"""Paired mine-island clone runs. All production experimental flags stay False.

Forza names reachable things; GPT requests predictions and records actual
one-action observations. Adam alone chooses every action. No target metric or
private truth is written into his brain. Existing teacher safety stops apply.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import aibot, bioexams, books, bots, chemistry, dialogue, engine, english, learning as learning_mod, plant_teaching, ready, slowmodel, world, worldmodel
from sim.learning import act_name, action_parts, model_inputs
from tools.forza_sandbox import ForzaTeacher, GPTTeacher, clone_adam_into_sandbox


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def append(path, row):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row) + '\n')


def flags_off():
    flags = {'BOOK_EXPERIMENTS': books.BOOK_EXPERIMENTS,
             'CONDITIONAL_CONTEXT': slowmodel.CONDITIONAL_CONTEXT,
             'MATCHED_TIMELAPSE': bioexams.MATCHED_TIMELAPSE,
             'PLANT_TIMELAPSE': plant_teaching.PLANT_TIMELAPSE,
             'WATER_CUES': slowmodel.WATER_CUES, 'WINTER_PHYSICS': world.WINTER_PHYSICS}
    if any(value is not False for value in flags.values()):
        raise RuntimeError('Mine runs require every experimental flag False')
    return flags


def snapshot(w, seed, mode, elapsed_days, initial_fire):
    adam = next(b for b in w.bots if b.is_main)
    br = adam.brain
    fire = dict(w.teacher.get(str(adam.id), {}).get('fire', {}))
    lifetimes = [r['ticks'] for r in adam.lives] + [w.tick - adam.born_tick]
    reactions = chemistry.materials_made(w, adam.id)
    years = [sum(start < r.get('died_tick', 0) <= end for r in adam.lives)
             for start, end in ((max(0, w.tick - 2 * 120 * 96), w.tick - 120 * 96),
                                (max(0, w.tick - 120 * 96), w.tick))]
    claims = []
    from tools.book_experiments_test import EVAL_CLAIMS
    for text, expected in EVAL_CLAIMS:
        result = dialogue.verify_claim(w, text)
        claims.append({'claim': text, 'expected': expected, 'verdict': result['verdict']})
    checks = {
        'fire_learned_3_correct': bool(fire.get('learned')) and fire.get('correct', 0) >= 3,
        'fire_on_purpose_ge_10': br.fire_on_purpose >= 10,
        'reactions_ge_3': len(reactions) >= 3,
        'physics_ge_75': bool(w.exams) and w.exams[-1]['score'] >= 75,
        'longest_life_ge_120d': max(lifetimes) >= 120 * 96,
        'dreams_lt_3_last_year': w.tick >= 120 * 96 and years[-1] < 3,
    }
    return {'seed': seed, 'mode': mode, 'elapsed_days': elapsed_days, 'world_day': w.tick // 96,
            'fire_record': fire, 'fire_on_purpose': br.fire_on_purpose,
            'new_fire_on_purpose': br.fire_on_purpose - initial_fire,
            'reactions': reactions, 'physics': w.exams[-1]['score'] if w.exams else None,
            'longest_life_days': max(lifetimes) / 96,
            'bad_dreams_last_two_years': years,
            'dream_causes': dict(Counter(r['cause'] for r in adam.lives)),
            'ready': ready.check(w), 'goal2_checks': checks,
            'goal2_pass': all(checks.values()), 'claims': claims,
            'claim_accuracy': sum(c['verdict'] == c['expected'] for c in claims) / len(claims)}


def eligible_vision_row(row):
    """Every stated readiness/control gate is required; never trust a supplied eligible list."""
    record = row.get('fire_record', {})
    dreams = row.get('bad_dreams_last_two_years', [])
    checks = {
        'fire_learned_3_correct': bool(record.get('learned')) and record.get('correct', 0) >= 3,
        'fire_on_purpose_ge_10': row.get('fire_on_purpose', 0) >= 10,
        'reactions_ge_3': len(set(row.get('reactions', []))) >= 3,
        'physics_ge_75': row.get('physics') is not None and row['physics'] >= 75,
        'longest_life_ge_120d': row.get('longest_life_days', 0) >= 120,
        'dreams_lt_3_last_year': row.get('elapsed_days', 0) >= 120 and len(dreams) == 2 and dreams[-1] < 3,
    }
    readiness = row.get('ready', {})
    flags = row.get('flags', {})
    trials = row.get('controlled_trial_stats', {})
    return bool(row.get('mode') == 'combined' and row.get('elapsed_days', 0) >= 240
                and all(checks.values()) and row.get('goal2_checks') == checks
                and row.get('goal2_pass') is True and row.get('claim_accuracy', 0) >= .875
                and set(readiness) == {key for key, _, _ in ready.CHECKS}
                and all(value[0] is True for value in readiness.values())
                and row.get('source_hashes_unchanged') is True and row.get('origin_revealed') is False
                and set(flags) == set(flags_off()) and all(value is False for value in flags.values())
                and row.get('controlled_trials_enabled') is True and trials.get('pairs', 0) > 0
                and trials.get('input_alias_pairs') == 0)



def _step_toward(w, body, tx, ty):
    sx, sy = body.x, body.y
    cur_d = max(abs(sx - tx), abs(sy - ty))
    if cur_d == 0:
        return
    dirs = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
    # Run bounded radius-12 BFS FIRST to pick the true shortest detour step (avoiding U-pocket ping-pong).
    from collections import deque
    q = deque()
    seen = {(sx, sy)}
    closest = (cur_d, 10**9, None)
    for d_idx, (dx, dy) in enumerate(dirs):
        nx, ny = sx + dx, sy + dy
        if w.inside(nx, ny) and w.walkable(w.idx(nx, ny)):
            seen.add((nx, ny))
            q.append((nx, ny, d_idx, 1))
    while q:
        cx, cy, first_dir, depth = q.popleft()
        d = max(abs(cx - tx), abs(cy - ty))
        if (d, depth) < (closest[0], closest[1]):
            closest = (d, depth, first_dir)
            if d == 0:
                break
        if depth >= 12:
            continue
        for dx, dy in dirs:
            nx, ny = cx + dx, cy + dy
            if (nx, ny) not in seen and w.inside(nx, ny) and max(abs(nx - sx), abs(ny - sy)) <= 12:
                if w.walkable(w.idx(nx, ny)):
                    seen.add((nx, ny))
                    q.append((nx, ny, first_dir, depth + 1))
    if closest[2] is not None:
        body.brain.plan.append(('move', closest[2]))
        return
    # Fallback to 1-step greedy only if BFS could not reduce distance within radius 12.
    best_dir, best_d = None, cur_d
    for d_idx, (dx, dy) in enumerate(dirs):
        nx, ny = sx + dx, sy + dy
        if w.inside(nx, ny) and w.walkable(w.idx(nx, ny)):
            nd = max(abs(nx - tx), abs(ny - ty))
            if nd < best_d:
                best_d, best_dir = nd, d_idx
    if best_dir is not None:
        body.brain.plan.append(('move', best_dir))


def _guide_teacher_companion(w, body, adam):
    """Moderator teacher uses privileged terrain/poison truth in BOTH clone arms.

    Only the teacher's native action plan is affected; never Adam's observations,
    actions, rewards or discoveries. This is assisted-clone evidence, not an
    unassisted-survival benchmark or an observation-only teacher policy.
    """
    if not body.alive or not adam.alive or body.brain is None or body.brain.plan:
        return
    reach = bots.reach(w, body)
    # 1. Thirst: drink any fresh water in reach (river or lake) or walk toward nearest fresh water.
    if body.thirst < 0.65:
        for k, (kind, ti, _) in enumerate(reach):
            if kind == 'water' and w.ground[ti] in world.FRESH:
                body.brain.plan.append(('eat', k + 2))
                return
        best = None
        for dy in range(-12, 13):
            for dx in range(-12, 13):
                nx, ny = body.x + dx, body.y + dy
                if w.inside(nx, ny) and w.ground[w.idx(nx, ny)] in world.FRESH:
                    d = max(abs(dx), abs(dy))
                    if best is None or d < best[0]:
                        best = (d, nx, ny)
        if best is not None:
            _step_toward(w, body, best[1], best[2])
            return
    # 2. Hunger: eat safe fruit in reach or walk toward nearest safe fruiting bush.
    if body.hunger < 0.65:
        for k, (kind, ti, thing) in enumerate(reach):
            if kind == 'plant' and w.plant[ti] == world.BUSH and w.fruit[ti] > 0 and not w.poison[ti]:
                body.brain.plan.append(('eat', k + 2))
                return
            if kind == 'item' and thing.get('food', 0) > 0 and thing.get('poison', 0) <= 0:
                body.brain.plan.append(('eat', k + 2))
                return
        best = None
        for dy in range(-12, 13):
            for dx in range(-12, 13):
                nx, ny = body.x + dx, body.y + dy
                if w.inside(nx, ny):
                    ti = w.idx(nx, ny)
                    if w.plant[ti] == world.BUSH and w.fruit[ti] > 0 and not w.poison[ti]:
                        d = max(abs(dx), abs(dy))
                        if best is None or d < best[0]:
                            best = (d, nx, ny)
        if best is not None:
            _step_toward(w, body, best[1], best[2])
            return
    # 3. Warmth: stay beside a live fire if cold, or shelter under trees/hollow out of wind.
    if body.warmth < 0.55:
        if w.fires:
            fx, fy = min((w.xy(fi) for fi in w.fires), key=lambda p: max(abs(p[0] - body.x), abs(p[1] - body.y)))
            if max(abs(fx - body.x), abs(fy - body.y)) <= 1:
                body.brain.plan.append(('rest',))
                return
            _step_toward(w, body, fx, fy)
            return
        best = None
        for dy in range(-8, 9):
            for dx in range(-8, 9):
                nx, ny = body.x + dx, body.y + dy
                if w.inside(nx, ny):
                    ti = w.idx(nx, ny)
                    if w.walkable(ti) and (w.hollow(ti) or w.plant[ti] >= world.BUSH):
                        d = max(abs(dx), abs(dy))
                        if best is None or d < best[0]:
                            best = (d, nx, ny)
        if best is not None:
            if best[0] == 0:
                body.brain.plan.append(('rest',))
            else:
                _step_toward(w, body, best[1], best[2])
            return
    # 4. Energy / recovery: rest when tired or healing so teacher companions don't die of exhaustion.
    if body.energy < 0.45 or (body.health < 0.75 and body.thirst >= 0.65 and body.hunger >= 0.65 and body.warmth >= 0.55):
        body.brain.plan.append(('rest',))
        return
    # 5. Stay within hearing range of Adam.
    if max(abs(body.x - adam.x), abs(body.y - adam.y)) > 4:
        _step_toward(w, body, adam.x, adam.y)


def run_one(job):
    src, out_dir, seed, mode, maximum_days, *options = job
    controlled_trials = bool(options[0]) if options else False
    use_survival_planner = bool(options[1]) if len(options) > 1 else False
    out = Path(out_dir)
    name = f'mine-{mode}-{seed}'
    trace = out / (name + '-teacher.jsonl')
    source_hashes = {p: digest(p) for p in (src, english.path_for(src))}
    flags_off()
    prev_survival_planner = learning_mod.SURVIVAL_PLANNER
    learning_mod.SURVIVAL_PLANNER = use_survival_planner
    try:
        return _run_one_sim(src, out_dir, seed, mode, maximum_days, controlled_trials, use_survival_planner)
    finally:
        learning_mod.SURVIVAL_PLANNER = prev_survival_planner


def _run_one_sim(src, out_dir, seed, mode, maximum_days, controlled_trials, use_survival_planner):
    out = Path(out_dir)
    name = f'mine-{mode}-{seed}'
    trace = out / (name + '-teacher.jsonl')
    source_hashes = {p: digest(p) for p in (src, english.path_for(src))}
    aibot.set_budget(0)
    w = clone_adam_into_sandbox(src, mine_island=True, seed=seed)
    adam = next(b for b in w.bots if b.is_main)
    # Paired worlds have identical teacher bodies/habits, including the baseline.
    initial_fire = adam.brain.fire_on_purpose
    teachers = [ForzaTeacher(), GPTTeacher(name='GPT')]
    trial_stats = {'pairs': 0, 'input_alias_pairs': 0, 'different_outcome_pairs': 0}
    gpt_bot = engine.add_ai_bot(w, name='GPT')
    gpt_bot.x, gpt_bot.y = adam.x, adam.y
    teacher_bodies = {b.name: b for b in w.bots if b.name in ('Forza', 'GPT')}

    def in_hearing(teacher):
        body = teacher_bodies[teacher.name]
        return body.alive and max(abs(body.x - adam.x), abs(body.y - adam.y)) <= 7
    if mode == 'combined':
        for t in teachers:
            intro = t.introduce()
            adam.brain.hear(t.name, intro)
            append(trace, {'tick': w.tick, 'speaker': t.name, 'action': 'introduce', 'say': intro})
    prediction = {}
    capture = [False]
    original_decide = adam.brain.decide

    def observed_decide(obs, rng):
        action = original_decide(obs, rng)
        if capture[0]:
            target, tool = action_parts(obs, action)
            act = act_name(action)
            expected = adam.brain.model.predict(act, model_inputs(act, target, tool, obs=obs))
            prediction.update({'before': obs, 'action': list(action), 'expected': list(expected)})
        return action

    adam.brain.decide = observed_decide
    rows = []
    last_trial_day = -1
    start = time.monotonic()
    for tick in range(maximum_days * 96):
        for body in teacher_bodies.values():
            _guide_teacher_companion(w, body, adam)
        if mode == 'combined' and tick % 8 == 0:
            healthy = adam.alive and adam.sick <= 0 and min(adam.needs()) >= .55 and adam.fear <= .15
            for teacher in teachers:
                if not in_hearing(teacher):
                    append(trace, {'tick': w.tick, 'speaker': teacher.name, 'action': 'silent_out_of_hearing'})
                    continue
                if teacher.stopped and healthy:
                    teacher.resume()
                    append(trace, {'tick': w.tick, 'speaker': teacher.name, 'action': 'resume_after_recovery'})
                response = teacher.respond(w)
                append(trace, {'tick': w.tick, 'speaker': teacher.name, **response})
                if response['action'] in ('guide', 'teach_step'):
                    adam.brain.hear(teacher.name, response['say'])
            if in_hearing(teachers[0]) and not teachers[0].stopped:
                drills = teachers[0].drill_vocab(w, max_prompts=4)
                for drill in drills:
                    append(trace, {'tick': w.tick, 'speaker': 'Forza', 'drill': drill})
        day_idx = tick // 96
        if (controlled_trials and mode == 'combined' and tick % 8 == 0
                and day_idx > last_trial_day
                and in_hearing(teachers[1]) and not teachers[1].stopped):
            from tools.gpt_variable_trials import controlled_heat_trial, controlled_wetness_trial
            trial_seed = seed * 1000003 + w.tick * 97 + 1907
            if day_idx % 2 == 0:
                trial = controlled_wetness_trial(w, teachers[1], trial_seed)
            else:
                item_kind = ('stick', 'clay', 'fruit')[(day_idx // 2) % 3]
                trial = controlled_heat_trial(w, teachers[1], trial_seed, item_kind=item_kind)
            append(trace, {'tick': w.tick, 'speaker': 'GPT', **trial})
            if trial['action'] == 'controlled_variable_trial':
                last_trial_day = day_idx
                trial_stats['pairs'] += 1
                trial_stats['input_alias_pairs'] += trial['model_input_alias']
                trial_stats['different_outcome_pairs'] += trial['outcomes_differ']
        capture[0] = mode == 'combined' and tick % 8 == 0 and in_hearing(teachers[1]) and not teachers[1].stopped
        prediction.clear()
        engine.step(w)
        if prediction:
            actual = list(worldmodel.outcome(prediction['before'], bots.observe(w, adam)))
            append(trace, {'tick': w.tick, 'speaker': 'GPT', 'action': 'prediction_and_observation',
                           'chosen_by': 'Adam', 'primitive_action': prediction['action'],
                           'expected_before_feedback': prediction['expected'], 'actual': actual,
                           'model_note': 'observational single-action comparison; not a controlled causal trial'})
        elapsed_days = (tick + 1) // 96
        if tick + 1 in (120 * 96, 240 * 96):
            row = snapshot(w, seed, mode, elapsed_days, initial_fire)
            save = out / (name + f'-{elapsed_days}d.json.gz')
            engine.save(w, str(save))
            # English is attached read-only in-memory and is saved only to clone sidecars.
            ep = english.path_for(str(save))
            shutil.copy2(english.path_for(src), ep)
            row.update({'save': str(save), 'seconds': time.monotonic() - start,
                        'source_hashes_unchanged': all(digest(p) == h for p, h in source_hashes.items()),
                        'flags_policy': 'all six experimental flags False; no runtime overrides',
                        'teacher_turns': [t.lessons_given for t in teachers],
                        'origin_revealed': any(t.origin_revealed for t in teachers)})
            row['flags'] = flags_off()
            row['survival_planner'] = use_survival_planner
            row['teacher_privilege_policy'] = 'terrain/water/poison truth steers teacher bodies only in both arms; never passed to Adam'
            row['controlled_trials_enabled'] = controlled_trials
            row['controlled_trial_stats'] = dict(trial_stats)
            rows.append(row)
            append(out / (name + '-metrics.jsonl'), row)
        if tick % (30 * 96) == 0:
            print(json.dumps({'seed': seed, 'mode': mode, 'elapsed_days': tick // 96}), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--save', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--seeds', nargs='+', type=int, default=[11, 13, 29, 37])
    ap.add_argument('--days', type=int, default=240)
    ap.add_argument('--controlled-trials', action='store_true',
                    help='add one safety/hearing-gated matched wet/dry demonstration per day on combined clones')
    ap.add_argument('--survival-planner', action='store_true',
                    help='enable default-False SURVIVAL_PLANNER Brain v2 controller inside worker clones')
    args = ap.parse_args()
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    # First copy inputs to the run directory. Workers never write either original.
    source = Path(args.save).resolve()
    clone = out / 'adam-input.json.gz'
    if clone.exists() or Path(english.path_for(str(clone))).exists():
        raise FileExistsError('Refusing to overwrite an existing mine input snapshot')
    shutil.copy2(source, clone)
    shutil.copy2(english.path_for(str(source)), english.path_for(str(clone)))
    jobs = [(str(clone), str(out), s, mode, args.days, args.controlled_trials, args.survival_planner)
            for s in args.seeds for mode in ('baseline', 'combined')]
    source_files = list((Path(__file__).resolve().parents[1] / 'sim').glob('*.py')) + [
        Path(__file__).resolve(), Path(__file__).with_name('forza_sandbox.py').resolve(),
        Path(__file__).with_name('book_experiments_test.py').resolve()]
    if args.controlled_trials:
        source_files.append(Path(__file__).resolve().with_name('gpt_variable_trials.py'))
    source_hashes = {str(p): digest(p) for p in source_files}
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_one, job) for job in jobs]
        for future in as_completed(futures):
            rows.extend(future.result())
            (out / 'mine-partial.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    unchanged = all(digest(p) == h for p, h in source_hashes.items())
    result = {'rows': rows, 'source_hashes': source_hashes, 'source_hashes_unchanged': unchanged,
              'eligible_vision_clones': [r['save'] for r in rows if unchanged and eligible_vision_row(r)]}
    (out / 'mine-final.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
