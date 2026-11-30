"""Candidate 2 paired-stream gate. Fresh islands only; Forza owns 60-day runs.

Probe banks adapted from Forza's diag_same_stream.py. Record program labels from
actual selected lessons, never from the last candidate considered by the teacher.
"""
import copy
import argparse
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import aibot, bioexams as bio, engine, plant_teaching as pt, slowmodel as sm
from sim import world as world_mod
from sim.bots import observe
from sim.experiments import _scratch
from sim.world import CLAY, DAYS_PER_SEASON, SOIL, TICKS_PER_DAY


def build_probe_bank(world):
    """Precompute all read-only scratch probe scenes ONCE per world/seed."""
    # 1. Legacy bio.take_exam bank (exact same seeds as bio.take_exam)
    base = world.seed * 104729 + world.tick
    legacy_bank = []
    for n, (name, q) in enumerate(bio.QUESTIONS.items()):
        if name in bio.WINTER_QUESTIONS and not world_mod.WINTER_PHYSICS:
            continue
        key = q[6]
        k = sm.CHANGES.index(key)
        scenes = []
        for r in range(bio.REPEATS):
            look0, look1, days, warm0, warm1 = bio.run(world, name, base + 1000 * n + r)
            scenes.append((look0, days, warm0, warm1, look1[sm.LOOK.index(key)]))
        legacy_bank.append((name, k, scenes))

    # 2. Longer-wait transfer bank (exact same seeds as tools/plant_teaching_test.py)
    cases = [
        ("fruit_wet", bio._fruit, bio.SPRING, True, False, "plant"),
        ("fruit_dry", bio._fruit, bio.SUMMER, False, False, "plant"),
        ("bush_wet", bio._bush, bio.SUMMER, True, False, "plant"),
        ("bush_dry", bio._bush, bio.SUMMER, False, False, "plant"),
        ("reed_near_water", bio._reed, bio.SUMMER, True, True, "plant"),
        ("reed_away", bio._reed, bio.SPRING, True, False, "plant"),
        ("bush_fruit", bio._bush, bio.SPRING, True, False, "fruit"),
        ("fruit_rotted", bio._fruit, bio.SPRING, True, False, "things"),
    ]
    wait_bank = []
    for n, (name, put, season, wet, water, watch) in enumerate(cases):
        k = sm.CHANGES.index(watch)
        scenes = []
        for r in range(8):
            days = 43 if r % 2 else 47
            rng = random.Random(world.seed * 2000003 + n * 100 + r + 89000000)
            look0, look1, _, warm0, warm1 = bio.scene(world, rng, CLAY, season, wet, days, put, water)
            scenes.append((look0, days, warm0, warm1, look1[sm.LOOK.index(watch)]))
        wait_bank.append((name, k, scenes))

    # 3. tools/context_life_test.conditional_probe bank
    cond_bank = []
    for n, (kind, put) in enumerate((("fruit", bio._fruit), ("bush", bio._bush))):
        for wet in (False, True):
            program = "kept_wet" if wet else "kept_dry"
            scenes = []
            for repeat in range(16):
                days = 13 if repeat % 2 else 27
                rng = random.Random(
                    world.seed * 1000003 + 230000000 + n * 1000 + int(wet) * 100 + repeat
                )
                before, after, _, warm0, _ = bio.scene(
                    world,
                    rng,
                    SOIL if repeat % 2 else CLAY,
                    bio.SPRING if repeat % 3 else bio.SUMMER,
                    wet,
                    days,
                    put,
                    False,
                )
                scenes.append((before, days, warm0, program, after[sm.LOOK.index("plant")]))
            cond_bank.append((kind, program, scenes))

    # 4. Same-start ambiguous probe (initial_dry <= 0.2: kept_wet vs uncontrolled)
    ambig_bank = []
    for i in range(48):
        seed = world.seed * 1000003 + 240000000 + i
        rng = random.Random(seed)
        ground = rng.choice((SOIL, CLAY))
        season = rng.choice((bio.SPRING, bio.SUMMER))
        days = 13 if i % 2 else 27
        kind = "fruit" if i % 3 else "bush"
        growth = rng.uniform(0.45, 1.0)
        init_dry = rng.choice((0.05, 0.1, 0.2))
        for kept in (False, True):
            sw, actor = _scratch(world, random.Random(seed))
            for j in range(sw.w * sw.h):
                sw.ground[j], sw.height[j], sw.dry[j] = SOIL, 0.2, 0.1
            idx = sw.idx(2, 2)
            sw.ground[idx] = ground
            sw.tick = season * DAYS_PER_SEASON * TICKS_PER_DAY + 9 * TICKS_PER_DAY // 24
            (bio._fruit if kind == "fruit" else bio._bush)(sw, idx)
            if kind == "bush":
                sw.growth[idx] = growth
            sw.dry[idx] = init_dry
            before = observe(sw, actor)
            warm = sm.warmth_of(before["felt_temp"])
            prog = "kept_wet" if kept else "uncontrolled"
            for _ in range(days * TICKS_PER_DAY):
                sw.weather = "clear"
                if kept:
                    sw.dry[idx] = min(sw.dry[idx], 0.2)
                sw.step_world()
            after = sm.spot_look(observe(sw, actor))
            ambig_bank.append((sm.spot_look(before), days, warm, prog, after[sm.LOOK.index("plant")]))

    return legacy_bank, wait_bank, cond_bank, ambig_bank


def score_bank(banks, base_model, specialist=None, use_prog_for_spec=True):
    legacy_bank, wait_bank, cond_bank, ambig_bank = banks

    # Legacy bio (always unknown context)
    errs = []
    for _, k, scenes in legacy_bank:
        g = sum(base_model.predict(sm.inputs(l0, d, w0, w1))[k] for l0, d, w0, w1, _ in scenes) / len(scenes)
        r = sum(y for _, _, _, _, y in scenes) / len(scenes)
        errs.append(abs(g - r))
    bio_score = round(100 * (1 - sum(errs) / len(errs)))

    # Longer-wait transfer (always unknown context)
    werrs = []
    for _, k, scenes in wait_bank:
        g = sum(base_model.predict(sm.inputs(l0, d, w0, w1))[k] for l0, d, w0, w1, _ in scenes) / len(scenes)
        r = sum(y for _, _, _, _, y in scenes) / len(scenes)
        werrs.append(abs(g - r))
    wait_score = round(100 * (1 - sum(werrs) / len(werrs)), 2)

    # Conditional probes
    target = specialist if specialist is not None else base_model
    ctx_on = specialist is not None
    k_plant = sm.CHANGES.index("plant")
    with patch.object(sm, "CONDITIONAL_CONTEXT", ctx_on):
        cell_mses = []
        for _, _, scenes in cond_bank:
            mses = []
            for before, days, warm0, prog, real in scenes:
                x = sm.inputs(before, days, warm0, warm0, program=(prog if use_prog_for_spec else None))
                g = target.predict(x)[k_plant]
                mses.append((g - real) ** 2)
            cell_mses.append(sum(mses) / len(mses))
        cond_mse = sum(cell_mses) / len(cell_mses)

        amb_mses = []
        for before, days, warm, prog, real in ambig_bank:
            x = sm.inputs(before, days, warm, warm, program=(prog if use_prog_for_spec else None))
            g = target.predict(x)[k_plant]
            amb_mses.append((g - real) ** 2)
        amb_mse = sum(amb_mses) / len(amb_mses)

    return {
        "legacy_biology": bio_score,
        "longer_wait": wait_score,
        "cond_probe_mse": round(cond_mse, 5),
        "ambig_probe_mse": round(amb_mse, 5),
    }


def base_state(model):
    state = copy.deepcopy(model.to_dict())
    state.pop('conditional', None)
    return state


def record_baseline_stream(seed, days, size):
    aibot.set_budget(0)
    stream = []
    original_inputs, original_learn = sm.inputs, sm.SlowModel.learn

    def annotated(look, waited, then, now, program=None):
        # Carry metadata even in baseline; the disabled learner strips it.
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            return original_inputs(look, waited, then, now, program=program)

    with patch.object(sm, 'CONDITIONAL_CONTEXT', False), patch.object(sm, 'WATER_CUES', False), \
            patch.object(pt, 'PLANT_TIMELAPSE', False):
        world = engine.new_world(seed, size=size, brain='neural')
        bot = next(b for b in world.bots if b.is_main)

        def recording(model, x, real, counts=True):
            if model is getattr(bot.brain, 'slow', None):
                base_x, code = model._split(x)
                stream.append({'x': base_x, 'real': list(real), 'counts': counts,
                               'program': code})
            return original_learn(model, x, real, counts=counts)

        with patch.object(sm, 'inputs', annotated), patch.object(sm.SlowModel, 'learn', recording):
            for _ in range(days * TICKS_PER_DAY):
                engine.step(world)
    return world, bot, stream


def run(seed, days, size):
    world, bot, stream = record_baseline_stream(seed, days, size)
    banks = build_probe_bank(world)
    with patch.object(sm, 'CONDITIONAL_CONTEXT', False):
        baseline = sm.SlowModel()
        for ev in stream:
            baseline.learn(ev['x'], ev['real'], counts=ev['counts'])
        # The live source also counts teacher presentations. Compare all learned state.
        source = base_state(bot.brain.slow)
        replayed = base_state(baseline)
        for key in ('spots', 'shown', 'extra_shown', 'plant_shown'):
            source.pop(key, None)
            replayed.pop(key, None)
        assert source == replayed, 'Recorded stream does not reproduce the live base'
        baseline_metrics = score_bank(banks, baseline, use_prog_for_spec=False)
    results = {}
    sham = random.Random(seed + 220000000)
    for arm in ('context', 'scrambled'):
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            model = sm.SlowModel()
            for ev in stream:
                code = ev['program']
                if code is not None and arm == 'scrambled':
                    code = sham.choice((-1., 1.))
                x = ev['x']
                if code is not None:
                    x = x[:-3] + [1., code] + x[-3:]
                model.learn(x, ev['real'], counts=ev['counts'])
            assert base_state(model) == base_state(baseline), 'Conditional training changed the base'
            before = copy.deepcopy(model.to_dict())
            metrics = score_bank(banks, model, specialist=model)
            assert before == model.to_dict(), 'Read-only probes changed model/replay'
            assert metrics['legacy_biology'] == baseline_metrics['legacy_biology']
            assert metrics['longer_wait'] == baseline_metrics['longer_wait']
            results[arm] = metrics
    return {'seed': seed, 'days': days, 'size': size, 'stream_length': len(stream),
            'known_lessons': sum(ev['program'] is not None for ev in stream),
            'base_state_exact': True, 'baseline': baseline_metrics, **results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--days', type=int, default=60)
    parser.add_argument('--size', type=int, default=48)
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 13, 29, 37])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with Path(args.output).open('x', encoding='utf-8', buffering=1) as stream:
        for seed in args.seeds:
            stream.write(json.dumps(run(seed, args.days, args.size)) + '\n')


if __name__ == '__main__':
    main()
