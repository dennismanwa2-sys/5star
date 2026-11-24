"""Paired tests of plant coverage vs extra general lessons vs the current teacher.

Run on new islands only; never loads a saved Adam. Extra-general and plant-focused
arms have the same two daily slots. Defaults: four seeds, 240 days, 96x96 islands
(two winters). A 60-day 48x48 run is only a quick check, not a keep/drop decision. The added
transfer probe waits 43/47 days, beyond every teacher's maximum of 40 days. Existing
biology exams are unchanged. No English file is needed: this tests the slow model.
"""
import argparse
import copy
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import aibot, bioexams as bio, engine, exams, plant_teaching as pt, slowmodel as sm
from sim.world import CLAY


def input_diagnostic(seed=11):
    from sim.world import World
    world = World(seed, 5, 5)
    rows, example = [], None
    for r in range(32):
        pair = []
        for water in (True, 'sea'):
            a, z, d, u, v = bio.scene(world, random.Random(r), bio.SOIL, bio.SUMMER,
                                    True, 20, bio._reed, water)
            pair.append((sm.inputs(a, d, u, v), z[0]))
        identical = pair[0][0] == pair[1][0]
        rows.append({'scene_seed': r, 'identical_inputs': identical,
                     'fresh_plant': pair[0][1], 'sea_plant': pair[1][1]})
        if identical and pair[0][1] != pair[1][1] and example is None:
            example = {'scene_seed': r, 'shared_inputs': pair[0][0],
                       'fresh_plant': pair[0][1], 'sea_plant': pair[1][1]}
    return {'description': 'Current biology inputs: fresh vs sea water beside reeds; no training.',
            'pairs': len(rows), 'identical_input_pairs': sum(r['identical_inputs'] for r in rows),
            'fresh_survival': sum(r['fresh_plant'] for r in rows) / len(rows),
            'sea_survival': sum(r['sea_plant'] for r in rows) / len(rows),
            'caution': 'Input ambiguity, not an isolated cause of the saved-Adam score drop.',
            'example': example, 'rows': rows}


def transfer(world, brain):
    cases = [
        ('fruit_wet', bio._fruit, bio.SPRING, True, False, 'plant'),
        ('fruit_dry', bio._fruit, bio.SUMMER, False, False, 'plant'),
        ('bush_wet', bio._bush, bio.SUMMER, True, False, 'plant'),
        ('bush_dry', bio._bush, bio.SUMMER, False, False, 'plant'),
        ('reed_near_water', bio._reed, bio.SUMMER, True, True, 'plant'),
        ('reed_away', bio._reed, bio.SPRING, True, False, 'plant'),
        ('bush_fruit', bio._bush, bio.SPRING, True, False, 'fruit'),
        ('fruit_rotted', bio._fruit, bio.SPRING, True, False, 'things'),
    ]
    rows = []
    for n, (name, put, season, wet, water, watch) in enumerate(cases):
        guesses, reals, same = [], [], []
        for r in range(8):
            days = 43 if r % 2 else 47
            rng = random.Random(world.seed * 2000003 + n * 100 + r + 89000000)
            look0, look1, _, warm0, warm1 = bio.scene(world, rng, CLAY, season, wet, days, put, water)
            guesses.append(brain.slow.predict(sm.inputs(look0, days, warm0, warm1))[sm.CHANGES.index(watch)])
            reals.append(look1[sm.LOOK.index(watch)])
            same.append(look0[sm.LOOK.index(watch)])
        mean = lambda values: sum(values) / len(values)
        rows.append({'test': name, 'expected': mean(guesses), 'real': mean(reals),
                     'no_change': mean(same)})
    mae = sum(abs(r['expected'] - r['real']) for r in rows) / len(rows)
    return {'score': round(100 * (1 - mae), 2),
            'newborn': round(100 * (1 - sum(r['real'] for r in rows) / len(rows)), 2),
            'no_change': round(100 * (1 - sum(abs(r['no_change'] - r['real']) for r in rows)
                                     / len(rows)), 2),
            'rows': rows}


def run(job, extra_probe=None, size=48):
    seed, arm, days = job
    aibot.set_budget(0)
    pt.PLANT_TIMELAPSE = arm != 'baseline'
    pt.SAMPLING = 'general' if arm == 'extra_general' else 'plants'
    world = engine.new_world(seed, size=size, brain='neural')
    began = time.monotonic()
    for i in range(days * 96):
        engine.step(world)
        if (i + 1) % (20 * 96) == 0:
            print(f'seed {seed}, {arm}: {(i+1)//96} days', file=sys.stderr, flush=True)
    bot = next(b for b in world.bots if b.is_main)
    brain = bot.brain
    before = copy.deepcopy(brain.to_dict())
    biology = bio.take_exam(world, bot)
    physics = exams.take_exam(world, bot)
    extended = transfer(world, brain)
    extra = extra_probe(world, brain) if extra_probe else None
    assert before == brain.to_dict(), 'Evaluation must not train or alter his brain'
    focus = ('bush_wet_summer', 'reed_by_water', 'fruit_wet_soil_spring')
    focus_rows = [r for r in biology['rows'] if r['test'] in focus]
    return {'seed': seed, 'arm': arm, 'days': days, 'size': size,
            'biology': biology['score'], 'biology_newborn': biology['newborn'],
            'biology_no_change': biology['no_change'],
            'focus_score': round(100 * (1 - sum(abs(r['expected'] - r['real']) for r in focus_rows)
                                            / len(focus_rows)), 2),
            'biology_rows': biology['rows'], 'physics': physics['score'],
            'bad_dreams': sum('body failed' in e['text'] for e in world.history),
            'reading_level': brain.reading['level'], 'compared_revisits': brain.slow.checks,
            'lessons': brain.slow.shown, 'extra_lessons': brain.slow.extra_shown,
            'plant_lessons': brain.slow.plant_shown,
            'transfer': extended, 'extra_probe': extra,
            'seconds': round(time.monotonic() - began, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--days', type=int, default=240)
    ap.add_argument('--size', type=int, default=96)
    ap.add_argument('--seeds', nargs='+', type=int, default=[11, 13, 29, 37])
    ap.add_argument('--arms', nargs='+', choices=['baseline', 'extra_general', 'plants'],
                    default=['baseline', 'extra_general', 'plants'])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--diagnose-inputs', action='store_true',
                    help='check freshwater/sea input ambiguity without training any brain')
    args = ap.parse_args()
    if args.diagnose_inputs:
        print(json.dumps(input_diagnostic(args.seeds[0])), flush=True)
        return
    jobs = [(seed, arm, args.days) for seed in args.seeds for arm in args.arms]
    if args.workers == 1:
        for job in jobs:
            print(json.dumps(run(job, size=args.size)), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(run, job, size=args.size) for job in jobs]):
                print(json.dumps(future.result()), flush=True)


if __name__ == '__main__':
    main()
