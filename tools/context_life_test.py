"""Candidate context comparison on fresh islands; never loads saved Adam.

Original general lessons are retained. Optional matched labs train only the
conditional correction, with equal extra dose in experimental arms. Legacy exams stay
unchanged. A separately labelled conditional probe explicitly states lab programs.
"""
import argparse
import copy
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import aibot, bioexams as bio, engine, exams, plant_teaching as pt, slowmodel as sm
from sim.world import SOIL, CLAY
from tools.plant_teaching_test import transfer


def conditional_probe(world, brain):
    state = copy.deepcopy(brain.to_dict())
    rows = []
    for n, (kind, put) in enumerate((('fruit', bio._fruit), ('bush', bio._bush))):
        for wet in (False, True):
            program = 'kept_wet' if wet else 'kept_dry'
            guesses, actual = [], []
            for repeat in range(16):
                days = 13 if repeat % 2 else 27
                rng = random.Random(world.seed * 1000003 + 230000000 + n * 1000 + int(wet) * 100 + repeat)
                # Program and horizon are specified before the scratch outcome.
                before, after, _, warm0, _ = bio.scene(world, rng,
                    SOIL if repeat % 2 else CLAY, bio.SPRING if repeat % 3 else bio.SUMMER,
                    wet, days, put, False)
                x = sm.inputs(before, days, warm0, warm0, program=program)
                guesses.append(brain.slow.predict(x)[sm.CHANGES.index('plant')])
                actual.append(after[sm.LOOK.index('plant')])
            rows.append({'kind': kind, 'program': program,
                         'mse': sum((a-b)**2 for a, b in zip(guesses, actual))/len(actual)})
    assert state == brain.to_dict(), 'Probe changed the learner'
    return {'label': 'Conditional lab probe; not the legacy biology score', 'rows': rows,
            'plant_mse': sum(r['mse'] for r in rows)/len(rows)}


def run(seed, arm, days, size, matched_teaching=False):
    began = time.monotonic()
    aibot.set_budget(0)
    original_inputs = sm.inputs
    sham = random.Random(seed + 220000000)
    sham_cycle = []
    def annotated(look, waited, then, now, program=None):
        if arm == 'scrambled' and program is not None:
            if matched_teaching:
                if not sham_cycle:
                    sham_cycle.extend(bio.MATCHED_PROGRAMS)
                    sham.shuffle(sham_cycle)
                program = sham_cycle.pop()  # balanced each triad, independent of outcomes
            else:
                program = sham.choice(('kept_wet', 'kept_dry'))
        elif arm == 'constant' and program is not None:
            program = 'uncontrolled'
        return original_inputs(look, waited, then, now, program=program)
    use_matched = matched_teaching and arm != 'legacy'
    with patch.object(sm, 'CONDITIONAL_CONTEXT', arm in ('context', 'scrambled', 'constant')), \
         patch.object(bio, 'MATCHED_TIMELAPSE', use_matched), \
         patch.object(sm, 'WATER_CUES', False), patch.object(pt, 'PLANT_TIMELAPSE', False):
        world = engine.new_world(seed, size=size, brain='neural')
        with patch.object(sm, 'inputs', annotated):
            for tick in range(days * 96):
                engine.step(world)
                if (tick + 1) % (30 * 96) == 0:
                    print(f'{seed} {arm}: {(tick+1)//96} days', file=sys.stderr, flush=True)
        bot = next(b for b in world.bots if b.is_main)
        saved = copy.deepcopy(bot.brain.to_dict())
        legacy = bio.take_exam(world, bot)
        physics = exams.take_exam(world, bot)
        extended = transfer(world, bot.brain)
        probe = conditional_probe(world, bot.brain)
        assert saved == bot.brain.to_dict(), 'Evaluation changed the brain'
        return {'seed': seed, 'arm': arm, 'days': days, 'size': size,
                'matched_teaching': use_matched,
                'legacy_biology': legacy['score'], 'legacy_biology_rows': legacy['rows'],
                'physics': physics['score'],
                'bad_dreams': sum('body failed' in e['text'] for e in world.history),
                'general_lessons': bot.brain.slow.shown, 'revisits': bot.brain.slow.checks,
                'matched_lessons': bot.brain.slow.matched_shown,
                'longer_wait': extended, 'conditional_probe': probe,
                'input_layout': bot.brain.slow.to_dict()['input_layout'],
                'seconds': round(time.monotonic()-began, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--days', type=int, default=240)
    ap.add_argument('--size', type=int, default=96)
    ap.add_argument('--seeds', type=int, nargs='+', default=[11, 13, 29, 37])
    ap.add_argument('--matched-teaching', action='store_true',
                    help='Supplementary specialist-only labs in every arm except legacy; defaults off')
    ap.add_argument('--arms', nargs='+', choices=['legacy','baseline','context','scrambled','constant'],
                    default=['baseline','context','scrambled'])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    with Path(a.output).open('x', encoding='utf-8', buffering=1) as stream:
        jobs = [(s, arm, a.days, a.size, a.matched_teaching) for s in a.seeds for arm in a.arms]
        if a.workers == 1:
            for job in jobs:
                stream.write(json.dumps(run(*job))+'\n')
        else:
            with ProcessPoolExecutor(max_workers=a.workers) as pool:
                for future in as_completed([pool.submit(run,*job) for job in jobs]):
                    stream.write(json.dumps(future.result())+'\n')


if __name__ == '__main__':
    main()
