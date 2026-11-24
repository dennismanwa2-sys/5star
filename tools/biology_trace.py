"""Read-only biology probes around learning updates in fresh normal lives.

Fixed scratch scenes stop changing test questions from looking like forgetting.
The trace records immediate changes after revisits/general/extra plant lessons,
including each update's normal replay. This is attribution along a trajectory,
not proof of the counterfactual cause of a difference between two lives.
"""
import argparse
import copy
import hashlib
import json
import random
import sys
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import aibot, bioexams as bio, engine, exams, plant_teaching as pt, slowmodel as sm
from sim import world as world_mod


def fixed_probes(world):
    before = copy.deepcopy(world.to_dict())
    rows = []
    for n, (name, q) in enumerate(bio.QUESTIONS.items()):
        if name in bio.WINTER_QUESTIONS and not world_mod.WINTER_PHYSICS:
            continue
        scenes = []
        for r in range(bio.REPEATS):
            a, z, days, u, v = bio.run(world, name, world.seed * 104729 + 910000000 + n * 1000 + r)
            scenes.append((sm.inputs(a, days, u, v), z[sm.LOOK.index(q[6])]))
        rows.append((name, sm.CHANGES.index(q[6]), scenes))
    assert before == world.to_dict(), 'Probe construction changed the live world/RNG'
    return rows


def measure(model, probes):
    rows = []
    for name, channel, scenes in probes:
        guess = sum(model.predict(x)[channel] for x, _ in scenes) / len(scenes)
        real = sum(y for _, y in scenes) / len(scenes)
        rows.append({'test': name, 'expected': guess, 'real': real})
    return {'score': 100 * (1 - sum(abs(r['expected'] - r['real']) for r in rows) / len(rows)),
            'rows': rows}


def run(seed, arm, days=240, size=96, instrument=True):
    aibot.set_budget(0)
    with patch.object(pt, 'PLANT_TIMELAPSE', arm == 'plants'), patch.object(pt, 'SAMPLING', 'plants'):
        world = engine.new_world(seed, size=size, brain='neural')
        bot = next(b for b in world.bots if b.is_main)
        probes = fixed_probes(world)
        initial = measure(sm.SlowModel(), probes)
        source = ['revisit']
        origins = deque(maxlen=sm.REPLAY_KEEP)
        daily, biggest, curve = {}, [], [{'day': 0, **initial, 'replay_sources': {}}]
        learn = sm.SlowModel.learn
        general, extra = bio.timelapse, pt.timelapse

        def wrapped_general(w, b):
            old = source[0]
            source[0] = 'general_lesson'
            try:
                return general(w, b)
            finally:
                source[0] = old

        def wrapped_extra(w, b):
            old = source[0]
            source[0] = 'plant_lesson'
            try:
                return extra(w, b)
            finally:
                source[0] = old

        def wrapped_learn(model, x, real, counts=True):
            if model is not getattr(bot.brain, 'slow', None):
                return learn(model, x, real, counts=counts)
            before = measure(model, probes)
            result = learn(model, x, real, counts=counts)
            after = measure(model, probes)
            label = source[0]
            origins.append(label)
            key = (world.tick // 96, label)
            row = daily.setdefault(key, {'day': key[0], 'source': label, 'updates': 0,
                                         'net_score_delta': 0., 'negative_updates': 0})
            delta = after['score'] - before['score']
            row['updates'] += 1
            row['net_score_delta'] += delta
            row['negative_updates'] += delta < 0
            event = {'tick': world.tick, 'day': world.tick / 96, 'source': label,
                     'score_before': before['score'], 'score_after': after['score'],
                     'delta': delta, 'predictions_before': before['rows'],
                     'predictions_after': after['rows'], 'replay_sources': dict(Counter(origins))}
            biggest.append(event)
            biggest.sort(key=lambda e: e['delta'])
            del biggest[12:]
            assert len(origins) == len(model.memory)
            return result

        def live():
            for i in range(days * 96):
                engine.step(world)
                if (i + 1) % (5 * 96) == 0 or i + 1 == days * 96:
                    state = copy.deepcopy(bot.brain.slow.to_dict())
                    curve.append({'day': (i + 1) / 96, **measure(bot.brain.slow, probes),
                                  'replay_sources': dict(Counter(origins))})
                    assert state == bot.brain.slow.to_dict()
                if (i + 1) % (30 * 96) == 0:
                    print(f'trace seed {seed}, {arm}: {(i+1)//96} days', file=sys.stderr, flush=True)

        if instrument:
            with patch.object(sm.SlowModel, 'learn', wrapped_learn), \
                 patch.object(bio, 'timelapse', wrapped_general), \
                 patch.object(pt, 'timelapse', wrapped_extra):
                live()
        else:
            live()
        final = measure(bot.brain.slow, probes)
        if instrument:
            assert abs(sum(r['net_score_delta'] for r in daily.values()) -
                       (final['score'] - initial['score'])) < 1e-7, 'Unattributed score change'
        # Fingerprint before ordinary exams add their usual log entries.
        fingerprint = hashlib.sha256(json.dumps(world.to_dict(), sort_keys=True).encode()).hexdigest()
        saved = copy.deepcopy(bot.brain.to_dict())
        biology, physics = bio.take_exam(world, bot), exams.take_exam(world, bot)
        assert saved == bot.brain.to_dict()
        return {'seed': seed, 'arm': arm, 'days': days, 'size': size,
                'world_sha256_before_final_exams': fingerprint,
                'fixed_initial': initial, 'fixed_final': final, 'curve': curve,
                'daily_updates': list(daily.values()), 'largest_drops': biggest,
                'standard_biology': biology['score'], 'standard_physics': physics['score'],
                'bad_dreams': sum('body failed' in e['text'] for e in world.history),
                'compared_revisits': bot.brain.slow.checks}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--days', type=int, default=240)
    ap.add_argument('--size', type=int, default=96)
    ap.add_argument('--seeds', nargs='+', type=int, default=[11, 13, 29, 37])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    jobs = [(s, a, args.days, args.size) for s in args.seeds for a in ('baseline', 'plants')]
    with Path(args.output).open('x', encoding='utf-8', buffering=1) as stream:
        if args.workers == 1:
            for job in jobs:
                stream.write(json.dumps(run(*job)) + '\n')
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for future in as_completed([pool.submit(run, *job) for job in jobs]):
                    stream.write(json.dumps(future.result()) + '\n')


if __name__ == '__main__':
    main()
