"""Test known experimental plans, not hidden future information in ordinary life.

Scratch learners get an arbitrary code for a moisture-control program assigned
before a scene runs. The outcome still comes from world rules. Controls hide,
hold constant or scramble that code. Candidate 2 keeps base weights/replay separate;
these extended test learners must never be loaded as Adam's saved SlowModel.
"""
import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import bioexams as bio, slowmodel as sm
from sim.bots import observe
from sim.experiments import _scratch
from sim.world import World, SOIL, CLAY, TICKS_PER_DAY, DAYS_PER_SEASON


class ConditionalLearner:
    """Candidate 2: equal base training in all arms, isolated conditional correction."""

    def __init__(self, base=None):
        self.model = copy.deepcopy(base) if base is not None else sm.SlowModel()

    @staticmethod
    def inputs(x, context):
        known, code = context
        # Arbitrary scratch codebook: 0/1 maps to -1/+1; constant .5 maps to 0.
        pair = [1., 2. * code - 1.] if known else [0., 0.]
        return x[:sm.N_IN - 3] + pair + x[-3:]

    def learn(self, example, context):
        from unittest.mock import patch
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            return self.model.learn(self.inputs(example['x'], context), example['real'], counts=False)

    def predict(self, example, context):
        from unittest.mock import patch
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            return self.model.predict(self.inputs(example['x'], context))


def scene(world, seed, setup, maintained):
    """The treatment is specified before the outcome, never inferred afterward."""
    sw, actor = _scratch(world, random.Random(seed))
    for i in range(sw.w * sw.h):
        sw.ground[i], sw.height[i], sw.dry[i] = SOIL, .2, .1
    i = sw.idx(2, 2)
    sw.ground[i] = setup['ground']
    sw.tick = setup['season'] * DAYS_PER_SEASON * TICKS_PER_DAY + 9 * TICKS_PER_DAY // 24
    (bio._fruit if setup['kind'] == 'fruit' else bio._bush)(sw, i)
    if setup['kind'] == 'bush':
        sw.growth[i] = setup['growth']
    sw.dry[i] = setup['initial_dry']
    before = observe(sw, actor)
    # Only information available at the start. No final temperature/outcome feature.
    warm = sm.warmth_of(before['felt_temp'])
    x = sm.inputs(sm.spot_look(before), setup['days'], warm, warm)
    for _ in range(setup['days'] * TICKS_PER_DAY):
        sw.weather = 'clear'
        if maintained:
            sw.dry[i] = min(sw.dry[i], .2)
        sw.step_world()
    after = sm.spot_look(observe(sw, actor))
    return {'x': x, 'real': [after[sm.LOOK.index(c)] for c in sm.CHANGES]}


def dataset(world, count, offset, waits, flip):
    samples = []
    for i in range(count):
        seed = world.seed * 1000003 + offset + i
        rng = random.Random(seed)
        setup = {'kind': rng.choice(('fruit', 'bush')), 'ground': rng.choice((SOIL, CLAY)),
                 'season': rng.choice((bio.SPRING, bio.SUMMER)), 'days': rng.choice(waits),
                 'growth': rng.uniform(.45, 1.), 'initial_dry': rng.choice((.05, .1, .2))}
        # Assign BOTH true and sham codes before either outcome is observed.
        plans = [{'maintained': keep, 'code': int(keep) ^ flip, 'sham': rng.randrange(2)}
                 for keep in (False, True)]
        pair = []
        for plan in plans:
            example = scene(world, seed, setup, plan['maintained'])
            pair.append({**example, **plan, 'scene_seed': seed, 'setup': setup})
        assert pair[0]['x'] == pair[1]['x'], 'Only the known future program may distinguish a pair'
        samples.extend(pair)
    return samples


def context(example, arm):
    if arm == 'known_plan':
        return (1., float(example['code']))
    if arm == 'scrambled_plan':
        return (1., float(example['sham']))
    if arm == 'constant_plan':
        return (1., .5)
    if arm == 'hidden_plan':
        return (0., 0.)
    raise ValueError(arm)


def measure(learner, samples, arm):
    state = copy.deepcopy(learner.model.to_dict())
    k = sm.CHANGES.index('plant')
    mse, mae, full = 0., 0., 0.
    for example in samples:
        guess = learner.predict(example, context(example, arm))
        error = guess[k] - example['real'][k]
        mse += error * error
        mae += abs(error)
        full += sum(abs(g - y) for g, y in zip(guess, example['real'])) / len(guess)
    assert state == learner.model.to_dict(), 'Evaluation must not train or change replay'
    return {'plant_mse': mse / len(samples), 'plant_mae': mae / len(samples),
            'all_channel_mae': full / len(samples)}


def run(seed, train_pairs=256, test_pairs=96):
    world = World(seed, 5, 5)
    before = copy.deepcopy(world.to_dict())
    flip = random.Random(seed + 170000000).randrange(2)
    train = dataset(world, train_pairs, 180000000, (4, 7, 11, 17, 23, 29, 37), flip)
    test = dataset(world, test_pairs, 190000000, (13, 27), flip)
    assert {e['scene_seed'] for e in train}.isdisjoint({e['scene_seed'] for e in test})
    assert {e['setup']['days'] for e in train}.isdisjoint({e['setup']['days'] for e in test})
    random.Random(seed + 200000000).shuffle(train)
    arms = {}
    for arm in ('hidden_plan', 'constant_plan', 'scrambled_plan', 'known_plan'):
        learner = ConditionalLearner()
        for example in train:
            learner.learn(example, context(example, arm))
        arms[arm] = measure(learner, test, arm)
    k = sm.CHANGES.index('plant')
    different = sum(test[i]['real'][k] != test[i + 1]['real'][k] for i in range(0, len(test), 2))
    assert world.to_dict() == before, 'Scratch experiments changed the source world/RNG'
    return {'seed': seed, 'train_examples': len(train), 'test_examples': len(test),
            'codebook_flip': flip, 'identical_start_pairs': test_pairs,
            'plant_outcomes_differ_in_pairs': different, 'arms': arms,
            'caution': 'Conditional scratch experiment with known preassigned programs; '
                       'not an autonomous-life improvement, language comprehension, '
                       'or validation of a live model/save migration.'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds', nargs='+', type=int, default=[11, 13, 29, 37])
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    with Path(args.output).open('x', encoding='utf-8', buffering=1) as stream:
        for seed in args.seeds:
            print(f'Conditional biology experiment, seed {seed}', flush=True)
            stream.write(json.dumps(run(seed)) + '\n')
            print(f'Finished seed {seed}', flush=True)


if __name__ == '__main__':
    main()
