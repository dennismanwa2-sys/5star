"""Isolate plant-lesson interference in scratch learners, not saved Adam.

Pretrain on general time-lapse observations, clone the learner, then compare equal
doses of general/plant lessons. Experimental replay policies live only here:
retain all old rows, or rehearse only the original buffer. Neither is a proposed
production change. Read-only probes use unseen scene seeds, never exam answers.
This does not measure survival or explain the whole 240-day world comparison.
"""
import argparse
import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import plant_teaching as pt, slowmodel as sm
from sim.world import World


def dataset(world, count, offset, sampling):
    return [pt.sample(world, i, world.seed * 1000003 + offset + i, sampling)
            for i in range(count)]


def measure(model, samples):
    before = copy.deepcopy(model.to_dict())
    error = [0.] * len(sm.CHANGES)
    for sample in samples:
        guess = model.predict(sample['x'])
        for k, real in enumerate(sample['real']):
            error[k] += abs(guess[k] - real)
    result = {'mae': sum(error) / (len(samples) * len(error)),
              'by_channel': {c: error[k] / len(samples) for k, c in enumerate(sm.CHANGES)}}
    assert before == model.to_dict(), 'Evaluation changed its learner'
    return result


ARMS = ('general', 'plants', 'plants_keep_all', 'plants_old_replay',
        'mixed', 'mixed_keep_all')


def run(seed, base_count=360, extra_count=360, probe_count=96, arms=ARMS):
    world = World(seed, 5, 5)
    world_before = copy.deepcopy(world.to_dict())
    train = dataset(world, base_count, 110000000, 'general')
    general = dataset(world, extra_count, 120000000, 'general')
    plants = dataset(world, extra_count, 130000000, 'plants')
    probes = {'unseen_general': dataset(world, probe_count, 140000000, 'general'),
              'unseen_plants': dataset(world, probe_count, 150000000, 'plants')}
    assert world.to_dict() == world_before, 'Scratch samples changed the source world/RNG'
    # Explicitly rule out reused random scene seeds across train and probes.
    assert max(base_count, extra_count, probe_count) < 10000000
    blank = sm.SlowModel()
    learner = sm.SlowModel()
    for sample in train:
        learner.learn(sample['x'], sample['real'], counts=False)
    saved = copy.deepcopy(learner.to_dict())
    old_buffer = copy.deepcopy(learner.memory)
    probes['earlier_training_buffer'] = [{'x': x, 'real': y} for x, y in old_buffer]
    evaluate = lambda m: {name: measure(m, data) for name, data in probes.items()}
    baseline = evaluate(learner)
    rows = []
    checkpoints = {n for n in (1, 50, 150, sm.REPLAY_KEEP, extra_count) if n <= extra_count}
    for arm in arms:
        model = sm.SlowModel.from_dict(copy.deepcopy(saved))
        assert evaluate(model) == baseline, 'Clones must start identically'
        examples = general if arm == 'general' else plants
        keep = len(old_buffer) + extra_count if arm.endswith('_keep_all') else sm.REPLAY_KEEP
        with patch.object(sm, 'REPLAY_KEEP', keep):
            for n, sample in enumerate(examples, 1):
                if arm.startswith('mixed'):
                    # Three general and two plant lessons, matching the daily
                    # proportions. No movement or policy differences intervene.
                    sample = general[n - 1] if (n - 1) % 5 < 3 else plants[n - 1]
                model.learn(sample['x'], sample['real'], counts=False)
                if arm == 'plants_old_replay':
                    # Rehearse original observations after each new lesson. New
                    # lessons still update weights, but are not kept in this arm.
                    model.memory = list(old_buffer)
                if n in checkpoints:
                    old_rows = (len(old_buffer) if arm.endswith('_keep_all') or arm == 'plants_old_replay'
                                else max(0, len(old_buffer) - n))
                    rows.append({'arm': arm, 'extra_seen': n, 'old_replay_rows': old_rows,
                                 'total_replay_rows': len(model.memory), 'probes': evaluate(model)})
    assert world.to_dict() == world_before
    return {'seed': seed, 'base_count': base_count, 'extra_count': extra_count,
            'probe_count': probe_count, 'replay_each': sm.REPLAY_EACH,
            'replay_keep_default': sm.REPLAY_KEEP,
            'newborn': evaluate(blank), 'before_extra': baseline, 'rows': rows,
            'caution': 'Controlled predictor diagnostic only, not a survival/keep-drop test.'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds', nargs='+', type=int, default=[11, 13, 29, 37])
    ap.add_argument('--output', required=True)
    ap.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    args = ap.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', buffering=1) as stream:
        for seed in args.seeds:
            print(f'Preparing controlled memory comparison, seed {seed}', flush=True)
            result = run(seed, arms=args.arms)
            stream.write(json.dumps(result) + '\n')
            print(f'Finished controlled memory comparison, seed {seed}', flush=True)


if __name__ == '__main__':
    main()
