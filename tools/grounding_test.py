"""Controlled caption demonstrations and held-out scenes; never changes a save.

This tests the NEW bridge, not Adam's existing scientific knowledge. Reuses the
world's experiment machinery, but trains on separate scene seeds from evaluation.
Reports a per-question baseline and shuffled associations to avoid a mostly-no
test making an untrained learner look good. No facts or synonyms are injected.

python tools/grounding_test.py --english saves/world.english.npz
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import engine, english, experiments, language, worldmodel as wm
from sim.grounding import Grounding
from sim.world import World


def roles(page):
    return [page['names']['tool'], language.vocab()['actions'].get(page['action'][0]),
            page['names']['target']]


def run(model, seed, rounds):
    world = World(seed, 5, 5)
    rng = random.Random(seed)
    world.safe_hue, world.poison_hue = rng.random(), rng.random()
    tasks = [n for n in experiments.EXPERIMENTS
             if n not in ('drink_frozen', 'break_ice', 'knapping', 'stick_burns_out')]
    train = []
    for i in range(rounds):
        for n, name in enumerate(tasks):
            p = experiments.run_page(world, name, seed * 1000000 + i * 100 + n)
            train.append((roles(p), p['y']))
    learner, shuffled, random_words = Grounding(), Grounding(), Grounding()
    random_model = type('RandomWords', (), {})()
    random_model.index, random_model.knows = model.index, model.knows
    random_model.E = np.random.default_rng(seed).normal(size=model.E.shape)
    order = list(range(len(train)))
    rng.shuffle(order)
    for i, (caption, y) in enumerate(train):
        learner.learn(caption, y, model)
        shuffled.learn(caption, train[order[i]][1], model)
        random_words.learn(caption, y, random_model)
    before = json.dumps(learner.to_dict(), sort_keys=True)
    rows = []
    for n, name in enumerate(tasks):
        k = wm.OUTCOMES.index(experiments.EXPERIMENTS[name][1])
        truth, guess, control, random_guess = [], [], [], []
        for i in range(32):
            p = experiments.run_page(world, name, seed * 1000000 + 500000 + i * 100 + n)
            caption = roles(p)
            a, b = learner.predict(caption, model), shuffled.predict(caption, model)
            if a is None or b is None:
                continue
            truth.append(p['y'][k])
            guess.append(a[k])
            control.append(b[k])
            random_guess.append(random_words.predict(caption, random_model)[k])
        if truth:
            # A training-only per-outcome mean, with no caption input.
            prior = float(np.mean([y[k] for _, y in train]))
            rows.append({'task': name, 'samples': len(truth),
                         'observed': round(float(np.mean(truth)), 3),
                         'predicted': round(float(np.mean(guess)), 3),
                         'mse': round(float(np.mean((np.array(truth) - guess) ** 2)), 4),
                         'prior_mse': round(float(np.mean((np.array(truth) - prior) ** 2)), 4),
                         'shuffled_mse': round(float(np.mean((np.array(truth) - control) ** 2)), 4),
                         'random_words_mse': round(float(np.mean((np.array(truth) - random_guess) ** 2)), 4)})
    assert before == json.dumps(learner.to_dict(), sort_keys=True), 'exam mutated the learner'
    return {'seed': seed, 'examples': learner.examples, 'tasks': rows,
            **{key: round(float(np.mean([r[key] for r in rows])), 4) if rows else None
               for key in ('mse', 'prior_mse', 'shuffled_mse', 'random_words_mse')}}


def live(model, seed, days):
    world = engine.new_world(seed, size=48, brain='neural')
    world.english = model
    for _ in range(days * 96):
        engine.step(world)
    brain = next(b.brain for b in world.bots if b.is_main)
    return {'seed': seed, 'live_days': days, 'size': 48,
            'reading_level': brain.reading['level'],
            'grounded_examples': brain.grounding.examples,
            'grounded_words': sorted(brain.grounding.vectors)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--english', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=[11, 13, 29, 37])
    ap.add_argument('--rounds', type=int, default=64)
    ap.add_argument('--live-days', type=int, default=0,
                    help='also watch new 48x48 autonomous islands (no save written)')
    args = ap.parse_args()
    model = english.English.load(args.english)
    for seed in args.seeds:
        print(json.dumps(run(model, seed, args.rounds)), flush=True)
        if args.live_days:
            print(json.dumps(live(model, seed, args.live_days)), flush=True)


if __name__ == '__main__':
    main()
