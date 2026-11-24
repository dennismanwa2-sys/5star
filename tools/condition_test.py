"""Controlled word recognition/conditional prediction plus four-island on/off checks.

No save or story weights are changed. Word tests use held-out materials; fire tests
train on grass and test on fresh reed scenes with new moisture levels. Grades do not
teach the learner. This isolates a common moisture sense, not broad comprehension.
"""
import argparse
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import english, experiments, items, properties, teaching, worldmodel as wm
from sim.bots import apply_action, observe
from sim.grounding import Grounding
from sim.properties import PropertyWords
from sim.world import GRASS, REED, SOIL, World
from tools.varied_demo_test import live


def fire_scene(world, seed, plant, dryness):
    rng = random.Random(seed)
    sw, bot = experiments._scratch(world, rng)
    for i in range(25):
        sw.ground[i] = SOIL
        sw.set_plant(i, plant)
        sw.growth[i], sw.dry[i] = rng.uniform(.5, 1.), dryness
    action = experiments._spark(sw, bot)
    before = observe(sw, bot)
    apply_action(sw, bot, action)
    return before, wm.outcome(before, observe(sw, bot))


def controlled(model, seed):
    world = World(seed, 5, 5)
    p, context, blind, shuffled = PropertyWords(), Grounding(), Grounding(), Grounding()
    shuffle_rng = random.Random(seed + 9273)
    # Teach the word mapping on visible sensations from grass/sticks only.
    # Neither material identity nor outcome is an input to this mapping.
    for i in range(256):
        item = items.grass_bundle(world, float(i % 2)) if i % 4 < 2 else items.stick(world, float(i % 2))
        value = properties.moisture('item', items.visible(item))
        word = properties.teacher_word(value)
        p.learn(value, word)
    # Check new material identity with values not explicitly shown during training.
    word_rows = []
    for i in range(200):
        item = items.reed(world, float(i % 2)) if i % 4 < 2 else items.lump(world, 'clay')
        # Weather is an existing process. Vary how far along soaking/drying has gone.
        from sim import chemistry
        for _ in range(4 + i % 20):
            chemistry.weather(item, bool(i % 2))
        value = properties.moisture('item', items.visible(item))
        answer = properties.teacher_word(value)
        if answer:
            word_rows.append((answer, p.name(value)))
    roles = ['stone', 'hit', 'stone']
    for i in range(2048):
        obs, y = fire_scene(world, seed * 1000000 + i, GRASS, float(i % 2))
        condition = p.name(properties.nearby_moisture(obs))
        context.learn(roles, y, model, condition)
        blind.learn(roles, y, model)
        shuffled.learn(roles, y, model, shuffle_rng.choice(('wet', 'dry')))
    before = copy.deepcopy((p.to_dict(), context.to_dict(), blind.to_dict(), shuffled.to_dict()))
    rows = []
    for dryness in (.1, .9):
        actual, named, plain, scrambled = [], [], [], []
        for i in range(512):
            obs, y = fire_scene(world, seed * 1000000 + 500000 + i, REED, dryness)
            condition = p.name(properties.nearby_moisture(obs))
            named.append(context.predict(roles, model, condition)[4])
            plain.append(blind.predict(roles, model)[4])
            scrambled.append(shuffled.predict(roles, model, condition)[4])
            actual.append(y[4])
        n = len(actual)
        rows.append({'reed_dryness': dryness, 'condition': condition,
                     'observed_fire': sum(actual) / n, 'predicted_fire': sum(named) / n,
                     'no_condition_prediction': sum(plain) / n,
                     'mse': sum((a-b)**2 for a,b in zip(actual,named)) / n,
                     'no_condition_mse': sum((a-b)**2 for a,b in zip(actual,plain)) / n,
                     'shuffled_condition_mse': sum((a-b)**2 for a,b in zip(actual,scrambled)) / n})
    assert before == (p.to_dict(), context.to_dict(), blind.to_dict(), shuffled.to_dict())
    return {'seed': seed, 'meaning_test_materials': ['reed', 'clay'],
            'meaning_scored': len(word_rows),
            'meaning_correct': sum(a == b for a,b in word_rows),
            'meaning_abstained': sum(b is None for _,b in word_rows),
            'fire_test': rows,
            'mse': sum(r['mse'] for r in rows)/2,
            'no_condition_mse': sum(r['no_condition_mse'] for r in rows)/2,
            'shuffled_condition_mse': sum(r['shuffled_condition_mse'] for r in rows)/2}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--english', required=True)
    ap.add_argument('--days', type=int, default=60)
    ap.add_argument('--seeds', nargs='+', type=int, default=[11, 13, 29, 37])
    ap.add_argument('--controlled-only', action='store_true')
    args = ap.parse_args()
    model = english.English.load(args.english)
    teaching.VARIED_DEMOS = True
    for seed in args.seeds:
        print(json.dumps(controlled(model, seed)), flush=True)
        if not args.controlled_only:
            for enabled in (False, True):
                properties.CONDITION_WORDS = enabled
                row = live(model, seed, args.days, True)
                row['condition_words'] = enabled
                print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
