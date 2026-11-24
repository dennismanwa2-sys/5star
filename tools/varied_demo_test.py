"""Compare varied demonstrations on matched islands; never load or write a world save.

Uses English read-only. Transfer check withholds all clay/fire demonstrations,
then tests new scenes of that combination. Live comparisons retain ordinary books
and old demonstrations: their exam results are generalization checks, not proof
of an unseen combination. The separate controlled transfer check has no books.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import aibot, engine, english, exams, teaching, worldmodel as wm
from sim.brains import make_brain
from sim.learning import LearningBrain, act_name, action_parts, model_inputs
from sim.world import World


def predict(brain, page):
    target, tool = action_parts(page['before'], page['action'])
    act = act_name(page['action'])
    return brain.model.predict(act, model_inputs(act, target, tool))


def transfer(model, seed):
    world = World(seed, 5, 5)
    bot = type('Learner', (), {})()
    bot.brain = LearningBrain()
    bot.brain.english = model
    blank = LearningBrain()
    for i in range(768):
        teaching.show(world, bot, teaching.example(world, seed * 1000000 + i))
    before = json.dumps(bot.brain.to_dict(), sort_keys=True)
    rows = []
    for i in range(64):
        page = teaching.example(world, seed * 1000000 + 900000 + i, held_out=True)
        k = wm.OUTCOMES.index('changed')
        truth = page['y'][k]
        rows.append((truth, predict(bot.brain, page)[k], predict(blank, page)[k]))
    assert before == json.dumps(bot.brain.to_dict(), sort_keys=True)
    return {'seed': seed, 'transfer': 'clay/fire: withheld from all controlled teaching',
            'observed': sum(r[0] for r in rows) / len(rows),
            'predicted': sum(r[1] for r in rows) / len(rows),
            'mse': sum((r[0] - r[1]) ** 2 for r in rows) / len(rows),
            'blank_mse': sum((r[0] - r[2]) ** 2 for r in rows) / len(rows)}


def live(model, seed, days, enabled):
    teaching.VARIED_DEMOS = enabled
    world = engine.new_world(seed, size=48, brain='neural')
    world.english = model
    bot = next(b for b in world.bots if b.is_main)
    for _ in range(days * 96):
        engine.step(world)
    brain = bot.brain or make_brain(bot)
    # Grade after the run; the exam scenes are never shown back to the brain.
    state = copy.deepcopy(brain.to_dict())
    result = exams.take_exam(world, bot)
    assert state == brain.to_dict()
    return {'seed': seed, 'varied': enabled, 'days': days, 'size': 48,
            'physics': result['score'], 'newborn': result['newborn'],
            'biology': world.bio_exams[-1]['score'] if world.bio_exams else None,
            'bad_dreams': sum('body failed' in e['text'] for e in world.history),
            'demonstrations': getattr(brain, 'varied_demonstrations', 0),
            'reading': brain.reading_summary(), 'scored_sentences': len(brain.reading['comp'])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--english', required=True)
    ap.add_argument('--days', type=int, default=60)
    ap.add_argument('--seeds', nargs='+', type=int, default=[11, 13, 29, 37])
    args = ap.parse_args()
    model = english.English.load(args.english)
    for seed in args.seeds:
        print(json.dumps(transfer(model, seed)), flush=True)
        for enabled in (False, True):
            print(json.dumps(live(model, seed, args.days, enabled)), flush=True)


if __name__ == '__main__':
    main()
