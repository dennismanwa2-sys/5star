"""Train Adam on training islands, then move each brain into a normal world.

Run:  python tools/training_test.py [train_days] [main_days] [seeds...]
      e.g. python tools/training_test.py 1500 480 42 5 7 2
      SIM_BRAINS=learning,neural,neural-nomem,neural-nomastery python tools/training_test.py ...   (compare brains)
      SIM_SAVE_DIR=saves/ready ...   also saves each normal world (for `python -m sim ready`)
"""
import os
import sys
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim import engine, training                      # noqa: E402
from sim.world import TICKS_PER_DAY                    # noqa: E402

YEAR_DAYS = training.YEAR // TICKS_PER_DAY


def _lives(bot, world):
    lengths = [l["ticks"] for l in bot.lives] + [world.tick - bot.born_tick]
    return (len(bot.lives), max(lengths) // TICKS_PER_DAY,
            Counter(l["cause"] for l in bot.lives).most_common(3))


def run(args):
    seed, train_days, main_days, brain = args
    if brain == "neural-nomem":            # the neural brain without memory over time
        from sim import neural
        neural.MEMORY = False
        brain = "neural"
    if brain == "neural-nomastery":        # the neural brain without the "getting better" drive
        from sim import learning
        learning.MASTERY = False
        brain = "neural"
    if brain == "neural-mastery":          # the neural brain with the "getting better" drive
        from sim import learning
        learning.MASTERY = True
        brain = "neural"
    if brain == "neural-nofuel":           # without the "dry fuel within reach" sense
        from sim import learning
        learning.FUEL_SENSE = False
        brain = "neural"
    if brain == "neural-nostone":          # without the cold pull toward fire stones
        from sim import learning
        learning.STONE_PULL = False
        brain = "neural"
    if brain == "neural-nofeed":           # without the cold pull to feed a fire
        from sim import learning
        learning.FEED_PULL = False
        brain = "neural"
    if brain == "neural-oldearth":         # loose earth does NOT blend back (before Nov 21)
        from sim import world
        world.LOOSE_EARTH_BLENDS = False
        brain = "neural"
    nursery = engine.new_world(seed, 96, brain)
    training.start(nursery)
    adam = nursery.bots[0]
    levels = []
    for d in range(train_days):
        for _ in range(TICKS_PER_DAY):
            engine.step(nursery)
        if d % YEAR_DAYS == YEAR_DAYS - 1:
            levels.append(nursery.winter_level)
    t = _lives(adam, nursery)
    out = {"seed": seed, "brain": args[3], "levels": levels, "graduated": nursery.graduated,
           "train": t, "train_over_year": sum(1 for l in adam.lives if l["days"] >= YEAR_DAYS)}
    # Move the brain into a fresh normal world (same island seed, normal winters).
    adam.brain_state = adam.brain.to_dict()
    main = engine.new_world(seed, 96, brain)
    m = main.bots[0]
    m.brain_state, m.brain = adam.brain_state, None
    main.teacher[str(m.id)] = nursery.teacher.get(str(adam.id), {})
    for _ in range(main_days * TICKS_PER_DAY):
        engine.step(main)
    out["main"] = _lives(m, main)
    out["main_over_year"] = sum(1 for l in m.lives if l["days"] >= YEAR_DAYS) + \
        (1 if (main.tick - m.born_tick) // TICKS_PER_DAY >= YEAR_DAYS else 0)
    if os.environ.get("SIM_SAVE_DIR"):     # keep the normal world, e.g. for `python -m sim ready`
        os.makedirs(os.environ["SIM_SAVE_DIR"], exist_ok=True)
        engine.save(main, os.path.join(os.environ["SIM_SAVE_DIR"], f"island{seed}-{args[3]}.json.gz"))
    return out


def main():
    train_days = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    main_days = int(sys.argv[2]) if len(sys.argv) > 2 else 480
    seeds = [int(s) for s in sys.argv[3:]] or [42, 5, 7, 2]
    brains = os.environ.get("SIM_BRAINS", "learning").split(",")
    jobs = [(s, train_days, main_days, b) for s in seeds for b in brains]
    with Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
        for r in pool.imap_unordered(run, jobs):     # print each island as soon as it's done
            report(r, train_days, main_days)


def report(r, train_days, main_days):
    n, longest, causes = r["train"]
    print(f"island {r['seed']:>3} {r['brain']:12} TRAINING {train_days} d | winter level at each year's end "
          f"{r['levels']} | graduated {r['graduated']}x | bad dreams {n} | longest {longest} d "
          f"| lives of a year+ {r['train_over_year']} | {causes}")
    n, longest, causes = r["main"]
    print(f"           then MAIN WORLD {main_days} d | bad dreams {n} | longest {longest} d | "
          f"lives of a year+ {r['main_over_year']} | {causes}", flush=True)


if __name__ == "__main__":
    main()
