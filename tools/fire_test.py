"""Test world: can Adam learn to keep a fire going when he gets plenty of chances?

Only for testing; the main world's rules are not changed. Compared with a normal
world, a fire-rich world adds two things near where Adam's life began:
  - dry sticks lying around (topped up each day, since sticks rot)
  - lightning fires more often, in every season
Everything else (his brain, the world rules, chemistry) is exactly the same.

Run:  python tools/fire_test.py [days] [seeds...]
      e.g. python tools/fire_test.py 625 42 5 7 2
"""
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim import engine, items as it                          # noqa: E402
from sim.world import TICKS_PER_DAY, SEASONS                  # noqa: E402

RADIUS = 10          # how far from where his life began the extras go
STICKS = 30          # dry sticks kept lying around that area
FIRE_EVERY = 2       # about one lightning fire in that area every N days


def _near(world, cx, cy, r):
    x = cx + world.rng.randint(-r, r)
    y = cy + world.rng.randint(-r, r)
    if world.inside(x, y) and world.walkable(world.idx(x, y)):
        return world.idx(x, y)
    return None


def _fire_rich(world, adam):
    """Once a day: top up dry sticks; now and then a lightning fire nearby."""
    cx, cy = adam.life_start
    if world.tick % TICKS_PER_DAY == 0:
        have = 0
        for dy in range(-RADIUS, RADIUS + 1):
            for dx in range(-RADIUS, RADIUS + 1):
                if world.inside(cx + dx, cy + dy):
                    have += sum(1 for t in world.items.get(world.idx(cx + dx, cy + dy), [])
                                if t.get("was") == "stick" and t["lit"] <= 0)
        for _ in range(max(0, STICKS - have)):
            i = _near(world, cx, cy, RADIUS)
            if i is not None:
                world.add_item(i, it.stick(world, 1.0))
    if world.rng.random() < 1.0 / (FIRE_EVERY * TICKS_PER_DAY):
        for _ in range(10):
            i = _near(world, cx, cy, RADIUS)
            if i is not None and world.plant[i]:
                world.dry[i] = max(world.dry[i], 0.8)
                world.ignite(i)
                break


def run(args):
    seed, days, rich = args
    world = engine.new_world(seed, 96, "learning")
    adam = world.bots[0]
    t0 = time.time()
    near_fire = 0          # ticks spent next to a fire
    best_stay = stay = 0   # longest stretch next to a fire
    winters = []           # lives that saw winter: how many winter days each got through
    for _ in range(days * TICKS_PER_DAY):
        if rich:
            _fire_rich(world, adam)
        engine.step(world)
        close = any(abs(world.xy(i)[0] - adam.x) <= 1 and abs(world.xy(i)[1] - adam.y) <= 1
                    for i in world.fires) if world.fires else False
        near_fire += close
        stay = stay + 1 if close else 0
        best_stay = max(best_stay, stay)
    brain = adam.brain
    book = brain.model.book
    puts = {k: v for k, v in book.items() if k.startswith("put ")}
    onto_fire = {k: v for k, v in puts.items() if k.endswith("onto fire")}
    woody = {k: v for k, v in onto_fire.items() if "woody" in k}
    warm = [v["d"][2] / v["n"] for v in woody.values() if v["n"]]
    lives = adam.lives
    return {
        "seed": seed, "rich": rich, "secs": round(time.time() - t0),
        "lives": len(lives) + 1,
        "longest_days": max([x["ticks"] for x in lives] + [world.tick - adam.born_tick]) // TICKS_PER_DAY,
        "over_120_days": sum(1 for x in lives if x["ticks"] > 120 * TICKS_PER_DAY),
        "causes": Counter(x["cause"] for x in lives).most_common(3),
        "puts_total": sum(v["n"] for v in puts.values()),
        "puts_onto_fire": sum(v["n"] for v in onto_fire.values()),
        "sticks_onto_fire": sum(v["n"] for v in woody.values()),
        "warmth_after_stick_on_fire": round(sum(warm) / len(warm), 3) if warm else None,
        "hours_next_to_fire": near_fire // 4,
        "longest_stay_by_fire_h": best_stay // 4,
        "fire_on_purpose": brain.fire_on_purpose,
        "skills_with_fire": [k for k in brain.skills if "fire" in k][:6],
    }


def main():
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 625
    seeds = [int(s) for s in sys.argv[2:]] or [42, 5, 7, 2]
    jobs = [(s, days, rich) for s in seeds for rich in (False, True)]
    with Pool(min(len(jobs), os.cpu_count() or 1)) as pool:
        results = pool.map(run, jobs)
    for r in results:
        kind = "FIRE-RICH" if r["rich"] else "normal   "
        print(f"island {r['seed']:>3} {kind} | lives {r['lives']:>3} | longest {r['longest_days']:>3} d | "
              f">120 d: {r['over_120_days']} | causes {r['causes']}")
        print(f"      puts {r['puts_total']}, onto fire {r['puts_onto_fire']}, sticks onto fire "
              f"{r['sticks_onto_fire']} (warmth after: {r['warmth_after_stick_on_fire']}) | "
              f"hours by fire {r['hours_next_to_fire']}, longest stay {r['longest_stay_by_fire_h']} h | "
              f"fire on purpose {r['fire_on_purpose']}")
        for k in r["skills_with_fire"]:
            print("        skill:", k)


if __name__ == "__main__":
    main()
