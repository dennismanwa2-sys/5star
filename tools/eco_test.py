"""Animal populations on their own (no Adam): do grazers, hunters and fish all last?

Run:  python tools/eco_test.py [days] [seeds...]
      e.g. python tools/eco_test.py 1440 11 29 37 41 53      (4 years, 5 islands)

Prints, for each island, how many grazers / hunters / fish there are every 120 days,
and the newcomers that walked in over the sea ice. Animals are switched on for this test
only (animals.ANIMALS stays off in the code until they're shown to last).
"""
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run(job):
    seed, days = job
    from sim import animals, engine
    from sim.world import TICKS_PER_DAY
    animals.ANIMALS = True
    w = engine.new_world(seed, 96, "neural")
    w.bots = []                                   # the ecosystem alone (fast)
    series = []
    for d in range(days):
        for _ in range(TICKS_PER_DAY):
            engine.step(w)
        if d % 120 == 119:
            n = {k: sum(1 for a in w.animals if a.alive and a.kind == k) for k in animals.KINDS}
            series.append(f"{n['grazer']}/{n['hunter']}/{n['fish']}")
    arrivals = getattr(w, "animal_arrivals", {})
    return (f"island {seed:>3}: grazer/hunter/fish every 120 days: {' '.join(series)}"
            f"\n            newcomers over the sea ice: {arrivals or 'none'}")


def main():
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 1440
    seeds = [int(s) for s in sys.argv[2:]] or [11, 29, 37, 41, 53]
    with Pool(min(len(seeds), os.cpu_count() or 1)) as pool:
        for line in pool.imap_unordered(run, [(s, days) for s in seeds]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
