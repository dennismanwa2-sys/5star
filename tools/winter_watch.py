"""Watch Adam's winters on a training island: what does he do in the winters he
gets through, versus the ones he doesn't? Also films one of each with the camera.

Run:  python tools/winter_watch.py [days] [seed] [out_dir]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim import camera, engine, training              # noqa: E402
from sim.world import DIRS4, TICKS_PER_DAY            # noqa: E402

FILM_EVERY = 2


def _near_fire(w, a):
    return any(abs(w.xy(i)[0] - a.x) <= 1 and abs(w.xy(i)[1] - a.y) <= 1 for i in w.fires)


def _sides(w, a):
    n = 0
    for dx, dy in DIRS4:
        if w.inside(a.x + dx, a.y + dy) and any(
                t["hard"] > 0.2 or t["length"] > 0.5 for t in w.items.get(w.idx(a.x + dx, a.y + dy), [])):
            n += 1
    return n


def main():
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 720
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    out = sys.argv[3] if len(sys.argv) > 3 else "."
    w = engine.new_world(seed, 96, "learning")
    training.start(w)
    a = w.bots[0]
    winters = []
    cur = None
    for _ in range(days * TICKS_PER_DAY):
        engine.step(w)
        if w.season == 3:
            if cur is None:
                cur = {"level": w.winter_level, "start_life": a.life, "ticks": 0, "fire": 0,
                       "hollow": 0, "worn": 0, "shelter": 0, "rest": 0,
                       "sticks_on_fire": 0, "warm_stone": 0, "lives_lost": 0, "frames": []}
            cur["ticks"] += 1
            act = a.recent_actions[-1] if a.recent_actions else None
            cur["fire"] += _near_fire(w, a)
            cur["hollow"] += w.hollow(w.idx(a.x, a.y))
            cur["worn"] += a.worn is not None and a.worn["hard"] < 0.5
            cur["shelter"] += _sides(w, a)
            cur["rest"] += bool(act and act[0] == "rest")
            cur["warm_stone"] += any(h is not None and h["heat"] > 40 and h["hard"] > 0.5 for h in a.hands)
            if act and act[0] == "drop" and len(act) > 2:
                tgt = a.brain.last[4] if a.brain.last else None
                if tgt and tgt[0] == "fire":
                    cur["sticks_on_fire"] += 1
            if w.tick % FILM_EVERY == 0:
                cur["frames"].append(camera.frame(w, a))
        elif cur is not None:
            cur["survived"] = a.life == cur["start_life"]
            cur["lives_lost"] = a.life - cur["start_life"]
            winters.append(cur)
            cur = None
    print(f"island {seed}, {days} days on the training island")
    print("winter | level | got through | by a fire | in a hollow | wearing soft | sides sheltered"
          " | resting | warm stone | things put on fire | bad dreams")
    for n, c in enumerate(winters):
        t = max(1, c["ticks"])
        print(f"{n + 1:>6} | {c['level']:>5} | {'YES' if c['survived'] else 'no':>11} | "
              f"{c['fire'] / t:>9.0%} | {c['hollow'] / t:>11.0%} | {c['worn'] / t:>12.0%} | "
              f"{c['shelter'] / t:>15.2f} | {c['rest'] / t:>7.0%} | {c['warm_stone'] / t:>10.0%} | "
              f"{c['sticks_on_fire']:>18} | {c['lives_lost']}")
    good = [c for c in winters if c["survived"]]
    bad = [c for c in winters if not c["survived"]]
    for name, group in (("survived", good), ("failed", bad)):
        if group:
            c = max(group, key=lambda c: c["level"])
            path = os.path.join(out, f"winter_{name}_island{seed}.json.gz")
            camera.save(c["frames"], path)
            print(f"filmed a {name} winter (level {c['level']}): {path} ({len(c['frames'])} frames)")


if __name__ == "__main__":
    main()
