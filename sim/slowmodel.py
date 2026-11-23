"""Slow-change memory (Nov 23): how places change over days, learned from his own eyes.

His world model (worldmodel.py) guesses what an action does right away. Life is slow:
a seed sprouts after days, fruit rots, a bush wilts in a dry summer. Nobody can see that
in one tick. So this is a second, slower habit of guessing (a way his brain learns, not
knowledge): he remembers what the spots he stood on looked like, and when he stands on
one again a day or more later, he first guesses what it looks like now, then sees.
The guess is from his own past returns only; the world rules stay hidden.

What a spot looks like to him (his own senses, numbers only): is a plant here, how big,
how grown, how green, fruit on it, things lying here (how many, how hard/woody/dry/long,
their colour), how wet the ground looks. What he knows besides: how many days passed,
how warm it felt then and how warm it feels now. No calendar, no names.
"""
import math


def _hue(h):
    return [math.sin(2 * math.pi * h), math.cos(2 * math.pi * h)]

LOOK = ("plant", "size", "growth", "green", "fruit", "things", "count",
        "hard", "burn", "dry", "length", "hue_s", "hue_c", "wet")
CHANGES = ("plant", "size", "growth", "green", "fruit", "things", "count", "wet")
N_IN = 1 + len(LOOK) + 3
MAX_SPOTS = 60          # spots he remembers (the oldest is forgotten)
MIN_DAYS = 1.0          # he only compares when at least this long has passed
RATE = 0.1


def spot_look(obs):
    """What the spot under his feet looks like, from his senses."""
    plant = [r["f"] for r in obs["reach"] if r["type"] == "plant" and r["dx"] == 0 and r["dy"] == 0]
    items = [r["f"] for r in obs["reach"] if r["type"] == "item" and r["dx"] == 0 and r["dy"] == 0]
    ground = [r["f"] for r in obs["reach"] if r["type"] == "ground"]
    p = plant[0] if plant else None
    look = [1.0 if p else 0.0, p[0] if p else 0.0, p[1] if p else 0.0, p[2] if p else 0.0,
            1.0 if p and p[3] > 0 else 0.0]
    n = len(items)
    look += [1.0 if n else 0.0, n / (n + 1.0)]
    if items:
        avg = [sum(f[k] for f in items) / n for k in range(4)]          # hard, sharp, burn, dry
        length = sum(f[4] for f in items) / n
        look += [avg[0], avg[2], avg[3], length / (1 + length)] + _hue(items[0][6])
    else:
        look += [0.0] * 6
    look.append(ground[0][4] if ground and len(ground[0]) > 4 else 0.0)  # wet-looking ground
    return look


def warmth_of(temp):
    return max(0.0, min(1.0, (temp + 10.0) / 40.0))


def inputs(look, days, warm_then, warm_now):
    return [1.0] + list(look) + [days / (days + 5.0), warm_then, warm_now]


class SlowModel:
    def __init__(self):
        self.w = [[0.0] * N_IN for _ in CHANGES]
        self.spots = {}          # "x,y" -> [look, tick, warmth then]
        self.checks = 0          # how many returns he has compared
        self.err = 0.3           # running average of how wrong his guesses were

    def predict(self, x):
        return [max(0.0, min(1.0, sum(a * b for a, b in zip(wk, x)))) for wk in self.w]

    def learn(self, x, real):
        guess = self.predict(x)
        norm = sum(v * v for v in x) or 1.0
        err = 0.0
        for k, (g, y) in enumerate(zip(guess, real)):
            d = y - g
            err += abs(d)
            step = RATE * d / norm
            wk = self.w[k]
            for i, v in enumerate(x):
                wk[i] += step * v
        err /= len(CHANGES)
        self.err += 0.02 * (err - self.err)
        self.checks += 1
        return err

    def notice(self, obs, tick, ticks_per_day):
        """Called as he lives. Returns how surprised he was (0 if nothing compared)."""
        if not obs.get("reach"):
            return 0.0
        key = f"{obs['pos'][0]},{obs['pos'][1]}"
        look = spot_look(obs)
        warm = warmth_of(obs["felt_temp"])
        old = self.spots.get(key)
        surprise = 0.0
        if old is not None:
            days = (tick - old[1]) / ticks_per_day
            if days < MIN_DAYS:
                return 0.0
            real = [look[LOOK.index(c)] for c in CHANGES]
            surprise = self.learn(inputs(old[0], days, old[2], warm), real)
            del self.spots[key]
        elif len(self.spots) >= MAX_SPOTS:
            del self.spots[min(self.spots, key=lambda k: self.spots[k][1])]
        self.spots[key] = [look, tick, warm]
        return surprise

    def to_dict(self):
        return {"w": self.w, "spots": self.spots, "checks": self.checks, "err": self.err}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        if d:
            m.w = d.get("w", m.w)
            m.spots = d.get("spots", {})
            m.checks = d.get("checks", 0)
            m.err = d.get("err", 0.3)
        return m


def describe_change(before, after):
    """For Dennis: what changed on a spot, in plain words."""
    out = []
    if before[0] < 0.5 <= after[0]:
        out.append("a plant grew")
    if before[0] >= 0.5 > after[0]:
        out.append("the plant is gone")
    if before[5] >= 0.5 > after[5]:
        out.append("what lay here is gone")
    if before[4] < 0.5 <= after[4]:
        out.append("fruit appeared")
    return ", ".join(out) or "little changed"

