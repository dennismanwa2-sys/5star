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
import copy

import numpy as np


def _hue(h):
    return [math.sin(2 * math.pi * h), math.cos(2 * math.pi * h)]

OLD_LOOK = ("plant", "size", "growth", "green", "fruit", "things", "count",
        "hard", "burn", "dry", "length", "hue_s", "hue_c", "wet", "water_near", "snow", "ice")
WATER_LOOK = ('water_flow', 'water_waves', 'water_r', 'water_g', 'water_b')
LOOK = OLD_LOOK + WATER_LOOK
WATER_CUES = False  # experimental: water-specific gains, broader regressions (HISTORY 85)
CHANGES = ("plant", "size", "growth", "green", "fruit", "things", "count", "wet", "snow", "ice")
N_IN = 1 + len(LOOK) + 3
CONDITIONAL_CONTEXT = False  # experimental; known lab programs, never inferred future weather
BASE_INPUT_LAYOUT = ('bias',) + LOOK + ('wait', 'warm_then', 'warm_now')
CONTEXT_INPUT_LAYOUT = BASE_INPUT_LAYOUT[:-3] + ('condition_known', 'moisture_program') + BASE_INPUT_LAYOUT[-3:]
PROGRAMS = {'kept_dry': -1., 'uncontrolled': 0., 'kept_wet': 1.}


def _cue_mask(x):
    if WATER_CUES:
        return x
    start = 1 + len(OLD_LOOK)
    return list(x[:start]) + [0.] * len(WATER_LOOK) + list(x[start + len(WATER_LOOK):])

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
    look.append(1.0 if any(r["type"] == "water" for r in obs["reach"]) else 0.0)   # water next to it
    look.append(ground[0][5] if ground and len(ground[0]) > 5 else 0.0)  # snow lying here
    look.append(max([r["f"][5] for r in obs["reach"] if r["type"] == "water" and len(r["f"]) > 5]
                    or [0.0]))                                            # ice on water next to it
    water = [r['f'] for r in obs['reach'] if r['type'] == 'water' and len(r['f']) >= 5]
    look.extend([sum(f[k] for f in water) / len(water) for k in range(5)]
                if WATER_CUES and water else [0.] * len(WATER_LOOK))
    return look


def warmth_of(temp):
    return max(0.0, min(1.0, (temp + 10.0) / 40.0))


def inputs(look, days, warm_then, warm_now, program=None):
    if program is not None and program not in PROGRAMS:
        raise ValueError('Unknown experimental moisture program')
    context = ([0., 0.] if program is None else [1., PROGRAMS[program]]) if CONDITIONAL_CONTEXT else []
    return [1.0] + list(look) + context + [days / (days + 5.0), warm_then, warm_now]


# Its own small neural network (Nov 23): his simple guess + a network's correction, like
# his main brain (neural.py), so it can combine conditions ("wet AND warm AND soil").
# The network starts at zero, so a new slow memory guesses exactly like the simple one.
NEURAL = True
HIDDEN = 24
NET_RATE = 0.05
REPLAY_KEEP = 300        # recent comparisons he keeps to go over again (like the world model)
REPLAY_EACH = 3          # old ones gone over each time he learns something new


class SlowModel:
    def __init__(self, seed=0):
        self.w = [[0.0] * N_IN for _ in CHANGES]
        self.spots = {}          # "x,y" -> [look, tick, warmth then]
        self.checks = 0          # how many returns he has compared
        self.shown = 0           # time-lapse pictures the teacher showed him
        self.extra_shown = 0     # extra time-lapses, including equal-dose test controls
        self.plant_shown = 0     # specifically plant-focused demonstrations
        self.err = 0.3           # running average of how wrong his guesses were
        r = np.random.default_rng(seed + 11)
        # Draw the original network first. New input rows start at zero, preserving
        # the original initial guesses and the seeded off-switch comparison.
        old = r.normal(0, 0.3, (1 + len(OLD_LOOK) + 3, HIDDEN))
        self.W1 = np.vstack([old[:-3], np.zeros((len(WATER_LOOK), HIDDEN)), old[-3:]])
        self.b1 = np.zeros(HIDDEN)
        self.W2 = np.zeros((HIDDEN, len(CHANGES)))
        self.memory = []         # recent [x, real] to go over again
        self.learned = 0         # how many things learned (picks what to go over, saved)
        self.conditional = None
        self.matched_shown = 0   # supplementary lab lessons, separate from general shown
        self._conditional_seed = seed

    @staticmethod
    def _split(x):
        x = list(x)
        program = None
        if len(x) == N_IN + 2:
            known, code = x[N_IN - 3:N_IN - 1]
            if (known not in (0., 1.) or code not in PROGRAMS.values()
                    or (known == 0. and code != 0.)):
                raise ValueError('Invalid conditional program envelope')
            program = code if known == 1. else None
            x = x[:N_IN - 3] + x[-3:]
        if len(x) != N_IN:
            raise ValueError('SlowModel input width does not match its base layout')
        return _cue_mask(x), program

    def _prepare(self, x):
        return self._split(x)[0]

    def _linear(self, x):
        return [sum(a * b for a, b in zip(wk, x)) for wk in self.w]

    def _base_predict(self, x):
        x = self._prepare(x)
        out = self._linear(x)
        if NEURAL:
            h = np.tanh(np.asarray(x) @ self.W1 + self.b1)
            out = [a + b for a, b in zip(out, (h @ self.W2).tolist())]
        return [max(0.0, min(1.0, v)) for v in out]

    def predict(self, x):
        base_x, program = self._split(x)
        out = self._base_predict(base_x)
        if CONDITIONAL_CONTEXT and program is not None and self.conditional is not None:
            ctx_x = base_x[:-3] + [1., program] + base_x[-3:]
            return self.conditional.predict(ctx_x, out)
        return out

    def learn(self, x, real, counts=True):
        x, program = self._split(x)
        # Always exactly one unconditional update, with the original replay schedule.
        err = self._learn_one(x, real)
        if counts:
            self.err += 0.02 * (err - self.err)
            self.checks += 1
        self.learned += 1
        if self.memory:
            for r in range(REPLAY_EACH):
                self._learn_one(*self.memory[(self.learned * 7919 + r * 104729) % len(self.memory)])
        self.memory.append([list(x), list(real)])
        del self.memory[:-REPLAY_KEEP]
        if program is not None:
            ctx_x = x[:-3] + [1., program] + x[-3:]
            self.learn_conditional(ctx_x, real)
        return err

    def learn_conditional(self, x, real):
        """A lab-only update: no base learning, replay, error, surprise or counters."""
        base_x, program = self._split(x)
        if not CONDITIONAL_CONTEXT or program is None:
            return False
        if self.conditional is None:
            from .conditional import ResidualSpecialist
            self.conditional = ResidualSpecialist(self._conditional_seed)
        ctx_x = base_x[:-3] + [1., program] + base_x[-3:]
        self.conditional.learn(ctx_x, real, self._base_predict)
        return True

    def _learn_one(self, x, real):
        x = self._prepare(x)
        guess = self._base_predict(x)
        lin = self._linear(x)
        norm = sum(v * v for v in x) or 1.0
        err = 0.0
        for k, (g, y) in enumerate(zip(guess, real)):
            d = y - g
            err += abs(d)
            step = RATE * (y - max(0.0, min(1.0, lin[k]))) / norm    # the simple part on its own
            wk = self.w[k]
            for i, v in enumerate(x):
                wk[i] += step * v
        if NEURAL:
            xa = np.asarray(x)
            h = np.tanh(xa @ self.W1 + self.b1)
            # Older replay memories may predate snow/ice outputs. Train only
            # outcomes they actually recorded, rather than inventing zero labels.
            predicted = np.clip(np.asarray(lin) + h @ self.W2, 0, 1)
            d = np.zeros(len(CHANGES))
            d[:len(real)] = np.asarray(real) - predicted[:len(real)]
            gh = (self.W2 @ d) * (1 - h * h)
            self.W2 += NET_RATE * np.outer(h, d)
            self.W1 += NET_RATE * np.outer(xa, gh)
            self.b1 += NET_RATE * gh
        return err / max(1, len(real))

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
        data = {"w": self.w, "spots": self.spots, "checks": self.checks, "err": self.err,
                "shown": self.shown, "W1": self.W1.tolist(), "b1": self.b1.tolist(),
                "extra_shown": self.extra_shown, "plant_shown": self.plant_shown,
                "look_layout": list(LOOK),
                "input_layout": list(BASE_INPUT_LAYOUT),
                "W2": self.W2.tolist(), "memory": self.memory, "learned": self.learned}
        if self.conditional is not None:
            data['conditional'] = self.conditional.to_dict()
        if self.matched_shown:
            data['matched_shown'] = self.matched_shown
        return data

    @classmethod
    def from_dict(cls, d):
        d = copy.deepcopy(d)
        width = len(d['w'][0]) if d and d.get('w') else N_IN
        layout = tuple(d.get('input_layout', ())) if d else ()
        if layout and layout not in (BASE_INPUT_LAYOUT, CONTEXT_INPUT_LAYOUT):
            raise ValueError('Unsupported SlowModel input layout; refusing to guess a migration')
        if layout == CONTEXT_INPUT_LAYOUT:
            raise ValueError('Unsupported candidate-1 shared weights; load an untouched base save')
        if width > N_IN or width < 4 or (layout and width != N_IN):
            raise ValueError('Unsupported or unversioned wider SlowModel inputs')
        if d and (any(len(row) != width for row in d.get('w', []))
                  or any(len(x) > N_IN or len(x) < 4 for x, _ in d.get('memory', []))):
            raise ValueError('Unsupported SlowModel weight/replay width')
        if d and 'W1' in d and np.asarray(d['W1']).shape != (width, HIDDEN):
            raise ValueError('Unsupported SlowModel network input width')
        m = cls()
        if d:
            matched_shown = d.get('matched_shown', 0)
            if type(matched_shown) is not int or matched_shown < 0:
                raise ValueError('Malformed matched lesson counter')
            m.matched_shown = matched_shown
            m.w = d.get("w", m.w)
            m.spots = d.get("spots", {})
            m.checks = d.get("checks", 0)
            m.err = d.get("err", 0.3)
            m.shown = d.get("shown", 0)
            m.extra_shown = d.get('extra_shown', 0)
            m.plant_shown = d.get('plant_shown', 0)
            if "W1" in d:
                m.W1, m.b1, m.W2 = np.array(d["W1"]), np.array(d["b1"]), np.array(d["W2"])
            m.memory = d.get("memory", [])
            m.learned = d.get("learned", 0)
            if m.w and len(m.w[0]) != N_IN:             # saved before new things to look at
                # new looks go in before the last 3 inputs (days, warm then, warm now)
                old = len(m.w[0])
                m.w = [wk[:old - 3] + [0.0] * (N_IN - old) + wk[old - 3:] for wk in m.w]
                # Keep old comparisons. Missing cues remain zero (unobserved),
                # never reconstructed from hidden world state or assigned labels.
                if m.W1.shape[0] == old:
                    m.W1 = np.vstack([m.W1[:old - 3], np.zeros((N_IN - old, HIDDEN)), m.W1[old - 3:]])
            m.memory = [[x[:-3] + [0.] * (N_IN - len(x)) + x[-3:], y] for x, y in m.memory]
            m.spots = {k: [v[0] + [0.] * (len(LOOK) - len(v[0])), v[1], v[2]]
                       for k, v in m.spots.items() if len(v[0]) <= len(LOOK)}
            while len(m.w) < len(CHANGES):              # new things to guess
                m.w.append([0.0] * N_IN)
            if m.W2.shape[1] < len(CHANGES):
                m.W2 = np.hstack([m.W2, np.zeros((HIDDEN, len(CHANGES) - m.W2.shape[1]))])
        if d and 'conditional' in d:
            from .conditional import ResidualSpecialist
            m.conditional = ResidualSpecialist.from_dict(d['conditional'])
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


