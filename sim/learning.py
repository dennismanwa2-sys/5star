"""The learning brain (version 1).

What it gets each tick: the same numbers every brain gets (needs, fear, what it
sees and touches, its own position). Afterwards it feels whether each need got
better or worse. Nothing tells it what water, fruit or fire are.

How it learns (reinforcement learning):
  - It has a separate sense per feeling ("heads"): hunger, thirst, warmth,
    energy, health, calm (less fear) and curiosity. Each head learns, from
    experience only, which actions make ITS feeling better soon, e.g. the
    thirst head may learn that "eating" the blue thing helps.
  - To choose, it asks every head about every possible action and weighs the
    answers by how urgent each feeling is right now. Very thirsty means the
    thirst head gets the biggest say. It mostly picks the best, and sometimes
    tries something random (more often if it's curious).
  - After acting, each head compares its guess with what really happened and
    nudges its numbers toward the truth. The credit also flows back along the
    recent path ("traces"), so a long walk that ends at water gets credit too.
    These numbers ARE the brain. Learning = changing them.
  (Separate heads per reward: "Hybrid Reward Architecture", van Seijen et al. 2017.)

Two built-in abilities (not knowledge):
  - Place memory: it remembers where a need suddenly got better and can sense
    which direction those places are. Animals have this too.
  - Guessing (world model, worldmodel.py): before every action it guesses what
    will happen, then checks. Being surprised feels interesting (curiosity,
    scaled by the curiosity trait), so it is drawn to experiments it can't
    predict yet, like hitting stones together. Being somewhere new does too.

This is a small brain (under 1,000 numbers). It's a start: a bigger neural
network can replace it later with the same decide/feedback methods.
"""
import math

from . import worldmodel as wm
from .brain_base import Brain

TYPES = ("none", "hand", "water", "plant", "item", "bot", "fire")
DESC = len(TYPES) + 10          # what a target looks like
ITEM = 9                        # what a held/lying thing looks like
MOVE = 16                       # what a direction looks like
STATE = 5                       # a little about its situation: bias, dark, sick, cold, fear
BLOCKS = {"move": MOVE, "rest": 1, "drop": DESC, "combine": 2 * ITEM,
          "grab": DESC, "eat": DESC, "hit": DESC + ITEM}
DIRS8 = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
NEEDS = 5                       # hunger, thirst, warmth, energy, health
HEADS = ("hunger", "thirst", "warmth", "energy", "health", "calm", "curiosity")
MEMORY_PER_NEED = 8
GAMMA = 0.95
LAMBDA = 0.9                    # how far back along its recent path credit flows
LEARN_RATE = 0.2
ALPHA = LEARN_RATE * (1 - GAMMA * LAMBDA)
CURIOSITY_SCALE = 0.2

OFFSETS = {}
_o = 0
for _name, _size in BLOCKS.items():
    OFFSETS[_name] = _o
    _o += _size + STATE
N_WEIGHTS = _o


def _hue(h):
    return [math.sin(2 * math.pi * h), math.cos(2 * math.pi * h)]


def _item_desc(f):
    # visible props: hard, sharp, burn, dry, length, weight, hue, lit
    if f is None:
        return [0.0] * ITEM
    hard, sharp, burn, dry, length, weight = f[:6]
    # Senses saturate: a very long or heavy thing just feels "long"/"heavy".
    return ([hard, sharp, burn, dry, length / (1 + length), weight / (1 + weight)]
            + _hue(f[6]) + [min(1.0, f[7] / 30.0)])


def _thing_desc(kind, f):
    onehot = [1.0 if t == kind else 0.0 for t in TYPES]
    if kind in ("item", "hand"):
        feats = _item_desc(f)
    elif kind == "plant":   # size, growth, green, fruit, fruit hue
        feats = list(f[:4]) + (_hue(f[4]) if f[3] > 0 else [0.0, 0.0])
    else:
        feats = list(f or [])
    feats = (feats + [0.0] * 10)[:10]
    return onehot + feats


def _state(obs):
    temp = obs["felt_temp"]
    return [1.0, 1 - obs["light"], obs["sick"], max(0.0, min(1.0, (15 - temp) / 20)), obs["fear"]]


def _urges(obs):
    """How much each head gets a say right now."""
    n = obs["needs"]
    u = [0.05 + 3 * (1 - n[k]) ** 2 for k in range(4)]   # hunger, thirst, warmth, energy
    u.append(1.0 + 2 * (1 - n[4]))                        # health always matters
    u.append(obs["fear"])                                 # calm
    u.append(0.3 * obs["curiosity"])                      # curiosity
    return u


def _cos(ax, ay, bx, by):
    la, lb = math.hypot(ax, ay), math.hypot(bx, by)
    if la == 0 or lb == 0:
        return 0.0
    return (ax * bx + ay * by) / (la * lb)


def action_parts(obs, action):
    """What an action touches and what it's done with: (target, tool)."""
    hands = obs["hands"]
    targets = [("hand", hands[0]), ("hand", hands[1])] + [(r["type"], r["f"]) for r in obs["reach"]]
    name = action[0]
    if name == "hit":
        t = action[2]
        return (targets[t] if t < len(targets) else None), hands[action[1] % 2]
    if name in ("grab", "eat", "drop"):
        t = action[1]
        return (targets[t] if t < len(targets) else None), None
    if name == "combine":
        return targets[0], hands[1]
    return None, None


def model_inputs(act, target, tool):
    """What the guessing brain notices about an action."""
    if act == "move" or not target:
        tdesc = [0.0] * DESC
    else:
        kind, f = target
        tdesc = _thing_desc(kind, f) if (kind != "hand" or f is not None) else [0.0] * DESC
    return wm.inputs(tdesc, _item_desc(tool))


class LearningBrain(Brain):
    kind = "learning"

    def __init__(self):
        self.w = [[0.0] * N_WEIGHTS for _ in HEADS]
        self.trace = [{} for _ in HEADS]
        self.places = [[] for _ in range(NEEDS)]   # where each need got better
        self.model = wm.WorldModel()               # its own guesses about how the world works
        self.news = []                             # new beliefs for the history log
        self.visits = {}                           # how often it has been in each area
        self.steps = 0
        self.pending = None      # [features, head rewards, terminal] waiting for the next guess
        self.last = None         # [features, obs, action, target type, target, tool]

    # ---------- saving ----------
    def to_dict(self):
        return {"w": self.w, "places": self.places, "model": self.model.to_dict(),
                "visits": self.visits,
                "steps": self.steps, "pending": self.pending, "last": self.last,
                "trace": [{str(k): v for k, v in t.items()} for t in self.trace]}

    @classmethod
    def from_dict(cls, d):
        b = cls()
        if d and isinstance(d.get("w", [None])[0], list):
            b.w = d["w"]
            b.places = d["places"]
            b.model = wm.WorldModel.from_dict(d.get("model"))
            b.visits = d.get("visits", {})
            b.steps = d["steps"]
            b.pending = d.get("pending")
            b.last = d.get("last")
            b.trace = [{int(k): v for k, v in t.items()} for t in d.get("trace", [{} for _ in HEADS])]
        return b

    # ---------- features ----------
    @staticmethod
    def _features(block, state, desc):
        desc = [max(-1.0, min(1.0, d)) for d in desc]
        off = OFFSETS[block]
        out = [(off + j, d) for j, d in enumerate(desc) if d]
        off += len(desc)
        out += [(off + j, v) for j, v in enumerate(state) if v]
        return out

    @staticmethod
    def _dot(w, feats):
        return sum(w[i] * v for i, v in feats)

    def _move_descs(self, obs):
        """What each of the 8 directions looks like, in one pass over the view."""
        acc = [[0.0] * 6 for _ in DIRS8]
        total = [0.0] * 8
        nxt = [[0.0, 0.0, 0.0] for _ in DIRS8]
        for v in obs["view"]:
            vx, vy = v["dx"], v["dy"]
            if vx == 0 and vy == 0:
                continue
            dist = max(abs(vx), abs(vy))
            look = v["look"]
            vals = (look[0], look[1], look[2], v["plant"], v["fire"], min(1.0, v["things"]))
            for d, (dx, dy) in enumerate(DIRS8):
                if dist == 1 and (vx, vy) == (dx, dy):
                    nxt[d] = list(look)
                c = _cos(dx, dy, vx, vy)
                if c <= 0.5:
                    continue
                wgt = c / dist
                total[d] += wgt
                a = acc[d]
                for k in range(6):
                    a[k] += wgt * vals[k]
        px, py = obs["pos"]
        nearest = []
        for need in range(NEEDS):
            best, bd = None, 1e9
            for x, y in self.places[need]:
                dd = abs(x - px) + abs(y - py)
                if 0 < dd < bd:
                    best, bd = (x, y), dd
            nearest.append(best)
        out = []
        for d, (dx, dy) in enumerate(DIRS8):
            a = [x / total[d] for x in acc[d]] if total[d] else acc[d]
            mem = [_cos(dx, dy, b[0] - px, b[1] - py) if b else 0.0 for b in nearest]
            dream = sum(dr["strength"] * _cos(dx, dy, dr["dx"], dr["dy"]) for dr in obs["dreams"])
            # How unexplored that way is (curiosity about places).
            region = self._region(px + 3 * dx, py + 3 * dy)
            new = 1.0 / math.sqrt(1 + self.visits.get(region, 0))
            out.append(a + nxt[d] + mem + [dream, new])
        return out

    @staticmethod
    def _region(x, y):
        return f"{x // 3},{y // 3}"

    def _candidates(self, obs):
        """Every action it could take now: (action, target type, features, target, tool)."""
        st = _state(obs)
        reach = obs["reach"]
        hands = obs["hands"]
        targets = [("hand", hands[0]), ("hand", hands[1])] + [(r["type"], r["f"]) for r in reach]
        descs = [_thing_desc(k, f) if (k != "hand" or f is not None) else _thing_desc("none", None)
                 for k, f in targets]
        out = []
        for d, desc in enumerate(self._move_descs(obs)):
            out.append((("move", d), "move", self._features("move", st, desc), None, None))
        out.append((("rest",), "rest", self._features("rest", st, [1.0]), None, None))
        for h in (0, 1):
            if hands[h] is not None:
                out.append((("drop", h), "hand", self._features("drop", st, descs[h]),
                            targets[h], None))
        if hands[0] is not None and hands[1] is not None:
            out.append((("combine",), "hand",
                        self._features("combine", st, _item_desc(hands[0]) + _item_desc(hands[1])),
                        targets[0], hands[1]))
        if hands[0] is None or hands[1] is None:
            for t in range(2, len(targets)):
                out.append((("grab", t), targets[t][0], self._features("grab", st, descs[t]),
                            targets[t], None))
        for t in range(len(targets)):
            if t < 2 and hands[t] is None:
                continue
            out.append((("eat", t), targets[t][0], self._features("eat", st, descs[t]),
                        targets[t], None))
        for h in (0, 1):
            tool = _item_desc(hands[h])
            for t in range(len(targets)):
                if t != h:
                    out.append((("hit", h, t), targets[t][0],
                                self._features("hit", st, descs[t] + tool), targets[t], hands[h]))
        return out

    # ---------- learning ----------
    def _learn(self, k, feats, target, terminal):
        """Nudge head k's numbers toward what really happened.

        The trace remembers which numbers were used recently, so a good (or bad)
        surprise also credits the steps that led up to it, not just the last one.
        """
        w, trace = self.w[k], self.trace[k]
        err = target - self._dot(w, feats)
        norm = sum(v * v for _, v in feats) or 1.0
        step = max(-1.0, min(1.0, ALPHA * err / norm))
        decay = GAMMA * LAMBDA
        for i in list(trace):
            t = trace[i] * decay
            if -0.02 < t < 0.02:
                del trace[i]
            else:
                trace[i] = t
        for i, v in feats:
            if abs(v) > abs(trace.get(i, 0.0)):
                trace[i] = v
        for i, t in trace.items():
            w[i] += step * t
        if terminal:
            trace.clear()

    def decide(self, obs, rng):
        cands = self._candidates(obs)
        # Every head's guess for every action.
        q = [[self._dot(w, c[2]) for c in cands] for w in self.w]
        self.steps += 1
        urges = _urges(obs)
        totals = [sum(urges[k] * q[k][a] for k in range(len(HEADS))) for a in range(len(cands))]
        explore = 0.02 + 0.08 * obs["curiosity"]
        if rng.random() < explore:
            a = rng.randrange(len(cands))
        else:
            best = max(totals)
            a = rng.choice([i for i, v in enumerate(totals) if v >= best - 1e-9])
        if self.pending is not None:
            # Each head checks its last guess against the action he actually takes now
            # (not the best imaginable one, which makes guesses inflate).
            feats, rewards, terminal = self.pending
            for k in range(len(HEADS)):
                self._learn(k, feats, rewards[k] + GAMMA * q[k][a], False)
            self.pending = None
        action, ttype, feats, target, tool = cands[a]
        self.last = [feats, obs, list(action), ttype, target, tool]
        # Replay a surprising memory now and then; more while resting.
        self.model.replay(rng, 3 if action[0] == "rest" else 1)
        return action

    def feedback(self, reward, obs, terminal=False):
        """`reward` is only used for the bad dream; each head reads its own feeling."""
        if self.last is None:
            return
        feats, before, action, ttype, target, tool = self.last
        if terminal:
            # The bad dream: only the health head feels it; nothing else is comparable.
            rewards = [0.0] * len(HEADS)
            rewards[4] = reward
            for k in range(len(HEADS)):
                self._learn(k, feats, rewards[k], True)
            self.pending = None
            return
        rewards = [(obs["needs"][k] - before["needs"][k]) * 10 for k in range(NEEDS)]
        rewards.append(-(obs["fear"] - before["fear"]) * 10)
        # Guess vs reality: how surprised is it? Surprise feels interesting.
        surprise = self._check_guess(action[0], target, tool, before, obs)
        region = self._region(*obs["pos"])
        v = self.visits.get(region, 0) + 1
        self.visits[region] = v
        rewards.append(CURIOSITY_SCALE * (2.0 * surprise + 0.3 / math.sqrt(v)))
        # Place memory: remember where a need suddenly got better.
        for k in range(NEEDS):
            if obs["needs"][k] - before["needs"][k] > 0.05:
                mem = self.places[k]
                pos = list(obs["pos"])
                if pos not in mem:
                    mem.append(pos)
                    del mem[:-MEMORY_PER_NEED]
        self.pending = [feats, rewards, False]

    def _check_guess(self, act, target, tool, before, after):
        x = model_inputs(act, target, tool)
        y = wm.outcome(before, after)
        surprise = self.model.learn(act, x, y)
        tname = wm.describe(target[0], target[1]) if target else None
        self.news += self.model.record(act, tname, wm.describe("item", tool) if tool else None, y)
        return surprise

    def see_page(self, before, action, y):
        """Looking at a picture in a book: like watching someone else do an experiment.
        It learns from it the same way, and a surprising picture is interesting."""
        target, tool = action_parts(before, action)
        surprise = self.model.learn(action[0], model_inputs(action[0], target, tool), y)
        if self.pending is not None:
            self.pending[1][-1] += CURIOSITY_SCALE * 2.0 * surprise
        return surprise
