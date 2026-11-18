"""A rule-based brain: cheap, doesn't learn like Adam. A listener for signaling.

Rules (simple, fixed; this is what makes it rule-based):
  Survival
    - Thirsty: drink water in reach, otherwise walk toward water it can see.
      It remembers what water that made it sick looked like and avoids it, and
      where it last drank, to walk back there when no water is in sight.
    - Hungry: eat fruit in reach, otherwise walk toward bushes it can see.
    - Tired or dark: rest. Very tired: rest even when hungry or thirsty (unless
      thirst is critical).
  Company
    - Follow whoever is strongest (CLAUDE.md): stay within a few steps of another
      creature it can see.
    - Carry food: when not hungry, pick fruit and keep it in hand.
  Words (signaling)
    - Ask about things it looks at that it has no word for (more curious = asks more).
      The teacher's answer is linked to the thing it asked about.
    - If it hears a word while looking at something, link the word to that thing.
    - Repeat sounds that worked: a word said shortly before something good happened
      gets said more.
    - Hearing a word it has linked to something good: go for it if in reach.
      Something bad: move away.
    - Share: hearing a word for the thing it's holding, from someone close by, it drops
      it for them. (So saying "fruit" can get the speaker fruit.)
    - Warn: near something that hurt it before, say its word.
"""
from . import language
from .brain_base import Brain
from .learning import _thing_desc
from .worldmodel import TYPES

NT = len(TYPES)       # a description starts with the thing's type; the looks come after
DIRS8 = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
FOLLOW_DIST = 3


def _step_toward(dx, dy):
    sx = (dx > 0) - (dx < 0)
    sy = (dy > 0) - (dy < 0)
    return DIRS8.index((sx, sy)) if (sx, sy) != (0, 0) else None


def _bluish(look):
    return look[2] > look[0] + 0.2 and look[2] > look[1]


class RuleBrain(Brain):
    kind = "rule"

    def __init__(self):
        self.links = {}           # word -> {"kind": ..., "proto": [...], "n": k}
        self.score = {}           # word -> how often saying it worked
        self.valence = {}         # kind -> how things of that kind went for me
        self.said = []            # [word, step] recently said
        self.asked = None         # [kind, looks] of the thing it last asked about
        self.bad_water = []       # looks of water that made it sick
        self.last = None          # [action name, water look or None]
        self.water_at = None      # [x, y] where it last drank good water
        self.heading = 0          # direction it keeps walking in when searching
        self.steps = 0

    def to_dict(self):
        return {k: getattr(self, k) for k in
                ("links", "score", "valence", "said", "asked", "bad_water", "last",
                 "water_at", "heading", "steps")}

    @classmethod
    def from_dict(cls, d):
        b = cls()
        for k, v in (d or {}).items():
            setattr(b, k, v)
        return b

    # ---------- looking ----------
    @staticmethod
    def _look_at(obs):
        """What it's looking at: the first thing in reach that isn't ground or a creature."""
        for k, r in enumerate(obs["reach"]):
            if r["type"] not in ("ground", "bot"):
                return k + 2, (r["type"], _thing_desc(r["type"], r["f"])[NT:])
        for h, f in enumerate(obs["hands"]):
            if f is not None:
                return h, ("item", _thing_desc("item", f)[NT:])
        return None, None

    def _word_for(self, kind, looks):
        best, best_s = None, 0.3
        for w, l in self.links.items():
            if l["kind"] == kind:
                s = language._similar(l["proto"], looks)
                if s > best_s:
                    best, best_s = w, s
        return best

    def _link(self, word, kind, looks):
        link = self.links.setdefault(word, {"kind": kind, "proto": list(looks), "n": 0})
        if link["kind"] == kind:
            link["n"] += 1
            k = min(link["n"], 20)
            link["proto"] = [p + (v - p) / k for p, v in zip(link["proto"], looks)]

    @staticmethod
    def _look_of(obs, dx, dy):
        for v in obs["view"]:
            if v["dx"] == dx and v["dy"] == dy:
                return v["look"]
        return None

    def _good_water(self, look):
        # Only water that looks almost exactly like the water that made it sick.
        return look is not None and not any(language._similar(b, look) > 0.99 for b in self.bad_water)

    def _walk_to(self, obs, wanted):
        best, bd = None, 99
        for v in obs["view"]:
            if (v["dx"], v["dy"]) != (0, 0) and wanted(v):
                d = max(abs(v["dx"]), abs(v["dy"]))
                if d < bd:
                    best, bd = v, d
        if best is None:
            return None
        k = _step_toward(best["dx"], best["dy"])
        return ("move", k) if k is not None else None

    # ---------- deciding ----------
    def decide(self, obs, rng):
        self.steps += 1
        act = self._decide(obs, rng)
        water = None
        if act[0] == "eat" and act[1] >= 2:
            r = obs["reach"][act[1] - 2]
            if r["type"] == "water":
                water = self._look_of(obs, r["dx"], r["dy"])
        self.last = [act[0], water]
        if act[0] == "ask":
            _, att = self._look_at(obs)
            self.asked = list(att) if att else None
        return act

    def _decide(self, obs, rng):
        target, att = self._look_at(obs)
        n, reach, hands = obs["needs"], obs["reach"], obs["hands"]
        if n[3] < 0.15 and n[1] > 0.15:
            return ("rest",)                                    # too tired to go on
        if min(n[0], n[1]) < 0.3:
            urgent = self._survive(obs, rng)
            if urgent:
                return urgent

        # Listen.
        for h in obs.get("heard", []):
            word = h["word"]
            if h["from"] == "teacher" and self.asked:
                self._link(word, self.asked[0], self.asked[1])   # the answer to its question
                continue
            if att is not None:
                self._link(word, att[0], att[1])
            link = self.links.get(word)
            if not link:
                continue
            for hand, f in enumerate(hands):                     # share
                if f is not None and link["kind"] == "item" and \
                        language._similar(link["proto"], _thing_desc("item", f)[NT:]) > 0.5:
                    return ("drop", hand)
            mood = self.valence.get(link["kind"], 0)
            for k, r in enumerate(reach):
                if r["type"] == link["kind"]:
                    if mood > 0:
                        return ("eat", k + 2) if r["type"] in ("water", "plant") else ("grab", k + 2)
                    if mood < 0:
                        return ("move", rng.randrange(8))

        urgent = self._survive(obs, rng)
        if urgent:
            return urgent
        if n[3] < 0.3 or obs["light"] < 0.2:
            return ("rest",)
        return self._social(obs, rng, target, att)

    def _survive(self, obs, rng):
        n, reach, hands = obs["needs"], obs["reach"], obs["hands"]
        if n[1] < 0.5:
            for k, r in enumerate(reach):
                if r["type"] == "water" and self._good_water(self._look_of(obs, r["dx"], r["dy"])):
                    return ("eat", k + 2)
            go = self._walk_to(obs, lambda v: _bluish(v["look"]) and self._good_water(v["look"]))
            if go:
                return go
            if self.water_at:                                   # walk back to where it drank
                k = _step_toward(self.water_at[0] - obs["pos"][0], self.water_at[1] - obs["pos"][1])
                if k is not None:
                    return ("move", k)
            return self._search(rng)
        if n[0] < 0.5:
            for hand, f in enumerate(hands):
                if f is not None and f[2] < 0.5 and f[5] < 0.15:   # small, not woody: food it carries
                    return ("eat", hand)
            for k, r in enumerate(reach):
                if r["type"] == "plant" and r["f"][3] > 0:
                    return ("eat", k + 2)
            go = self._walk_to(obs, lambda v: v["plant"] >= 0.5)
            if go:
                return go
            return self._search(rng)
        return None

    def _search(self, rng):
        """Nothing in sight: keep walking one way, now and then turning."""
        if rng.random() < 0.1:
            self.heading = (self.heading + rng.choice((-1, 1))) % 8
        return ("move", self.heading)

    def _social(self, obs, rng, target, att):
        n, reach, hands = obs["needs"], obs["reach"], obs["hands"]
        # Warn: near something that hurt it before, say its word.
        for k, r in enumerate(reach):
            if self.valence.get(r["type"], 0) < -0.2:
                word = self._word_for(r["type"], _thing_desc(r["type"], r["f"])[NT:])
                if word and rng.random() < 0.3:
                    return self._say(word, k + 2)

        # Carry food when not hungry.
        if n[0] > 0.6 and hands[0] is None and hands[1] is None:
            for k, r in enumerate(reach):
                if r["type"] == "plant" and r["f"][3] > 0:
                    return ("grab", k + 2)

        # Words.
        if att is not None:
            word = self._word_for(*att)
            if word is None and rng.random() < 0.05 * obs["curiosity"]:
                return ("ask", target)
            if word is not None and rng.random() < 0.02 * (1 + self.score.get(word, 0)):
                return self._say(word, target)

        # Follow whoever is around.
        go = self._walk_to(obs, lambda v: v.get("bot") and max(abs(v["dx"]), abs(v["dy"])) > FOLLOW_DIST)
        if go and rng.random() < 0.5:
            return go
        return ("move", rng.randrange(8)) if rng.random() < 0.4 else ("rest",)

    def _say(self, word, target):
        self.said = (self.said + [[word, self.steps]])[-5:]
        return ("say", word, target)

    def feedback(self, reward, obs, terminal=False):
        if reward > 0.05:
            for word, step in self.said:
                if self.steps - step <= 4:
                    self.score[word] = self.score.get(word, 0) + 1   # repeat sounds that worked
        if self.last and self.last[0] == "eat" and self.last[1] is not None:
            if obs["sick"]:
                if self.last[1] not in self.bad_water:
                    self.bad_water.append(self.last[1])              # that water made it sick
            else:
                self.water_at = list(obs["pos"])                     # good water near here
        _, att = self._look_at(obs)
        if att is not None:
            kind = att[0]
            self.valence[kind] = 0.95 * self.valence.get(kind, 0.0) + 0.05 * reward
