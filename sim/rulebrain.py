"""A rule-based brain: cheap, doesn't learn like Adam. A listener for signaling.

Habits: drink when thirsty, eat when hungry, rest when tired or in the dark.

Listening rules (how words spread through the world):
  - If you hear a sound while looking at something, link that sound to that thing.
  - Repeat sounds that worked: a word said shortly before something good happened
    gets used more.
  - When you hear a word you've linked to something that went well for you, go
    for that thing if it's in reach; if it went badly, move away.
  - If you hear a word for the thing you're holding, and the speaker is close,
    drop it for them (so a word can get the speaker something).
  - Ask about things you look at that have no word yet; more curious bots ask more.
"""
from .brain_base import Brain
from .learning import _thing_desc
from . import language
from .worldmodel import TYPES

NT = len(TYPES)       # a description starts with the thing's type; the looks come after


def _kind(t):
    return "item" if t["type"] == "hand" else t["type"]


class RuleBrain(Brain):
    kind = "rule"

    def __init__(self):
        self.links = {}           # word -> {"kind": ..., "proto": [...], "n": k}
        self.score = {}           # word -> how often saying it worked
        self.valence = {}         # kind -> how things of that kind went for me
        self.said = []            # [word, step] recently said
        self.attention = None     # (kind, looks) of what I'm looking at
        self.steps = 0
        self.last_needs = None

    def to_dict(self):
        return {k: getattr(self, k) for k in ("links", "score", "valence", "said", "steps")}

    @classmethod
    def from_dict(cls, d):
        b = cls()
        for k, v in (d or {}).items():
            setattr(b, k, v)
        return b

    def _look_at(self, obs):
        for k, r in enumerate(obs["reach"]):
            if r["type"] not in ("ground", "bot"):      # look at things, not at the speaker
                return k + 2, (r["type"], _thing_desc(r["type"], r["f"]))
        return None, None

    def _word_for(self, kind, desc):
        best, best_s = None, 0.3
        for w, l in self.links.items():
            if l["kind"] == kind:
                s = language._similar(l["proto"], desc[NT:])
                if s > best_s:
                    best, best_s = w, s
        return best

    def decide(self, obs, rng):
        self.steps += 1
        target, att = self._look_at(obs)
        # Listen.
        for h in obs.get("heard", []):
            word = h["word"]
            if att is not None:
                kind, desc = att
                link = self.links.setdefault(word, {"kind": kind, "proto": list(desc[NT:]), "n": 0})
                if link["kind"] == kind:
                    link["n"] += 1
                    link["proto"] = [p + (d - p) / min(link["n"], 20) for p, d in zip(link["proto"], desc[NT:])]
            link = self.links.get(word)
            if link:
                for k, r in enumerate(obs["reach"]):
                    if r["type"] == link["kind"]:
                        if self.valence.get(link["kind"], 0) > 0:
                            return ("eat", k + 2) if r["type"] in ("water", "plant") else ("grab", k + 2)
                        if self.valence.get(link["kind"], 0) < 0:
                            return ("move", rng.randrange(8))
                for hnd, f in enumerate(obs["hands"]):
                    if f is not None and link["kind"] == "item" and \
                            language._similar(link["proto"], _thing_desc("item", f)[8:]) > 0.5:
                        return ("drop", hnd)
        # Habits.
        n = obs["needs"]
        reach = obs["reach"]
        if n[1] < 0.5:
            for k, r in enumerate(reach):
                if r["type"] == "water" and r["f"] and r["f"][0]:
                    return ("eat", k + 2)
        if n[0] < 0.5:
            for k, r in enumerate(reach):
                if r["type"] == "plant" and r["f"][3] > 0:
                    return ("eat", k + 2)
        if n[3] < 0.3 or obs["light"] < 0.2:
            return ("rest",)
        # Words.
        if att is not None:
            word = self._word_for(*att)
            if word is None and rng.random() < 0.05 * obs["curiosity"]:
                return ("ask", target)
            if word is not None and rng.random() < 0.02 * (1 + self.score.get(word, 0)):
                self.said = (self.said + [[word, self.steps]])[-5:]
                return ("say", word, target)
        return ("move", rng.randrange(8)) if rng.random() < 0.5 else ("rest",)

    def feedback(self, reward, obs, terminal=False):
        if reward > 0.05:
            for word, step in self.said:
                if self.steps - step <= 4:
                    self.score[word] = self.score.get(word, 0) + 1   # repeat sounds that worked
        _, att = self._look_at(obs)
        if att is not None:
            kind = att[0]
            self.valence[kind] = 0.95 * self.valence.get(kind, 0.0) + 0.05 * reward
