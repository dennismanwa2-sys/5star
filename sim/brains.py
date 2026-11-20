"""Brains decide which basic action a bot takes each tick.

Every brain gets the same thing: an observation (numbers only) and, after it
acts, a reward (how much better or worse its body feels). Nothing else.

- RandomBrain: a placeholder. It presses random buttons. It is here so the
  world can run before the learning brain exists, and as the baseline the
  learning brain must beat.
- LearningBrain (learning.py): the main bot's own brain. It learns from the reward.
"""

from .bots import ACTIONS
from .brain_base import Brain
from .learning import LearningBrain


class RandomBrain(Brain):
    kind = "random"
    WEIGHTS = {"move": 35, "rest": 15, "grab": 12, "eat": 15, "hit": 12,
               "drop": 5, "combine": 6, "ask": 3, "say": 0, "wear": 2}   # no words to say

    def decide(self, obs, rng):
        names = list(self.WEIGHTS)
        name = rng.choices(names, weights=[self.WEIGHTS[n] for n in names])[0]
        n_targets = 2 + len(obs["reach"])
        if name == "move":
            return ("move", rng.randrange(8))
        if name == "grab":
            if not obs["reach"]:
                return ("rest",)
            return ("grab", 2 + rng.randrange(len(obs["reach"])))
        if name in ("drop", "wear"):
            return (name, rng.randrange(2))
        if name == "hit":
            return ("hit", rng.randrange(2), rng.randrange(n_targets))
        if name == "eat":
            return ("eat", rng.randrange(n_targets))
        if name == "ask":
            return ("ask", rng.randrange(n_targets))
        return (name,)


from .aibot import AIBrain  # noqa: E402
from .rulebrain import RuleBrain  # noqa: E402

BRAINS = {"random": RandomBrain, "learning": LearningBrain, "ai": AIBrain, "rule": RuleBrain}
try:
    from .neural import NeuralBrain  # noqa: E402  (needs numpy)
    BRAINS["neural"] = NeuralBrain
except ImportError:
    pass
assert set(RandomBrain.WEIGHTS) == set(ACTIONS)


def make_brain(bot):
    cls = BRAINS[bot.brain_kind]
    return cls.from_dict(bot.brain_state or {})
