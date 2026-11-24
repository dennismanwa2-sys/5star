"""Learn text -> observed outcomes; story embeddings are features, never answers.

This is a shadow prediction path, not an action policy or a conversation model.
Caption roles: tool, action, target, plus an optional learned condition word for
nearby vegetation. No synonyms, physical laws or answers are supplied here.
"""
import numpy as np

from . import worldmodel as wm

GROUNDING = True
DIM = 64
RATE = 0.3


class Grounding:
    def __init__(self):
        self.weights = np.zeros((4 * DIM + 1, len(wm.OUTCOMES)))
        self.vectors = {}  # snapshots: further English training cannot change old meanings
        self.examples = 0

    def _features(self, roles, english, learn=False, condition=None):
        if english is None or len(roles) != 3:
            return None
        x = np.zeros(4 * DIM + 1)
        found = 0
        for slot, word in enumerate(list(roles) + [condition]):
            if not word:
                continue
            vector = self.vectors.get(word)
            if vector is None:
                i = english.index.get(word)
                if i is None or i < 2 or not english.knows(word):
                    return None  # don't turn an unknown word into a confident guess
                v = np.asarray(english.E[i], dtype=float)
                if v.shape != (DIM,):
                    return None
                vector = (v / max(float(np.linalg.norm(v)), 1e-9)).tolist()
                if learn:
                    self.vectors[word] = vector
            offset = slot * DIM if slot < 3 else 3 * DIM + 1
            x[offset:offset + DIM] = vector
            found += 1
        if not roles[1] or not roles[2] or found < 2:
            return None
        x[3 * DIM] = 1  # keep the old bias position: old saves' guesses stay the same
        return x

    def predict(self, roles, english, condition=None):
        """Read only. Returns None before learning or when a word is unavailable."""
        x = self._features(roles, english, condition=condition)
        if x is None or not self.examples:
            return None
        return self._predict(x).tolist()

    def _predict(self, x):
        z = x @ self.weights
        y = np.tanh(z)
        y[:wm.BINARY] = 1 / (1 + np.exp(-np.clip(z[:wm.BINARY], -30, 30)))
        return y

    def learn(self, roles, outcome, english, condition=None):
        """Called AFTER an observation. No outcome/result word is an input."""
        x = self._features(roles, english, learn=True, condition=condition)
        if x is None:
            return False
        truth = np.asarray(outcome, dtype=float)
        if truth.shape != (len(wm.OUTCOMES),) or not np.all(np.isfinite(truth)):
            raise ValueError('Expected one finite value per observed outcome')
        guess = self._predict(x)
        error = np.clip(truth, -1, 1) - guess
        error[wm.BINARY:] *= 1 - guess[wm.BINARY:] ** 2
        self.weights += RATE * np.outer(x, error) / float(x @ x)
        self.examples += 1
        return True

    def to_dict(self):
        return {'weights': self.weights.tolist(), 'vectors': self.vectors,
                'examples': self.examples}

    @classmethod
    def from_dict(cls, data):
        obj = cls()
        if data:
            obj.weights = np.asarray(data['weights'], dtype=float)
            if obj.weights.shape == (3 * DIM + 1, len(wm.OUTCOMES)):
                obj.weights = np.pad(obj.weights, ((0, DIM), (0, 0)))
            if obj.weights.shape != (4 * DIM + 1, len(wm.OUTCOMES)):
                raise ValueError('Unrecognized grounding weight layout')
            obj.vectors = data['vectors']
            obj.examples = data['examples']
        return obj


def observe(world, bot, names, outcome, before=None):
    """Pair readable caption roles with what his own action actually caused.

    Includes uneventful actions; no filtering on the answer. Does not advance his
    reading level, give rewards, change the world model, or consume the world RNG.
    """
    from . import language
    brain = bot.brain
    if (not GROUNDING or not language.EVERYDAY_WRITING or not bot.is_main
            or not hasattr(brain, 'grounding') or brain.reading['level'] < 3
            or world.tick % language.SENTENCE_EVERY or not names):
        return
    roles = []
    for word in names:
        if word is None:
            roles.append(None)
        else:
            read, _ = language.recognize(brain.reading, brain.words, language.write(world, word))
            if read != word:
                return
            roles.append(read)
    from . import properties
    condition = properties.context_word(brain, before, world) if before else None
    brain.grounding.learn(roles, outcome, getattr(brain, 'english', None), condition)
