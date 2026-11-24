"""Words for an already available moisture sensation; no physical laws supplied.

The teacher names clearly wet/dry sensations. The learner's mapping starts empty
and comes from those pairings. Material identity and chemical contents are not inputs.
"""
import math

CONDITION_WORDS = True


class PropertyWords:
    def __init__(self):
        self.weights = {}
        self.counts = {}

    def probabilities(self, moisture):
        if not self.weights or moisture is None:
            return {}
        z = {word: w[0] + w[1] * moisture for word, w in self.weights.items()}
        peak = max(z.values())
        p = {word: math.exp(v - peak) for word, v in z.items()}
        total = sum(p.values())
        return {word: v / total for word, v in p.items()}

    def learn(self, moisture, word):
        if moisture is None or not word:
            return
        self.weights.setdefault(word, [0.0, 0.0])
        self.counts[word] = self.counts.get(word, 0) + 1
        for label, probability in self.probabilities(moisture).items():
            error = float(label == word) - probability
            self.weights[label][0] += .5 * error
            self.weights[label][1] += .5 * error * moisture

    def name(self, moisture):
        if len(self.counts) < 2 or min(self.counts.values()) < 3:
            return None
        p = self.probabilities(moisture)
        if not p:
            return None
        best = max(p, key=p.get)
        return best if p[best] >= .6 else None

    def to_dict(self):
        return {'weights': self.weights, 'counts': self.counts}

    @classmethod
    def from_dict(cls, data):
        obj = cls()
        if data:
            obj.weights = data['weights']
            obj.counts = data['counts']
        return obj


def moisture(kind, features):
    """Read only the EXISTING visible/touchable moisture sense, not chemistry."""
    if features is None:
        return None
    if kind in ('item', 'hand') and len(features) >= 4:
        return 1 - features[3]  # existing item dryness sense
    if kind == 'plant' and len(features) >= 3:
        return features[2]      # existing plant greenness/moisture sense
    return None


def nearby_moisture(obs):
    """Caption context is explicitly the nearby vegetation, not the tool or weather."""
    values = [moisture('plant', r['f']) for r in obs['reach'] if r['type'] == 'plant']
    return sum(values) / len(values) if values else None


def teacher_word(value):
    from . import language
    names = language.vocab().get('properties', {})
    if value is None:
        return None
    return names.get('wet') if value >= .7 else names.get('dry') if value <= .3 else None


def context_word(brain, obs, world=None):
    from . import language
    if not CONDITION_WORDS or not hasattr(brain, 'properties'):
        return None
    word = brain.properties.name(nearby_moisture(obs))
    if word and world is not None:
        read, _ = language.recognize(brain.reading, brain.words, language.write(world, word))
        if read != word:
            return None
    return word


def teach(world, brain, kind, features):
    from . import language
    if not CONDITION_WORDS:
        return
    value = moisture(kind, features)
    word = teacher_word(value)
    if word:
        brain.properties.learn(value, word)
        brain.see_label(word, language.write(world, word))
