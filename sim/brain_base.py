"""The shape every brain has: decide what to do, then feel how it went."""


class Brain:
    kind = "base"

    def decide(self, obs, rng):
        raise NotImplementedError

    def feedback(self, reward, obs, terminal=False):
        pass

    def to_dict(self):
        return {}

    @classmethod
    def from_dict(cls, d):
        return cls()
