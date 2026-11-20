"""Adam's bigger brain (Dennis, Nov 20): his own learning brain, grown.

It is his exact current brain (sim/learning.py: one simple guess per feeling, built
from straight-line sums) PLUS a small neural network next to it. The network adds
what straight lines can't: combinations ("cold AND night AND the fire is small").

  every feeling's guess = his old simple guess + the network's correction

When a brain is grown, the network's last layer starts at zero, so on day one he is
exactly the same Adam making the same choices; nothing he learned is replaced. From
then on both parts learn from the same experience (his feelings getting better or
worse). Same senses, same feelings, same everything else (world model, skills, words,
aftermath memory, instincts).

Needs numpy (Dennis approved: pip install numpy). No graphics card.
  python -m sim new --brain neural            start with a neural brain
  python -m sim grow-brain                    grow the main bot's current brain
"""
import numpy as np

from . import learning
from .learning import HEADS, N_WEIGHTS, LearningBrain

HIDDEN = 64              # size of the network's middle layer (~19,000 numbers in all)
NET_RATE = 0.002         # how fast the network learns
ERR_CLIP = 5.0


class NeuralBrain(LearningBrain):
    kind = "neural"

    def __init__(self, seed=0):
        super().__init__()
        r = np.random.default_rng(seed)
        self.W1 = r.normal(0, 0.1, (N_WEIGHTS, HIDDEN))
        self.b1 = np.zeros(HIDDEN)
        self.W2 = np.zeros((HIDDEN, len(HEADS)))      # starts doing nothing
        self.b2 = np.zeros(len(HEADS))

    # ---------- the network ----------
    @staticmethod
    def _dense(feats):
        x = np.zeros(N_WEIGHTS)
        for i, v in feats:
            if i < N_WEIGHTS:
                x[i] = max(-1.0, min(1.0, v))
        return x

    def _hidden(self, X):
        return np.tanh(X @ self.W1 + self.b1)

    def _q_values(self, cands):
        X = np.zeros((len(cands), N_WEIGHTS))
        for n, c in enumerate(cands):
            for i, v in c[2]:
                if i < N_WEIGHTS:
                    X[n, i] = max(-1.0, min(1.0, v))
        lin = X @ np.asarray(self.w).T                 # his simple guesses
        net = self._hidden(X) @ self.W2 + self.b2       # the network's corrections
        return (lin + net).T.tolist()

    def _net_step(self, x, h, err):
        """Backpropagation: nudge the network toward what really happened."""
        err = np.clip(err, -ERR_CLIP, ERR_CLIP)
        dh = (self.W2 @ err) * (1 - h * h)
        self.W2 += NET_RATE * np.outer(h, err)
        self.b2 += NET_RATE * err
        self.W1 += NET_RATE * np.outer(x, dh)
        self.b1 += NET_RATE * dh

    def _learn_heads(self, feats, targets, terminal):
        x = self._dense(feats)
        h = self._hidden(x)
        q = np.asarray(self.w) @ x + h @ self.W2 + self.b2
        err = np.asarray(targets) - q
        for k in range(len(HEADS)):                    # the simple part, as always (traces)
            self._learn(k, feats, targets[k], terminal, err=float(err[k]))
        self._net_step(x, h, err)

    def _nudge(self, k, feats, target):
        x = self._dense(feats)
        h = self._hidden(x)
        q = float(np.dot(self.w[k], x) + h @ self.W2[:, k] + self.b2[k])
        err = target - q
        norm = sum(v * v for _, v in feats) or 1.0
        step = max(-1.0, min(1.0, learning.LEARN_RATE * err / norm))
        for i, v in feats:
            self.w[k][i] += step * v
        e = np.zeros(len(HEADS))
        e[k] = err
        self._net_step(x, h, e)

    # ---------- saving ----------
    def to_dict(self):
        d = super().to_dict()
        d["net"] = {"W1": np.round(self.W1, 6).tolist(), "b1": self.b1.tolist(),
                    "W2": np.round(self.W2, 6).tolist(), "b2": self.b2.tolist()}
        return d

    @classmethod
    def from_dict(cls, d):
        b = super().from_dict(d)
        net = (d or {}).get("net")
        if net and len(net["W1"]) == N_WEIGHTS:
            b.W1, b.b1 = np.array(net["W1"]), np.array(net["b1"])
            b.W2, b.b2 = np.array(net["W2"]), np.array(net["b2"])
        return b

    def size(self):
        return (len(HEADS) * N_WEIGHTS + self.W1.size + self.b1.size
                + self.W2.size + self.b2.size)


def grow(bot):
    """Turn the main bot's learning brain into a neural one, keeping everything."""
    if bot.brain_kind != "learning":
        return False
    bot.brain_kind = "neural"
    bot.brain = None                                   # rebuilt from the same saved state
    return True

