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
from .learning import HEADS, N_WEIGHTS, OLD_STATE, STATE, LearningBrain, layout_map

HIDDEN = 64              # size of the network's middle layer (~19,000 numbers in all)
# Memory over time (Dennis, Nov 20): slow-fading echoes of the last hours, fed only to
# the network (the simple part stays as it was). An ability, like an animal's short-term
# memory: how needs have been trending, whether the fire next to him is growing or
# dying, how long since he ate, drank or was by a fire.
# Off (Nov 20 test, HISTORY 55): with it he died of thirst far more often in training and
# did no better in the normal world. The code stays for a later, better try.
MEMORY = False
MEM = ("hunger_trend", "thirst_trend", "warmth_trend", "fire_here", "fire_trend",
       "since_ate", "since_drank", "since_fire", "felt_trend")
FADE = 16.0              # echoes fade over about 16 ticks (4 hours)
LONG = 48.0              # "how long since" saturates over about 12 hours
NET_RATE = 0.002         # how fast the network learns
ERR_CLIP = 5.0


def _spread(W1, old_state):
    """Rows of a network's first layer from the layout with `old_state` situation senses
    to today's (rows for new senses are zeros); memory rows stay at the end."""
    m = layout_map(old_state)
    out = np.zeros((N_WEIGHTS + len(MEM), W1.shape[1]))
    n = min(len(m), len(W1))
    out[m[:n]] = W1[:n]
    if len(W1) > len(m):                                   # memory rows
        k = min(len(MEM), len(W1) - len(m))
        out[N_WEIGHTS:N_WEIGHTS + k] = W1[len(m):len(m) + k]
    return out


class NeuralBrain(LearningBrain):
    kind = "neural"

    def __init__(self, seed=0):
        super().__init__()
        r = np.random.default_rng(seed)
        # Drawn in the old layout, then spread out (new senses start at zero), so a brain
        # with new senses switched off is exactly the brain it was before them.
        self.W1 = _spread(r.normal(0, 0.1, (len(layout_map()) + len(MEM), HIDDEN)), OLD_STATE)
        self.b1 = np.zeros(HIDDEN)
        self.W2 = np.zeros((HIDDEN, len(HEADS)))      # starts doing nothing
        self.b2 = np.zeros(len(HEADS))
        self.mem = {"trend": [0.0] * 5, "since": [LONG * 3] * 3, "fire": 0.0, "fire_trend": 0.0,
                    "felt": None, "felt_trend": 0.0, "needs": None}
        self._mem_now = np.zeros(len(MEM))
        self._mem_prev = np.zeros(len(MEM))

    # ---------- memory over time ----------
    def _remember(self, obs):
        m = self.mem
        needs = obs["needs"]
        fire = max([r["f"][0] for r in obs["reach"] if r["type"] == "fire"] or [0.0])
        if m["needs"] is not None:
            for k in range(3):
                d = (needs[k] - m["needs"][k]) * 50
                m["trend"][k] += (max(-1.0, min(1.0, d)) - m["trend"][k]) / FADE
            ate, drank = needs[0] - m["needs"][0] > 0.05, needs[1] - m["needs"][1] > 0.1
            m["since"][0] = 0 if ate else m["since"][0] + 1
            m["since"][1] = 0 if drank else m["since"][1] + 1
            m["fire_trend"] += (max(-1.0, min(1.0, (fire - m["fire"]) * 10)) - m["fire_trend"]) / FADE
            m["felt_trend"] += (max(-1.0, min(1.0, (obs["felt_temp"] - m["felt"]) / 2)) - m["felt_trend"]) / FADE
        m["since"][2] = 0 if fire > 0 else m["since"][2] + 1
        m["needs"], m["fire"], m["felt"] = list(needs), fire, obs["felt_temp"]
        since = [1 - np.exp(-t / LONG) for t in m["since"]]
        self._mem_prev = self._mem_now
        self._mem_now = np.array(m["trend"][:3] + [fire, m["fire_trend"]] + since + [m["felt_trend"]]) \
            if MEMORY else np.zeros(len(MEM))

    def decide(self, obs, rng):
        self._remember(obs)
        return super().decide(obs, rng)

    # ---------- the network ----------
    @staticmethod
    def _dense(feats, mem):
        x = np.zeros(N_WEIGHTS + len(MEM))
        for i, v in feats:
            if i < N_WEIGHTS:
                x[i] = max(-1.0, min(1.0, v))
        x[N_WEIGHTS:] = mem
        return x

    def _hidden(self, X):
        return np.tanh(X @ self.W1 + self.b1)

    def _q_values(self, cands):
        X = np.zeros((len(cands), N_WEIGHTS + len(MEM)))
        rows, cols, vals = [], [], []
        for n, c in enumerate(cands):
            for i, v in c[2]:
                rows.append(n)
                cols.append(i)
                vals.append(v)
        cols = np.array(cols, dtype=int)
        keep = cols < N_WEIGHTS
        X[np.array(rows, dtype=int)[keep], cols[keep]] = np.clip(np.array(vals)[keep], -1.0, 1.0)
        X[:, N_WEIGHTS:] = self._mem_now               # the same recent past for every choice
        lin = X[:, :N_WEIGHTS] @ np.asarray(self.w).T  # his simple guesses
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
        # The choice being judged was made with the memory of that moment: the previous
        # tick's for ordinary learning, this tick's for a bad dream (judged right away).
        x = self._dense(feats, self._mem_now if terminal else self._mem_prev)
        h = self._hidden(x)
        q = np.asarray(self.w) @ x[:N_WEIGHTS] + h @ self.W2 + self.b2
        err = np.asarray(targets) - q
        for k in range(len(HEADS)):                    # the simple part, as always (traces)
            self._learn(k, feats, targets[k], terminal, err=float(err[k]))
        self._net_step(x, h, err)

    def _nudge(self, k, feats, target):
        x = self._dense(feats, np.zeros(len(MEM)))      # watching: not his own recent past
        h = self._hidden(x)
        q = float(np.dot(self.w[k], x[:N_WEIGHTS]) + h @ self.W2[:, k] + self.b2[k])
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
                    "W2": np.round(self.W2, 6).tolist(), "b2": self.b2.tolist(),
                    "mem": self.mem, "mem_now": self._mem_now.tolist()}
        return d

    @classmethod
    def from_dict(cls, d):
        b = super().from_dict(d)
        net = (d or {}).get("net")
        if net:
            W1 = np.array(net["W1"])
            old = d.get("state_size", OLD_STATE)
            if old != STATE:
                W1 = _spread(W1, old)
            if len(W1) < N_WEIGHTS + len(MEM):              # a brain from before memory: add
                W1 = np.vstack([W1, np.zeros((N_WEIGHTS + len(MEM) - len(W1), W1.shape[1]))])
            b.W1, b.b1 = W1, np.array(net["b1"])
            b.W2, b.b2 = np.array(net["W2"]), np.array(net["b2"])
            if net.get("mem"):
                b.mem = net["mem"]
                b._mem_now = b._mem_prev = np.array(net.get("mem_now", [0.0] * len(MEM)))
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

