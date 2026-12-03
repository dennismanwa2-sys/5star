"""Real English for Adam (Nov 24, Dennis: "train him on real English").

The plan in CLAUDE.md, step 1 of curriculum learning: very simple children's stories
(TinyStories). A new part of HIS brain learns English by guessing the next word, starting
from nothing (random numbers), with plain numpy on the CPU. Nobody writes rules of grammar
or meanings into it; what it knows comes from the stories it reads (that knowledge is
given from outside his world, as the plan says, Dennis's deliberate choice).

The model: a neural n-gram (Bengio et al., 2003). Each word has a small vector; the last
CONTEXT words' vectors go through one hidden layer to a guess for the next word over the
whole vocabulary. ~2.7 million numbers. It's saved next to his world save
(saves/world.english.npz): part of his brain, so back it up with the save.

Grounding: words he already knows from his own world (stone, water, fire, ...) are
words in this vocabulary too, so what he reads about them meets what he lived.

Training runs on the laptop: `python tools/get_english.py` downloads the stories,
`python tools/train_english.py --hours 8` trains (resumable, saves as it goes).
`python -m sim english` shows how far he has come.
"""
import json
import os
import re

import numpy as np

VOCAB = 8000
DIM = 64
CONTEXT = 6
HIDDEN = 256
UNK, BOS = "<unk>", "<s>"
WORD = re.compile(r"[a-z]+|[.!?]")


def tokenize(text):
    """Lower-case words; sentence ends become '.'."""
    return ["." if t in "!?" else t for t in WORD.findall(text.lower())]


class English:
    def __init__(self, words=None, seed=0):
        self.words = list(words or [])
        self.index = {w: i for i, w in enumerate(self.words)}
        r = np.random.default_rng(seed)
        v = len(self.words)
        self.E = (r.normal(0, 0.1, (v, DIM))).astype(np.float32)
        self.W1 = (r.normal(0, (CONTEXT * DIM) ** -0.5, (CONTEXT * DIM, HIDDEN))).astype(np.float32)
        self.b1 = np.zeros(HIDDEN, np.float32)
        self.W2 = (r.normal(0, HIDDEN ** -0.5, (HIDDEN, v))).astype(np.float32)
        self.b2 = np.zeros(v, np.float32)
        self.seen = np.zeros(v, np.int64)       # how often each word was read in training
        self.tokens = 0                         # words read in training so far
        self.loss = None                        # running average of how surprised it is
        self._adam = None
        self.step = 0

    # ---------- vocabulary ----------
    @classmethod
    def from_text(cls, tokens, size=VOCAB, seed=0):
        top = _ranked_tokens(tokens, exclude=(UNK, BOS))[:size - 2]
        return cls([UNK, BOS] + top, seed)

    def expand_vocab(self, new_words, seed=0):
        """Append new words without disturbing existing weights, counts, or Adam state."""
        added = []
        seen_new = set(self.index)
        for w in new_words:
            if isinstance(w, str) and w and w not in seen_new:
                seen_new.add(w)
                added.append(w)
        if not added:
            return []
        old_v = len(self.words)
        k = len(added)
        r = np.random.default_rng(seed)
        e_new = r.normal(0, 0.1, (k, DIM)).astype(np.float32)
        w2_new = r.normal(0, HIDDEN ** -0.5, (HIDDEN, k)).astype(np.float32)
        b2_init = np.float32(np.percentile(self.b2, 10)) if len(self.b2) > 2 else np.float32(0.0)
        b2_new = np.full(k, b2_init, np.float32)
        self.E = np.vstack([self.E, e_new])
        self.W2 = np.hstack([self.W2, w2_new])
        self.b2 = np.concatenate([self.b2, b2_new])
        self.seen = np.concatenate([self.seen, np.zeros(k, np.int64)])
        if self._adam is not None:
            m_e, v_e = self._adam[0]
            self._adam[0] = (
                np.vstack([m_e, np.zeros((k, DIM), np.float32)]),
                np.vstack([v_e, np.zeros((k, DIM), np.float32)]),
            )
            m_w2, v_w2 = self._adam[3]
            self._adam[3] = (
                np.hstack([m_w2, np.zeros((HIDDEN, k), np.float32)]),
                np.hstack([v_w2, np.zeros((HIDDEN, k), np.float32)]),
            )
            m_b2, v_b2 = self._adam[4]
            self._adam[4] = (
                np.concatenate([m_b2, np.zeros(k, np.float32)]),
                np.concatenate([v_b2, np.zeros(k, np.float32)]),
            )
        self.words.extend(added)
        for idx, w in enumerate(added, start=old_v):
            self.index[w] = idx
        return added

    def expand_from_text(self, tokens, add=2000, min_count=5, seed=0):
        """Pick up to `add` frequent alphabetical words from `tokens` not yet in vocab."""
        if add <= 0:
            return []
        candidates = [
            w for w in _ranked_tokens(tokens, exclude=self.index, min_count=min_count)
            if w.isalpha()
        ][:add]
        return self.expand_vocab(candidates, seed=seed)

    def ids(self, tokens):
        unk = self.index[UNK]
        return np.array([self.index.get(t, unk) for t in tokens], np.int64)

    # ---------- the network ----------
    def _forward(self, ctx):
        x = self.E[ctx].reshape(len(ctx), -1)
        h = np.tanh(x @ self.W1 + self.b1)
        logits = h @ self.W2 + self.b2
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits, out=logits)
        p /= p.sum(axis=1, keepdims=True)
        return x, h, p

    def train_batch(self, ctx, target, lr=1e-3):
        """One step of guess-the-next-word on a batch. Returns the average loss."""
        n = len(ctx)
        x, h, p = self._forward(ctx)
        row = np.arange(n)
        loss = float(-np.log(p[row, target] + np.float32(1e-9)).mean())
        d = p
        d[row, target] -= np.float32(1.0)
        d /= np.float32(n)
        gW2 = h.T @ d
        gb2 = d.sum(0)
        dh = (d @ self.W2.T) * (np.float32(1.0) - h * h)
        gW1 = x.T @ dh
        gb1 = dh.sum(0)
        dx = (dh @ self.W1.T).reshape(n, CONTEXT, DIM)
        u, inv = np.unique(ctx.ravel(), return_inverse=True)
        gE_u = np.zeros((len(u), DIM), np.float32)
        np.add.at(gE_u, inv, dx.reshape(-1, DIM))
        self._adam_step_sparse(u, gE_u, [(self.W1, gW1), (self.b1, gb1), (self.W2, gW2), (self.b2, gb2)], lr)
        np.add.at(self.seen, target, 1)
        self.tokens += n
        self.loss = loss if self.loss is None else 0.99 * self.loss + 0.01 * loss
        return loss

    def _adam_step_sparse(self, idx_E, gE_u, pairs, lr, b1=0.9, b2=0.999, eps=1e-8):
        if self._adam is None:
            self._adam = [(np.zeros_like(self.E), np.zeros_like(self.E))] + [
                (np.zeros_like(w), np.zeros_like(w)) for w, _ in pairs
            ]
        self.step += 1
        b1_32, ob1_32 = np.float32(b1), np.float32(1.0 - b1)
        b2_32, ob2_32 = np.float32(b2), np.float32(1.0 - b2)
        b2_pow = (1.0 - b2 ** self.step) ** 0.5
        eps_t = np.float32(eps * b2_pow)
        lr_t = np.float32(lr * b2_pow / (1.0 - b1 ** self.step))

        mE, vE = self._adam[0][0][idx_E], self._adam[0][1][idx_E]
        mE *= b1_32
        mE += ob1_32 * gE_u
        vE *= b2_32
        vE += ob2_32 * (gE_u * gE_u)
        self._adam[0][0][idx_E] = mE
        self._adam[0][1][idx_E] = vE
        self.E[idx_E] -= lr_t * mE / (np.sqrt(vE) + eps_t)

        for (w, g), (m, v) in zip(pairs, self._adam[1:]):
            m *= b1_32
            m += ob1_32 * g
            v *= b2_32
            v += ob2_32 * (g * g)
            w -= lr_t * m / (np.sqrt(v) + eps_t)

    @staticmethod
    def windows(ids, bos):
        """(context, next word) pairs from a run of word ids."""
        padded = np.concatenate([np.full(CONTEXT, bos, np.int64), ids])
        idx = np.arange(len(ids))[:, None] + np.arange(CONTEXT)[None, :]
        return padded[idx], ids

    # ---------- using it ----------
    def next_words(self, text, k=5):
        """His top guesses for the word after `text`."""
        toks = tokenize(text)[-CONTEXT:]
        ids = [self.index[BOS]] * (CONTEXT - len(toks)) + list(self.ids(toks))
        _, _, p = self._forward(np.array([ids]))
        top = np.argsort(-p[0])[:k]
        return [(self.words[i], round(float(p[0, i]), 3)) for i in top]

    def knows(self, word, min_seen=50):
        """A word counts as understood when he has read it often enough."""
        i = self.index.get(word)
        return i is not None and i > 1 and self.seen[i] >= min_seen

    def surprise(self, tokens):
        """Average surprise (loss) reading these words: lower = he understands them better."""
        ids = self.ids(tokens)
        if len(ids) == 0:
            return None
        ctx, tgt = self.windows(ids, self.index[BOS])
        total = 0.0
        for s in range(0, len(ids), 512):
            _, _, p = self._forward(ctx[s:s + 512])
            total += float(-np.log(p[np.arange(len(p)), tgt[s:s + 512]] + 1e-9).sum())
        return total / len(ids)

    # ---------- saving ----------
    def save(self, path):
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, E=self.E, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                            seen=self.seen, meta=np.array(json.dumps(
                                {"words": self.words, "tokens": self.tokens, "loss": self.loss,
                                 "step": self.step})))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        m = cls.__new__(cls)
        m.words = meta["words"]
        m.index = {w: i for i, w in enumerate(m.words)}
        m.E, m.W1, m.b1, m.W2, m.b2 = d["E"], d["W1"], d["b1"], d["W2"], d["b2"]
        m.seen = d["seen"]
        m.tokens, m.loss, m.step = meta["tokens"], meta["loss"], meta["step"]
        m._adam = None
        m.step = 0                                 # (optimizer restarts after loading)
        return m


def _ranked_tokens(tokens, exclude=(), min_count=1):
    excluded = set(exclude)
    counts = {}
    for t in tokens:
        if t not in excluded:
            counts[t] = counts.get(t, 0) + 1
    if min_count > 1:
        return sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: -counts[w])
    return sorted(counts, key=lambda w: -counts[w])


def path_for(save_path):
    """His English lives next to his world save."""
    base = save_path[:-8] if save_path.endswith(".json.gz") else save_path
    return base + ".english.npz"


def load_for(save_path):
    p = path_for(save_path)
    return English.load(p) if os.path.exists(p) else None
