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
CLUE_BRIDGE_WEIGHT_DIM = 23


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
        self.concept_U = None
        self._concept_adam = None
        self.concept_step = 0
        self.clue_ranker_weights = None
        self.clue_bridge_centers = None
        self.clue_bridge_e_center = None
        self.clue_bridge_proj_e = None
        self.clue_bridge_proj_ho = None
        self.clue_bridge_proj_oh = None
        self.clue_bridge_weights = None
        self.dist_cooc_idx = None
        self.dist_cooc_val = None
        self.dist_row_sum = None
        self.dist_U = None
        self.dist_hub = None
        self._pos_prior_cache = None

    # ---------- vocabulary ----------
    @classmethod
    def from_text(cls, tokens, size=VOCAB, seed=0):
        top = _ranked_tokens(tokens, exclude=(UNK, BOS))[:size - 2]
        return cls([UNK, BOS] + top, seed)

    def expand_vocab(self, new_words, seed=0):
        """Append new words without disturbing existing weights, counts, or Adam state."""
        self.validate_distributional()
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
        if getattr(self, "concept_U", None) is not None:
            new_v = self.concept_targets()[old_v:]
            self.concept_U = np.vstack([self.concept_U, new_v])
            if getattr(self, "_concept_adam", None) is not None:
                mc, vc = self._concept_adam
                self._concept_adam = (
                    np.vstack([mc, np.zeros((k, self.concept_U.shape[1]), np.float32)]),
                    np.vstack([vc, np.zeros((k, self.concept_U.shape[1]), np.float32)]),
                )
        if getattr(self, "dist_cooc_idx", None) is not None:
            new_v = old_v + k
            idx_dtype = np.uint16 if new_v < 65535 else np.uint32
            old_idx = self.dist_cooc_idx.astype(idx_dtype, copy=True)
            old_idx[old_idx >= old_v] = new_v
            pad_idx = np.full((k, old_idx.shape[1]), new_v, dtype=idx_dtype)
            self.dist_cooc_idx = np.vstack([old_idx, pad_idx])
            self.dist_cooc_val = np.vstack([self.dist_cooc_val, np.zeros((k, self.dist_cooc_val.shape[1]), np.float16)])
            self.dist_row_sum = np.concatenate([self.dist_row_sum, np.zeros(k, np.float32)])
            self.dist_U = np.vstack([self.dist_U, np.zeros((k, self.dist_U.shape[1]), np.float16)])
            self.dist_hub = np.concatenate([self.dist_hub, np.zeros(k, np.float32)])
        self._pos_prior_cache = None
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
    def _forward(self, ctx, excluded_output_ids=None):
        x = self.E[ctx].reshape(len(ctx), -1)
        h = np.tanh(x @ self.W1 + self.b1)
        logits = h @ self.W2 + self.b2
        if excluded_output_ids is not None:
            logits[:, excluded_output_ids] = -np.inf
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits, out=logits)
        p /= p.sum(axis=1, keepdims=True)
        return x, h, p

    def train_batch(self, ctx, target, lr=1e-3, excluded_output_ids=None, anchor=None, anchor_reg=0.0):
        """Train on allowed outputs only; held-out output rows and Adam state stay frozen."""
        if (isinstance(anchor_reg, bool) or not isinstance(anchor_reg, (int, float, np.integer, np.floating))
                or not np.isfinite(anchor_reg) or anchor_reg < 0
                or float(anchor_reg) > float(np.finfo(np.float32).max)):
            raise ValueError('Invalid anchor regularization')
        frozen = None
        if excluded_output_ids is not None:
            frozen = np.asarray(excluded_output_ids)
            if frozen.ndim != 1 or (frozen.size and not np.issubdtype(frozen.dtype, np.integer)):
                raise ValueError('Excluded output IDs must be a one-dimensional integer array')
            frozen = np.unique(frozen)
            if len(frozen) and (frozen[0] < 0 or frozen[-1] >= len(self.words)):
                raise ValueError('Excluded output ID outside vocabulary')
            if len(frozen) >= len(self.words) or np.isin(target, frozen).any():
                raise ValueError('Training targets must belong to the allowed output vocabulary')
            if not len(frozen):
                frozen = None
        n = len(ctx)
        x, h, p = self._forward(ctx) if frozen is None else self._forward(ctx, frozen)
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
        if anchor is not None and anchor_reg > 0:
            a_E, a_W1, a_b1, a_W2, a_b2 = anchor
            reg32 = np.float32(anchor_reg)
            gE_u += reg32 * (self.E[u] - a_E[u])
            gW1 += reg32 * (self.W1 - a_W1)
            gb1 += reg32 * (self.b1 - a_b1)
            gW2 += reg32 * (self.W2 - a_W2)
            gb2 += reg32 * (self.b2 - a_b2)
        if frozen is not None:
            gW2[:, frozen] = np.float32(0.0)
            gb2[frozen] = np.float32(0.0)
        saved = None
        if frozen is not None:
            saved = (self.W2[:, frozen].copy(), self.b2[frozen].copy())
            if self._adam is not None:
                saved += tuple(a[:, frozen].copy() for a in self._adam[3])
                saved += tuple(a[frozen].copy() for a in self._adam[4])
        self._adam_step_sparse(u, gE_u, [(self.W1, gW1), (self.b1, gb1), (self.W2, gW2), (self.b2, gb2)], lr)
        if saved is not None:
            self.W2[:, frozen], self.b2[frozen] = saved[:2]
            if len(saved) > 2:
                for a, value in zip((*self._adam[3], *self._adam[4]), saved[2:]):
                    if a.ndim == 2:
                        a[:, frozen] = value
                    else:
                        a[frozen] = value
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
        return bool(i is not None and i > 1 and self.seen[i] >= min_seen)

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

    # ---------- clue-to-concept head ----------
    def concept_targets(self):
        """Centered L2-normalized [E, W2.T] semantic space shared by all vocab words."""
        e_ref = self.E[2:] if len(self.E) > 2 else self.E
        e_c = self.E - e_ref.mean(axis=0, keepdims=True)
        e_n = e_c / (np.linalg.norm(e_c, axis=1, keepdims=True) + np.float32(1e-9))
        w2_t = self.W2.T
        w2_ref = w2_t[2:] if len(w2_t) > 2 else w2_t
        w2_c = w2_t - w2_ref.mean(axis=0, keepdims=True)
        w2_n = w2_c / (np.linalg.norm(w2_c, axis=1, keepdims=True) + np.float32(1e-9))
        v = np.hstack([e_n, w2_n]).astype(np.float32)
        v /= (np.linalg.norm(v, axis=1, keepdims=True) + np.float32(1e-9))
        return v

    def train_concept_batch(self, ctx_ids, ctx_weights, target_ids, candidate_ids,
                            lr=2.5e-3, scale=14.0, reg=1e-2, k_neg=512, rng=None, targets_mat=None):
        """One sparse-Adam InfoNCE step mapping bag-of-clue words into [E, W2.T] space."""
        v_mat = targets_mat if targets_mat is not None else self.concept_targets()
        if getattr(self, "concept_U", None) is None or self.concept_U.shape != v_mat.shape:
            self.concept_U = v_mat.copy()
            self._concept_adam = None
            self.concept_step = 0
        if self._concept_adam is None:
            self._concept_adam = (np.zeros_like(self.concept_U), np.zeros_like(self.concept_U))
        cand_pool = np.asarray(candidate_ids, dtype=np.int64)
        y_ids = np.asarray(target_ids, dtype=np.int64)
        if len(y_ids) == 0 or len(cand_pool) == 0:
            return 0.0
        if k_neg and len(cand_pool) > k_neg:
            gen = rng if rng is not None else np.random.default_rng(self.concept_step)
            neg_ids = cand_pool[gen.integers(0, len(cand_pool), size=k_neg)]
            cand_ids = np.unique(np.concatenate([y_ids, neg_ids]))
        else:
            cand_ids = np.unique(np.concatenate([y_ids, cand_pool]))
        yb = np.searchsorted(cand_ids, y_ids)
        v_c = v_mat[cand_ids]
        cb = np.asarray(ctx_ids, dtype=np.int64)
        wb = np.asarray(ctx_weights, dtype=np.float32)
        q_raw = (self.concept_U[cb] * wb[:, :, None]).sum(axis=1)
        qn = np.linalg.norm(q_raw, axis=1, keepdims=True) + np.float32(1e-9)
        q = q_raw / qn
        sc = np.float32(scale)
        logits = sc * (q @ v_c.T)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits, out=logits)
        p /= p.sum(axis=1, keepdims=True)
        row = np.arange(len(y_ids))
        loss = float(-np.log(p[row, yb] + np.float32(1e-9)).mean())
        d = p
        d[row, yb] -= np.float32(1.0)
        d /= np.float32(len(y_ids))
        dq = sc * (d @ v_c)
        dq_raw = (dq - (dq * q).sum(axis=1, keepdims=True) * q) / qn
        mask = wb > 0
        if not np.any(mask):
            return loss
        tok_ids = cb[mask]
        grads = (dq_raw[:, None, :] * wb[:, :, None])[mask]
        uniq, inv = np.unique(tok_ids, return_inverse=True)
        g_u = np.zeros((len(uniq), self.concept_U.shape[1]), dtype=np.float32)
        np.add.at(g_u, inv, grads)
        if reg > 0:
            g_u += np.float32(reg) * (self.concept_U[uniq] - v_mat[uniq])
        self.concept_step += 1
        b1, b2 = np.float32(0.9), np.float32(0.999)
        ob1, ob2 = np.float32(0.1), np.float32(0.001)
        b2_pow = (1.0 - 0.999 ** self.concept_step) ** 0.5
        lr_t = np.float32(lr * b2_pow / (1.0 - 0.9 ** self.concept_step))
        eps_t = np.float32(1e-8 * b2_pow)
        m_u = self._concept_adam[0][uniq]
        v_u = self._concept_adam[1][uniq]
        m_u *= b1
        m_u += ob1 * g_u
        v_u *= b2
        v_u += ob2 * (g_u * g_u)
        self._concept_adam[0][uniq] = m_u
        self._concept_adam[1][uniq] = v_u
        self.concept_U[uniq] -= lr_t * m_u / (np.sqrt(v_u) + eps_t)
        return loss

    def score_clue_concepts(self, clue_ids, pool_ids, targets_mat=None):
        """Score candidate vocab indices for an ordered sequence of clue content-word IDs."""
        pool_arr = np.asarray(pool_ids, dtype=np.int64)
        if len(pool_arr) == 0 or not clue_ids:
            return np.zeros(len(pool_arr), dtype=np.float32)
        v_mat = targets_mat if targets_mat is not None else self.concept_targets()
        c_arr = np.asarray(clue_ids[:24], dtype=np.int64)
        seen = np.maximum(self.seen.astype(np.float32), np.float32(1.0))
        idf = np.maximum(
            np.log((seen.max() + np.float32(10.0)) / (seen[c_arr] + np.float32(10.0))),
            np.float32(0.05),
        )
        pos = np.array([1.5 / (1.0 + 0.12 * i) for i in range(len(c_arr))], dtype=np.float32)
        wt = idf * pos
        wt /= (wt.sum() + np.float32(1e-9))
        q_v = (v_mat[c_arr] * wt[:, None]).sum(axis=0)
        q_v /= (np.linalg.norm(q_v) + np.float32(1e-9))
        v_pool = v_mat[pool_arr]
        if getattr(self, "concept_U", None) is not None and self.concept_U.shape == v_mat.shape:
            q_u = (self.concept_U[c_arr] * wt[:, None]).sum(axis=0)
            q_u /= (np.linalg.norm(q_u) + np.float32(1e-9))
            return (v_pool @ q_u) * np.float32(12.0) + (v_pool @ q_v) * np.float32(2.5)
        return (v_pool @ q_v) * np.float32(4.0)

    def clue_hidden_vectors(self, ids):
        """Frozen single-word hidden representations, averaged across all positions."""
        result = []
        for start in range(0, len(ids), 128):
            batch = np.asarray(ids[start:start + 128], dtype=np.int64)
            ctx = np.full((len(batch), CONTEXT, CONTEXT), self.index[BOS], dtype=np.int64)
            for position in range(CONTEXT):
                ctx[:, position, position] = batch
            hidden = np.tanh(self.E[ctx].reshape(len(batch) * CONTEXT, -1) @ self.W1 + self.b1)
            result.append(hidden.reshape(len(batch), CONTEXT, -1).mean(axis=1))
        return np.concatenate(result) if result else np.empty((0, self.W2.shape[0]))

    def validate_clue_bridge(self):
        centers = getattr(self, 'clue_bridge_centers', None)
        e_center = getattr(self, 'clue_bridge_e_center', None)
        proj_e = getattr(self, 'clue_bridge_proj_e', None)
        proj_ho = getattr(self, 'clue_bridge_proj_ho', None)
        proj_oh = getattr(self, 'clue_bridge_proj_oh', None)
        weights = getattr(self, 'clue_bridge_weights', None)
        learned = (e_center, proj_e, proj_ho, proj_oh, weights)
        if centers is None:
            if any(x is not None for x in learned):
                raise ValueError('Invalid bidirectional clue-bridge state')
            return
        h_dim = self.W2.shape[0]
        e_dim = self.E.shape[1]
        centers_arr = np.asarray(centers)
        if (centers_arr.shape != (2, h_dim)
                or not np.isfinite(centers_arr).all()
                or self.clue_ranker_weights is None):
            raise ValueError('Invalid bidirectional clue-bridge state')
        if any(x is not None for x in learned):
            if any(x is None for x in learned):
                raise ValueError('Invalid bidirectional clue-bridge state')
            specs = (
                (e_center, (e_dim,)),
                (proj_e, (e_dim, e_dim)),
                (proj_ho, (h_dim, h_dim)),
                (proj_oh, (h_dim, h_dim)),
                (weights, (CLUE_BRIDGE_WEIGHT_DIM,)),
            )
            for arr, shape in specs:
                a = np.asarray(arr)
                if a.shape != shape or not np.isfinite(a).all():
                    raise ValueError('Invalid bidirectional clue-bridge state')

    def validate_distributional(self):
        fields = (
            getattr(self, 'dist_cooc_idx', None),
            getattr(self, 'dist_cooc_val', None),
            getattr(self, 'dist_row_sum', None),
            getattr(self, 'dist_U', None),
            getattr(self, 'dist_hub', None),
        )
        if all(x is None for x in fields):
            return
        if any(x is None for x in fields):
            raise ValueError('Invalid distributional semantic state')
        v = len(self.words)
        c_idx, c_val, r_sum, u_mat, hub = (np.asarray(x) for x in fields)
        if (c_idx.ndim != 2 or c_val.ndim != 2 or c_idx.shape != c_val.shape
                or c_idx.shape[0] != v or c_idx.shape[1] < 1):
            raise ValueError('Invalid distributional co-occurrence shape')
        if not np.issubdtype(c_idx.dtype, np.integer):
            raise ValueError('Invalid distributional index dtype')
        if (c_idx < 0).any() or (c_idx > v).any():
            raise ValueError('Invalid distributional co-occurrence index')
        if not np.isfinite(c_val).all() or (c_val < 0).any():
            raise ValueError('Invalid distributional co-occurrence values')
        if r_sum.shape != (v,) or not np.isfinite(r_sum).all() or (r_sum < 0).any():
            raise ValueError('Invalid distributional row sums')
        if u_mat.ndim != 2 or u_mat.shape[0] != v or u_mat.shape[1] < 1 or not np.isfinite(u_mat).all():
            raise ValueError('Invalid distributional SVD matrix')
        if hub.shape != (v,) or not np.isfinite(hub).all():
            raise ValueError('Invalid distributional hubness vector')

    # ---------- saving ----------
    def save(self, path):
        tmp = path + ".tmp.npz"
        payload = {
            "E": self.E, "W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2,
            "seen": self.seen,
            "meta": np.array(json.dumps(
                {"words": self.words, "tokens": self.tokens, "loss": self.loss, "step": self.step}
            )),
        }
        if getattr(self, "concept_U", None) is not None:
            payload["concept_U"] = self.concept_U.astype(np.float32, copy=False)
        if getattr(self, 'clue_ranker_weights', None) is not None:
            weights = np.asarray(self.clue_ranker_weights, dtype=np.float64)
            if weights.shape != (7,) or not np.isfinite(weights).all():
                raise ValueError('Invalid shared clue-ranker coefficients')
            payload['clue_ranker_weights'] = weights
        self.validate_clue_bridge()
        if getattr(self, 'clue_bridge_centers', None) is not None:
            payload['clue_bridge_centers'] = np.asarray(self.clue_bridge_centers, dtype=np.float64)
        if getattr(self, 'clue_bridge_e_center', None) is not None:
            payload['clue_bridge_e_center'] = np.asarray(self.clue_bridge_e_center, dtype=np.float64)
        if getattr(self, 'clue_bridge_proj_e', None) is not None:
            payload['clue_bridge_proj_e'] = np.asarray(self.clue_bridge_proj_e, dtype=np.float32)
        if getattr(self, 'clue_bridge_proj_ho', None) is not None:
            payload['clue_bridge_proj_ho'] = np.asarray(self.clue_bridge_proj_ho, dtype=np.float32)
        if getattr(self, 'clue_bridge_proj_oh', None) is not None:
            payload['clue_bridge_proj_oh'] = np.asarray(self.clue_bridge_proj_oh, dtype=np.float32)
        if getattr(self, 'clue_bridge_weights', None) is not None:
            payload['clue_bridge_weights'] = np.asarray(self.clue_bridge_weights, dtype=np.float64)
        self.validate_distributional()
        if getattr(self, 'dist_cooc_idx', None) is not None:
            idx_dtype = np.uint16 if len(self.words) < 65535 else np.uint32
            with np.errstate(over='ignore'):
                c_val16 = np.asarray(self.dist_cooc_val, dtype=np.float16)
                u16 = np.asarray(self.dist_U, dtype=np.float16)
                r_sum32 = np.asarray(self.dist_row_sum, dtype=np.float32)
                hub32 = np.asarray(self.dist_hub, dtype=np.float32)
            if not (np.isfinite(c_val16).all() and np.isfinite(u16).all()
                    and np.isfinite(r_sum32).all() and np.isfinite(hub32).all()):
                raise ValueError('Distributional arrays overflow persisted float precision')
            payload['dist_cooc_idx'] = np.asarray(self.dist_cooc_idx, dtype=idx_dtype)
            payload['dist_cooc_val'] = c_val16
            payload['dist_row_sum'] = r_sum32
            payload['dist_U'] = u16
            payload['dist_hub'] = hub32
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            meta = json.loads(str(d["meta"]))
            m = cls.__new__(cls)
            m.words = meta["words"]
            m.index = {w: i for i, w in enumerate(m.words)}
            m.E, m.W1, m.b1, m.W2, m.b2 = d["E"], d["W1"], d["b1"], d["W2"], d["b2"]
            m.seen = d["seen"]
            m.tokens, m.loss, m.step = meta["tokens"], meta["loss"], meta["step"]
            m._adam = None
            m.step = 0                                 # (optimizer restarts after loading)
            m.concept_U = d["concept_U"] if "concept_U" in d else None
            m._concept_adam = None
            m.concept_step = 0
            m.clue_ranker_weights = d['clue_ranker_weights'] if 'clue_ranker_weights' in d else None
            if m.clue_ranker_weights is not None and (
                    m.clue_ranker_weights.shape != (7,) or not np.isfinite(m.clue_ranker_weights).all()):
                raise ValueError('Invalid shared clue-ranker coefficients')
            m.clue_bridge_centers = d['clue_bridge_centers'] if 'clue_bridge_centers' in d else None
            m.clue_bridge_e_center = d['clue_bridge_e_center'] if 'clue_bridge_e_center' in d else None
            m.clue_bridge_proj_e = d['clue_bridge_proj_e'] if 'clue_bridge_proj_e' in d else None
            m.clue_bridge_proj_ho = d['clue_bridge_proj_ho'] if 'clue_bridge_proj_ho' in d else None
            m.clue_bridge_proj_oh = d['clue_bridge_proj_oh'] if 'clue_bridge_proj_oh' in d else None
            m.clue_bridge_weights = d['clue_bridge_weights'] if 'clue_bridge_weights' in d else None
            m.dist_cooc_idx = d['dist_cooc_idx'] if 'dist_cooc_idx' in d else None
            m.dist_cooc_val = d['dist_cooc_val'] if 'dist_cooc_val' in d else None
            m.dist_row_sum = d['dist_row_sum'] if 'dist_row_sum' in d else None
            m.dist_U = d['dist_U'] if 'dist_U' in d else None
            m.dist_hub = d['dist_hub'] if 'dist_hub' in d else None
            m._pos_prior_cache = None
            m.validate_clue_bridge()
            m.validate_distributional()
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
