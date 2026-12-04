import os
import tempfile
import unittest

import numpy as np


class EnglishTests(unittest.TestCase):
    def _stories(self):
        s = "Once upon a time there was a little girl. She saw a big tree. The tree was tall. "
        return s * 300

    def test_it_learns_to_guess_the_next_word(self):
        from sim import english
        toks = english.tokenize(self._stories())
        m = english.English.from_text(toks, size=50)
        ctx, tgt = m.windows(m.ids(toks), m.index[english.BOS])
        before = m.surprise(toks[:200])
        r = np.random.default_rng(0)
        for _ in range(300):
            b = r.integers(0, len(tgt), 64)
            m.train_batch(ctx[b], tgt[b], 3e-3)
        self.assertLess(m.surprise(toks[:200]), before / 2)
        self.assertEqual(m.next_words("there was a little", 1)[0][0], "girl")

    def test_save_load_and_reading_counts_story_words(self):
        from sim import english
        toks = english.tokenize(self._stories())
        m = english.English.from_text(toks, size=50)
        ctx, tgt = m.windows(m.ids(toks), m.index[english.BOS])
        m.train_batch(ctx, tgt)
        with tempfile.TemporaryDirectory() as d:
            save = os.path.join(d, "w.json.gz")
            m.save(english.path_for(save))
            m2 = english.load_for(save)
        self.assertEqual(m2.words, m.words)
        self.assertTrue(m2.knows("tree"))
        self.assertFalse(m2.knows("candle"))

    def test_expand_vocab_preserves_weights_and_learns_new_words(self):
        from sim import english
        toks = english.tokenize(self._stories())
        m = english.English.from_text(toks, size=25)
        ctx, tgt = m.windows(m.ids(toks), m.index[english.BOS])
        r = np.random.default_rng(0)
        for _ in range(200):
            b = r.integers(0, len(tgt), 64)
            m.train_batch(ctx[b], tgt[b], 3e-3)
        old_v = len(m.words)
        e_prev = m.E.copy()
        w2_prev = m.W2.copy()
        b2_prev = m.b2.copy()
        seen_prev = m.seen.copy()
        before_surprise = m.surprise(toks[:200])

        added = m.expand_vocab(["candle", "combustion", "candle", "girl", ""])
        self.assertEqual(added, ["candle", "combustion"])
        self.assertEqual(len(m.words), old_v + 2)
        self.assertTrue(np.array_equal(m.E[:old_v], e_prev))
        self.assertTrue(np.array_equal(m.W2[:, :old_v], w2_prev))
        self.assertTrue(np.array_equal(m.b2[:old_v], b2_prev))
        self.assertTrue(np.array_equal(m.seen[:old_v], seen_prev))
        self.assertLess(abs(m.surprise(toks[:200]) - before_surprise), 0.1)
        self.assertEqual(m.next_words("there was a little", 1)[0][0], "girl")

        wiki_toks = english.tokenize("The candle showed bright combustion. " * 60)
        ctx2, tgt2 = m.windows(m.ids(wiki_toks), m.index[english.BOS])
        for _ in range(40):
            b = r.integers(0, len(tgt2), 32)
            m.train_batch(ctx2[b], tgt2[b], 3e-3)
        self.assertTrue(m.knows("candle"))
        self.assertTrue(m.knows("combustion"))

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "w.english.npz")
            m.save(p)
            m2 = english.English.load(p)
        self.assertEqual(m2.words, m.words)
        self.assertTrue(m2.knows("candle"))

    def test_expand_from_text_and_pos_tracking(self):
        from sim import english
        from tools import train_english
        m = english.English.from_text(english.tokenize("the cat sat. " * 20), size=20)
        sample = english.tokenize("carbon carbon carbon hydrogen hydrogen rare_once 123!")
        added = m.expand_from_text(sample, add=5, min_count=2)
        self.assertEqual(added, ["carbon", "hydrogen"])

        with tempfile.TemporaryDirectory() as d:
            pos_file = os.path.join(d, "world.english.npz.pos.json")
            with open(pos_file, "w", encoding="utf-8") as f:
                import json
                json.dump({"pos": 12345}, f)
            self.assertEqual(train_english._load_pos(pos_file, "TinyStoriesV2-GPT4-train.txt"), 12345)
            self.assertEqual(train_english._load_pos(pos_file, "SimpleWikipedia.txt"), 0)
            train_english._save_pos(pos_file, "SimpleWikipedia.txt", 999)
            self.assertEqual(train_english._load_pos(pos_file, "TinyStoriesV2-GPT4-train.txt"), 12345)
            self.assertEqual(train_english._load_pos(pos_file, "SimpleWikipedia.txt"), 999)

            sample_path = os.path.join(d, "wiki.txt")
            with open(sample_path, "wb") as f:
                f.write(b"the cat sat. xylophone unknownword the cat.\n")
            with open(sample_path, "rb") as f:
                _, ctx, tgt = train_english._read_chunk_windows(
                    f, 0, 1024, m, m.index[english.BOS], m.index[english.UNK], skip_unk=True
                )
            self.assertTrue(len(tgt) > 0)
            self.assertNotIn(m.index[english.UNK], set(tgt.tolist()))

    def test_concept_head_training_roundtrip_and_expand_vocab(self):
        from sim import english
        toks = english.tokenize(
            "fire is a hot burning flame. water is a clear cool liquid. "
            "stone is a hard solid mineral. " * 20
        )
        m = english.English.from_text(toks, size=40)
        self.assertIsNone(m.concept_U)
        with tempfile.TemporaryDirectory() as d:
            legacy = os.path.join(d, "legacy.npz")
            m.save(legacy)
            m_old = english.English.load(legacy)
            self.assertIsNone(m_old.concept_U)

            ctx = np.array([[m.index["hot"], m.index["burning"]],
                            [m.index["clear"], m.index["cool"]]], dtype=np.int64)
            wts = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32)
            tgt = np.array([m.index["fire"], m.index["water"]], dtype=np.int64)
            cands = np.array([i for i in range(2, len(m.words))], dtype=np.int64)
            loss = m.train_concept_batch(ctx, wts, tgt, cands, lr=5e-3, k_neg=16, rng=np.random.default_rng(1))
            self.assertTrue(np.isfinite(loss))
            self.assertEqual(m.concept_U.shape, (len(m.words), english.DIM + english.HIDDEN))
            scores = m.score_clue_concepts([m.index["hot"], m.index["burning"]], cands)
            self.assertEqual(scores.shape, (len(cands),))

            old_v = len(m.words)
            added = m.expand_vocab(["ember", "glacier"])
            self.assertEqual(added, ["ember", "glacier"])
            self.assertEqual(m.concept_U.shape, (old_v + 2, english.DIM + english.HIDDEN))

            with_head = os.path.join(d, "with_head.npz")
            m.save(with_head)
            m2 = english.English.load(with_head)
            self.assertIsNotNone(m2.concept_U)
            self.assertTrue(np.array_equal(m2.concept_U, m.concept_U))
