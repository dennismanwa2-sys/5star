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
