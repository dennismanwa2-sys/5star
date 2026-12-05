"""Held-out classes must not receive negative-only output updates or stale Adam steps."""
import unittest
import numpy as np
from sim import english


class HeldoutOutputTests(unittest.TestCase):
    def test_output_weights_and_existing_momentum_are_frozen(self):
        model = english.English.from_text(english.tokenize('boy bed book hand girl tree light fire. ' * 10))
        frozen = model.ids(['boy', 'bed', 'book', 'hand'])
        warm_x, warm_y = model.windows(frozen, model.index[english.BOS])
        model.train_batch(warm_x, warm_y)  # establish nonzero momentum in these classes
        before = [model.W2[:, frozen].copy(), model.b2[frozen].copy(),
                  *[a[:, frozen].copy() for a in model._adam[3]],
                  *[a[frozen].copy() for a in model._adam[4]]]
        seen = model.seen[frozen].copy()
        tokens = english.tokenize('girl tree light fire. ' * 8)
        x, y = model.windows(model.ids(tokens), model.index[english.BOS])
        active_before = model.W2[:, model.index['girl']].copy()
        for _ in range(12):
            self.assertTrue(np.isfinite(model.train_batch(x, y, excluded_output_ids=frozen)))
        after = [model.W2[:, frozen], model.b2[frozen],
                 *[a[:, frozen] for a in model._adam[3]], *[a[frozen] for a in model._adam[4]]]
        for a, b in zip(before, after):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(seen, model.seen[frozen])
        self.assertFalse(np.array_equal(active_before, model.W2[:, model.index['girl']]))
        _, _, p = model._forward(x, frozen)
        self.assertTrue((p[:, frozen] == 0).all())
        np.testing.assert_allclose(p.sum(axis=1), 1., atol=1e-6)
        self.assertTrue((model._forward(x)[2][:, frozen] > 0).all())  # inference still has full vocab

    def test_invalid_targets_fail_before_mutation(self):
        model = english.English.from_text(english.tokenize('boy girl tree fire.'))
        x = np.full((1, english.CONTEXT), model.index[english.BOS], dtype=np.int64)
        before = model.W2.copy()
        for forbidden in ([model.index['boy']], list(range(len(model.words)))):
            with self.assertRaises(ValueError):
                model.train_batch(x, model.ids(['boy']), excluded_output_ids=forbidden)
        np.testing.assert_array_equal(before, model.W2)
        self.assertIsNone(model._adam)
