import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from sim import engine, language, properties, worldmodel as wm
from sim.grounding import DIM, Grounding
from sim.learning import LearningBrain
from sim.properties import PropertyWords
from tests.test_grounding import english


class PropertyTests(unittest.TestCase):
    def test_meanings_start_empty_and_follow_labels_even_when_renamed(self):
        p = PropertyWords()
        self.assertIsNone(p.name(0.))
        for _ in range(150):
            p.learn(0., 'dax')
            p.learn(1., 'wug')
        self.assertEqual(p.name(.1), 'dax')
        self.assertEqual(p.name(.9), 'wug')
        reverse = PropertyWords()
        for _ in range(150):
            reverse.learn(1., 'dax')
            reverse.learn(0., 'wug')
        self.assertEqual(reverse.name(.9), 'dax')

    def test_material_identity_and_chemistry_are_not_classifier_inputs(self):
        # Items and plants expose different existing slots for the SAME sensation.
        self.assertAlmostEqual(properties.moisture('hand', [1, 0, 0, .2]), .8)
        self.assertAlmostEqual(properties.moisture('plant', [.2, 1., .8]), .8)
        self.assertIsNone(properties.moisture('water', [.2, .3]))

    def test_old_grounding_layout_keeps_guesses_exactly(self):
        eng, g = english(), Grounding()
        roles = [None, 'eat', 'water']
        for _ in range(20):
            g.learn(roles, [0.] * len(wm.OUTCOMES), eng)
        before = g.predict(roles, eng)
        old = copy.deepcopy(g.to_dict())
        old['weights'] = old['weights'][:3 * DIM + 1]
        restored = Grounding.from_dict(old)
        np.testing.assert_array_equal(before, restored.predict(roles, eng))

    def test_context_can_separate_identical_nouns_and_actions(self):
        eng, g = english(), Grounding()
        roles = ['stone', 'hit', 'stone']
        a, b = [0.] * len(wm.OUTCOMES), [0.] * len(wm.OUTCOMES)
        a[wm.OUTCOMES.index('fire')] = 1.
        for _ in range(300):
            g.learn(roles, a, eng, 'dry')
            g.learn(roles, b, eng, 'wet')
        self.assertGreater(g.predict(roles, eng, 'dry')[4], .8)
        self.assertLess(g.predict(roles, eng, 'wet')[4], .2)

    def test_read_only_guesses_save_roundtrip_and_old_brain(self):
        b = LearningBrain()
        for _ in range(50):
            b.properties.learn(0., 'dry')
            b.properties.learn(1., 'wet')
        data = json.loads(json.dumps(b.to_dict()))
        restored = LearningBrain.from_dict(data)
        self.assertEqual(restored.properties.name(.9), 'wet')
        before = copy.deepcopy(restored.to_dict())
        restored.properties.name(.1)
        self.assertEqual(before, restored.to_dict())
        data.pop('properties')
        self.assertIsNone(LearningBrain.from_dict(data).properties.name(.1))

    def test_disabled_property_teacher_has_no_side_effects(self):
        w = engine.new_world(11, size=16)
        b = LearningBrain()
        before = copy.deepcopy(b.to_dict())
        with patch.object(properties, 'CONDITION_WORDS', False):
            properties.teach(w, b, 'plant', [.2, 1., 1.])
        self.assertEqual(before, b.to_dict())


if __name__ == '__main__':
    unittest.main()
