import copy
import unittest

from sim import slowmodel as sm
from sim.world import World, SOIL
from tools.biology_context_test import ConditionalLearner, scene


class BiologyContextTests(unittest.TestCase):
    def test_added_plan_inputs_preserve_existing_guesses_and_original_learner(self):
        base = sm.SlowModel()
        x = sm.inputs([.2] * len(sm.LOOK), 7, .4, .6)
        base.learn(x, [.3] * len(sm.CHANGES), counts=False)
        before = copy.deepcopy(base.to_dict())
        clone = ConditionalLearner(base)
        for plan in ((0., 0.), (1., 0.), (1., 1.)):
            for got, expected in zip(clone.predict({'x': x}, plan), base.predict(x)):
                self.assertAlmostEqual(got, expected, places=14)
        clone.learn({'x': x, 'real': [.9] * len(sm.CHANGES)}, (1., 1.))
        self.assertEqual(before, base.to_dict())

    def test_plans_share_starting_features_without_final_temperature_leakage(self):
        w = World(11, 5, 5)
        before = copy.deepcopy(w.to_dict())
        setup = {'kind': 'fruit', 'ground': SOIL, 'season': 0, 'days': 30,
                 'growth': .7, 'initial_dry': .1}
        free = scene(w, 321, setup, False)
        kept = scene(w, 321, setup, True)
        self.assertEqual(free['x'], kept['x'])
        self.assertEqual(free['x'][-1], free['x'][-2])
        self.assertEqual(w.to_dict(), before)


if __name__ == '__main__':
    unittest.main()
