import copy
import unittest
from unittest.mock import patch

import numpy as np

from sim import slowmodel as sm


class WaterCueTests(unittest.TestCase):
    def test_existing_visible_water_features_are_retained(self):
        obs = {'reach': [{'type': 'water', 'f': [0., 1., .15, .3, .6, 0.]}]}
        with patch.object(sm, 'WATER_CUES', True):
            self.assertEqual(sm.spot_look(obs)[-5:], [0., 1., .15, .3, .6])
        with patch.object(sm, 'WATER_CUES', False):
            self.assertEqual(sm.spot_look(obs)[-5:], [0.] * 5)

    def test_missing_or_short_observations_do_not_invent_cues(self):
        self.assertEqual(sm.spot_look({'reach': []})[-5:], [0.] * 5)
        self.assertEqual(sm.spot_look({'reach': [{'type': 'water', 'f': [0., 1.]}]})[-5:], [0.] * 5)

    def test_old_network_rows_preserved_new_rows_zero(self):
        m = sm.SlowModel(seed=7)
        old = np.random.default_rng(18).normal(0, .3, (1 + len(sm.OLD_LOOK) + 3, sm.HIDDEN))
        np.testing.assert_array_equal(m.W1[:-8], old[:-3])
        np.testing.assert_array_equal(m.W1[-3:], old[-3:])
        np.testing.assert_array_equal(m.W1[-8:-3], np.zeros((5, sm.HIDDEN)))

    def test_legacy_upgrade_keeps_predictions_memories_and_places(self):
        rng = np.random.default_rng(4)
        m = sm.SlowModel()
        for i in range(25):
            x = list(rng.random(sm.N_IN)); x[-8:-3] = [0.] * 5
            m.learn(x, list(rng.random(len(sm.CHANGES))))
        m.spots['2,3'] = [[.1] * len(sm.LOOK), 960, .7]
        d = copy.deepcopy(m.to_dict())
        cut = lambda x: x[:-8] + x[-3:]
        d['w'] = [cut(row) for row in d['w']]
        d['W1'] = d['W1'][:-8] + d['W1'][-3:]
        d['memory'] = [[cut(x), y] for x,y in d['memory']]
        d['spots']['2,3'][0] = d['spots']['2,3'][0][:-5]
        d.pop('look_layout')
        d.pop('input_layout')
        before = copy.deepcopy(d)
        upgraded = sm.SlowModel.from_dict(d)
        for x,y in before['memory']:
            h = np.tanh(np.asarray(x) @ np.asarray(before['W1']) + before['b1'])
            old_prediction = np.clip(np.asarray(before['w']) @ x + h @ np.asarray(before['W2']),0,1)
            new_x = x[:-3] + [0.] * 5 + x[-3:]
            np.testing.assert_allclose(upgraded.predict(new_x),old_prediction,atol=1e-12,rtol=1e-12)
        self.assertEqual(len(upgraded.memory), len(before['memory']))
        self.assertEqual(upgraded.checks, before['checks'])
        self.assertEqual(upgraded.spots['2,3'][1:], [960,.7])
        self.assertEqual(upgraded.spots['2,3'][0][-5:], [0.] * 5)
        self.assertEqual(before, d)

    def test_new_layout_roundtrip_preserves_water_memory(self):
        m = sm.SlowModel()
        x = [1.] * sm.N_IN
        with patch.object(sm,'WATER_CUES',True):
            m.learn(x, [.3] * len(sm.CHANGES))
        m.spots['0,0'] = [[.4] * len(sm.LOOK), 1, .8]
        restored = sm.SlowModel.from_dict(copy.deepcopy(m.to_dict()))
        self.assertEqual(m.to_dict(), restored.to_dict())
        self.assertEqual(m.predict(x), restored.predict(x))

    def test_older_replay_with_fewer_outputs_still_trains(self):
        m = sm.SlowModel()
        d = m.to_dict()
        d['w'] = d['w'][:-2]
        d['W2'] = [row[:-2] for row in d['W2']]
        d['memory'] = [[[1.] * sm.N_IN, [.2] * (len(sm.CHANGES)-2)]]
        restored = sm.SlowModel.from_dict(d)
        self.assertEqual(len(restored.memory[0][1]),len(sm.CHANGES)-2)
        restored.learn([1.] * sm.N_IN,[.5] * len(sm.CHANGES))
        self.assertEqual(len(restored.predict([1.] * sm.N_IN)),len(sm.CHANGES))

    def test_switch_masks_cached_and_replayed_water_cues(self):
        m = sm.SlowModel()
        x = [1.] * sm.N_IN
        with patch.object(sm,'WATER_CUES',False):
            for _ in range(5):
                m.learn(x,[.5] * len(sm.CHANGES))
            no_cues = list(x); no_cues[-8:-3] = [0.] * 5
            self.assertEqual(m.predict(x),m.predict(no_cues))
            np.testing.assert_array_equal(m.W1[-8:-3],np.zeros((5,sm.HIDDEN)))
            self.assertTrue(all(row[-8:-3] == [0.] * 5 for row in m.w))


if __name__ == '__main__':
    unittest.main()
