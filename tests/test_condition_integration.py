import copy
import unittest
from unittest.mock import patch

import numpy as np

from sim import bioexams as bio, engine, slowmodel as sm


class ConditionIntegrationTests(unittest.TestCase):
    def x(self, program=None):
        return sm.inputs([.2] * len(sm.LOOK), 7, .4, .5, program=program)

    def base_state(self, model):
        state = copy.deepcopy(model.to_dict())
        state.pop('conditional', None)
        return state

    def test_independent_heads_only_selected_head_updates_on_kept_dry(self):
        from sim.conditional import ResidualSpecialist
        model = ResidualSpecialist(seed=3)
        model.W_dry[:] = .02
        model.W_wet[:] = .03
        dry_w, dry_p = model.W_dry.copy(), model.P_dry.copy()
        wet_w, wet_p = model.W_wet.copy(), model.P_wet.copy()
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            model.learn(self.x('kept_dry'), [.8] * len(sm.CHANGES),
                        lambda _: [.2] * len(sm.CHANGES))
        np.testing.assert_array_equal(model.W_wet, wet_w)
        np.testing.assert_array_equal(model.P_wet, wet_p)
        self.assertFalse(np.array_equal(model.W_dry, dry_w))
        self.assertFalse(np.array_equal(model.P_dry, dry_p))
        self.assertFalse(np.shares_memory(model.W_dry, model.W_wet))
        self.assertFalse(np.shares_memory(model.P_dry, model.P_wet))

    def test_nonlinear_species_wait_separation_and_long_run_covariance_stability(self):
        from sim.conditional import ResidualSpecialist, MAX_COV_RATIO, REG
        model = ResidualSpecialist(seed=11)
        def make_look(growth, fruit, wet):
            v = [0.0] * len(sm.LOOK)
            v[0], v[1], v[2], v[3], v[4], v[13] = 1.0, 0.5, growth, 0.0, fruit, wet
            return v
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            fruit_x = sm.inputs(make_look(0.6, 1.0, 0.9), 27, 0.5, 0.5, program='kept_dry')
            bush_long_mid = sm.inputs(make_look(0.6, 0.0, 0.9), 27, 0.5, 0.5, program='kept_dry')
            bush_long_high = sm.inputs(make_look(1.0, 0.0, 0.0), 27, 0.5, 0.5, program='kept_dry')
            bush_short = sm.inputs(make_look(0.6, 0.0, 0.9), 13, 0.5, 0.5, program='kept_dry')
            base = lambda _: [0.6] * len(sm.CHANGES)
            for _ in range(25):
                model.learn(fruit_x, [0.0] + [0.5] * (len(sm.CHANGES) - 1), base)
                model.learn(bush_long_mid, [0.0] + [0.5] * (len(sm.CHANGES) - 1), base)
                model.learn(bush_long_high, [1.0] + [0.5] * (len(sm.CHANGES) - 1), base)
                model.learn(bush_short, [1.0] + [0.5] * (len(sm.CHANGES) - 1), base)
            self.assertLess(model.predict(fruit_x, base(fruit_x))[0], 0.25)
            self.assertLess(model.predict(bush_long_mid, base(bush_long_mid))[0], 0.25)
            self.assertGreater(model.predict(bush_long_high, base(bush_long_high))[0], 0.75)
            self.assertGreater(model.predict(bush_short, base(bush_short))[0], 0.75)

            # Stability over 2000 repeated updates (covariance stays finite, symmetric, bounded).
            for i in range(2000):
                p = ('kept_dry', 'kept_wet', 'uncontrolled')[i % 3]
                x = sm.inputs(make_look(0.5 + 0.5 * (i % 2), float(i % 2), 0.1 * (i % 10)),
                              13 if i % 2 else 27, 0.4, 0.5, program=p)
                model.learn(x, [float(i % 2)] * len(sm.CHANGES), base)
            for P, W in ((model.P_dry, model.W_dry), (model.P_wet, model.W_wet)):
                self.assertTrue(np.isfinite(P).all())
                self.assertTrue(np.isfinite(W).all())
                np.testing.assert_allclose(P, P.T, atol=1e-12)
                self.assertLessEqual(float(np.max(np.diag(P))), MAX_COV_RATIO / REG + 1e-9)

    def test_reject_legacy_versions_even_with_flag_off_and_malformed_v3_weights(self):
        from sim.conditional import ResidualSpecialist, FORGET, PHI_DIM
        for old_ver in (1, 2):
            raw_spec = ResidualSpecialist().to_dict()
            raw_spec['version'] = old_ver
            with self.assertRaisesRegex(ValueError, 'intentionally rejected'):
                ResidualSpecialist.from_dict(raw_spec)
            raw_slow = sm.SlowModel().to_dict()
            raw_slow['conditional'] = raw_spec
            with patch.object(sm, 'CONDITIONAL_CONTEXT', False):
                with self.assertRaises(ValueError):
                    sm.SlowModel.from_dict(raw_slow)

        for key in ('W_dry', 'W_wet', 'P_dry', 'P_wet'):
            raw = ResidualSpecialist().to_dict()
            raw[key] = [[float('nan')]]
            with self.assertRaises(ValueError):
                ResidualSpecialist.from_dict(raw)
            raw = ResidualSpecialist().to_dict()
            raw.pop(key)
            with self.assertRaises(ValueError):
                ResidualSpecialist.from_dict(raw)

        # Reject correct-shape finite invalid covariances (zero, negative, indefinite, asymmetric)
        for p_key in ('P_dry', 'P_wet'):
            zero_cov = np.zeros((PHI_DIM, PHI_DIM))
            neg_diag = zero_cov.copy()
            neg_diag[0, 0] = -FORGET
            indef = np.eye(PHI_DIM) * 0.1
            indef[0, 0] = -0.2
            asym = np.eye(PHI_DIM) * 0.1
            asym[0, 1] = 0.05
            for bad_p in (zero_cov, neg_diag, indef, asym):
                raw = ResidualSpecialist().to_dict()
                raw[p_key] = bad_p.tolist()
                with self.assertRaises(ValueError):
                    ResidualSpecialist.from_dict(raw)

    def test_runtime_denominator_guard_and_valid_save_resume_equivalence(self):
        from sim.conditional import ResidualSpecialist, FORGET, PHI_DIM
        model = ResidualSpecialist()
        model.P_wet = np.zeros((PHI_DIM, PHI_DIM))
        model.P_wet[0, 0] = -FORGET
        before = model.W_wet.copy()
        with np.errstate(all='raise'):
            with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
                with self.assertRaisesRegex(ValueError, 'denominator'):
                    model.learn(self.x('kept_wet'), [.8] * len(sm.CHANGES), lambda _: [.2] * len(sm.CHANGES))
        np.testing.assert_array_equal(model.W_wet, before)

        # Valid trained state survives save/reload and resumes bit-identically.
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            full = sm.SlowModel(seed=5)
            for i in range(15):
                prog = ('kept_dry', 'uncontrolled', 'kept_wet')[i % 3]
                full.learn(self.x(prog), [(i % 4) * 0.25] * len(sm.CHANGES))
            resumed = sm.SlowModel.from_dict(copy.deepcopy(full.to_dict()))
            for i in range(15, 24):
                prog = ('kept_dry', 'uncontrolled', 'kept_wet')[i % 3]
                y = [0.2 + 0.5 * (i % 2)] * len(sm.CHANGES)
                full.learn(self.x(prog), y)
                resumed.learn(self.x(prog), y)
            self.assertEqual(full.to_dict(), resumed.to_dict())
            self.assertEqual(full.predict(self.x('kept_wet')), resumed.predict(self.x('kept_wet')))

    def test_uncontrolled_stays_exactly_base_across_training_and_save_reload(self):
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            model = sm.SlowModel()
            for i in range(18):
                program = ('kept_dry', 'uncontrolled', 'kept_wet')[i % 3]
                model.learn(self.x(program), [float(i % 2)] * len(sm.CHANGES))
            model.conditional.W_dry[:] = .2
            model.conditional.W_wet[:] = .2
            raw = copy.deepcopy(model.to_dict())
            for candidate in (model, sm.SlowModel.from_dict(raw)):
                for look in (0., .2, .9):
                    unknown = sm.inputs([look] * len(sm.LOOK), 13, .4, .6)
                    uncontrolled = sm.inputs([look] * len(sm.LOOK), 13, .4, .6, program='uncontrolled')
                    self.assertEqual(candidate.predict(unknown), candidate.predict(uncontrolled))
                self.assertNotEqual(candidate.predict(self.x()), candidate.predict(self.x('kept_wet')))
                self.assertEqual(candidate.to_dict(), raw)

    def test_uncontrolled_target_cannot_fit_correction_and_relaxes_symmetrically(self):
        from sim.conditional import ResidualSpecialist, UNCTRL_DECAY
        model = ResidualSpecialist()
        model.W_dry[:] = .15
        model.W_wet[:] = .15
        w_dry0, w_wet0 = model.W_dry.copy(), model.W_wet.copy()
        p_dry0, p_wet0 = model.P_dry.copy(), model.P_wet.copy()
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            x = self.x('uncontrolled')
            model._learn_one(x, [.9] * len(sm.CHANGES), lambda _: [.1] * len(sm.CHANGES))
        np.testing.assert_array_equal(model.W_dry, w_dry0 * UNCTRL_DECAY)
        np.testing.assert_array_equal(model.W_wet, w_wet0 * UNCTRL_DECAY)
        np.testing.assert_array_equal(model.P_dry, p_dry0)
        np.testing.assert_array_equal(model.P_wet, p_wet0)

    def test_unobserved_outputs_stay_zero_on_short_real_vector(self):
        from sim.conditional import ResidualSpecialist
        model = ResidualSpecialist()
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            x = self.x('kept_dry')
            model.learn(x, [.2], lambda _: [.4] * len(sm.CHANGES))
            self.assertTrue(np.all(model.W_dry[:, 1:] == 0.0))
            self.assertLess(float((model._features(x, [.4] * len(sm.CHANGES))[0] @ model.W_dry)[0]), 0.0)

    def test_partial_label_sequence_allows_later_full_output_learning(self):
        from sim.conditional import ResidualSpecialist
        model = ResidualSpecialist()
        base = lambda _: [.4] * len(sm.CHANGES)
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            x = self.x('kept_dry')
            for _ in range(10):
                model.learn(x, [.1], base)
            self.assertTrue(np.all(model.W_dry[:, 1:] == 0.0))
            for _ in range(15):
                model.learn(x, [.1] + [.9] * (len(sm.CHANGES) - 1), base)
            mid_pred = model.predict(x, base(x))[1]
            self.assertGreater(mid_pred, 0.6)
            for _ in range(30):
                model.learn(x, [.1] + [.9] * (len(sm.CHANGES) - 1), base)
            pred = model.predict(x, base(x))
            self.assertLess(pred[0], 0.2)
            self.assertGreater(pred[1], mid_pred)
            self.assertGreater(pred[1], 0.8)

    def test_default_off_keeps_base_width_and_ignores_program(self):
        with patch.object(sm, 'CONDITIONAL_CONTEXT', False):
            self.assertEqual(self.x(), self.x('kept_wet'))
            self.assertEqual(len(sm.SlowModel().w[0]), sm.N_IN)
            self.assertNotIn('conditional', sm.SlowModel().to_dict())

    def test_unknown_is_not_a_known_uncontrolled_program(self):
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            slot = slice(sm.N_IN - 3, sm.N_IN - 1)
            for p, pair in ((None, [0., 0.]), ('uncontrolled', [1., 0.]),
                            ('kept_dry', [1., -1.]), ('kept_wet', [1., 1.])):
                self.assertEqual(self.x(p)[slot], pair)
            with self.assertRaises(ValueError):
                self.x('guessed_future_weather')

    def test_paired_training_preserves_every_base_weight_replay_and_counter(self):
        baseline, model = sm.SlowModel(3), sm.SlowModel(3)
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            for i in range(25):
                y = [float(i % 2)] * len(sm.CHANGES)
                baseline.learn(self.x(), y, counts=i % 3 == 0)
                model.learn(self.x(('kept_dry', 'uncontrolled', 'kept_wet')[i % 3]), y, counts=i % 3 == 0)
                self.assertEqual(self.base_state(baseline), self.base_state(model))
                self.assertEqual(baseline.predict(self.x()), model.predict(self.x()))
            self.assertIsNotNone(model.conditional)
            self.assertTrue(all(len(x) == sm.N_IN for x, _ in model.memory))

    def test_specialist_is_inert_for_unknown_revisits_and_when_disabled(self):
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            model = sm.SlowModel()
            model.learn(self.x('kept_wet'), [.6] * len(sm.CHANGES))
            model.conditional.W_wet[0, :] = 10.
            self.assertNotEqual(model.predict(self.x()), model.predict(self.x('kept_wet')))
            before = copy.deepcopy(model.conditional.to_dict())
            obs = {'pos': [1, 1], 'felt_temp': 15.,
                   'reach': [{'type': 'ground', 'f': [0., 0., 0., 0., .9]}]}
            model.notice(obs, 0, 96)
            model.notice(obs, 192, 96)
            self.assertEqual(before, model.conditional.to_dict())
            known = self.x('kept_wet')
        with patch.object(sm, 'CONDITIONAL_CONTEXT', False):
            self.assertEqual(model.predict(known), model.predict(self.x()))
            model.learn(known, [.3] * len(sm.CHANGES))
            self.assertEqual(before, model.conditional.to_dict())

    def test_legacy_load_and_conditional_roundtrip_preserve_source_and_predictions(self):
        model = sm.SlowModel()
        model.learn(self.x(), [.3] * len(sm.CHANGES))
        legacy = copy.deepcopy(model.to_dict())
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            restored = sm.SlowModel.from_dict(legacy)
            self.assertEqual(legacy, restored.to_dict())
            self.assertIsNone(restored.conditional)
            restored.learn(self.x('kept_wet'), [.6] * len(sm.CHANGES))
            raw = copy.deepcopy(restored.to_dict())
            clone = sm.SlowModel.from_dict(raw)
            self.assertEqual(raw, clone.to_dict())
            self.assertEqual(clone.predict(self.x('kept_wet')), restored.predict(self.x('kept_wet')))
        with patch.object(sm, 'CONDITIONAL_CONTEXT', False):
            clone = sm.SlowModel.from_dict(raw)
            self.assertEqual(raw, clone.to_dict())
        self.assertEqual(model.to_dict(), legacy)

    def test_reject_candidate1_and_malformed_specialist_saves(self):
        raw = sm.SlowModel().to_dict()
        raw['input_layout'] = list(sm.CONTEXT_INPUT_LAYOUT)
        with self.assertRaisesRegex(ValueError, 'candidate-1'):
            sm.SlowModel.from_dict(raw)
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            model = sm.SlowModel()
            model.learn(self.x('kept_wet'), [.6] * len(sm.CHANGES))
        raw = copy.deepcopy(model.to_dict())
        raw['conditional']['W_wet'] = [[0.]]
        with self.assertRaises(ValueError):
            sm.SlowModel.from_dict(raw)
        raw = sm.SlowModel().to_dict()
        raw['w'] = [row + [0., 0.] for row in raw['w']]
        raw.pop('input_layout')
        with self.assertRaises(ValueError):
            sm.SlowModel.from_dict(raw)

    def test_mask_water_cues_in_specialist_and_read_only_prediction(self):
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True), patch.object(sm, 'WATER_CUES', False):
            model = sm.SlowModel()
            x = self.x('kept_wet')
            model.learn(x, [.6] * len(sm.CHANGES))
            before = copy.deepcopy(model.to_dict())
            noisy = list(x)
            noisy[1 + len(sm.OLD_LOOK):1 + len(sm.LOOK)] = [1.] * len(sm.WATER_LOOK)
            self.assertEqual(model.predict(x), model.predict(noisy))
            self.assertEqual(before, model.to_dict())

    @patch.object(bio, 'TIMELAPSE_CHOICES', 3)
    def test_teacher_selection_and_natural_surprise_preserve_base_behavior(self):
        with patch.object(sm, 'CONDITIONAL_CONTEXT', False):
            world = engine.new_world(11, size=16)
            bot = next(b for b in world.bots if b.is_main)
            engine.step(world)
            world.tick = bio.TIMELAPSE_HOURS[0] * 96 // 24
            other = copy.deepcopy(world)
            twin = next(b for b in other.bots if b.is_main)
            bio.timelapse(world, bot)
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            from sim.conditional import ResidualSpecialist
            twin.brain.slow.conditional = ResidualSpecialist()
            twin.brain.slow.conditional.W_wet[0, :] = 10.
            bio.timelapse(other, twin)
            self.assertEqual(self.base_state(bot.brain.slow), self.base_state(twin.brain.slow))
            before = copy.deepcopy(twin.brain.slow.conditional.to_dict())
            bio.take_exam(other, twin)
            self.assertEqual(before, twin.brain.slow.conditional.to_dict())
            obs = {'pos': [1, 1], 'felt_temp': 15.,
                   'reach': [{'type': 'ground', 'f': [0., 0., 0., 0., .9]}]}
            for tick in (0, 192):
                self.assertEqual(bot.brain.slow.notice(obs, tick, 96),
                                 twin.brain.slow.notice(obs, tick, 96))


if __name__ == '__main__':
    unittest.main()
