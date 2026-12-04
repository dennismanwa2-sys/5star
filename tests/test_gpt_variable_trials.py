import copy
import json
import unittest
from unittest.mock import patch

from sim import engine
from sim.brains import make_brain
from tools.forza_sandbox import GPTTeacher
from tools.gpt_variable_trials import controlled_wetness_trial


class GPTControlledVariableTests(unittest.TestCase):
    def make_world(self):
        world = engine.new_world(11, size=16, brain='neural')
        adam = next(b for b in world.bots if b.is_main)
        adam.brain = make_brain(adam)
        return world, adam, GPTTeacher(name='GPT')

    def test_both_predictions_precede_either_learning_exposure(self):
        world, adam, teacher = self.make_world()
        events = []
        predict, learn = adam.brain.model.predict, adam.brain.see_page
        def observed_predict(*args, **kwargs):
            events.append('predict')
            return predict(*args, **kwargs)
        def observed_learn(*args, **kwargs):
            events.append('learn')
            return learn(*args, **kwargs)
        with patch.object(adam.brain.model, 'predict', side_effect=observed_predict):
            with patch.object(adam.brain, 'see_page', side_effect=observed_learn) as exposure:
                result = controlled_wetness_trial(world, teacher, 140)
        self.assertEqual(events[:2], ['predict', 'predict'])
        self.assertEqual(exposure.call_count, 2)
        self.assertTrue(result['single_factor_verified'])
        self.assertEqual([r['grass_dryness'] for r in result['arms']], [1., 0.])
        # Environmental dry_fuel/moisture sensory inputs distinguish wet vs dry surroundings.
        self.assertFalse(result['model_input_alias'])

    def test_scene_and_rng_unchanged_while_copy_brain_learns(self):
        world, adam, teacher = self.make_world()
        before = copy.deepcopy(world.to_dict())
        physical_before = copy.deepcopy(before)
        for bot in physical_before['bots']:
            bot.pop('brain_state', None)
        model_before = json.dumps(adam.brain.model.to_dict(), sort_keys=True)
        result = controlled_wetness_trial(world, teacher, 29)
        after = world.to_dict()
        for bot in after['bots']:
            bot.pop('brain_state', None)
        self.assertEqual(physical_before, after)
        self.assertNotEqual(model_before, json.dumps(adam.brain.model.to_dict(), sort_keys=True))
        self.assertEqual(adam.brain.fire_on_purpose, 0)
        self.assertFalse(result['physical_adam_action_forced'])

    def test_safety_pause_and_latched_stop_prevent_learning(self):
        world, adam, teacher = self.make_world()
        before = json.dumps(adam.brain.to_dict(), sort_keys=True)
        adam.warmth = .3
        self.assertEqual(controlled_wetness_trial(world, teacher, 4)['arms'], [])
        self.assertTrue(teacher.stopped)
        adam.warmth = 1.
        self.assertEqual(controlled_wetness_trial(world, teacher, 4)['arms'], [])
        self.assertEqual(before, json.dumps(adam.brain.to_dict(), sort_keys=True))

    def test_trial_does_not_toggle_experimental_flags(self):
        from tools.roadmap_mine import flags_off
        world, adam, teacher = self.make_world()
        before = flags_off()
        controlled_wetness_trial(world, teacher, 13)
        self.assertEqual(flags_off(), before)
