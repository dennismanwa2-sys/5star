"""Tests for T2 Goal 2 mine-clone improvements: winter survival instincts, teacher companion presence, and heat trials."""
import copy
import json
import unittest
from unittest.mock import patch

from sim import engine, learning, world as world_mod
from sim.brains import make_brain
from tools.forza_sandbox import GPTTeacher
from tools.gpt_variable_trials import controlled_heat_trial
from tools.roadmap_mine import _guide_teacher_companion, flags_off


class T2ProductionPolicyRegressionTests(unittest.TestCase):
    def test_rejected_extra_fire_and_striking_priors_are_not_enabled(self):
        # The 120-day benchmark rejected these unflagged production changes.
        # Learning from experience remains available; no extra recipe nudge ships.
        brain = learning.LearningBrain()
        held = [0.9, 0.1, 0., 0., 0.15, 0.3, 0.15, 0., 15.]
        obs = {'pos': (5, 5), 'needs': [0.8] * 5, 'fear': 0.,
               'hands': [held, None], 'reach': [{'type': 'fire', 'dx': 1, 'dy': 0, 'f': [0.5]}],
               'view': [{'dx': 1, 'dy': 0, 'fire': .5, 'water': 0, 'plant': 0,
                         'things': 0, 'look': [0, 0, 0]}]}
        totals = [0.]
        brain._instinct(obs, [(('hit', 0, 2), 'hit', [], ('fire', [.5]), held)], totals)
        self.assertEqual(totals, [0.])
        brain._remember_fire_look(held)
        obs.update(needs=[.8, .8, .2, .8, .8], hands=[held, list(held)], reach=[], view=[])
        totals = [0.]
        brain._stone_pull(obs, [(('hit', 0, 1), 'hit', [], ('hand', held), held)], totals, [])
        self.assertEqual(totals, [0.])


class T2TeacherCompanionAndHeatTrialTests(unittest.TestCase):
    def test_controlled_heat_trial_single_factor_and_non_mutating(self):
        w = engine.new_world(11, size=16, brain='neural')
        adam = next(b for b in w.bots if b.is_main)
        adam.brain = make_brain(adam)
        teacher = GPTTeacher(name='GPT')
        before = copy.deepcopy(w.to_dict())
        for bot in before['bots']:
            bot.pop('brain_state', None)
        events = []
        orig_pred, orig_see = adam.brain.model.predict, adam.brain.see_page

        def rec_pred(*args, **kwargs):
            events.append('predict')
            return orig_pred(*args, **kwargs)

        def rec_see(*args, **kwargs):
            events.append('learn')
            return orig_see(*args, **kwargs)

        with patch.object(adam.brain.model, 'predict', side_effect=rec_pred):
            with patch.object(adam.brain, 'see_page', side_effect=rec_see):
                res = controlled_heat_trial(w, teacher, 123, item_kind='stick')
        self.assertEqual(events[:2], ['predict', 'predict'])
        self.assertEqual(res['action'], 'controlled_variable_trial')
        self.assertTrue(res['single_factor_verified'])
        self.assertEqual(res['arms'][0]['action'], res['arms'][1]['action'])
        self.assertNotEqual(res['arms'][0]['initial_item_temperature'], res['arms'][1]['initial_item_temperature'])
        self.assertFalse(res['physical_adam_action_forced'])
        after = w.to_dict()
        for bot in after['bots']:
            bot.pop('brain_state', None)
        self.assertEqual(before, after)
        self.assertTrue(all(v is False for v in flags_off().values()))

    def test_teacher_companion_drinks_from_lake_and_follows_adam(self):
        w = engine.new_world(11, size=24, brain='neural')
        adam = next(b for b in w.bots if b.is_main)
        adam.brain = make_brain(adam)
        gpt = engine.add_ai_bot(w, name='GPT')
        gpt.brain = make_brain(gpt)
        # Place GPT 6 tiles away from Adam and healthy -> should plan a native move toward Adam.
        for dx, dy in ((6, 0), (-6, 0), (0, 6), (0, -6)):
            nx, ny = adam.x + dx, adam.y + dy
            if w.inside(nx, ny) and w.walkable(w.idx(nx, ny)):
                gpt.x, gpt.y = nx, ny
                break
        gpt.hunger = gpt.thirst = gpt.warmth = gpt.energy = gpt.health = 0.9
        _guide_teacher_companion(w, gpt, adam)
        self.assertTrue(gpt.brain.plan)
        self.assertEqual(gpt.brain.plan[0][0], 'move')

        # Place lake adjacent to thirsty GPT -> should plan native ('eat', k+2) to drink.
        gpt.brain.plan.clear()
        gpt.thirst = 0.3
        lx, ly = min(gpt.x + 1, w.w - 1), gpt.y
        w.ground[w.idx(lx, ly)] = world_mod.LAKE
        _guide_teacher_companion(w, gpt, adam)
        self.assertTrue(gpt.brain.plan)
        self.assertEqual(gpt.brain.plan[0][0], 'eat')


if __name__ == '__main__':
    unittest.main()
