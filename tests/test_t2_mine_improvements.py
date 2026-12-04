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


class T2WinterAndChemistryInstinctTests(unittest.TestCase):
    def test_live_fire_adjacent_stays_beside_fire_and_avoids_stepping_into_it(self):
        b = learning.LearningBrain()
        b.places[2] = [[0, 0]]  # distant dead warm spot
        # Fire is at dx=1, dy=0 (East = dir 2). Moving E steps INTO fire; moving W (dir 6) moves AWAY.
        obs = {
            'pos': (10, 10),
            'needs': [0.8, 0.8, 0.2, 0.8, 0.8],
            'fear': 0.0,
            'hands': [None, None],
            'reach': [{'type': 'fire', 'dx': 1, 'dy': 0, 'f': [0.5]}],
            'view': [{'dx': 1, 'dy': 0, 'fire': 0.5, 'water': 0, 'plant': 0, 'things': 0, 'look': [0, 0, 0]}],
        }
        cands = [
            (('move', 2), 'move', [], None, None),  # E into fire
            (('move', 6), 'move', [], None, None),  # W away from fire
            (('rest',), 'rest', [], None, None),
        ]
        totals = [0.0, 0.0, 0.0]
        b._instinct(obs, cands, totals)
        self.assertLess(totals[0], 0.0)
        self.assertLess(totals[1], 0.0)
        self.assertGreater(totals[2], 0.0)

    def test_holding_two_fire_stones_when_cold_boosts_striking(self):
        b = learning.LearningBrain()
        spark = [0.9, 0.1, 0, 0, 0.15, 0.3, 0.15, 0, 15]
        b._remember_fire_look(spark)
        obs = {
            'pos': (5, 5),
            'needs': [0.8, 0.8, 0.2, 0.8, 0.8],
            'fear': 0.0,
            'hands': [spark, list(spark)],
            'reach': [],
            'view': [],
        }
        cands = [(('hit', 0, 1), 'hit', [], ('hand', spark), spark)]
        totals = [0.0]
        b._stone_pull(obs, cands, totals, [])
        self.assertGreater(totals[0], 0.0)

        # Warm: no pull.
        obs['needs'][2] = 0.9
        totals = [0.0]
        b._stone_pull(obs, cands, totals, [])
        self.assertEqual(totals[0], 0.0)

    def test_calm_fire_curiosity_respects_all_safety_guards(self):
        b = learning.LearningBrain()
        stick = [0.3, 0.0, 0.9, 1.0, 1.0, 0.2, 0.55, 0, 15]
        cands = [(('hit', 0, 2), 'hit', [], ('fire', [0.5]), stick)]
        base_obs = {
            'pos': (5, 5),
            'needs': [0.8, 0.8, 0.8, 0.8, 0.8],
            'fear': 0.0,
            'hands': [stick, None],
            'reach': [{'type': 'fire', 'dx': 1, 'dy': 0, 'f': [0.5]}],
            'view': [{'dx': 1, 'dy': 0, 'fire': 0.5, 'water': 0, 'plant': 0, 'things': 0, 'look': [0, 0, 0]}],
        }
        # Negative guard checks across all 5 needs and fear.
        for need_idx in range(5):
            obs = copy.deepcopy(base_obs)
            obs['needs'][need_idx] = 0.4
            totals = [0.0]
            b._instinct(obs, cands, totals)
            self.assertEqual(totals[0], 0.0)
        obs_fear = copy.deepcopy(base_obs)
        obs_fear['fear'] = 0.3
        totals = [0.0]
        b._instinct(obs_fear, cands, totals)
        self.assertEqual(totals[0], 0.0)
        # Positive activation when all 5 needs >= 0.55 and fear <= 0.15.
        totals = [0.0]
        b._instinct(base_obs, cands, totals)
        self.assertGreater(totals[0], 0.0)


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
