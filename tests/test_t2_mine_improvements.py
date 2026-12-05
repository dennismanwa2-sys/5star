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


    def test_teacher_companion_rests_when_tired_and_detours_around_water(self):
        w = engine.new_world(11, size=24, brain='neural')
        adam = next(b for b in w.bots if b.is_main)
        adam.brain = make_brain(adam)
        gpt = engine.add_ai_bot(w, name='GPT')
        gpt.brain = make_brain(gpt)
        # Low energy -> teacher plans native rest instead of exhausting to death.
        gpt.hunger = gpt.thirst = gpt.warmth = gpt.health = 0.9
        gpt.energy = 0.3
        _guide_teacher_companion(w, gpt, adam)
        self.assertEqual(gpt.brain.plan, [('rest',)])

        # Water barrier directly between GPT and Adam -> BFS detour still finds a walkable move.
        gpt.brain.plan.clear()
        gpt.energy = 0.9
        # Clear a clean 9x9 soil patch around (10, 10), put Adam at (14, 10) and GPT at (9, 10)
        # with a vertical lake wall at x=10, y in 8..12 (gap at y=7 and y=13).
        for y in range(6, 15):
            for x in range(6, 16):
                w.ground[w.idx(x, y)] = world_mod.SOIL
        for y in range(8, 13):
            w.ground[w.idx(10, y)] = world_mod.LAKE
        adam.x, adam.y = 14, 10
        gpt.x, gpt.y = 9, 10
        # Direct E/NE/SE steps (x=10, y=9..11) are all blocked by LAKE; BFS must detour N/S/NW/SW.
        _guide_teacher_companion(w, gpt, adam)
        self.assertTrue(gpt.brain.plan)
        self.assertEqual(gpt.brain.plan[0][0], 'move')


    def test_teacher_companion_escapes_deep_u_shaped_lake_pocket(self):
        from sim import bots
        w = engine.new_world(11, size=24, brain='neural')
        adam = next(b for b in w.bots if b.is_main)
        adam.brain = make_brain(adam)
        gpt = engine.add_ai_bot(w, name='GPT')
        gpt.brain = make_brain(gpt)
        # Deep U-shaped lake pocket opening west; GPT at (9,8), Adam outside right wall at (14,8).
        for y in range(4, 20):
            for x in range(4, 20):
                w.ground[w.idx(x, y)] = world_mod.SOIL
        for x in range(7, 12):
            w.ground[w.idx(x, 6)] = world_mod.LAKE
            w.ground[w.idx(x, 10)] = world_mod.LAKE
        for y in range(6, 11):
            w.ground[w.idx(11, y)] = world_mod.LAKE
        gpt.x, gpt.y = 9, 8
        adam.x, adam.y = 14, 8
        gpt.hunger = gpt.thirst = gpt.warmth = gpt.energy = gpt.health = 0.95
        visited = [(gpt.x, gpt.y)]
        for _ in range(20):
            gpt.brain.plan.clear()
            _guide_teacher_companion(w, gpt, adam)
            if gpt.brain.plan:
                bots.apply_action(w, gpt, gpt.brain.plan.pop(0))
            visited.append((gpt.x, gpt.y))
            if max(abs(gpt.x - adam.x), abs(gpt.y - adam.y)) <= 4:
                break
        self.assertLessEqual(max(abs(gpt.x - adam.x), abs(gpt.y - adam.y)), 4,
                             f'Failed to escape U-pocket; path={visited}')


if __name__ == '__main__':
    unittest.main()
