import copy
import json
import unittest
from unittest.mock import patch

from sim import engine, plant_teaching as pt, slowmodel as sm
from sim.learning import LearningBrain
from sim.world import World


class PlantTeachingTests(unittest.TestCase):
    def test_repeatable_scratch_lesson_preserves_world_and_rng(self):
        w = World(11, 5, 5)
        before = copy.deepcopy(w.to_dict())
        a = pt.sample(w, 7, 123)
        self.assertEqual(a, pt.sample(w, 7, 123))
        self.assertEqual(before, w.to_dict())

    def test_plan_covers_conditions_without_using_exam_durations(self):
        w = World(13, 5, 5)
        # Forty-eight distinct setups, chosen before their outcomes are known.
        lessons = [pt.sample(w, i, i + 1000) for i in range(48)]
        covered = {(p['setup']['kind'], p['setup']['season'], p['setup']['wet'],
                    p['setup']['water']) for p in lessons}
        self.assertEqual(len(covered), 48)
        exam_days = {q[3] for q in pt.bio.QUESTIONS.values() if q[4] in pt.PUT.values()}
        self.assertFalse(set(pt.DAYS) & exam_days)
        self.assertTrue(any(p['real'][sm.CHANGES.index('plant')] > .5 for p in lessons))
        self.assertTrue(any(p['real'][sm.CHANGES.index('plant')] < .5 for p in lessons))

    def test_observation_updates_only_slow_memory_not_policy_or_physics(self):
        b = LearningBrain()
        policy, physics = copy.deepcopy(b.w), copy.deepcopy(b.model.to_dict())
        lesson = pt.sample(World(11, 5, 5), 0, 4321)
        pt.show(b.slow, lesson)
        self.assertEqual(b.w, policy)
        self.assertEqual(b.model.to_dict(), physics)
        self.assertEqual(b.slow.checks, 0)
        self.assertEqual(b.slow.shown, 1)
        self.assertEqual(b.slow.plant_shown, 1)
        restored = LearningBrain.from_dict(json.loads(json.dumps(b.to_dict())))
        self.assertEqual(restored.slow.to_dict(), b.slow.to_dict())

    def test_disabled_teacher_is_noop_even_on_scheduled_tick(self):
        w = engine.new_world(11, size=16)
        bot = next(b for b in w.bots if b.is_main)
        bot.brain = LearningBrain()
        w.tick = pt.HOURS[0] * 4
        before = copy.deepcopy(w.to_dict())
        with patch.object(pt, 'PLANT_TIMELAPSE', False):
            pt.timelapse(w, bot)
        self.assertEqual(before, w.to_dict())

    def test_old_slow_memory_loads_without_losing_weights(self):
        old = sm.SlowModel().to_dict()
        old.pop('plant_shown')
        old.pop('extra_shown')
        old['w'][0][0] = .123
        loaded = sm.SlowModel.from_dict(old)
        self.assertEqual(loaded.w, old['w'])
        self.assertEqual(loaded.extra_shown, 0)
        self.assertEqual(loaded.plant_shown, 0)


if __name__ == '__main__':
    unittest.main()
