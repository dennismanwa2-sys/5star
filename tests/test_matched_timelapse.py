import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sim import bioexams as bio, slowmodel as sm
from sim.world import World, TICKS_PER_DAY


class MatchedTimelapseTests(unittest.TestCase):
    def test_supplemental_labs_preserve_legacy_general_state_and_history(self):
        legacy_world, lab_world = World(11, 5, 5), World(11, 5, 5)
        legacy, lab = self.actor(), self.actor()
        def scene(world, rng, ground, season, wet, days, put, water):
            value = .2 if wet else .8
            return ([value] * len(sm.LOOK), [.3] * len(sm.LOOK), days, .3, .4)
        def lesson(_, ordinal):
            program = bio.MATCHED_PROGRAMS[ordinal % 3]
            return {'x': sm.inputs([.7] * len(sm.LOOK), 7, .3, .3, program=program),
                    'real': [float(ordinal % 2)] * len(sm.CHANGES), 'days': 7}
        with patch.object(bio, 'scene', scene), patch.object(bio, 'matched_lesson', lesson):
            for day in range(2):
                for hour in bio.TIMELAPSE_HOURS:
                    tick = day * TICKS_PER_DAY + hour * TICKS_PER_DAY // 24
                    legacy_world.tick = lab_world.tick = tick
                    with patch.object(bio, 'MATCHED_TIMELAPSE', False), patch.object(sm, 'CONDITIONAL_CONTEXT', False):
                        bio.timelapse(legacy_world, legacy)
                    with patch.object(bio, 'MATCHED_TIMELAPSE', True), patch.object(sm, 'CONDITIONAL_CONTEXT', True):
                        bio.timelapse(lab_world, lab)
                    state = copy.deepcopy(lab.brain.slow.to_dict())
                    state.pop('conditional', None)
                    state.pop('matched_shown', None)
                    self.assertEqual(state, legacy.brain.slow.to_dict())
                    self.assertEqual(lab_world.to_dict(), legacy_world.to_dict())
        self.assertEqual(lab.brain.slow.shown, 6)
        self.assertEqual(lab.brain.slow.matched_shown, 6)
        self.assertEqual(lab.brain.slow.conditional.learned, 6)

    def test_conditional_only_update_preserves_base_and_honors_unknown_and_off(self):
        model = sm.SlowModel()
        model.learn(sm.inputs([.2] * len(sm.LOOK), 7, .3, .3), [.4] * len(sm.CHANGES))
        base = copy.deepcopy(model.to_dict())
        with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            unknown = sm.inputs([.8] * len(sm.LOOK), 13, .4, .4)
            self.assertFalse(model.learn_conditional(unknown, [1.] * len(sm.CHANGES)))
            self.assertEqual(base, model.to_dict())
            for program in bio.MATCHED_PROGRAMS:
                x = sm.inputs([.8] * len(sm.LOOK), 13, .4, .4, program=program)
                self.assertTrue(model.learn_conditional(x, [1.] * len(sm.CHANGES)))
                state = copy.deepcopy(model.to_dict())
                state.pop('conditional')
                self.assertEqual(state, base)
            known = x
        before = copy.deepcopy(model.to_dict())
        with patch.object(sm, 'CONDITIONAL_CONTEXT', False):
            self.assertFalse(model.learn_conditional(known, [0.] * len(sm.CHANGES)))
        self.assertEqual(before, model.to_dict())

    def test_matched_counter_save_reload_and_old_save_compatibility(self):
        model = sm.SlowModel()
        old = copy.deepcopy(model.to_dict())
        self.assertNotIn('matched_shown', old)
        self.assertEqual(sm.SlowModel.from_dict(old).matched_shown, 0)
        model.matched_shown = 4
        saved = model.to_dict()
        self.assertEqual(sm.SlowModel.from_dict(saved).to_dict(), saved)
        for bad in (-1, True, .5):
            raw = copy.deepcopy(saved)
            raw['matched_shown'] = bad
            with self.assertRaises(ValueError):
                sm.SlowModel.from_dict(raw)

    def actor(self):
        return SimpleNamespace(is_main=True, id=0, name='test',
                               brain=SimpleNamespace(slow=sm.SlowModel()))

    def test_switch_defaults_off_and_legacy_route_avoids_new_generator(self):
        self.assertFalse(bio.MATCHED_TIMELAPSE)
        world, bot = World(11, 5, 5), self.actor()
        world.tick = bio.TIMELAPSE_HOURS[0] * TICKS_PER_DAY // 24
        looks = [.2] * len(sm.LOOK)
        with patch.object(bio, 'matched_lesson', side_effect=AssertionError('new route used')), \
                patch.object(bio, 'scene', return_value=(looks, looks, 7, .3, .4)):
            bio.timelapse(world, bot)
        self.assertEqual(bot.brain.slow.shown, 1)

    def test_triads_share_start_and_balance_programs_and_moisture(self):
        world = World(11, 5, 5)
        before = copy.deepcopy(world.to_dict())
        with patch.object(bio, 'MATCHED_WAITS', (1,)), patch.object(sm, 'CONDITIONAL_CONTEXT', False):
            lessons = [bio.matched_lesson(world, i) for i in range(6)]
        for group in (lessons[:3], lessons[3:]):
            self.assertEqual({e['program'] for e in group}, set(bio.MATCHED_PROGRAMS))
            self.assertTrue(all(e['x'] == group[0]['x'] for e in group))
            self.assertTrue(all(e['setup'] == group[0]['setup'] for e in group))
            self.assertEqual(group[0]['x'][-1], group[0]['x'][-2])  # no final temperature input
        self.assertIn(lessons[0]['setup']['initial_dry'], (.1, .2))
        self.assertIn(lessons[3]['setup']['initial_dry'], (.85, 1.))
        self.assertEqual(world.to_dict(), before)

    def test_generator_is_repeatable_after_restore_and_independent_of_context_switch(self):
        world = World(13, 5, 5)
        saved = copy.deepcopy(world.to_dict())
        with patch.object(bio, 'MATCHED_WAITS', (1,)), patch.object(sm, 'CONDITIONAL_CONTEXT', False):
            off = bio.matched_lesson(world, 7)
        restored = World.from_dict(saved)
        with patch.object(bio, 'MATCHED_WAITS', (1,)), patch.object(sm, 'CONDITIONAL_CONTEXT', True):
            on = bio.matched_lesson(restored, 7)
        base_x, code = sm.SlowModel._split(on['x'])
        self.assertEqual(base_x, off['x'])
        self.assertEqual(code, sm.PROGRAMS[off['program']])
        self.assertEqual({k: v for k, v in on.items() if k != 'x'},
                         {k: v for k, v in off.items() if k != 'x'})

    def test_schedule_keeps_one_lesson_per_slot_and_resume_ordinal(self):
        world, bot = World(11, 5, 5), self.actor()
        seen = []
        def lesson(_, ordinal):
            seen.append(ordinal)
            return {'x': sm.inputs([.2] * len(sm.LOOK), 7, .3, .3),
                    'real': [.3] * len(sm.CHANGES), 'days': 7}
        looks = [.2] * len(sm.LOOK)
        with patch.object(bio, 'MATCHED_TIMELAPSE', True), patch.object(bio, 'matched_lesson', lesson), \
                patch.object(bio, 'scene', return_value=(looks, looks, 7, .3, .4)):
            for tick in range(2 * TICKS_PER_DAY):
                world.tick = tick
                bio.timelapse(world, bot)
            world.tick = 4 * TICKS_PER_DAY + bio.TIMELAPSE_HOURS[1] * TICKS_PER_DAY // 24
            bio.timelapse(world, bot)
        self.assertEqual(seen, [0, 1, 2, 3, 4, 5, 13])
        self.assertEqual(bot.brain.slow.shown, len(seen))
        self.assertEqual(bot.brain.slow.matched_shown, len(seen))
        self.assertEqual(bot.brain.slow.checks, 0)

    def test_matched_teacher_keeps_base_state_exact_across_context_arms(self):
        world = World(11, 5, 5)
        baseline, model = self.actor(), self.actor()
        def lesson(_, ordinal):
            program = bio.MATCHED_PROGRAMS[ordinal % 3]
            return {'x': sm.inputs([.2] * len(sm.LOOK), 7, .3, .3, program=program),
                    'real': [float(ordinal % 2)] * len(sm.CHANGES), 'days': 7}
        looks = [.2] * len(sm.LOOK)
        with patch.object(bio, 'MATCHED_TIMELAPSE', True), patch.object(bio, 'matched_lesson', lesson), \
                patch.object(bio, 'scene', return_value=(looks, looks, 7, .3, .4)):
            for day in range(2):
                for hour in bio.TIMELAPSE_HOURS:
                    world.tick = day * TICKS_PER_DAY + hour * TICKS_PER_DAY // 24
                    with patch.object(sm, 'CONDITIONAL_CONTEXT', False):
                        bio.timelapse(world, baseline)
                    with patch.object(sm, 'CONDITIONAL_CONTEXT', True):
                        bio.timelapse(world, model)
                    state = copy.deepcopy(model.brain.slow.to_dict())
                    state.pop('conditional', None)
                    self.assertEqual(state, baseline.brain.slow.to_dict())

    def test_bad_schedule_and_ordinals_fail_before_generating_lessons(self):
        world, bot = World(11, 5, 5), self.actor()
        for ordinal in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                bio.matched_lesson(world, ordinal)
        world.tick = 8 * TICKS_PER_DAY // 24
        with patch.object(bio, 'MATCHED_TIMELAPSE', True), patch.object(bio, 'TIMELAPSE_HOURS', (8, 14)):
            with self.assertRaises(ValueError):
                bio.timelapse(world, bot)

    def test_teaching_waits_exclude_probe_and_legacy_fruit_bush_waits(self):
        self.assertTrue(set(bio.MATCHED_WAITS).isdisjoint({13, 27}))
        exam_waits = {q[3] for q in bio.QUESTIONS.values() if q[4] in (bio._fruit, bio._bush)}
        self.assertTrue(set(bio.MATCHED_WAITS).isdisjoint(exam_waits))


if __name__ == '__main__':
    unittest.main()
