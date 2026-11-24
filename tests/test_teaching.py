import copy
import json
import unittest
from unittest.mock import patch

from sim import engine, teaching
from sim.learning import LearningBrain
from sim.world import World
from tests.test_grounding import english


class TeachingTests(unittest.TestCase):
    def test_picture_names_leave_personal_dictionary_and_lookup_timing_unchanged(self):
        w = engine.new_world(11, size=16)
        bot = next(b for b in w.bots if b.is_main)
        b = bot.brain = LearningBrain()
        page = teaching.example(w, 201, held_out=True)
        word = page['roles'][0]
        b.steps = 200
        b.look_up(word, 'item', [0.] * 16, pos=(2, 3))
        personal = copy.deepcopy(b.dictionary.to_dict())
        heard = b.words.words[word]['heard']
        b.steps += 96
        self.assertTrue(b.dictionary.due(word, b.steps))
        with patch.object(b, 'see_label', wraps=b.see_label) as labels:
            teaching.show(w, bot, page)
        self.assertEqual(b.dictionary.to_dict(), personal)
        self.assertTrue(b.dictionary.due(word, b.steps))
        self.assertGreater(b.words.words[word]['heard'], heard)
        self.assertTrue(any(call.args[0] == word for call in labels.call_args_list))
        b.look_up(word, 'item', [0.] * 16, pos=(4, 5))
        self.assertEqual(b.dictionary.entries[word]['seen'], personal[word]['seen'] + 1)
        self.assertIn([4, 5], b.dictionary.entries[word]['where'])

    def test_scenes_are_repeatable_and_do_not_touch_real_world_or_rng(self):
        world = World(11, 5, 5)
        before = copy.deepcopy(world.to_dict())
        a = teaching.example(world, 123)
        b = teaching.example(world, 123)
        self.assertEqual(a, b)
        self.assertEqual(world.to_dict(), before)

    def test_samples_failures_and_varies_actions_materials_and_conditions(self):
        world = World(13, 5, 5)
        pages = [teaching.example(world, i) for i in range(200)]
        self.assertEqual({p['action'][0] for p in pages}, {'hit', 'eat'})
        self.assertGreaterEqual(len({p['tool_kind'] for p in pages}), 6)
        self.assertGreaterEqual(len({p['target_kind'] for p in pages}), 4)
        self.assertTrue(any(not any(p['y'][3:9]) for p in pages))
        self.assertTrue(any(any(p['y'][3:9]) for p in pages))
        self.assertFalse(any(p['tool_kind'] == 'clay' and p['target_kind'] == 'fire'
                             for p in pages))
        held = teaching.example(world, 201, held_out=True)
        self.assertEqual((held['tool_kind'], held['target_kind']), ('clay', 'fire'))

    def test_disabled_teacher_has_no_side_effects(self):
        w = engine.new_world(11, size=16)
        bot = next(b for b in w.bots if b.is_main)
        bot.brain = LearningBrain()
        w.tick = 48
        before = copy.deepcopy(w.to_dict())
        with patch.object(teaching, 'VARIED_DEMOS', False):
            teaching.demonstrate(w, bot)
        self.assertEqual(w.to_dict(), before)

    def test_paired_demonstrations_preserve_original_english_and_round_trip(self):
        w = engine.new_world(11, size=16)
        bot = next(b for b in w.bots if b.is_main)
        bot.brain = LearningBrain()
        bot.brain.english = english()
        weights = bot.brain.english.E.copy()
        for i in range(40):
            teaching.show(w, bot, teaching.example(w, i))
        b = bot.brain
        self.assertEqual(b.varied_demonstrations, 40)
        self.assertGreater(len(b.words.words), 3)
        self.assertTrue(b.picture_sources)
        self.assertTrue(all(s == 'a teacher demonstration' for s in b.picture_sources.values()))
        self.assertTrue((weights == b.english.E).all())
        restored = LearningBrain.from_dict(json.loads(json.dumps(b.to_dict())))
        self.assertEqual(restored.varied_demonstrations, 40)
        self.assertEqual(restored.words.to_dict(), b.words.to_dict())
        self.assertEqual(restored.picture_sources, b.picture_sources)


if __name__ == '__main__':
    unittest.main()
