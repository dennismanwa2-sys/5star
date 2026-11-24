import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sim import grounding, language, worldmodel as wm
from sim.grounding import Grounding
from sim.learning import LearningBrain
from sim.neural import NeuralBrain
from tests.test_language import scene


def english():
    words = ['<unk>', '<s>'] + sorted(set(language.vocab()['things'].values())
                                    | set(language.vocab()['actions'].values())
                                    | set(language.vocab().get('properties', {}).values()))
    return SimpleNamespace(index={w: i for i, w in enumerate(words)},
                           E=np.random.default_rng(5).normal(size=(len(words), 64)),
                           knows=lambda w: w in words[2:])


class GroundingTests(unittest.TestCase):
    def test_learns_observations_and_keeps_roles_separate(self):
        eng, g = english(), Grounding()
        a, b = ['stone', 'hit', 'fire'], ['fire', 'hit', 'stone']
        positive, negative = [0.] * len(wm.OUTCOMES), [0.] * len(wm.OUTCOMES)
        positive[3] = 1.
        self.assertIsNone(g.predict(a, eng))
        for _ in range(200):
            g.learn(a, positive, eng)
            g.learn(b, negative, eng)
        self.assertGreater(g.predict(a, eng)[3], .8)
        self.assertLess(g.predict(b, eng)[3], .2)

    def test_predictions_are_read_only_and_do_not_change_english(self):
        eng, g = english(), Grounding()
        original = eng.E.copy()
        g.learn([None, 'eat', 'water'], [0.] * len(wm.OUTCOMES), eng)
        state = json.dumps(g.to_dict(), sort_keys=True)
        g.predict(['stone', 'hit', 'fire'], eng)
        self.assertEqual(state, json.dumps(g.to_dict(), sort_keys=True))
        np.testing.assert_array_equal(original, eng.E)

    def test_saved_vectors_survive_further_story_training(self):
        eng, g = english(), Grounding()
        roles = [None, 'eat', 'water']
        g.learn(roles, [0.] * len(wm.OUTCOMES), eng)
        before = g.predict(roles, eng)
        eng.E[:] = 0
        restored = Grounding.from_dict(json.loads(json.dumps(g.to_dict())))
        np.testing.assert_array_equal(before, restored.predict(roles, eng))

    def test_unknown_or_incomplete_words_abstain(self):
        eng, g = english(), Grounding()
        self.assertFalse(g.learn([None, 'eat', 'unseen'], [0.] * len(wm.OUTCOMES), eng))
        self.assertFalse(g.learn([None, 'eat', None], [0.] * len(wm.OUTCOMES), eng))
        self.assertFalse(g.learn([None, 'eat', 'water'], [0.] * len(wm.OUTCOMES), None))
        self.assertEqual(g.examples, 0)

    def test_old_and_new_brains_load_without_losing_memories(self):
        for cls in (LearningBrain, NeuralBrain):
            b = cls()
            b.steps = 123
            d = b.to_dict()
            d.pop('grounding')
            old = cls.from_dict(d)
            self.assertEqual(old.steps, 123)
            self.assertEqual(old.grounding.examples, 0)
            old.grounding.learn([None, 'eat', 'water'], [0.] * len(wm.OUTCOMES), english())
            restored = cls.from_dict(json.loads(json.dumps(old.to_dict())))
            self.assertEqual(restored.grounding.examples, 1)
            self.assertEqual(restored.words.to_dict(), old.words.to_dict())

    def test_live_observer_includes_no_event_and_respects_reading_and_switch(self):
        w, bot = scene()
        bot.brain = LearningBrain()
        bot.brain.english = english()
        bot.brain.reading['level'] = 3
        w.tick = 12
        for word in ('eat', 'water'):
            for _ in range(3):
                language.learn_caption(bot.brain.reading, language.write(w, word), word)
        names = [None, 'eat', 'water']
        with patch.object(grounding, 'GROUNDING', False):
            grounding.observe(w, bot, names, [0.] * len(wm.OUTCOMES))
        self.assertEqual(bot.brain.grounding.examples, 0)
        grounding.observe(w, bot, names, [0.] * len(wm.OUTCOMES))
        self.assertEqual(bot.brain.grounding.examples, 1)
        bot.brain.reading['level'] = 2
        grounding.observe(w, bot, names, [0.] * len(wm.OUTCOMES))
        self.assertEqual(bot.brain.grounding.examples, 1)

    def test_shadow_observer_keeps_world_and_choices_identical(self):
        from sim import engine
        results = []
        examples = []
        for enabled in (False, True):
            w, bot = scene()
            bot.brain_kind = 'learning'
            bot.brain = LearningBrain()
            bot.brain.english = english()
            bot.brain.reading['level'] = 3
            for word in english().index:
                for _ in range(3):
                    language.learn_caption(bot.brain.reading, language.write(w, word), word)
            with patch.object(grounding, 'GROUNDING', enabled):
                for _ in range(96):
                    engine.step(w)
            d = w.to_dict()
            examples.append(bot.brain.grounding.examples)
            for b in d['bots']:
                b['brain_state'].pop('grounding', None)
            results.append(d)
        self.assertEqual(results[0], results[1])
        self.assertEqual(examples[0], 0)
        self.assertGreater(examples[1], 0)


if __name__ == '__main__':
    unittest.main()
