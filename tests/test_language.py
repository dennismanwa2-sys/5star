"""Words: the teacher, word memory, spaced repetition, reading, listeners."""
import random
import unittest

from sim import engine, items as it, language
from sim.bots import Bot, apply_action, observe, reach
from sim.learning import LearningBrain, _thing_desc
from sim.world import LAKE, World


def scene():
    w = World(1, 5, 5)
    adam = Bot(w.new_id(), "Adam", 2, 2, is_main=True)
    w.bots.append(adam)
    w.ground[w.idx(3, 2)] = LAKE
    return w, adam


def water_target(w, bot):
    return 2 + [t for t, _, _ in reach(w, bot)].index("water")


def teacher_words(w):
    return [s["word"] for s in w.sounds if s["who"] == "teacher"]


class TeacherTests(unittest.TestCase):
    def test_teacher_only_names_things_when_asked(self):
        w, adam = scene()
        t = water_target(w, adam)
        apply_action(w, adam, ("rest",))
        self.assertEqual(teacher_words(w), [])
        apply_action(w, adam, ("ask", t))
        self.assertEqual(teacher_words(w), ["water"])

    def test_three_correct_uses_and_the_teacher_stops(self):
        w, adam = scene()
        t = water_target(w, adam)
        for _ in range(3):
            w.sounds = []
            apply_action(w, adam, ("say", "water", t))
        self.assertTrue(w.teacher[str(adam.id)]["water"]["learned"])
        self.assertTrue(any(e["kind"] == "word_learned" for e in w.history))
        w.sounds = []
        apply_action(w, adam, ("ask", t))
        self.assertEqual(teacher_words(w), [])          # learned: no more naming

    def test_spaced_repetition_reminds_once_only_when_forgetting(self):
        w, adam = scene()
        t = water_target(w, adam)
        for _ in range(3):
            apply_action(w, adam, ("say", "water", t))
        w.sounds = []
        apply_action(w, adam, ("say", "sea", t))         # wrong, but recently used: no review
        self.assertEqual(teacher_words(w), [])
        w.tick += language.REVIEW_AFTER + 1
        apply_action(w, adam, ("say", "sea", t))         # wrong after a long time: reminded
        self.assertEqual(teacher_words(w), ["water"])
        w.sounds = []
        apply_action(w, adam, ("say", "sea", t))         # only ONCE
        self.assertEqual(teacher_words(w), [])


class WordMemoryTests(unittest.TestCase):
    def test_one_hearing_is_enough_and_words_fade_without_use(self):
        w, adam = scene()
        mem = language.WordMemory(8)
        stone = it.stone(w, False)
        desc = _thing_desc("item", it.visible(stone))
        self.assertTrue(mem.hear("stone", "item", desc, now=0))
        self.assertEqual(mem.recall("item", desc, now=1)[0], "stone")
        fresh = mem.strength("stone", 1)
        later = mem.strength("stone", 2000)
        self.assertLess(later, fresh)
        mem.use("stone", 2000)
        self.assertGreater(mem.strength("stone", 2400), later)

    def test_new_word_saved_on_first_hearing_and_logged(self):
        w = engine.new_world(4)
        adam = w.bots[0]
        engine.step(w)
        brain = adam.brain
        obs = observe(w, adam)
        stone = it.stone(w, False)
        adam.hands = [stone, None]
        brain.last = [[], observe(w, adam), ["ask", 0], "hand", ("hand", it.visible(stone)), None]
        obs["heard"] = [{"word": "stone", "from": "teacher"}]
        brain.feedback(0.0, obs)
        self.assertIn("stone", brain.words.words)
        self.assertTrue(any(k == "word_heard" for k, _ in brain.word_news))


class ReadingTests(unittest.TestCase):
    def test_letters_learned_from_captions_let_him_sound_out_new_words(self):
        w = World(3, 5, 5)
        R = language.new_reading()
        mem = language.WordMemory(8)
        for word in ("stone", "fire", "water", "ash", "clay", "metal", "pot", "sea", "dirt"):
            for _ in range(3):
                language.learn_caption(R, language.write(w, word), word)
        mem.hear("rest", None, None, 0)
        sound, how = language.recognize(R, mem, language.write(w, "rest"))   # never seen written
        self.assertEqual((sound, how), ("rest", "by sounding it out"))


class ListenerTests(unittest.TestCase):
    def test_listener_links_a_heard_word_to_what_it_looks_at(self):
        from sim.rulebrain import RuleBrain
        w, adam = scene()
        eve = Bot(w.new_id(), "Eve", 2, 3)
        eve.brain = RuleBrain()
        w.bots.append(eve)
        language.make_sound(w, 2, 2, adam.id, "water")
        eve.brain.decide(observe(w, eve), random.Random(1))
        self.assertIn("water", eve.brain.links)
        self.assertEqual(eve.brain.links["water"]["kind"], "water")


class ListenerRuleTests(unittest.TestCase):
    def _eve(self):
        from sim.rulebrain import RuleBrain
        w, adam = scene()
        eve = Bot(w.new_id(), "Eve", 2, 3)
        eve.brain = RuleBrain()
        w.bots.append(eve)
        return w, adam, eve

    def test_thirsty_listener_drinks_water_in_reach(self):
        w, adam, eve = self._eve()
        eve.thirst = 0.2
        act = eve.brain.decide(observe(w, eve), random.Random(1))
        self.assertEqual(act[0], "eat")
        self.assertEqual(reach(w, eve)[act[1] - 2][0], "water")

    def test_listener_shares_what_a_nearby_creature_names(self):
        w, adam, eve = self._eve()
        fruit = it.fruit(w, False, w.safe_hue)
        eve.hands = [fruit, None]
        eve.brain._link("fruit", "item", _thing_desc("item", it.visible(fruit))[8:])
        language.make_sound(w, 2, 2, adam.id, "fruit")
        act = eve.brain.decide(observe(w, eve), random.Random(1))
        self.assertEqual(act, ("drop", 0))


if __name__ == "__main__":
    unittest.main()
