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


class SkillReuseTests(unittest.TestCase):
    def test_a_saved_skill_skips_done_steps_and_does_the_last_one(self):
        w = World(9, 5, 5)
        adam = Bot(w.new_id(), "Adam", 2, 2, is_main=True)
        w.bots.append(adam)
        adam.hands = [it.stone(w, True), it.stone(w, True)]     # already holding two stones
        brain = LearningBrain()
        hue = round(adam.hands[0]["hue"], 3)
        brain.skills["a flash <- hit hard thing with hard thing"] = {
            "steps": [], "times": 3, "from": "his own discovery", "outcome": "flash",
            "used": 0, "worked": 0,
            "recipe": [{"act": "grab", "t": ["item", True, False, hue], "tool": None},
                       {"act": "hit", "t": ["hand", True, False, hue], "tool": [True, False, hue]}]}
        obs = observe(w, adam)
        cands = brain._candidates(obs, random.Random(1))
        brain.plan = [dict(s) for s in brain.skills["a flash <- hit hard thing with hard thing"]["recipe"]]
        brain.plan_key = "a flash <- hit hard thing with hard thing"
        i = brain._next_step(cands)
        self.assertEqual(cands[i][0][0], "hit")          # grab skipped: hands already full
        self.assertEqual(brain.plan_check, brain.plan_key)

    def test_skill_is_offered_only_where_it_can_be_done(self):
        w = World(9, 5, 5)
        adam = Bot(w.new_id(), "Adam", 2, 2, is_main=True)
        w.bots.append(adam)
        brain = LearningBrain()
        brain.skills["x"] = {"steps": [], "times": 1, "from": "own", "outcome": "flash",
                             "recipe": [{"act": "hit", "t": ["hand", True, False, 0.15],
                                         "tool": [True, False, 0.15]}]}
        obs = observe(w, adam)                            # empty hands: can't hit stone on stone
        from sim.learning import _state
        self.assertEqual(brain._skill_candidates(_state(obs), brain._candidates(obs)), [])
        adam.hands = [it.stone(w, True), it.stone(w, True)]
        obs = observe(w, adam)
        self.assertEqual(len(brain._skill_candidates(_state(obs), brain._candidates(obs))), 1)
        adam.hands = [it.stone(w, False), it.stone(w, False)]   # plain stones: other colour
        obs = observe(w, adam)
        self.assertEqual(brain._skill_candidates(_state(obs), brain._candidates(obs)), [])


class SkillGrowthTests(unittest.TestCase):
    def _brain_with_skill(self):
        brain = LearningBrain()
        brain.skills["a flash <- hit hard thing with hard thing"] = {
            "steps": ["hit hard orange thing with hard orange thing"], "times": 5, "from": "own",
            "outcome": "flash", "used": 1, "worked": 1,
            "recipe": [{"act": "hit", "t": ["hand", True, False, 0.15], "tool": [True, False, 0.15]}]}
        return brain, "a flash <- hit hard thing with hard thing"

    def test_skill_remembers_what_it_did_for_his_feelings(self):
        from sim import worldmodel as wm
        brain, key = self._brain_with_skill()
        brain.tracking = [key, 2, [0.0] * 5]
        y = [0.0] * len(wm.OUTCOMES)
        y[wm.OUTCOMES.index("warmth")] = 0.3
        brain.last_y = y
        brain._track_skill()
        brain._track_skill()
        self.assertAlmostEqual(brain.skills[key]["helps"][2], 0.6)    # warmth helped

    def test_a_good_next_step_makes_a_bigger_skill(self):
        from sim import worldmodel as wm
        brain, key = self._brain_with_skill()
        brain.after_skill = [key, 8]
        brain.recent = ["hit fire with dry woody long teal thing"]
        brain.recent_steps = [{"act": "hit", "t": ["fire", None, None, None], "tool": [False, True, 0.55]}]
        brain.last = [[], None, ["hit", 0, 3], "fire", ("fire", [1.0]), None]
        y = [0.0] * len(wm.OUTCOMES)
        y[wm.OUTCOMES.index("warmth")] = 0.2
        brain.last_y = y
        brain._bigger_skill()
        big = [k for k in brain.skills if k.startswith("warmer <- [")]
        self.assertEqual(len(big), 1)
        self.assertEqual(len(brain.skills[big[0]]["recipe"]), 2)
        self.assertEqual(brain.skills[big[0]]["outcome"], "warmth")

    def test_unrelated_next_step_does_not_join_the_skill(self):
        from sim import worldmodel as wm
        brain, key = self._brain_with_skill()
        brain.after_skill = [key, 8]
        brain.recent = ["eat still water"]
        brain.recent_steps = [{"act": "eat", "t": ["water", None, None, None], "tool": None}]
        brain.last = [[], None, ["eat", 3], "water", ("water", [0.0]), None]
        y = [0.0] * len(wm.OUTCOMES)
        y[wm.OUTCOMES.index("thirst")] = 1.0          # drinking helps, but not because of the spark
        brain.last_y = y
        brain._bigger_skill()
        self.assertEqual([k for k in brain.skills if k.startswith("less thirsty")], [])


class FalseSkillTests(unittest.TestCase):
    def test_walking_when_a_fire_happens_to_start_is_not_a_skill(self):
        from sim import worldmodel as wm
        brain = LearningBrain()
        y = [0.0] * len(wm.OUTCOMES)
        y[wm.OUTCOMES.index("fire")] = 1.0
        brain._remember_skill("move", None, None, None, None, y)
        self.assertEqual(brain.skills, {})
        brain._remember_skill("hit", ("hand", [1, 0, 0, 0, 0.2, 0.3, 0.1, 0, 15, 15]),
                              [1, 0, 0, 0, 0.2, 0.3, 0.1, 0, 15, 15], "hard thing", "hard thing", y)
        self.assertEqual(len(brain.skills), 1)


class WinterHelpTests(unittest.TestCase):
    def test_feeding_a_fire_keeps_you_warmer_in_the_demonstration(self):
        from sim import engine, experiments
        w = engine.new_world(7, 48, "learning")
        before, action, gain = experiments.demo_feed_fire(w, 1)
        self.assertEqual(action[0], "drop")
        self.assertGreater(gain, 0.1)

    def test_watching_teaches_the_warmth_feeling_only(self):
        from sim import engine, experiments
        w = engine.new_world(7, 48, "learning")
        brain = LearningBrain()
        before, action, gain = experiments.demo_feed_fire(w, 1)
        brain.watch(before, action, gain)
        self.assertEqual(brain.watched, 1)
        k = 2   # warmth head
        self.assertTrue(any(brain.w[k]))
        self.assertFalse(any(brain.w[0]))   # hunger head untouched

    def test_making_a_fire_is_worth_a_little_per_strike_in_the_demonstration(self):
        from sim import engine, experiments
        w = engine.new_world(7, 48, "learning")
        gains = [experiments.demo_make_fire(w, s)[2] for s in range(20)]
        before, action, _ = experiments.demo_make_fire(w, 1)
        self.assertEqual(action, ("hit", 0, 1))
        self.assertGreater(max(gains), 0.02)               # sometimes a fire catches
        self.assertLess(min(gains), 0.0)                   # sometimes 30 strikes do nothing
        self.assertGreater(sum(gains) / len(gains), 0.0)   # on average it's worth it

    def test_watching_a_strike_teaches_the_hit_choice(self):
        from sim import engine, experiments, learning
        w = engine.new_world(7, 48, "learning")
        brain = LearningBrain()
        before, action, gain = experiments.demo_make_fire(w, 3)
        brain.watch(before, action, gain)
        self.assertEqual(brain.watched_by, {"hit": 1})
        off = learning.OFFSETS["hit"]
        self.assertTrue(any(brain.w[2][off:off + 5]))     # the warmth head, "hit" part

    def test_an_event_learns_what_it_is_worth_over_the_next_hours(self):
        from sim import learning
        brain = LearningBrain()
        brain.after_windows = [["sick", 1, [0.0, 0.0, -0.05, 0.0, -0.08]]]
        brain.last_y = [0.0] * 15
        obs = {"needs": [0.5] * 5, "reach": []}
        brain._aftermath(obs, obs, [0.0] * 6)
        self.assertLess(brain.event_worth["sick"][4], 0)
        self.assertEqual(brain.after_windows, [])


class NeuralBrainTests(unittest.TestCase):
    def test_a_grown_brain_starts_out_making_the_same_guesses(self):
        from sim import engine
        from sim.bots import observe
        from sim.neural import NeuralBrain
        w = engine.new_world(7, 48, "learning")
        a = w.bots[0]
        for _ in range(300):
            engine.step(w)
        old = a.brain
        new = NeuralBrain.from_dict(old.to_dict())
        obs = observe(w, a)
        cands = old._candidates(obs, w.rng)
        q_old, q_new = old._q_values(cands), new._q_values(cands)
        for ro, rn in zip(q_old, q_new):
            for x, y in zip(ro, rn):
                self.assertAlmostEqual(x, y, places=6)

    def test_the_network_part_learns_and_saves(self):
        from sim.neural import NeuralBrain
        b = NeuralBrain()
        feats = [(0, 1.0), (5, 0.5)]
        for _ in range(50):
            b._learn_heads(feats, [1.0] * 7, False)
        self.assertGreater(abs(b.W2).sum(), 0)
        b2 = NeuralBrain.from_dict(b.to_dict())
        self.assertTrue((abs(b2.W2 - b.W2) < 1e-5).all())

    def test_grow_brain_command(self):
        import os, tempfile
        from sim import engine
        from sim.__main__ import main
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "w.gz")
            main(["--save", p, "new", "--seed", "3", "--size", "48", "--brain", "learning"])
            self.assertEqual(main(["--save", p, "grow-brain"]), 0)
            self.assertEqual(engine.load(p).bots[0].brain_kind, "neural")


class MemoryOverTimeTests(unittest.TestCase):
    # Memory over time is switched off in the sim (HISTORY 55); these test the ability itself.
    def setUp(self):
        from sim import neural
        self._was, neural.MEMORY = neural.MEMORY, True

    def tearDown(self):
        from sim import neural
        neural.MEMORY = self._was

    def _obs(self, fire, warmth, felt):
        reach = [{"type": "fire", "f": [fire]}] if fire else []
        return {"needs": [0.5, 0.5, warmth, 0.5, 1.0], "reach": reach, "felt_temp": felt}

    def test_he_notices_a_fire_dying_and_getting_colder(self):
        from sim.neural import NeuralBrain, MEM
        b = NeuralBrain()
        for t in range(20):
            b._remember(self._obs(1.0 - t * 0.04, 0.8 - t * 0.01, 15 - t * 0.5))
        m = dict(zip(MEM, b._mem_now))
        self.assertLess(m["fire_trend"], 0)
        self.assertLess(m["warmth_trend"], 0)
        self.assertLess(m["felt_trend"], 0)
        self.assertEqual(m["since_fire"], 0)

    def test_how_long_since_grows_when_nothing_happens(self):
        from sim.neural import NeuralBrain, MEM
        b = NeuralBrain()
        b._remember(self._obs(0.5, 0.5, 10))
        for _ in range(60):
            b._remember(self._obs(0.0, 0.5, 10))
        m = dict(zip(MEM, b._mem_now))
        self.assertGreater(m["since_fire"], 0.6)

    def test_a_brain_saved_before_memory_still_loads(self):
        import numpy as np
        from sim.neural import NeuralBrain, MEM
        from sim.learning import N_WEIGHTS
        d = NeuralBrain().to_dict()
        d["net"]["W1"] = d["net"]["W1"][:N_WEIGHTS]
        del d["net"]["mem"]
        b = NeuralBrain.from_dict(d)
        self.assertEqual(b.W1.shape[0], N_WEIGHTS + len(MEM))


class DryFuelSenseTests(unittest.TestCase):
    def test_dry_burnable_things_in_reach_are_sensed(self):
        from sim import learning
        dry_stick = [0.3, 0.0, 0.9, 1.0, 1.0, 0.2, 0.55, 0, 15]
        wet_stick = [0.3, 0.0, 0.9, 0.2, 1.0, 0.2, 0.55, 0, 15]
        obs = {"reach": [{"type": "item", "f": wet_stick}]}
        self.assertEqual(learning._dry_fuel(obs), 0.0)
        obs["reach"].append({"type": "item", "f": dry_stick})
        self.assertEqual(learning._dry_fuel(obs), 0.5)
        obs["reach"].append({"type": "plant", "f": [0.3, 1.0, 0.1, 0, 0]})   # dried-out grass
        self.assertEqual(learning._dry_fuel(obs), 1.0)

    def test_a_brain_saved_before_the_sense_keeps_every_number(self):
        from sim import learning
        from sim.neural import NeuralBrain
        b = NeuralBrain(seed=3)
        for k in range(len(b.w)):
            for i in range(0, learning.N_WEIGHTS, 7):
                b.w[k][i] = 0.01 * (i % 13) + k
        m = learning.layout_map()
        d = b.to_dict()
        d.pop("state_size")
        d["w"] = [[wk[i] for i in m] for wk in b.w]                 # the old layout
        d["net"]["W1"] = [d["net"]["W1"][i] for i in m] + d["net"]["W1"][learning.N_WEIGHTS:]
        b2 = NeuralBrain.from_dict(d)
        new = set(range(learning.N_WEIGHTS)) - set(m)                # the new sense's slots
        for k in range(len(b.w)):
            for i in m:
                self.assertAlmostEqual(b2.w[k][i], b.w[k][i])
            self.assertTrue(all(b2.w[k][i] == 0.0 for i in new))
        self.assertEqual(b2.W1.shape, b.W1.shape)


class FireStonePullTests(unittest.TestCase):
    def _obs(self, warmth, stone):
        return {"needs": [1.0, 1.0, warmth, 1.0], "pos": [5, 5], "view": [],
                "hands": [None, None],
                "reach": [{"type": "item", "dx": 1, "dy": 0, "f": stone}]}

    def test_cold_pulls_toward_things_that_look_like_what_made_fire(self):
        from sim import learning
        b = learning.LearningBrain()
        spark = [0.9, 0.1, 0, 0, 0.15, 0.3, 0.15, 0, 15]
        plain = [0.9, 0.1, 0, 0, 0.15, 0.3, 0.35, 0, 15]
        self.assertEqual(b._fire_like(spark), 0.0)              # nothing seen yet: no pull
        b._remember_fire_look(spark)
        self.assertGreater(b._fire_like(spark), 0.9)
        self.assertEqual(b._fire_like(plain), 0.0)
        cands = [(("grab", 2), "item", None, ("item", spark), None)]
        totals = [0.0]
        b._stone_pull(self._obs(1.0, spark), cands, totals, [])
        self.assertEqual(totals, [0.0])                         # warm: no pull
        b._stone_pull(self._obs(0.1, spark), cands, totals, [])
        self.assertGreater(totals[0], 0.0)                      # cold: the hand is pulled
        self.assertEqual(b.stone_spots, [[6, 5]])               # and he remembers where

    def test_watching_the_fire_demo_teaches_the_look(self):
        from sim import learning
        b = learning.LearningBrain()
        spark = [0.9, 0.1, 0, 0, 0.15, 0.3, 0.15, 0, 15]
        before = {"hands": [spark, list(spark)], "reach": [], "needs": [1, 1, 0.4, 1],
                  "light": 0, "sick": 0, "felt_temp": 0, "fear": 0}
        b.watch(before, ("hit", 0, 1), 0.01)
        self.assertGreater(b._fire_like(spark), 0.9)


class FireFeedPullTests(unittest.TestCase):
    def test_cold_by_a_fire_pulls_a_held_stick_onto_it(self):
        from sim import learning
        b = learning.LearningBrain()
        stick = [0.3, 0.0, 0.9, 1.0, 1.0, 0.2, 0.55, 0, 15]
        stone = [0.9, 0.1, 0.0, 0.0, 0.15, 0.3, 0.35, 0, 15]
        fire = ("fire", [0.3])
        cands = [(("drop", 0, 2), "fire", None, fire, stick),
                 (("drop", 0, 2), "fire", None, fire, stone)]
        obs = {"needs": [1.0, 1.0, 0.1, 1.0], "reach": [{"type": "fire", "f": [0.3]}]}
        totals = [0.0, 0.0]
        b._feed_pull(obs, cands, totals)
        self.assertEqual(totals, [0.0, 0.0])                  # never seen it: no pull
        before = {"hands": [stick, None], "reach": [{"type": "fire", "f": [0.1]}],
                  "needs": [1, 1, 0.4, 1], "light": 0, "sick": 0, "felt_temp": 0, "fear": 0}
        b.watch(before, ("drop", 0, 2), 0.02)                 # the teacher's demonstration
        b._feed_pull(obs, cands, totals)
        self.assertGreater(totals[0], 0.0)
        self.assertEqual(totals[1], 0.0)                      # a stone doesn't look like fuel
        obs["needs"][2] = 1.0
        totals = [0.0, 0.0]
        b._feed_pull(obs, cands, totals)
        self.assertEqual(totals, [0.0, 0.0])                  # warm: no pull


class WorldDictionaryTests(unittest.TestCase):
    def _world(self):
        from sim import engine
        w = engine.new_world(13, 48, "neural")
        engine.step(w)
        return w

    def test_seeing_a_thing_brings_its_name_and_nothing_else(self):
        from sim import dictionary
        w = self._world()
        adam = w.bots[0]
        w.tick = 8 * 100                                   # a lookup tick
        dictionary.look_up(w, adam)
        d = adam.brain.dictionary.entries
        self.assertEqual(len(d), 1)
        word, e = next(iter(d.items()))
        self.assertEqual(e["seen"], 1)
        self.assertEqual(e["did"], {})                     # avoided so far: nothing written
        self.assertIn(word, adam.brain.words.words)        # the name is in his word memory
        dictionary.look_up(w, adam)                        # the same name not again right away
        self.assertEqual(next(iter(d.values()))["seen"], 1)

    def test_doing_things_writes_his_own_notes(self):
        from sim import dictionary, worldmodel as wm
        book = dictionary.Dictionary()
        y = [0.0] * len(wm.OUTCOMES)
        y[wm.OUTCOMES.index("hunger")] = 1.0
        book.note("fruit", "eat", y, 5)
        y2 = list(y)
        y2[wm.OUTCOMES.index("sick")] = 1.0
        book.note("fruit", "eat", y2, 6)
        ate = book.entries["fruit"]["did"]["eat"]
        self.assertEqual(ate["times"], 2)
        self.assertEqual(ate["hunger better"], 2)
        self.assertEqual(ate["sick"], 1)
        lines = dictionary.describe(book.entries)
        self.assertTrue(any("ate/drank it 2x" in l for l in lines))

    def test_dictionary_survives_a_save(self):
        from sim.neural import NeuralBrain
        b = NeuralBrain(seed=1)
        b.dictionary.looked_up("stone", 3)
        b2 = NeuralBrain.from_dict(b.to_dict())
        self.assertEqual(b2.dictionary.entries["stone"]["seen"], 1)


class WordReasonTests(unittest.TestCase):
    def test_a_pressing_need_brings_a_known_word_and_its_place(self):
        from sim import learning, worldmodel as wm
        b = learning.LearningBrain()
        b.words.hear("water", "water", [0.0] * 30, 0)
        b.dictionary.looked_up("water", 0, (10, 4))
        y = [0.0] * len(wm.OUTCOMES)
        y[wm.OUTCOMES.index("thirst")] = 1.0
        b.dictionary.note("water", "eat", y, 1)
        obs = {"pos": [4, 4], "needs": [1.0, 0.1, 1.0, 1.0]}
        pulls = []
        b._word_pull(obs, pulls)
        self.assertEqual(len(pulls), 1)
        self.assertEqual(pulls[0][1], (6, 0))                 # toward where he saw it
        b.steps = 10 ** 6                                     # a long time later: the word faded
        pulls = []
        b._word_pull(obs, pulls)
        self.assertEqual(pulls, [])


class NarrationTests(unittest.TestCase):
    def test_teacher_names_what_just_happened_and_judges_it(self):
        from sim import engine, language, worldmodel as wm
        w = engine.new_world(13, 48, "neural")
        engine.step(w)
        adam = w.bots[0]
        before = {"hands": [None, None], "reach": [], "view": [], "sick": 0.0,
                  "needs": [0.5, 0.5, 0.5, 0.5, 0.5]}
        after = dict(before, view=[{"flash": 1.0, "fire": 0.0}])
        w.sounds = []
        self.assertTrue(language.narrate(w, adam, before, after))
        heard = language.heard_by(w, adam)
        self.assertEqual(heard[0]["word"], "spark")
        self.assertEqual(heard[0]["about"], "event")
        for _ in range(language.LEARN_AFTER):                 # he says it back, right after
            adam.last_event = [w.tick, "spark"]
            language.on_say(w, adam, "spark", ("event", None, None))
        rec = w.teacher[str(adam.id)]["spark"]
        self.assertTrue(rec["learned"])
        w.sounds = []
        self.assertFalse(language.narrate(w, adam, before, after))   # learned: no more naming
        language.on_say(w, adam, "spark", ("event", None, None))
        adam.last_event = [w.tick - 50, "spark"]                    # long ago: not "just happened"
        n = rec["correct"]
        language.on_say(w, adam, "spark", ("event", None, None))
        self.assertEqual(rec["correct"], n)

    def test_he_links_a_named_event_to_how_it_felt(self):
        from sim import engine, language
        from sim.world import TICKS_PER_DAY
        w = engine.new_world(13, 48, "neural")
        for _ in range(8 * TICKS_PER_DAY):
            engine.step(w)
        events = [k for k, e in w.bots[0].brain.words.words.items() if "event" in e["senses"]]
        named = {r for r, v in w.teacher.get(str(w.bots[0].id), {}).items() if v.get("taught")}
        self.assertTrue(set(events) <= set(language.vocab()["events"].values()))
        self.assertTrue(events or not named)


class EverydayWritingTests(unittest.TestCase):
    def test_seeing_words_written_teaches_letters_outside_books(self):
        from sim import engine, language
        w = engine.new_world(13, 48, "neural")
        engine.step(w)
        b = w.bots[0].brain
        for word in ("stone", "stick", "water", "tree", "grass", "fruit", "bush", "sand"):
            b.words.hear(word, "item", [0.0] * 30, b.steps)
            for _ in range(4):
                b.see_label(word, language.write(w, word))
        self.assertGreaterEqual(language.letters_known(b.reading), 8)
        self.assertGreaterEqual(b.reading["level"], 2)

    def test_everyday_sentence_only_from_level_3(self):
        from sim import engine, language, worldmodel as wm
        w = engine.new_world(13, 48, "neural")
        engine.step(w)
        adam = w.bots[0]
        y = [0.0] * len(wm.OUTCOMES)
        y[wm.OUTCOMES.index("flash")] = 1.0
        language.everyday_sentence(w, adam, ["stone", "hit", "stone"], y)
        self.assertEqual(adam.brain.reading["sentences"], 0)
        adam.brain.reading["level"] = 3
        language.everyday_sentence(w, adam, ["stone", "hit", "stone"], y)
        self.assertEqual(adam.brain.reading["sentences"], 1)
