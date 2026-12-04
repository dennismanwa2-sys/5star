import os
import tempfile
import unittest

from sim import engine, items
from sim.bots import Bot, apply_action, reach
from sim.world import WATER, GRASS, World


class WorldTests(unittest.TestCase):
    def test_world_has_land_water_plants_and_adam(self):
        w = engine.new_world(1)
        self.assertTrue(any(g in WATER for g in w.ground))
        self.assertTrue(any(w.plant))
        adam = w.bots[0]
        self.assertEqual(adam.name, "Adam")
        self.assertTrue(w.walkable(w.idx(adam.x, adam.y)))
        self.assertEqual(adam.skill_library, {})   # knows nothing

    def test_body_failure_is_a_bad_dream_and_he_wakes_where_life_began(self):
        w = engine.new_world(2)
        adam = w.bots[0]
        start = list(adam.life_start)
        for _ in range(30000):
            engine.step(w)
            if adam.life > 1:
                break
        self.assertEqual(adam.life, 2)
        self.assertTrue(adam.alive)
        self.assertEqual([adam.x, adam.y], start)
        self.assertEqual(len(adam.dreams), 1)
        self.assertGreater(adam.fear, 0.4)
        self.assertEqual(adam.health, 1.0)
        kinds = [e["kind"] for e in w.history]
        self.assertIn("dream", kinds)
        self.assertIn("wake", kinds)
        self.assertNotIn("death", kinds)

    def test_brain_survives_the_dream(self):
        w = engine.new_world(4)
        adam = w.bots[0]
        engine.step(w)
        brain = adam.brain
        # Exercise the engine's real body-failure/dream transition immediately.
        # Natural survival can last arbitrarily long as the policy improves.
        adam.health = 0.0
        adam.hunger = adam.thirst = adam.warmth = adam.energy = 0.0
        engine.step(w)
        self.assertEqual(adam.life, 2)
        self.assertTrue(adam.alive)
        self.assertEqual(len(adam.dreams), 1)
        self.assertIs(adam.brain, brain)

    def test_rivers_come_from_rain_and_connect(self):
        from sim.world import RIVER, LAKE, OCEAN, DIRS8
        for seed in (1, 2, 3):
            w = engine.new_world(seed)
            rivers = [i for i, g in enumerate(w.ground) if g == RIVER]
            self.assertTrue(rivers, "rain should carve at least one river")
            for i in rivers:
                x, y = w.xy(i)
                near = [w.ground[w.idx(x + dx, y + dy)] for dx, dy in DIRS8
                        if w.inside(x + dx, y + dy)]
                self.assertTrue(any(g in (RIVER, LAKE, OCEAN) for g in near),
                                "every river tile joins other water")

    def test_save_load_continues_identically(self):
        a = engine.new_world(3)
        for _ in range(100):
            engine.step(a)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.json.gz")
            engine.save(a, path)
            b = engine.load(path)
        for _ in range(200):
            engine.step(a)
            engine.step(b)
        self.assertEqual(a.to_dict(), b.to_dict())


class BooksAndExamsTests(unittest.TestCase):
    def test_books_are_left_where_adam_goes_and_exams_run(self):
        from sim import exams
        w = engine.new_world(6)
        for _ in range(4 * 96):
            engine.step(w)
        self.assertTrue(any(e["kind"] == "book" for e in w.history))
        adam = w.bots[0]
        result = exams.take_exam(w, adam)
        from sim import experiments
        self.assertEqual(len(result["rows"]), len(experiments.EXPERIMENTS) - 2)   # no ice experiments (winter off)
        self.assertTrue(0 <= result["score"] <= 100)

    def test_exam_does_not_change_his_brain_or_the_world(self):
        from sim import exams
        w = engine.new_world(8)
        for _ in range(200):
            engine.step(w)
        adam = w.bots[0]
        before_brain = adam.brain.to_dict()
        before_world = w.to_dict()
        exams.take_exam(w, adam)
        w.exams.pop()
        w.history.pop()
        self.assertEqual(adam.brain.to_dict(), before_brain)
        self.assertEqual(w.to_dict(), before_world)


class RuleTests(unittest.TestCase):
    """Fire is not a button: it only happens through the world rules."""

    def _flat_world(self):
        w = World(5, 5, 5)
        bot = Bot(w.new_id(), "T", 2, 2)
        w.bots.append(bot)
        return w, bot

    def test_spark_stones_over_dry_grass_can_start_fire(self):
        w, bot = self._flat_world()
        for i in range(25):
            w.set_plant(i, GRASS)
            w.dry[i] = 1.0
        bot.hands = [items.stone(w, flint=True), items.stone(w, flint=True)]
        for _ in range(200):
            apply_action(w, bot, ("hit", 0, 1))   # hit hand 0 against hand 1
            if w.fires:
                break
        self.assertTrue(w.fires)
        self.assertIn("made_fire", bot.firsts)

    def test_plain_stones_never_start_fire(self):
        w, bot = self._flat_world()
        for i in range(25):
            w.set_plant(i, GRASS)
            w.dry[i] = 1.0
        bot.hands = [items.stone(w, flint=False), items.stone(w, flint=False)]
        for _ in range(500):
            apply_action(w, bot, ("hit", 0, 1))
        self.assertFalse(w.fires)

    def test_salt_water_makes_sick_fresh_does_not(self):
        from sim.world import OCEAN, LAKE
        w, bot = self._flat_world()
        w.ground[w.idx(2, 2)] = OCEAN
        target = 2 + [t for t, _, _ in reach(w, bot)].index("water")
        apply_action(w, bot, ("eat", target))
        self.assertGreater(bot.sick, 0)
        bot.sick = 0
        w.ground[w.idx(2, 2)] = LAKE
        apply_action(w, bot, ("eat", target))
        self.assertEqual(bot.sick, 0)


if __name__ == "__main__":
    unittest.main()


class PutTests(unittest.TestCase):
    """drop with a target: put a held thing onto a thing next to him."""

    def _world_with_fire(self):
        w = engine.new_world(7, 48, "learning")
        a = w.bots[0]
        w.weather = "clear"
        i = w.idx(a.x + 1, a.y)
        w.plant[i] = 0                     # a bare spot (so only the sticks feed it)
        w.fires[i] = 0.3
        return w, a, i

    def _fire_index(self, w, a):
        i = w.idx(a.x + 1, a.y)                      # the test's fire (others may catch nearby)
        return [(r[0], r[1]) for r in reach(w, a)].index(("fire", i)) + 2

    def test_drop_onto_a_fire_lands_on_the_fire(self):
        w, a, i = self._world_with_fire()
        stick = items.stick(w, 1.0)
        a.hands[0] = stick
        apply_action(w, a, ("drop", 0, self._fire_index(w, a)))
        self.assertIsNone(a.hands[0])
        self.assertIn(stick, w.items[i])

    def test_plain_drop_still_lands_underfoot(self):
        w, a, _ = self._world_with_fire()
        stick = items.stick(w, 1.0)
        a.hands[1] = stick
        apply_action(w, a, ("drop", 1))
        self.assertIn(stick, w.items[w.idx(a.x, a.y)])

    def test_feeding_sticks_keeps_a_fire_going(self):
        w, a, i = self._world_with_fire()
        for t in range(600):
            if t % 30 == 0:
                a.hands[0] = items.stick(w, 1.0)
                apply_action(w, a, ("drop", 0, self._fire_index(w, a)))
            w._fires(w.rng)
            w._items()
            w.weather = "clear"
            w.tick += 1                      # time passes (rot/soak run every 24 ticks)
        self.assertIn(i, w.fires)

    def test_unfed_fire_goes_out(self):
        w, a, i = self._world_with_fire()
        for _ in range(100):
            w._fires(w.rng)
            w._items()
            w.weather = "clear"
        self.assertNotIn(i, w.fires)

    def test_learning_brain_can_choose_to_put(self):
        from sim.bots import observe
        w, a, _ = self._world_with_fire()
        a.hands[0] = items.stick(w, 1.0)
        from sim.learning import LearningBrain
        acts = [c[0] for c in LearningBrain()._candidates(observe(w, a), w.rng)]
        self.assertIn(("drop", 0, self._fire_index(w, a)), acts)

    def test_a_fire_next_to_him_keeps_him_warm_on_a_winter_night(self):
        from sim.bots import felt_temperature
        w, a, _ = self._world_with_fire()
        w.tick = 3 * 30 * 96 + 2 * 4          # winter, 02:00
        cold = felt_temperature(w, a) - w.heat_near(a.x, a.y)
        warm = felt_temperature(w, a)
        self.assertLess(cold, 5)
        self.assertGreater(warm - cold, 20)


class ReadyTests(unittest.TestCase):
    def test_a_new_world_is_not_ready_and_says_why(self):
        from sim import ready
        w = engine.new_world(7, 48, "learning")
        r = ready.check(w)
        self.assertEqual(set(r), {k for k, _, _ in ready.CHECKS})
        self.assertFalse(r["year"][0])
        self.assertIsNone(r["dreams"][0])          # too early to tell
        self.assertIn("0 of 7", ready.report([w], ["new"]))

    def test_a_long_life_passes_the_year_check(self):
        from sim import ready
        from sim.world import TICKS_PER_DAY
        w = engine.new_world(7, 48, "learning")
        a = w.bots[0]
        a.lives.append({"life": 1, "days": 130, "ticks": 130 * TICKS_PER_DAY, "cause": "cold",
                        "died_tick": 0, "x": 0, "y": 0})
        self.assertTrue(ready.check(w)["year"][0])


class LookAlikeTests(unittest.TestCase):
    def test_old_fruit_looks_brown(self):
        w = engine.new_world(7, 48, "learning")
        f = items.fruit(w, False, w.safe_hue)
        fresh = f["hue"]
        f["age"] = 3 * items.ROT_TICKS
        items.ripen(f)
        self.assertNotAlmostEqual(f["hue"], fresh, places=2)
        self.assertAlmostEqual(f["hue"], items.BROWN, places=3)

    def test_sea_water_makes_him_thirstier(self):
        from sim.world import OCEAN
        w = engine.new_world(7, 48, "learning")
        a = w.bots[0]
        i = w.idx(a.x + 1, a.y)
        w.ground[i] = OCEAN
        a.thirst = 0.5
        k = [r[1] for r in reach(w, a)].index(i)
        apply_action(w, a, ("eat", k + 2))
        self.assertLess(a.thirst, 0.5)
        self.assertGreater(a.sick, 0)


class MasteryTests(unittest.TestCase):
    def setUp(self):
        from sim import learning
        self._was = learning.MASTERY
        learning.MASTERY = True

    def tearDown(self):
        from sim import learning
        learning.MASTERY = self._was

    def test_getting_better_feels_good_and_fades_once_mastered(self):
        from sim.learning import LearningBrain
        from sim import worldmodel as wm
        b = LearningBrain()
        b.skills["k"] = {"outcome": "flash", "recipe": [], "used": 0, "worked": 0, "times": 1}
        y = [0.0] * len(wm.OUTCOMES)
        y[wm.OUTCOMES.index("flash")] = 1.0
        joys = []
        for _ in range(60):
            b.plan_check, b.last_y = "k", y
            joys.append(b._check_skill())
        self.assertGreater(joys[0], 0.2)          # the first successes feel good
        self.assertLess(joys[-1], 0.05)           # a mastered skill is no longer exciting
        b.plan_check, b.last_y = "k", [0.0] * len(wm.OUTCOMES)
        self.assertEqual(b._check_skill(), 0.0)   # failing never feels good


class LooseEarthTests(unittest.TestCase):
    def test_dropped_handfuls_blend_back_but_pottery_stays(self):
        from sim.world import SAND
        w = engine.new_world(3, 48, "learning")
        w.bots = []
        w.items = {}
        i = next(k for k in range(len(w.ground)) if w.ground[k] >= SAND)
        for _ in range(20):
            w.add_item(i, items.lump(w, "sand"))
        pot = items.lump(w, "clay")
        pot["fused"] = 1
        w.add_item(i, pot)
        for _ in range(40 * 96):
            w._items()
            w.tick += 1
        left = w.items.get(i, [])
        self.assertIn(pot, left)
        self.assertLess(sum(1 for t in left if t["was"] == "sand"), 4)


class WinterAbilityTests(unittest.TestCase):
    def _winter_night(self):
        w = engine.new_world(7, 48, "learning")
        a = w.bots[0]
        w.tick = 3 * 30 * 96 + 8          # winter, 02:00
        w.weather = "clear"
        w.items = {}
        return w, a

    def test_things_around_him_block_the_wind(self):
        from sim.bots import felt_temperature
        w, a = self._winter_night()
        open_ground = felt_temperature(w, a)
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            w.add_item(w.idx(a.x + dx, a.y + dy), items.stick(w, 1.0))
        self.assertAlmostEqual(felt_temperature(w, a) - open_ground, 4.0, places=3)

    def test_wearing_a_dry_grass_bundle_keeps_warmth_in(self):
        from sim.bots import update_body
        w, a = self._winter_night()
        b = Bot(99, "twin", a.x, a.y)
        a.warmth = b.warmth = 0.8
        a.hands[0] = items.grass_bundle(w, 1.0)
        apply_action(w, a, ("wear", 0))
        self.assertIsNotNone(a.worn)
        self.assertIsNone(a.hands[0])
        for _ in range(10):
            update_body(w, a, "rest")
            update_body(w, b, "rest")
        self.assertGreater(a.warmth, b.warmth)

    def test_fruit_keeps_longer_in_the_cold(self):
        w, a = self._winter_night()
        f = items.fruit(w, False, w.safe_hue)
        w.add_item(w.idx(a.x, a.y), f)
        for _ in range(40):
            w._items()
        self.assertLess(f["age"], 40)

    def test_scooping_one_spot_makes_a_warmer_hollow(self):
        from sim.bots import felt_temperature
        w, a = self._winter_night()
        before = felt_temperature(w, a)
        for _ in range(5):
            k = [r[0] for r in reach(w, a)].index("ground") + 2
            a.hands = [None, None]
            apply_action(w, a, ("grab", k))
        self.assertTrue(w.hollow(w.idx(a.x, a.y)))
        self.assertGreater(felt_temperature(w, a), before + 3)


class TrainingIslandTests(unittest.TestCase):
    def test_winter_is_milder_on_level_0_and_normal_in_the_main_world(self):
        from sim import training
        main = engine.new_world(7, 48, "learning")
        nursery = engine.new_world(7, 48, "learning")
        training.start(nursery)
        for w in (main, nursery):
            w.tick = 3 * 30 * 96 + 8
        self.assertAlmostEqual(nursery.air_temperature() - main.air_temperature(), 14.0)

    def test_surviving_a_winter_raises_the_level_and_failing_eases_it(self):
        from sim import training
        w = engine.new_world(7, 48, "learning")
        training.start(w)
        a = w.bots[0]
        a.born_tick = 0
        w.tick = training.YEAR
        training.update(w)
        self.assertEqual(w.winter_level, 1)
        for n in range(3):
            w.tick = training.YEAR * (2 + n)
            a.born_tick = w.tick - 10     # a fresh life: he didn't get through this winter
            training.update(w)
        self.assertEqual(w.winter_level, 0)

    def test_fog_and_snow_only_at_high_levels_in_winter(self):
        from sim import training
        from sim.bots import observe
        w = engine.new_world(7, 48, "learning")
        training.start(w)
        w.tick = 3 * 30 * 96 + 8
        a = w.bots[0]
        wide = len(observe(w, a)["view"])
        w.winter_level = training.FOG_LEVEL
        self.assertLess(len(observe(w, a)["view"]), wide)

    def test_moving_the_brain(self):
        import tempfile
        from sim.__main__ import main
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.gz"), os.path.join(d, "b.gz")
            main(["--save", a, "new", "--seed", "1", "--size", "48", "--training"])
            main(["--save", b, "new", "--seed", "2", "--size", "48"])
            wa = engine.load(a)
            wa.bots[0].brain_state = {"marker": 1}
            engine.save(wa, a)
            self.assertEqual(main(["move-brain", "--from", a, "--into", b]), 0)
            self.assertEqual(engine.load(b).bots[0].brain_state, {"marker": 1})
            self.assertEqual(engine.load(a).bots[0].brain_state, {})
