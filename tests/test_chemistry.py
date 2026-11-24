"""Chemistry: each discovery must be reachable through general rules alone."""
import unittest

from sim import chemistry
from sim import items as it
from sim.world import GRASS, World


def campfire(fuel_sticks=0, charcoal=0):
    w = World(1, 5, 5)
    w.weather = "clear"
    i = w.idx(2, 2)
    w.fires[i] = 50.0
    for _ in range(fuel_sticks):
        w.add_item(i, it.stick(w, 1.0))
    for _ in range(charcoal):
        c = it.make_item(w, "charcoal", comp={"ember": 0.2, "grit": 0.01})
        c["was_burnable"] = True
        w.add_item(i, c)
    return w, i


def burn(w, ticks):
    for _ in range(ticks):
        w.fires = {k: max(v, 1.0) for k, v in w.fires.items()}   # keep the fire alive
        w._items()


class ChemistryTests(unittest.TestCase):
    def test_wood_left_in_fire_becomes_ash(self):
        w, i = campfire()
        stick = it.stick(w, 1.0)
        w.add_item(i, stick)
        burn(w, 200)
        left = [x for x in w.items.get(i, []) if x["id"] == stick["id"]]
        self.assertTrue(not left or left[0]["kind"] == "ash")

    def test_stick_that_burns_out_in_hand_leaves_charcoal(self):
        w, i = campfire()
        stick = it.stick(w, 1.0)
        chemistry.heat_toward(stick, 750, 0.5)          # held into the fire once
        for _ in range(200):                             # then held in the air
            chemistry.step(w, stick, 15.0)
        self.assertEqual(stick["kind"], "charcoal")
        self.assertLess(stick["weight"], 0.25)

    def test_clay_in_a_wood_fire_becomes_hard_pottery(self):
        w, i = campfire(fuel_sticks=6)
        clay = it.lump(w, "clay")
        soft = clay["hard"]
        w.add_item(i, clay)
        for _ in range(120):
            burn(w, 1)
            if not any(x["lit"] > 0 for x in w.items[i] if x is not clay):
                w.add_item(i, it.stick(w, 1.0))         # someone keeps feeding the fire
        self.assertEqual(clay["kind"], "pottery")
        self.assertGreater(clay["hard"], soft + 0.3)

    def test_grass_fire_is_not_hot_enough_for_pottery(self):
        w, i = campfire()
        clay = it.lump(w, "clay")
        w.add_item(i, clay)
        burn(w, 150)
        self.assertNotEqual(clay["kind"], "pottery")

    def test_ore_mixed_with_charcoal_in_a_charcoal_fire_gives_metal(self):
        w, i = campfire(charcoal=4)
        ore = it.stone(w, False, ore=True)
        coal = it.make_item(w, "charcoal", comp={"ember": 0.3})
        mix = it.combined(w, ore, coal)
        w.add_item(i, mix)
        for _ in range(80):
            burn(w, 1)
            if not any(x["lit"] > 0 and x is not mix for x in w.items[i]):
                c = it.make_item(w, "charcoal", comp={"ember": 0.2})
                c["was_burnable"] = True
                c["heat"] = 900
                w.add_item(i, c)
        self.assertGreater(mix["comp"].get("metal", 0), 0.02)

    def test_ore_alone_in_fire_gives_no_metal(self):
        w, i = campfire(charcoal=4)
        ore = it.stone(w, False, ore=True)
        w.add_item(i, ore)
        burn(w, 80)
        self.assertEqual(ore["comp"].get("metal", 0), 0)

    def test_heat_breaks_down_fruit_poison(self):
        w = World(2, 5, 5)
        fruit = it.fruit(w, True, 0.3)
        for _ in range(30):
            chemistry.step(w, fruit, 15.0, fire=300.0)
            fruit["heat"] = min(fruit["heat"], 200)      # gently, not burning
        self.assertEqual(fruit["poison"], 0)


if __name__ == "__main__":
    unittest.main()


class ReedTests(unittest.TestCase):
    """Reeds (Nov 23): each step is reachable by general world rules alone."""

    def _world(self):
        from sim import engine
        return engine.new_world(5, 48, "learning")

    def test_reeds_grow_only_by_fresh_water(self):
        from sim.world import REED
        w = self._world()
        reeds = [i for i in range(len(w.plant)) if w.plant[i] == REED]
        self.assertTrue(reeds)
        self.assertTrue(all(w.by_fresh_water(i) for i in reeds))

    def _bot_with(self, w, a, b):
        bot = w.bots[0]
        bot.hands = [a, b]
        return bot

    def test_pounding_twisting_and_wearing(self):
        from sim import items
        from sim.bots import apply_action
        w = self._world()
        stone = items.stone(w, False)
        fibres = []
        for _ in range(4):
            reed = items.reed(w, 1.0)
            bot = self._bot_with(w, stone, reed)
            for _ in range(40):                       # pound it until the strands come loose
                apply_action(w, bot, ("hit", 0, 1))
                if reed.get("split"):
                    break
            self.assertEqual(reed["kind"], "fibre")
            fibres.append(reed)
        bot = self._bot_with(w, fibres[0], fibres[1])
        apply_action(w, bot, ("combine",))
        cord = bot.hands[0]
        self.assertEqual(cord["kind"], "cord")
        bot.hands = [cord, fibres[2]]
        apply_action(w, bot, ("combine",))
        bot.hands = [bot.hands[0], fibres[3]]
        apply_action(w, bot, ("combine",))
        cloth = bot.hands[0]
        self.assertEqual(cloth["kind"], "cloth")
        self.assertTrue(any("the first cloth" in e["text"] for e in w.history))

    def test_worn_cloth_keeps_more_warmth_than_a_grass_bundle(self):
        from sim import items
        from sim.bots import update_body
        w = self._world()
        w.tick = 3 * 30 * 96 + 2 * 4                 # a winter night
        cloth = items.reed(w, 1.0)
        cloth.update(split=1, woven=4, kind="cloth")
        losses = []
        for worn in (None, items.grass_bundle(w, 1.0), cloth):
            bot = w.bots[0]
            bot.worn, bot.warmth, bot.alive = worn, 0.8, True
            update_body(w, bot, "rest")
            losses.append(0.8 - bot.warmth)
        self.assertGreater(losses[0], losses[1])
        self.assertGreater(losses[1], losses[2])

    def test_wet_reeds_pounded_together_dry_into_a_sheet(self):
        from sim import items
        from sim.bots import apply_action
        w = self._world()
        a, b = items.reed(w, 0.0), items.reed(w, 0.0)    # fresh green, wet stems
        bot = self._bot_with(w, a, b)
        apply_action(w, bot, ("combine",))
        layer = bot.hands[0]
        bot.hands[1] = items.stone(w, False)
        for _ in range(40):
            apply_action(w, bot, ("hit", 1, 0))
            if layer.get("pressed"):
                break
        self.assertEqual(layer["kind"], "pressed reeds")
        w.weather = "clear"
        i = w.idx(bot.x, bot.y)
        bot.hands[0] = None
        w.add_item(i, layer)
        for t in range(24 * 40):
            w.tick = t
            w._items()
            if layer["kind"] == "sheet":
                break
        self.assertEqual(layer["kind"], "sheet")


class SeedTests(unittest.TestCase):
    """Plant biology (Nov 23): seeds in fruit, and what a seed needs to sprout."""

    def _world(self, season):
        from sim import engine
        from sim.world import DAYS_PER_SEASON, TICKS_PER_DAY
        w = engine.new_world(5, 48, "learning")
        w.tick = season * DAYS_PER_SEASON * TICKS_PER_DAY + TICKS_PER_DAY // 2   # noon
        w.weather = "clear"
        return w

    def _soil_tile(self, w):
        from sim.world import SOIL, NO_PLANT
        return next(i for i in range(len(w.ground)) if w.ground[i] == SOIL
                    and w.plant[i] == NO_PLANT and w.height[i] < 0.4)

    def _days(self, w, n):
        import random
        for _ in range(n):
            w._seeds(random.Random(len(w.seeds) + n))

    def test_rotted_fruit_leaves_its_seed(self):
        from sim import items
        w = self._world(0)
        i = self._soil_tile(w)
        f = items.fruit(w, True, 0.3)
        f["age"] = 10 * items.ROT_TICKS
        w.add_item(i, f)
        w._items()
        self.assertNotIn(f, w.items.get(i, []))
        self.assertEqual(w.seeds[i][:2], [2, True])          # a bush seed, poisonous kind

    def test_a_seed_needs_moisture_warmth_and_room(self):
        from sim.world import BUSH
        for season, moist, expect in ((1, True, True), (1, False, False), (3, True, False)):
            w = self._world(season)
            i = self._soil_tile(w)
            w.dry[i] = 0.1 if moist else 0.9
            w.seeds[i] = [BUSH, True, 0]
            self._days(w, 20)
            self.assertEqual(w.plant[i] == BUSH, expect, (season, moist))
            if expect:
                self.assertTrue(w.poison[i])                  # same kind as its parent
                self.assertEqual(w.fruit[i], 0)

    def test_a_seed_that_waits_too_long_dies(self):
        from sim.world import BUSH, SEED_WAIT_DAYS
        w = self._world(1)
        i = self._soil_tile(w)
        w.dry[i] = 0.9
        w.seeds[i] = [BUSH, False, 0]
        self._days(w, SEED_WAIT_DAYS + 2)
        self.assertNotIn(i, w.seeds)


class ReedFireTests(unittest.TestCase):
    def test_a_reed_patch_can_burn(self):
        from sim import engine
        from sim.world import REED
        w = engine.new_world(5, 48, "learning")
        i = next(i for i in range(len(w.plant)) if w.plant[i] == REED)
        w.dry[i] = 1.0
        w.growth[i] = 1.0
        self.assertTrue(w.ignite(i))


class SlowMemoryTests(unittest.TestCase):
    def test_coming_back_teaches_him_how_a_spot_changes(self):
        from sim import slowmodel as sm
        m = sm.SlowModel()
        def obs(fruit_here, day):
            reach = [{"type": "ground", "dx": 0, "dy": 0, "f": [0.4, 0.3, 0.2, 0.0, 0.8]}]
            if fruit_here:
                reach.append({"type": "item", "dx": 0, "dy": 0,
                              "f": [0.0, 0.0, 0.1, 0.0, 0.1, 0.05, 0.3, 0, 15]})
            return {"reach": reach, "pos": [3, 4], "felt_temp": 15.0}
        for n in range(300):            # every time: fruit left here is gone 20 days later
            t0 = n * 10_000
            m.notice(obs(True, 0), t0, 96)
            m.notice(obs(False, 20), t0 + 20 * 96, 96)
            m.spots.clear()
        x = sm.inputs(sm.spot_look(obs(True, 0)), 20, sm.warmth_of(15), sm.warmth_of(15))
        self.assertLess(m.predict(x)[sm.CHANGES.index("things")], 0.2)
        self.assertGreater(m.checks, 250)

    def test_biology_exam_runs_and_reads_only(self):
        from sim import engine, bioexams
        w = engine.new_world(5, 48, "neural")
        engine.step(w)
        before = [list(r) for r in w.bots[0].brain.slow.w]
        r = bioexams.take_exam(w, w.bots[0])
        self.assertEqual(len(r["rows"]), len(bioexams.QUESTIONS) - len(bioexams.WINTER_QUESTIONS))   # winter off
        self.assertEqual(before, w.bots[0].brain.slow.w)      # never trained by the exam
        rows = {x["test"]: x["real"] for x in r["rows"]}
        self.assertEqual(rows["fruit_wet_soil_winter"], 0.0)   # seeds wait in winter
        self.assertGreater(rows["fruit_wet_soil_spring"], 0.5)


class WinterPhysicsTests(unittest.TestCase):
    """Winter physics (Nov 24): ice and snow by general rules (switched on for these tests)."""

    def setUp(self):
        from sim import world
        self._was = world.WINTER_PHYSICS
        world.WINTER_PHYSICS = True

    def tearDown(self):
        from sim import world
        world.WINTER_PHYSICS = self._was

    def _world(self):
        from sim import engine
        from sim.world import DAYS_PER_SEASON, TICKS_PER_DAY
        w = engine.new_world(5, 48, "learning")
        w.tick = 3 * DAYS_PER_SEASON * TICKS_PER_DAY + 2 * TICKS_PER_DAY // 24   # winter night
        return w

    def test_fresh_water_freezes_before_the_sea(self):
        from sim.world import LAKE, OCEAN
        w = self._world()
        lake = next(i for i, g in enumerate(w.ground) if g == LAKE)
        sea = next(i for i, g in enumerate(w.ground) if g == OCEAN)
        w.weather = "clear"
        for _ in range(4):
            w._freeze(lake, False)
            w._freeze(sea, False)
        self.assertGreater(w.ice.get(lake, 0), w.ice.get(sea, 0))   # salt water freezes later
        for _ in range(30):
            w._freeze(lake, False)
        self.assertGreater(w.ice[lake], 0.6)
        self.assertTrue(w.walkable(lake))                    # thick ice holds

    def test_cannot_drink_through_ice_but_can_break_it(self):
        from sim import items
        from sim.bots import apply_action, reach
        from sim.world import LAKE
        w = self._world()
        bot = w.bots[0]
        j = w.idx(bot.x + 1, bot.y)
        w.ground[j] = LAKE
        w.ice[j] = 1.0
        t = [(r[0], r[1]) for r in reach(w, bot)].index(("water", j)) + 2
        bot.thirst = 0.4
        apply_action(w, bot, ("eat", t))
        self.assertAlmostEqual(bot.thirst, 0.4)              # hard and cold: no drink
        stone = items.stone(w, False)
        stone["hard"] = 0.9
        bot.hands = [stone, None]
        for _ in range(30):
            apply_action(w, bot, ("hit", 0, t))
            if j not in w.ice:
                break
        self.assertNotIn(j, w.ice)                           # a hole
        self.assertTrue(any(x["kind"] == "ice" for x in w.items.get(w.idx(bot.x, bot.y), [])))
        t = [(r[0], r[1]) for r in reach(w, bot)].index(("water", j)) + 2
        apply_action(w, bot, ("eat", t))
        self.assertGreater(bot.thirst, 0.4)                  # now he can drink

    def test_snow_piles_up_in_the_cold_and_melts_in_warmth(self):
        from sim.world import SOIL, DAYS_PER_SEASON, TICKS_PER_DAY
        w = self._world()
        i = next(i for i, g in enumerate(w.ground) if g == SOIL and w.height[i] < 0.4)
        w.weather = "rain"
        for _ in range(10):
            w._freeze(i, True)
        self.assertGreater(w.snow.get(i, 0), 0.5)
        w.tick = 1 * DAYS_PER_SEASON * TICKS_PER_DAY + 14 * TICKS_PER_DAY // 24   # summer noon
        w.weather = "clear"
        for _ in range(60):
            w._freeze(i, False)
        self.assertNotIn(i, w.snow)


class FrostWeatheringTests(unittest.TestCase):
    def test_frost_breaks_stones_that_roll_downhill(self):
        from sim import engine
        from sim.world import ROCK
        w = engine.new_world(11, 96, "learning")
        rock = max((i for i, g in enumerate(w.ground) if g == ROCK), key=lambda i: w.height[i])
        for _ in range(20):
            w._frost_break(rock)
        self.assertGreaterEqual(w.frost_stones, 1)
        lying = [i for i, v in w.items.items() for x in v if x["kind"] == "stone"]
        self.assertTrue(any(w.height[i] < w.height[rock] for i in lying))   # some rolled down
