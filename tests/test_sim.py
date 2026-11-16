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

    def test_runs_and_adam_eventually_dies_with_random_brain(self):
        w = engine.new_world(2)
        for _ in range(5000):
            if not engine.anyone_alive(w):
                break
            engine.step(w)
        self.assertFalse(w.bots[0].alive)
        self.assertEqual(w.history[-1]["kind"], "death")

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
