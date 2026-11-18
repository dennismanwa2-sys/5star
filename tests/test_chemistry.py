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
