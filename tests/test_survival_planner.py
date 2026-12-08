"""Tests for experience-only Brain v2 SURVIVAL_PLANNER (default False)."""
import ast
from pathlib import Path
import random
import unittest
from unittest.mock import patch

from sim import animals, bots, engine, items, learning, survival_planner, world as world_mod
from sim.brains import make_brain


class SurvivalPlannerTests(unittest.TestCase):
    def test_planner_module_imports_zero_private_world_internals(self):
        src = (Path(__file__).resolve().parents[1] / "sim" / "survival_planner.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    imports.add(f"{node.module or ''}.{alias.name}")
        forbidden = {"world", "bots", "items", "chemistry", "animals", "training", "books"}
        mod_names = {name.lstrip(".").split(".")[0] for name in imports}
        self.assertFalse(mod_names & forbidden, f"Unexpected imports: {imports}")
        for bad_attr in ("_hidden", "_stock", "poison", "flint", "chem_firsts"):
            self.assertNotIn(bad_attr, src)

    def test_default_flag_is_false_and_bit_identical_to_baseline_when_off(self):
        self.assertFalse(learning.SURVIVAL_PLANNER)
        w1 = engine.new_world(11, size=24, brain="neural")
        w2 = engine.new_world(11, size=24, brain="neural")
        for _ in range(150):
            engine.step(w1)
            engine.step(w2)
        adam = next(b for b in w1.bots if b.is_main)
        self.assertIsNone(adam.brain.planner)
        self.assertEqual(w1.to_dict(), w2.to_dict())

    def test_legacy_save_compatibility_and_planner_serialization_roundtrip(self):
        # Legacy world fixture (created with SURVIVAL_PLANNER=False, no 'planner' key) loads cleanly with planner=None.
        w_seed = engine.new_world(9, size=16, brain="neural")
        for _ in range(10):
            engine.step(w_seed)
        legacy_dict = w_seed.to_dict()
        for b in legacy_dict["bots"]:
            if isinstance(b.get("brain_state"), dict):
                b["brain_state"].pop("planner", None)
        w_legacy = world_mod.World.from_dict(legacy_dict)
        adam_legacy = next(b for b in w_legacy.bots if b.is_main)
        br_legacy = make_brain(adam_legacy)
        self.assertIsNone(br_legacy.planner)
        self.assertNotIn("planner", br_legacy.to_dict())
        save_path = Path("saves/world.json.gz")
        if save_path.exists():
            w_live = engine.load(str(save_path))
            adam_live = next(b for b in w_live.bots if b.is_main)
            br_live = make_brain(adam_live)
            self.assertIsNone(br_live.planner)
            self.assertNotIn("planner", br_live.to_dict())

        # With SURVIVAL_PLANNER=True, planner state serializes and restores cleanly.
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(13, size=24, brain="neural")
            for _ in range(40):
                engine.step(w)
            adam = next(b for b in w.bots if b.is_main)
            self.assertIsNotNone(adam.brain.planner)
            saved = w.to_dict()
            w_restored = world_mod.World.from_dict(saved)
            adam_restored = next(b for b in w_restored.bots if b.is_main)
            br_restored = make_brain(adam_restored)
            self.assertIsNotNone(br_restored.planner)
            self.assertEqual(br_restored.planner.to_dict(), adam.brain.planner.to_dict())

    def test_avoids_learned_sick_water_and_fire_tiles_and_makes_purposeful_fire(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(7, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(4, 12):
                for x in range(4, 12):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.GRASS
                    w.dry[w.idx(x, y)] = 0.9
            adam.x, adam.y = 8, 8
            # Place ocean next to Adam on (7, 8) and fresh lake at (9, 8).
            w.ground[w.idx(7, 8)] = world_mod.OCEAN
            w.ground[w.idx(9, 8)] = world_mod.LAKE
            # Learn salt water is sickening after one drink experience.
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            before_obs = bots.observe(w, adam)
            p.observe_state(before_obs)
            salt_r = next(r for r in before_obs["reach"] if r["type"] == "water" and r["dx"] == -1)
            y_sick = [0.0] * len(learning.wm.OUTCOMES)
            y_sick[learning.wm.OUTCOMES.index("sick")] = 1.0
            y_sick[learning.wm.BINARY + 1] = -0.1
            p.observe_feedback(adam.brain, before_obs, ("eat", 2), ("water", salt_r["f"]), None, before_obs, y_sick)
            # Thirsty Adam must choose fresh lake, never ocean.
            adam.thirst = 0.3
            thirsty_obs = bots.observe(w, adam)
            cands = adam.brain._candidates(thirsty_obs, random.Random(1))
            totals = [0.0] * len(cands)
            choice_idx = p.choose_action(adam.brain, thirsty_obs, cands, totals, len(cands), random.Random(1))
            self.assertIsNotNone(choice_idx)
            chosen_tgt = cands[choice_idx][3]
            self.assertEqual(chosen_tgt[0], "water")
            self.assertLess(chosen_tgt[1][1], 0.2)  # lake has waves==0.0

            # Cold Adam with two spark stones (flint hues slightly varied) strikes stones & creates fire skill.
            adam.thirst = 0.9
            adam.warmth = 0.4
            s1 = items.stone(w, flint=True)
            s2 = items.stone(w, flint=True)
            s2["hue"] = 0.24
            adam.hands = [s1, s2]
            adam.brain._remember_fire_look([s1["hard"], s1["sharp"], s1["burn"], s1["dry"], s1["length"], s1["weight"], s1["hue"]])
            # Run steps until fire skill is created and used on purpose.
            for _ in range(30):
                engine.step(w)
                if adam.brain.fire_on_purpose >= 1:
                    break
            self.assertTrue(w.fires or adam.brain.fire_on_purpose >= 1 or any(
                sk.get("outcome") in ("fire", "flash") for sk in adam.brain.skills.values()
            ))
            # Whenever standing on a burning tile, planner chooses a move off fire.
            if w.fires:
                fx, fy = w.xy(next(iter(w.fires)))
                adam.x, adam.y = fx, fy
                obs_fire = bots.observe(w, adam)
                fcands = adam.brain._candidates(obs_fire, random.Random(2))
                fidx = p.choose_action(adam.brain, obs_fire, fcands, [0.0] * len(fcands), len(fcands), random.Random(2))
                self.assertIsNotNone(fidx)
                self.assertEqual(fcands[fidx][0][0], "move")

    def test_evicts_ocean_spots_and_explores_inland_when_thirsty(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(9, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
            adam.x, adam.y = 8, 8
            w.ground[w.idx(7, 8)] = world_mod.OCEAN
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            # Pre-seed stale ocean tile into planner water_spots and legacy brain.places[1].
            p.water_spots.append([7, 8])
            adam.brain.places[1].append([7, 8])
            obs0 = bots.observe(w, adam)
            salt_r = next(r for r in obs0["reach"] if r["type"] == "water" and r["dx"] == -1)
            y_sick = [0.0] * len(learning.wm.OUTCOMES)
            y_sick[learning.wm.OUTCOMES.index("sick")] = 1.0
            y_sick[learning.wm.BINARY + 1] = -0.1
            p.observe_feedback(adam.brain, obs0, ("eat", 2), ("water", salt_r["f"]), None, obs0, y_sick)

            adam.thirst = 0.35
            obs1 = bots.observe(w, adam)
            cands = adam.brain._candidates(obs1, random.Random(3))
            idx = p.choose_action(adam.brain, obs1, cands, [0.0] * len(cands), len(cands), random.Random(3))
            self.assertIsNotNone(idx)
            # Must move inland away from ocean, NOT eat ocean water and NOT stall in place.
            self.assertEqual(cands[idx][0][0], "move")
            self.assertNotIn([7, 8], p.water_spots)
            self.assertIn([7, 8], p.bad_water_spots)

    def test_energy_rest_hysteresis_and_active_winter_clothing(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(12, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.GRASS
            adam.x, adam.y = 8, 8
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            # When energy drops below 0.24, rests instead of walking to distant water/food.
            p.water_spots.append([2, 2])
            adam.thirst = 0.45
            adam.hunger = 0.8
            adam.energy = 0.20
            obs_tired = bots.observe(w, adam)
            cands = adam.brain._candidates(obs_tired, random.Random(4))
            idx = p.choose_action(adam.brain, obs_tired, cands, [0.0] * len(cands), len(cands), random.Random(4))
            self.assertIsNotNone(idx)
            self.assertEqual(cands[idx][0], ("rest",))
            self.assertTrue(p._resting)

            # Hysteresis stays active until >= 0.65 (and resets at >= 0.78).
            adam.energy = 0.50
            obs_mid = bots.observe(w, adam)
            cands_mid = adam.brain._candidates(obs_mid, random.Random(4))
            idx_mid = p.choose_action(adam.brain, obs_mid, cands_mid, [0.0] * len(cands_mid), len(cands_mid), random.Random(4))
            self.assertIsNotNone(idx_mid)
            self.assertEqual(cands_mid[idx_mid][0], ("rest",))

            # Cold Adam with worn=None grabs nearby dry soft grass bundle then wears it.
            adam.energy = 0.90
            adam.thirst = 0.90
            adam.warmth = 0.45
            adam.hands = [None, None]
            adam.worn = None
            bundle = items.grass_bundle(w, 1.0)
            w.add_item(w.idx(8, 8), bundle)
            obs_cold = bots.observe(w, adam)
            cands_cold = adam.brain._candidates(obs_cold, random.Random(5))
            idx_grab = p.choose_action(adam.brain, obs_cold, cands_cold, [0.0] * len(cands_cold), len(cands_cold), random.Random(5))
            self.assertIsNotNone(idx_grab)
            self.assertEqual(cands_cold[idx_grab][0][0], "grab")

            adam.hands = [bundle, None]
            obs_hold = bots.observe(w, adam)
            cands_hold = adam.brain._candidates(obs_hold, random.Random(6))
            idx_wear = p.choose_action(adam.brain, obs_hold, cands_hold, [0.0] * len(cands_hold), len(cands_hold), random.Random(6))
            self.assertIsNotNone(idx_wear)
            self.assertEqual(cands_hold[idx_wear][0], ("wear", 0))

    def test_evicts_empty_bare_rock_spots_blacklists_inedible_and_caps_plan_yield(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(15, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.ROCK
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
            adam.x, adam.y = 8, 8
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            # 1. Empty bare rock tile (8, 8) is omitted from obs["reach"], yet 9-tile eviction drops it.
            p.wear_spots.append([8, 8])
            p.fuel_spots.append([8, 8])
            obs_rock = bots.observe(w, adam)
            p.observe_state(obs_rock)
            self.assertNotIn([8, 8], p.wear_spots)
            self.assertNotIn([8, 8], p.fuel_spots)

            # 2. Zero-nutrition item (reed, hard=0.15 < 0.3, food=0) eaten once gets blacklisted in inedible_looks.
            reed = items.reed(w, 1.0)
            w.add_item(w.idx(8, 8), reed)
            obs_ash = bots.observe(w, adam)
            ash_cand = next(r for r in obs_ash["reach"] if r["type"] == "item")
            y_zero = [0.0] * len(learning.wm.OUTCOMES)
            p.observe_feedback(adam.brain, obs_ash, ("eat", 0), ("item", ash_cand["f"]), None, obs_ash, y_zero)
            adam.hunger = 0.25
            obs_hungry = bots.observe(w, adam)
            cands_h = adam.brain._candidates(obs_hungry, random.Random(7))
            self.assertIsNone(p._pick_food_in_reach(obs_hungry, cands_h))

            # 3. Capped brain.plan yield when no fuel is in reach avoids winter lockout.
            w.items[w.idx(8, 8)].clear()
            adam.hunger = 0.90
            adam.warmth = 0.35
            adam.brain.plan = [{"act": "hit"}]
            adam.brain.plan_key = "fake_fire"
            adam.brain.skills["fake_fire"] = {"outcome": "fire", "recipe": [{"act": "hit"}]}
            cands_w = adam.brain._candidates(bots.observe(w, adam), random.Random(8))
            ch_w = p.choose_action(adam.brain, bots.observe(w, adam), cands_w, [0.0] * len(cands_w), len(cands_w), random.Random(8))
            self.assertIsNotNone(ch_w)
            self.assertEqual(cands_w[ch_w][0][0], "move")

    def test_grabs_second_stone_harvests_tree_for_fire_crit_rest_and_mild_night_yield(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(17, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
            adam.x, adam.y = 8, 8
            p = adam.brain.planner = survival_planner.SurvivalPlanner()

            # (a) Grabs 2nd spark stone into hand before striking when holding 1 stone + dry grass.
            w.plant[w.idx(8, 8)] = world_mod.GRASS
            w.dry[w.idx(8, 8)] = 0.9
            s1 = items.stone(w, flint=True)
            s2 = items.stone(w, flint=True)
            adam.hands = [s1, None]
            adam.brain._remember_fire_look([s1["hard"], s1["sharp"], s1["burn"], s1["dry"], s1["length"], s1["weight"], s1["hue"]])
            w.add_item(w.idx(8, 8), s2)
            adam.warmth = 0.45
            obs_s = bots.observe(w, adam)
            cands_s = adam.brain._candidates(obs_s, random.Random(9))
            idx_s = p.choose_action(adam.brain, obs_s, cands_s, [0.0] * len(cands_s), len(cands_s), random.Random(9))
            self.assertIsNotNone(idx_s)
            self.assertEqual(cands_s[idx_s][0][0], "grab")

            # (b) Harvests stick from adjacent tree to feed a low fire (< 0.85).
            w.items[w.idx(8, 8)].clear()
            w.plant[w.idx(8, 8)] = world_mod.NO_PLANT
            w.fires[w.idx(7, 8)] = 0.4
            w.plant[w.idx(9, 8)] = world_mod.TREE
            w.growth[w.idx(9, 8)] = 1.0
            adam.hands = [None, None]
            obs_t = bots.observe(w, adam)
            cands_t = adam.brain._candidates(obs_t, random.Random(10))
            idx_t = p.choose_action(adam.brain, obs_t, cands_t, [0.0] * len(cands_t), len(cands_t), random.Random(10))
            self.assertIsNotNone(idx_t)
            self.assertEqual(cands_t[idx_t][0][0], "grab")
            self.assertEqual(cands_t[idx_t][3][0], "plant")

            # (c) _crit_rest holds until energy >= 0.48 even while warmth is low (< 0.24).
            w.fires.clear()
            w.plant[w.idx(9, 8)] = world_mod.NO_PLANT
            adam.warmth = 0.15
            adam.energy = 0.20
            obs_cr = bots.observe(w, adam)
            cands_cr = adam.brain._candidates(obs_cr, random.Random(11))
            idx_cr = p.choose_action(adam.brain, obs_cr, cands_cr, [0.0] * len(cands_cr), len(cands_cr), random.Random(11))
            self.assertIsNotNone(idx_cr)
            self.assertEqual(cands_cr[idx_cr][0], ("rest",))
            self.assertTrue(p._crit_rest)
            adam.energy = 0.40
            obs_cr2 = bots.observe(w, adam)
            cands_cr2 = adam.brain._candidates(obs_cr2, random.Random(11))
            idx_cr2 = p.choose_action(adam.brain, obs_cr2, cands_cr2, [0.0] * len(cands_cr2), len(cands_cr2), random.Random(11))
            self.assertIsNotNone(idx_cr2)
            self.assertEqual(cands_cr2[idx_cr2][0], ("rest",))

            # (d) Mild 8C night with warmth=0.85 yields None cleanly to LearningBrain.
            p._crit_rest = False
            p._resting = False
            adam.warmth = 0.85
            adam.energy = 0.90
            adam.hunger = 0.90
            adam.thirst = 0.90
            adam.brain.fire_on_purpose = 15
            obs_m = bots.observe(w, adam)
            obs_m["felt_temp"] = 8.0
            cands_m = adam.brain._candidates(obs_m, random.Random(12))
            idx_m = p.choose_action(adam.brain, obs_m, cands_m, [0.0] * len(cands_m), len(cands_m), random.Random(12))
            self.assertIsNone(idx_m)

    def test_rejects_dud_stones_after_ten_zero_flash_hits(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(19, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.GRASS
                    w.dry[w.idx(x, y)] = 0.9
            adam.x, adam.y = 8, 8
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            d1 = items.stone(w, flint=False)
            d2 = items.stone(w, flint=False)
            d1["hue"] = 0.35
            d2["hue"] = 0.36
            adam.hands = [d1, d2]
            obs0 = bots.observe(w, adam)
            f1 = bots.it.visible(d1)
            f2 = bots.it.visible(d2)
            y_none = [0.0] * len(learning.wm.OUTCOMES)
            for _ in range(10):
                p.observe_feedback(adam.brain, obs0, ("hit", 0, 1), ("hand", f2), f1, obs0, y_none)
            self.assertIn(0.35, p.dud_stone_hues)
            self.assertFalse(survival_planner._is_fire_stone(f1, adam.brain.fire_looks, p.good_stone_hues, p.dud_stone_hues))
            self.assertFalse(survival_planner._is_fire_stone(f2, adam.brain.fire_looks, p.good_stone_hues, p.dud_stone_hues))
            flint = items.stone(w, flint=True)
            flint_f = bots.it.visible(flint)
            self.assertTrue(survival_planner._is_fire_stone(flint_f, adam.brain.fire_looks, p.good_stone_hues, p.dud_stone_hues))

            # Cold Adam holding two dud stones drops one to free a hand instead of forever striking duds.
            adam.warmth = 0.35
            obs_cold = bots.observe(w, adam)
            cands = adam.brain._candidates(obs_cold, random.Random(13))
            idx = p.choose_action(adam.brain, obs_cold, cands, [0.0] * len(cands), len(cands), random.Random(13))
            self.assertIsNotNone(idx)
            self.assertEqual(cands[idx][0][0], "drop")

            # Proven dud hue (0.02 ore) stays rejected even when good_stone_hues holds neighbor 0.08,
            # and good_stone_hues requires >= 2 flashes (immune to 1 stray ambient flash).
            ore = items.stone(w, flint=False, ore=True)
            ore_f = bots.it.visible(ore)
            y_flash = [0.0] * len(learning.wm.OUTCOMES)
            y_flash[learning.wm.OUTCOMES.index("flash")] = 1.0
            pottery = items.stone(w, flint=False)
            pottery["hue"] = 0.08
            pot_f = bots.it.visible(pottery)
            p.observe_feedback(adam.brain, obs0, ("hit", 0, 1), ("hand", pot_f), pot_f, obs0, y_flash)
            self.assertNotIn(0.08, p.good_stone_hues)
            self.assertFalse(survival_planner._is_fire_stone(ore_f, adam.brain.fire_looks, [0.08], [0.02]))
            p.observe_feedback(adam.brain, obs0, ("hit", 0, 1), ("hand", flint_f), flint_f, obs0, y_flash)
            p.observe_feedback(adam.brain, obs0, ("hit", 0, 1), ("hand", flint_f), flint_f, obs0, y_flash)
            self.assertIn(round(flint["hue"], 2), p.good_stone_hues)

    def test_ortho_fire_step_and_winter_hollow_digging_and_recording(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(23, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
            # Fire at (8, 8), Adam diagonally adjacent at (9, 9).
            w.fires[w.idx(8, 8)] = 0.85
            adam.x, adam.y = 9, 9
            adam.warmth = 0.45
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            obs_diag = bots.observe(w, adam)
            cands_diag = adam.brain._candidates(obs_diag, random.Random(14))
            idx_ortho = p.choose_action(adam.brain, obs_diag, cands_diag, [0.0] * len(cands_diag), len(cands_diag), random.Random(14))
            self.assertIsNotNone(idx_ortho)
            act = cands_diag[idx_ortho][0]
            self.assertEqual(act[0], "move")
            dx, dy = survival_planner.DIRS8[act[1] % 8]
            self.assertEqual(abs((adam.x + dx) - 8) + abs((adam.y + dy) - 8), 1)

            # Orthogonally beside warm strong fire (8, 9), warm & rested -> digs hollow.
            adam.x, adam.y = 8, 9
            adam.warmth = 0.70
            adam.energy = 0.80
            adam.hands = [None, None]
            obs_ort = bots.observe(w, adam)
            cands_ort = adam.brain._candidates(obs_ort, random.Random(15))
            idx_dig = p.choose_action(adam.brain, obs_ort, cands_ort, [0.0] * len(cands_ort), len(cands_ort), random.Random(15))
            self.assertIsNotNone(idx_dig)
            self.assertEqual(cands_ort[idx_dig][0][0], "grab")
            self.assertEqual(cands_ort[idx_dig][3][0], "ground")

            # Once dug >= HOLLOW_AT (f[3] >= 0.99), observe_state records [8, 9] in hollow_spots.
            w.dug[w.idx(8, 9)] = world_mod.HOLLOW_AT
            p.observe_state(bots.observe(w, adam))
            self.assertIn([8, 9], p.hollow_spots)

    def test_damp_fuel_put_teacher_heard_yield_and_two_stone_hollow_dig(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(29, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
            adam.x, adam.y = 8, 9
            w.fires[w.idx(8, 8)] = 0.60
            p = adam.brain.planner = survival_planner.SurvivalPlanner()

            # (a) Puts damp stick (dry=0.3, length=1.0) onto fire, while fruit (length=0.15) is NOT burned as fuel.
            damp_stick = items.stick(w, 0.3)
            fruit = items.fruit(w, poison=False, hue=0.5)
            self.assertTrue(survival_planner._is_burnable_fuel(bots.it.visible(damp_stick)))
            self.assertFalse(survival_planner._is_burnable_fuel(bots.it.visible(fruit)))
            adam.hands = [damp_stick, None]
            adam.warmth = 0.45
            obs_df = bots.observe(w, adam)
            cands_df = adam.brain._candidates(obs_df, random.Random(16))
            idx_df = p.choose_action(adam.brain, obs_df, cands_df, [0.0] * len(cands_df), len(cands_df), random.Random(16))
            self.assertIsNotNone(idx_df)
            self.assertEqual(survival_planner._act_name(cands_df[idx_df][0]), "put")

            # (b) Yields None to LearningBrain when obs["heard"] is non-empty and warm (>= 27.5C by fire).
            adam.warmth = 0.70
            adam.hunger = 0.80
            adam.thirst = 0.80
            adam.energy = 0.80
            obs_h = bots.observe(w, adam)
            obs_h["heard"] = [["Teacher", "fire"]]
            cands_h = adam.brain._candidates(obs_h, random.Random(17))
            self.assertIsNone(p.choose_action(adam.brain, obs_h, cands_h, [0.0] * len(cands_h), len(cands_h), random.Random(17)))

            # (c) Beside deep-winter hearth (felt_temp=18.0 < 20.0, warmth=0.92), stays and rests without dropping stones.
            w.fires[w.idx(8, 8)] = 0.90
            w.dug[w.idx(8, 9)] = world_mod.HOLLOW_AT
            s1 = items.stone(w, flint=True)
            s2 = items.stone(w, flint=True)
            adam.hands = [s1, s2]
            adam.warmth = 0.92
            adam.energy = 0.90
            adam.brain._remember_fire_look([s1["hard"], s1["sharp"], s1["burn"], s1["dry"], s1["length"], s1["weight"], s1["hue"]])
            p.good_stone_hues = [round(s1["hue"], 2)]
            obs_sh = bots.observe(w, adam)
            obs_sh["felt_temp"] = 18.0
            cands_sh = adam.brain._candidates(obs_sh, random.Random(18))
            idx_sh = p.choose_action(adam.brain, obs_sh, cands_sh, [0.0] * len(cands_sh), len(cands_sh), random.Random(18))
            self.assertIsNotNone(idx_sh)
            self.assertEqual(cands_sh[idx_sh][0], ("rest",))

    def test_wet_tree_exclusion_and_oscillation_breaker(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(31, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
            adam.x, adam.y = 8, 8
            s1 = items.stone(w, flint=True)
            s2 = items.stone(w, flint=True)
            adam.hands = [s1, s2]
            adam.warmth = 0.40
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            p.good_stone_hues = [round(s1["hue"], 2)]

            # Wet tree next to Adam at (9, 8) enters _wet_fuel_spots so he walks elsewhere instead of looping.
            w.plant[w.idx(9, 8)] = world_mod.TREE
            w.growth[w.idx(9, 8)] = 1.0
            w.dry[w.idx(9, 8)] = 0.1
            obs_wt = bots.observe(w, adam)
            cands_wt = adam.brain._candidates(obs_wt, random.Random(19))
            idx_wt = p.choose_action(adam.brain, obs_wt, cands_wt, [0.0] * len(cands_wt), len(cands_wt), random.Random(19))
            self.assertIsNotNone(idx_wt)
            self.assertIn([9, 8], p._wet_fuel_spots)

            # A <-> B oscillation triggers _is_oscillating() and chooses a non-oscillating direction.
            p._pos_history = [[7, 8], [8, 8], [7, 8], [8, 8]]
            p._recent_pos = [[7, 8], [8, 8]]
            self.assertTrue(p._is_oscillating())
            mi = p._bfs_move_idx(obs_wt, cands_wt, 5, 8, stop_dist=0)
            self.assertIsNotNone(mi)
            act = cands_wt[mi][0]
            self.assertEqual(act[0], "move")
            dx, dy = survival_planner.DIRS8[act[1] % 8]
            self.assertNotEqual([adam.x + dx, adam.y + dy], [7, 8])
            self.assertFalse(p._is_oscillating())

    def test_item_fuel_priority_and_angry_bot_dodge(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(37, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
                    w.items.pop(w.idx(x, y), None)
            adam.x, adam.y = 8, 8
            s1 = items.stone(w, flint=True)
            s2 = items.stone(w, flint=True)
            adam.hands = [s1, s2]
            adam.warmth = 0.40
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            p.good_stone_hues = [round(s1["hue"], 2)]

            # (a) Dry stick in reach enters item_fuel_spots and persists through to_dict/from_dict.
            st = items.stick(w, True)
            w.add_item(w.idx(9, 8), st)
            obs_stick = bots.observe(w, adam)
            p.observe_state(obs_stick, adam.brain.fire_looks)
            self.assertIn([9, 8], p.item_fuel_spots)
            p_restored = survival_planner.SurvivalPlanner.from_dict(p.to_dict())
            self.assertIn([9, 8], p_restored.item_fuel_spots)

            # (b) With empty fuel lists, v.get("things", 0) > 0 outranks a wet tree in obs["view"].
            w.items.pop(w.idx(9, 8), None)
            p.observe_state(bots.observe(w, adam), adam.brain.fire_looks)
            self.assertNotIn([9, 8], p.item_fuel_spots)
            w.plant[w.idx(11, 8)] = world_mod.TREE
            w.growth[w.idx(11, 8)] = 1.0
            w.dry[w.idx(11, 8)] = 0.1
            w.add_item(w.idx(5, 8), items.stick(w, True))
            obs_v = bots.observe(w, adam)
            cands_v = adam.brain._candidates(obs_v, random.Random(21))
            idx_v = p.choose_action(adam.brain, obs_v, cands_v, [0.0] * len(cands_v), len(cands_v), random.Random(21))
            self.assertIsNotNone(idx_v)
            self.assertEqual(cands_v[idx_v][0][0], "move")
            dx_v, _ = survival_planner.DIRS8[cands_v[idx_v][0][1] % 8]
            self.assertLess(dx_v, 0)

            # (c) Adjacent angry bot/animal triggers immediate step away.
            w.items.pop(w.idx(5, 8), None)
            w.plant[w.idx(11, 8)] = world_mod.NO_PLANT
            animal = animals.Animal(999, "grazer", 9, 8, {"size": 1.0, "speed": 0.5, "wary": 0.5, "hue": 0.09})
            animal.angry = 40
            w.animals.append(animal)
            animals.reindex(w)
            adam.warmth = 0.90
            obs_ang = bots.observe(w, adam)
            cands_ang = adam.brain._candidates(obs_ang, random.Random(22))
            idx_ang = p.choose_action(adam.brain, obs_ang, cands_ang, [0.0] * len(cands_ang), len(cands_ang), random.Random(22))
            self.assertIsNotNone(idx_ang)
            self.assertEqual(cands_ang[idx_ang][0][0], "move")
            dx_a, dy_a = survival_planner.DIRS8[cands_ang[idx_ang][0][1] % 8]
            self.assertGreater((adam.x + dx_a - 9) ** 2 + (adam.y + dy_a - 8) ** 2, 1)

    def test_fuel_fetch_no_bounce_pre_depart_feed_and_full_stomach_guard(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(41, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
                    w.items.pop(w.idx(x, y), None)
            p = adam.brain.planner = survival_planner.SurvivalPlanner()

            # (a) _fetching_fuel persists outside fire_in_reach so Adam reaches a tree 4 tiles away,
            #     grabs a stick, and clears _fetching_fuel once holding fuel.
            w.fires[w.idx(8, 8)] = 0.50
            w.dug[w.idx(8, 9)] = world_mod.HOLLOW_AT
            w.plant[w.idx(12, 8)] = world_mod.TREE
            w.growth[w.idx(12, 8)] = 1.0
            adam.x, adam.y = 8, 9
            adam.warmth = 0.65
            adam.energy = 0.80
            adam.hands = [None, None]
            obs1 = bots.observe(w, adam)
            obs1["felt_temp"] = 18.0
            cands1 = adam.brain._candidates(obs1, random.Random(23))
            idx1 = p.choose_action(adam.brain, obs1, cands1, [0.0] * len(cands1), len(cands1), random.Random(23))
            self.assertIsNotNone(idx1)
            self.assertTrue(p._fetching_fuel)
            self.assertEqual(cands1[idx1][0][0], "move")

            adam.x, adam.y = 10, 8  # out of fire_in_reach, still 2 tiles west of tree (12, 8)
            obs2 = bots.observe(w, adam)
            obs2["felt_temp"] = -5.0
            cands2 = adam.brain._candidates(obs2, random.Random(24))
            idx2 = p.choose_action(adam.brain, obs2, cands2, [0.0] * len(cands2), len(cands2), random.Random(24))
            self.assertIsNotNone(idx2)
            self.assertEqual(cands2[idx2][0][0], "move")
            dx2, _ = survival_planner.DIRS8[cands2[idx2][0][1] % 8]
            self.assertGreater(dx2, 0)  # moves east toward tree (12, 8), not back toward fire (8, 8)

            adam.x, adam.y = 11, 8
            obs3 = bots.observe(w, adam)
            obs3["felt_temp"] = -5.0
            cands3 = adam.brain._candidates(obs3, random.Random(25))
            idx3 = p.choose_action(adam.brain, obs3, cands3, [0.0] * len(cands3), len(cands3), random.Random(25))
            self.assertIsNotNone(idx3)
            self.assertEqual(cands3[idx3][0][0], "grab")

            adam.hands = [items.stick(w, True), None]
            obs4 = bots.observe(w, adam)
            obs4["felt_temp"] = -5.0
            cands4 = adam.brain._candidates(obs4, random.Random(26))
            idx4 = p.choose_action(adam.brain, obs4, cands4, [0.0] * len(cands4), len(cands4), random.Random(26))
            self.assertFalse(p._fetching_fuel)
            self.assertIsNotNone(idx4)
            self.assertEqual(cands4[idx4][0][0], "move")
            dx4, _ = survival_planner.DIRS8[cands4[idx4][0][1] % 8]
            self.assertLess(dx4, 0)  # now walks west back to fire with the stick

            # (b) Pre-departure feeding: puts held stick on < 0.95 winter fire before leaving to drink.
            p._fetching_fuel = False
            w.plant[w.idx(12, 8)] = world_mod.NO_PLANT
            adam.x, adam.y = 8, 9
            adam.thirst = 0.22
            obs_dep = bots.observe(w, adam)
            obs_dep["felt_temp"] = 18.0
            cands_dep = adam.brain._candidates(obs_dep, random.Random(27))
            idx_dep = p.choose_action(adam.brain, obs_dep, cands_dep, [0.0] * len(cands_dep), len(cands_dep), random.Random(27))
            self.assertIsNotNone(idx_dep)
            self.assertEqual(survival_planner._act_name(cands_dep[idx_dep][0]), "put")

            # (c) Full-stomach / full-thirst guard in _safe_move penalizes eating/drinking above 0.82.
            w.fires.clear()
            w.ground[w.idx(7, 8)] = world_mod.LAKE
            w.plant[w.idx(9, 8)] = world_mod.BUSH
            w.growth[w.idx(9, 8)] = 1.0
            w.fruit[w.idx(9, 8)] = 3
            adam.hunger = 0.90
            adam.thirst = 0.90
            obs_sat = bots.observe(w, adam)
            cands_sat = adam.brain._candidates(obs_sat, random.Random(28))
            totals_sat = [0.0] * len(cands_sat)
            p._safe_move(obs_sat, cands_sat, totals_sat)
            eat_water = [i for i, c in enumerate(cands_sat) if c[0][0] == "eat" and c[3] and c[3][0] == "water"]
            eat_fruit = [i for i, c in enumerate(cands_sat) if c[0][0] == "eat" and c[3] and c[3][0] == "plant"]
            self.assertTrue(eat_water and eat_fruit)
            self.assertLessEqual(totals_sat[eat_water[0]], -10.0)
            self.assertLessEqual(totals_sat[eat_fruit[0]], -10.0)

    def test_heatstroke_escape_hard_fire_skill_filter_and_bare_plant_guard(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(43, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
                    w.items.pop(w.idx(x, y), None)
            p = adam.brain.planner = survival_planner.SurvivalPlanner()

            # (a) Beside a hot summer fire (felt_temp=45.0, warmth=0.40), steps away instead of camping/rest.
            w.fires[w.idx(8, 8)] = 0.80
            adam.x, adam.y = 8, 9
            adam.warmth = 0.40
            adam.energy = 0.90
            obs_hot = bots.observe(w, adam)
            obs_hot["felt_temp"] = 45.0
            cands_hot = adam.brain._candidates(obs_hot, random.Random(31))
            idx_hot = p.choose_action(adam.brain, obs_hot, cands_hot, [0.0] * len(cands_hot), len(cands_hot), random.Random(31))
            self.assertIsNotNone(idx_hot)
            self.assertEqual(cands_hot[idx_hot][0][0], "move")
            dx_h, dy_h = survival_planner.DIRS8[cands_hot[idx_hot][0][1] % 8]
            self.assertGreater((adam.x + dx_h - 8) ** 2 + (adam.y + dy_h - 8) ** 2, 1)

            # (b) _fire_skill_index skips soft-target skills and selects hard-on-hard strike skill.
            w.fires.clear()
            adam.brain._skill_keys = ["soft_fire", "hard_fire"]
            adam.brain.skills["soft_fire"] = {
                "outcome": "fire",
                "recipe": [{"act": "hit", "t": ["item", False, False, 0.08], "tool": [True, False, 0.15]}],
            }
            adam.brain.skills["hard_fire"] = {
                "outcome": "fire",
                "recipe": [{"act": "hit", "t": ["hand", True, False, 0.15], "tool": [True, False, 0.15]}],
            }
            cands_sk = [
                (("move", 0), None, [], None, None),
                (("skill", 0), "skill", [], None, None),
                (("skill", 1), "skill", [], None, None),
            ]
            self.assertEqual(p._fire_skill_index(adam.brain, cands_sk, 1), 2)

            # (c) _safe_move penalizes fruitless grass eat when hunger >= 0.38, leaves fruiting bush unpenalized at 0.50.
            w.plant[w.idx(7, 8)] = world_mod.GRASS
            w.growth[w.idx(7, 8)] = 1.0
            w.fruit[w.idx(7, 8)] = 0
            w.plant[w.idx(9, 8)] = world_mod.BUSH
            w.growth[w.idx(9, 8)] = 1.0
            w.fruit[w.idx(9, 8)] = 3
            adam.hunger = 0.50
            obs_pl = bots.observe(w, adam)
            cands_pl = adam.brain._candidates(obs_pl, random.Random(32))
            totals_pl = [0.0] * len(cands_pl)
            p._safe_move(obs_pl, cands_pl, totals_pl)
            eat_grass = [i for i, c in enumerate(cands_pl) if c[0][0] == "eat" and c[3] and c[3][0] == "plant" and c[3][1][3] <= 0.0]
            eat_bush = [i for i, c in enumerate(cands_pl) if c[0][0] == "eat" and c[3] and c[3][0] == "plant" and c[3][1][3] > 0.0]
            self.assertTrue(eat_grass and eat_bush)
            self.assertLessEqual(totals_pl[eat_grass[0]], -10.0)
            self.assertEqual(totals_pl[eat_bush[0]], 0.0)

    def test_danger_bot_learning_hue_sick_matching_and_fire_word_practice(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(47, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
                    w.items.pop(w.idx(x, y), None)
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            adam.x, adam.y = 8, 8

            # (a) Sharp non-sick health drop beside non-angry predator (hue=0.02, angry=0) records danger hue & dodges it.
            wolf = animals.Animal(998, "hunter", 9, 8, {"size": 1.0, "speed": 0.5, "wary": 0.2, "hue": 0.02})
            wolf.angry = 0
            w.animals.append(wolf)
            animals.reindex(w)
            obs_b = bots.observe(w, adam)
            y_bite = [0.0] * len(learning.wm.OUTCOMES)
            y_bite[learning.wm.BINARY + 4] = -0.3
            p.observe_feedback(adam.brain, obs_b, ("rest",), None, None, obs_b, y_bite)
            self.assertIn(0.02, p.danger_bot_hues)
            p_round = survival_planner.SurvivalPlanner.from_dict(p.to_dict())
            self.assertIn(0.02, p_round.danger_bot_hues)
            cands_d = adam.brain._candidates(obs_b, random.Random(35))
            idx_d = p.choose_action(adam.brain, obs_b, cands_d, [0.0] * len(cands_d), len(cands_d), random.Random(35))
            self.assertIsNotNone(idx_d)
            self.assertEqual(cands_d[idx_d][0][0], "move")
            dx_d, dy_d = survival_planner.DIRS8[cands_d[idx_d][0][1] % 8]
            self.assertGreater((adam.x + dx_d - 9) ** 2 + (adam.y + dy_d - 8) ** 2, 1)

            # (b) Hue-tolerant _is_sick_look catches fallen fruit with aging burn & slight hue drift.
            p.sick_looks.append(["plant", 0.5, 0.22])
            rotten_fruit = items.fruit(w, poison=True, hue=0.21)
            f_vis = bots.it.visible(rotten_fruit)
            f_vis[2] = 0.9
            self.assertTrue(p._is_sick_look("item", f_vis))

            # (c) Beside a safe strong fire, selects say/ask about 'fire' and throttles repeat talks.
            w.animals.clear()
            animals.reindex(w)
            w.fires[w.idx(8, 7)] = 0.85
            adam.warmth = 0.75
            adam.hunger = 0.80
            adam.thirst = 0.80
            adam.energy = 0.80
            adam.hands = [None, None]
            adam.brain.steps = 30
            p.heated_looks = ["skip"] * 6
            p._dug_chem = [[8, 8]]
            obs_f = bots.observe(w, adam)
            obs_f["felt_temp"] = 30.0
            cands_f = adam.brain._candidates(obs_f, random.Random(36))
            idx_t = p.choose_action(adam.brain, obs_f, cands_f, [0.0] * len(cands_f), len(cands_f), random.Random(36))
            self.assertIsNotNone(idx_t)
            self.assertIn(cands_f[idx_t][0][0], ("say", "ask"))
            self.assertEqual(cands_f[idx_t][3][0], "fire")
            self.assertEqual(p._fire_talks, 1)
            self.assertEqual(p._last_fire_talk, 30)
            adam.brain.steps = 31
            self.assertIsNone(p.choose_action(adam.brain, obs_f, cands_f, [0.0] * len(cands_f), len(cands_f), random.Random(37)))

    def test_winter_nav_thresh_and_dry_backup_preservation(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(53, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
                    w.items.pop(w.idx(x, y), None)
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            w.fires[w.idx(8, 7)] = 0.85
            w.dug[w.idx(8, 8)] = world_mod.HOLLOW_AT
            adam.x, adam.y = 8, 8
            adam.warmth = 0.90
            adam.thirst = 0.40
            adam.hunger = 0.80
            adam.energy = 0.70  # < 0.78 -> rests by winter hearth instead of walking at thirst=0.40 >= 0.28
            s1 = items.stone(w, flint=True)
            dry_st = items.stick(w, True)
            adam.hands = [s1, dry_st]
            p.good_stone_hues = [round(s1["hue"], 2)]
            obs = bots.observe(w, adam)
            obs["felt_temp"] = 18.0
            cands = adam.brain._candidates(obs, random.Random(41))
            idx = p.choose_action(adam.brain, obs, cands, [0.0] * len(cands), len(cands), random.Random(41))
            self.assertIsNotNone(idx)
            # Holding dry stick with fire < 0.98 -> feeds held stick immediately via put (no drop/grab loop).
            self.assertEqual(survival_planner._act_name(cands[idx][0]), "put")

            feed_low = p._feed_fire_in_reach(obs, cands, adam.brain.fire_looks, allow_drop=False)
            self.assertIsNotNone(feed_low)
            self.assertEqual(survival_planner._act_name(cands[feed_low][0]), "put")

    def test_winter_nav_thresh_holds_hearth(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(59, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
                    w.items.pop(w.idx(x, y), None)
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            w.fires[w.idx(8, 7)] = 1.0
            w.dug[w.idx(8, 8)] = world_mod.HOLLOW_AT
            adam.x, adam.y = 8, 8
            adam.warmth = 0.90
            adam.thirst = 0.40
            adam.hunger = 0.80
            adam.energy = 0.70
            adam.hands = [None, None]
            obs = bots.observe(w, adam)
            obs["felt_temp"] = 18.0
            cands = adam.brain._candidates(obs, random.Random(42))
            idx = p.choose_action(adam.brain, obs, cands, [0.0] * len(cands), len(cands), random.Random(42))
            self.assertIsNotNone(idx)
            self.assertEqual(cands[idx][0], ("rest",))

    def test_fire_free_reed_pounding_and_dud_stone_hit_penalty(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(61, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
                    w.items.pop(w.idx(x, y), None)
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            adam.x, adam.y = 8, 8
            adam.warmth = 0.85
            adam.hunger = 0.85
            adam.thirst = 0.85
            adam.energy = 0.85
            s_flint = items.stone(w, flint=True)
            s_dud = items.stone(w, flint=False)
            s_dud["hue"] = 0.35
            p.dud_stone_hues = [0.35]

            # (a) Dud-stone hitting gets -15.0 penalty in _safe_move.
            adam.hands = [s_flint, s_dud]
            obs_dud = bots.observe(w, adam)
            cands_dud = adam.brain._candidates(obs_dud, random.Random(43))
            totals_dud = [0.0] * len(cands_dud)
            p._safe_move(obs_dud, cands_dud, totals_dud, adam.brain)
            hit_pair = [i for i, c in enumerate(cands_dud) if c[0] in (("hit", 0, 1), ("hit", 1, 0))]
            self.assertTrue(hit_pair)
            self.assertLessEqual(totals_dud[hit_pair[0]], -15.0)

            # (b) Outside fires, holding hard stone + reed immediately pounds reed toward fibre.
            rd = items.reed(w, True)
            adam.hands = [s_flint, rd]
            obs_r = bots.observe(w, adam)
            cands_r = adam.brain._candidates(obs_r, random.Random(44))
            idx_r = p.choose_action(adam.brain, obs_r, cands_r, [0.0] * len(cands_r), len(cands_r), random.Random(44))
            self.assertIsNotNone(idx_r)
            self.assertEqual(cands_r[idx_r][0], ("hit", 0, 1))

    def test_crit_rest_yields_when_starving_and_subzero_wake_prep(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(67, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
                    w.items.pop(w.idx(x, y), None)
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            adam.x, adam.y = 8, 8
            adam.warmth = 0.88
            adam.thirst = 0.70
            adam.energy = 0.08
            p._crit_rest = True

            # (a) Critical rest yields when starving (hunger < 0.15) instead of resting at hunger=0.0.
            adam.hunger = 0.10
            w.plant[w.idx(12, 8)] = world_mod.BUSH
            w.growth[w.idx(12, 8)] = 1.0
            w.fruit[w.idx(12, 8)] = 1.0
            p.food_spots = [[12, 8]]
            obs_m = bots.observe(w, adam)
            cands_m = adam.brain._candidates(obs_m, random.Random(45))
            idx_m = p.choose_action(adam.brain, obs_m, cands_m, [0.0] * len(cands_m), len(cands_m), random.Random(45))
            self.assertIsNotNone(idx_m)
            self.assertEqual(survival_planner._act_name(cands_m[idx_m][0]), "move")

            # (b) Sub-zero air triggers immediate fire prep even at post-wake warmth=0.88.
            adam.hunger = 0.70
            adam.energy = 0.80
            p._crit_rest = False
            s_flint = items.stone(w, flint=True)
            w.items[w.idx(9, 8)] = [s_flint]
            obs_w = bots.observe(w, adam)
            obs_w["felt_temp"] = -5.0
            cands_w = adam.brain._candidates(obs_w, random.Random(46))
            idx_w = p.choose_action(adam.brain, obs_w, cands_w, [0.0] * len(cands_w), len(cands_w), random.Random(46))
            self.assertIsNotNone(idx_w)
            self.assertEqual(survival_planner._act_name(cands_w[idx_w][0]), "grab")

    def test_hit_false_alarm_replay_is_flag_gated_and_reduces_overprediction(self):
        w = engine.new_world(71, size=16, brain="neural")
        adam = next(b for b in w.bots if b.is_main)
        for y in range(2, 14):
            for x in range(2, 14):
                w.ground[w.idx(x, y)] = world_mod.SOIL
                w.plant[w.idx(x, y)] = world_mod.NO_PLANT
                w.items.pop(w.idx(x, y), None)
        s_a = items.stone(w, flint=False)
        s_b = items.stone(w, flint=False)
        adam.hands = [s_a, s_b]
        before = bots.observe(w, adam)
        after = bots.observe(w, adam)
        target = ("hand", bots.it.visible(s_b))
        tool = bots.it.visible(s_a)
        x = learning.model_inputs("hit", target, tool, obs=before)
        fk = learning.wm.OUTCOMES.index("flash")
        y_flash = [0.0] * len(learning.wm.OUTCOMES)
        y_flash[fk] = 1.0

        b_off = make_brain(adam)
        b_on = make_brain(adam)
        for _ in range(6):
            b_off.model.learn("hit", x, y_flash)
            b_on.model.learn("hit", x, y_flash)
        pre_off = b_off.model.predict("hit", x)[fk]
        pre_on = b_on.model.predict("hit", x)[fk]
        self.assertGreater(pre_off, 0.5)
        self.assertAlmostEqual(pre_off, pre_on)

        calls_off, calls_on = [], []
        orig_off_learn = b_off.model.learn
        orig_on_learn = b_on.model.learn
        b_off.model.learn = lambda a, xx, yy, replay=False: (calls_off.append(replay), orig_off_learn(a, xx, yy, replay=replay))[1]
        b_on.model.learn = lambda a, xx, yy, replay=False: (calls_on.append(replay), orig_on_learn(a, xx, yy, replay=replay))[1]

        with patch.object(learning, "SURVIVAL_PLANNER", False):
            b_off._check_guess("hit", target, tool, before, after)
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            b_on._check_guess("hit", target, tool, before, after)

        self.assertEqual(calls_off, [False])
        self.assertEqual(calls_on, [False, True, True])
        post_off = b_off.model.predict("hit", x)[fk]
        post_on = b_on.model.predict("hit", x)[fk]
        self.assertLess(post_off, pre_off)
        self.assertLess(post_on, post_off)

    def test_reviewer12_p1_hot_reactant_guard_hard_tool_same_and_p2_food_safety(self):
        # 1. P1 #2: _same uses index 0 (hard?) on 3-elem tools and index 1 on 4-elem targets.
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            self.assertTrue(learning.LearningBrain._same([True, False, 0.15], [True, False, 0.24]))
            self.assertFalse(learning.LearningBrain._same([False, True, 0.15], [False, True, 0.24]))
            self.assertTrue(learning.LearningBrain._same(["hand", True, False, 0.15], ["hand", True, False, 0.24]))

        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(73, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
                    w.items.pop(w.idx(x, y), None)
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            adam.x, adam.y = 8, 8
            adam.warmth = 0.85
            adam.hunger = 0.85
            adam.thirst = 0.85
            adam.energy = 0.85
            w.fires[w.idx(8, 7)] = 0.95

            # 2. P1 #1: Burning-hot dropped clay lump (heat=280C > 60C) is NOT re-grabbed in drop<->grab loop.
            p._dug_chem = [[8, 8]]
            hot_clay = items.lump(w, "clay")
            hot_clay["heat"] = 280.0
            w.add_item(w.idx(8, 8), hot_clay)
            obs_hc = bots.observe(w, adam)
            cands_hc = adam.brain._candidates(obs_hc, random.Random(47))
            idx_hc = p._chem_by_fire_idx(adam.brain, obs_hc, cands_hc, allow_drop=True)
            self.assertIsNone(idx_hc)

            # 3. P2 #2 & #3 & #5: Known safe food eaten at hunger=0.99 does not enter inedible_looks; grass not flagged
            #    by red meat; and dry fruiting bush still enters food_spots.
            fruit = items.fruit(w, poison=False, hue=0.50)
            fruit_f = bots.it.visible(fruit)
            p.safe_food_looks = [survival_planner._look_sig("item", fruit_f)]
            adam.hunger = 0.99
            obs_full = bots.observe(w, adam)
            y_zero = [0.0] * len(learning.wm.OUTCOMES)
            p.observe_feedback(adam.brain, obs_full, ("eat", 0), ("item", fruit_f), None, obs_full, y_zero)
            self.assertNotIn(survival_planner._look_sig("item", fruit_f), p.inedible_looks)
            self.assertIn(survival_planner._look_sig("item", fruit_f), p.safe_food_looks)

            p.sick_looks = [["item", 0.1, 0.0, 0.98]]
            w.plant[w.idx(9, 8)] = world_mod.GRASS
            w.growth[w.idx(9, 8)] = 1.0
            w.dry[w.idx(9, 8)] = 0.9
            w.plant[w.idx(7, 8)] = world_mod.BUSH
            w.growth[w.idx(7, 8)] = 1.0
            w.dry[w.idx(7, 8)] = 0.9
            w.fruit[w.idx(7, 8)] = 1.0
            w.poison[w.idx(7, 8)] = False
            obs_b = bots.observe(w, adam)
            p.observe_state(obs_b)
            grass_r = next(r for r in obs_b["reach"] if r["type"] == "plant" and r["dx"] == 1)
            self.assertFalse(p._is_sick_look("plant", grass_r["f"]))
            self.assertIn([7, 8], p.food_spots)


    def test_n1_p1_7elem_hand_vector_and_p2_stone_hue_tolerance(self):
        brain = learning.LearningBrain()
        p = survival_planner.SurvivalPlanner()
        obs7 = {
            "pos": (5, 5), "felt_temp": -5.0, "sick": 0.0, "fear": 0.0, "worn": None,
            "needs": [0.8, 0.8, 0.8, 0.8, 0.9],
            "hands": [[0.2, 0.1, 0.8, 0.4, 0.8, 0.1, 0.1], None],
            "reach": [{"type": "fire", "dx": 1, "dy": 0, "f": [0.90]}],
            "view": [{"dx": 1, "dy": 0, "fire": 0.90}],
        }
        cands = [(("rest",), None, None, None, None)]
        p.choose_action(brain, obs7, cands, [0.0], 1, None)

        prev = learning.SURVIVAL_PLANNER
        learning.SURVIVAL_PLANNER = True
        try:
            self.assertFalse(learning.LearningBrain._same([True, False, 0.15], [True, False, 0.30]))
            self.assertFalse(learning.LearningBrain._same([True, False, 0.15], [True, False, 0.02]))
            self.assertTrue(learning.LearningBrain._same([True, False, 0.15], [True, False, 0.24]))
        finally:
            learning.SURVIVAL_PLANNER = prev

    def test_n1_p2_soil_hollow_dig_empty_water_fire_skill_and_persistence(self):
        w = engine.new_world(seed=2, size=24, brain="learning")
        adam = next(b for b in w.bots if b.is_main)
        brain = learning.LearningBrain()
        p = survival_planner.SurvivalPlanner()

        # 1. SOIL lump (burn ~0.211) is dropped and hollow dig runs BEFORE chemistry at max_fire >= 0.92.
        soil = items.lump(w, "soil")
        adam.hands[1] = soil
        sf = bots.observe(w, adam)["hands"][1]
        self.assertGreater(sf[2], 0.10)
        obs_soil = {
            "pos": (6, 6), "felt_temp": 18.0, "sick": 0.0, "fear": 0.0, "worn": [0.1, 0.1, 0.8, 0.8, 0.5, 0.1, 0.3],
            "needs": [0.85, 0.85, 0.80, 0.80, 0.95],
            "hands": [[0.8, 0.0, 0.0, 1.0, 0.3, 0.0, 0.15, 0.0, 20.0], sf],
            "reach": [
                {"type": "fire", "dx": 1, "dy": 0, "f": [0.95]},
                {"type": "ground", "dx": 0, "dy": 0, "f": [0.2, 0.3, 0.1, 0.2]},
            ],
            "view": [{"dx": 1, "dy": 0, "fire": 0.95}],
        }
        cands_soil = [
            (("drop", 1), None, None, None, None),
            (("hit", 1, 0), None, None, ("fire", [0.95]), sf),
            (("rest",), None, None, None, None),
        ]
        idx = p.choose_action(brain, obs_soil, cands_soil, [0.0, 0.0, 0.0], 3, None)
        self.assertEqual(cands_soil[idx][0], ("drop", 1))

        # 2. Transient empty shore goes to _empty_water_spots, NOT permanent bad_water_spots.
        brain.places[1] = [[6, 7]]
        obs_dry = {
            "pos": (6, 6), "felt_temp": 18.0, "sick": 0.0, "fear": 0.0, "worn": None,
            "needs": [0.8, 0.2, 0.8, 0.8, 0.9],
            "hands": [None, None], "reach": [], "view": [],
        }
        p.choose_action(brain, obs_dry, [(("move", 0), None, None, None, None)], [0.0], 1, None)
        self.assertIn([6, 7], p._empty_water_spots)
        self.assertNotIn([6, 7], p.bad_water_spots)

        # 3. _fire_skill_index rejects dud_stone_hues and unmatched recipes.
        p.dud_stone_hues = [0.35]
        brain.skills = {
            "dud_sk": {"outcome": "fire", "recipe": [{"act": "hit", "t": ["hand", True, False, 0.35], "tool": [True, False, 0.35]}]},
        }
        brain._skill_keys = ["dud_sk"]
        cands_sk = [
            (("hit", 0, 1), None, None, ("hand", [0.8, 0.0, 0.0, 1.0, 0.3, 0.0, 0.15]), [0.8, 0.0, 0.0, 1.0, 0.3, 0.0, 0.15]),
            (("skill", 0), None, None, None, None),
        ]
        self.assertIsNone(p._fire_skill_index(brain, cands_sk, 1))

        # 4. Persistence of _fire_talks, _last_fire_talk, _reed_hits, _crit_rest.
        p._fire_talks = 7
        p._last_fire_talk = 123
        p._reed_hits = 15
        p._crit_rest = True
        p2 = survival_planner.SurvivalPlanner.from_dict(p.to_dict())
        self.assertEqual(p2._fire_talks, 7)
        self.assertEqual(p2._last_fire_talk, 123)
        self.assertEqual(p2._reed_hits, 15)
        self.assertTrue(p2._crit_rest)

    def test_n1_winter_dying_hearth_preempts_rest_and_replaces_hard_worn(self):
        brain = learning.LearningBrain()
        p = survival_planner.SurvivalPlanner()
        p._resting = True
        stick_f = [0.2, 0.1, 0.8, 0.8, 0.8, 0.1, 0.1, 0.0, 20.0]
        obs_die = {
            "pos": (5, 5), "felt_temp": 18.0, "sick": 0.0, "fear": 0.0,
            "worn": [0.8, 0.0, 0.0, 1.0, 0.3, 0.0, 0.15],
            "needs": [0.6, 0.6, 0.7, 0.45, 0.9],
            "hands": [stick_f, None],
            "reach": [{"type": "fire", "dx": 1, "dy": 0, "f": [0.40]}],
            "view": [{"dx": 1, "dy": 0, "fire": 0.40}],
        }
        cands_die = [
            (("rest",), None, None, None, None),
            (("drop", 0, 1), None, None, ("fire", [0.40]), stick_f),
        ]
        idx = p.choose_action(brain, obs_die, cands_die, [0.0, 0.0], 2, None)
        self.assertEqual(cands_die[idx][0], ("drop", 0, 1))

        p._resting = False
        soft_f = [0.1, 0.1, 0.8, 0.8, 0.5, 0.1, 0.3, 0.0, 20.0]
        obs_wear = {
            "pos": (5, 5), "felt_temp": -5.0, "sick": 0.0, "fear": 0.0,
            "worn": [0.8, 0.0, 0.0, 1.0, 0.3, 0.0, 0.15],
            "needs": [0.8, 0.8, 0.4, 0.8, 0.9],
            "hands": [soft_f, None], "reach": [], "view": [],
        }
        cands_wear = [
            (("rest",), None, None, None, None),
            (("wear", 0), None, None, None, soft_f),
        ]
        idx2 = p.choose_action(brain, obs_wear, cands_wear, [0.0, 0.0], 2, None)
        self.assertEqual(cands_wear[idx2][0], ("wear", 0))



    def test_cold_wear_grab_ignores_non_wearable_dry_reed_plant(self):
        """Regression for P1: dry reed (0.7, length=1.2) is not wearable and must not trigger grab/drop thrash."""
        planner = survival_planner.SurvivalPlanner()
        brain = learning.LearningBrain()
        flint = [0.95, 0.2, 0.0, 0.0, 0.2, 0.2, 0.15, 0.0]
        reed_plant = [0.7, 0.5, 0.1, 0.0]   # dry reed plant -> produces length 1.2 item (not wearable)
        grass_plant = [0.2, 0.5, 0.1, 0.0]  # dry grass plant -> produces length 0.30 bundle (wearable)
        base_obs = {
            "pos": (10, 10),
            "needs": [0.8, 0.8, 0.30, 0.70, 0.9],
            "felt_temp": -4.0,
            "sun": 0.5,
            "rain": 0.0,
            "sick": 0.0,
            "fear": 0.0,
            "heard": [],
            "hands": [flint, None],
            "worn": None,
            "view": [],
            "reach": [{"type": "plant", "dx": 1, "dy": 0, "f": reed_plant}],
        }
        cands_reed = [
            (("grab", (1, 0), 0), None, None, ("plant", reed_plant), None),
            (("rest",), None, None, None, None),
        ]
        # Must NOT grab dry reed (length=1.2, non-wearable) for clothing even with flint in hand
        idx = planner.choose_action(brain, base_obs, cands_reed, [0.0, 0.0], 2, random.Random(0))
        self.assertNotEqual(idx, 0)

        # Dry grass plant IS grabbed for clothing when cold & unclothed
        obs_grass = dict(base_obs, reach=[{"type": "plant", "dx": 1, "dy": 0, "f": grass_plant}])
        cands_grass = [
            (("grab", (1, 0), 0), None, None, ("plant", grass_plant), None),
            (("rest",), None, None, None, None),
        ]
        self.assertEqual(planner.choose_action(brain, obs_grass, cands_grass, [0.0, 0.0], 2, random.Random(0)), 0)


    def test_no_fuel_item_tiles_marked_to_prevent_stone_circling(self):
        """Non-fuel items in reach when _has_dry_fuel_in_reach is False must be added to _no_fuel_tiles."""
        planner = survival_planner.SurvivalPlanner()
        brain = learning.LearningBrain()
        flint = [0.95, 0.2, 0.0, 0.0, 0.2, 0.2, 0.15, 0.0]
        obs = {
            "pos": (10, 10),
            "needs": [0.8, 0.8, 0.25, 0.70, 0.9],
            "felt_temp": -5.0,
            "sun": 0.5,
            "rain": 0.0,
            "sick": 0.0,
            "fear": 0.0,
            "heard": [],
            "hands": [flint, flint],
            "worn": [0.1, 0.0, 0.8, 0.9, 0.3, 0.1, 0.2, 0.0],
            "view": [{"dx": 1, "dy": 0, "things": 1.0, "plant": 0.0, "fire": 0.0, "water": 0.0, "passable": True}],
            "reach": [{"type": "item", "dx": 1, "dy": 0, "f": flint}],
        }
        cands = [
            (("move", 0), None, None, None, None),
            (("rest",), None, None, None, None),
        ]
        planner.choose_action(brain, obs, cands, [0.0, 0.0], 2, random.Random(0))
        self.assertIn([11, 10], planner._no_fuel_tiles)


    def test_soil_lump_guard_winter_heard_block_and_emergency_exhaustion_rest(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(77, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
            adam.x, adam.y = 8, 8
            p = adam.brain.planner = survival_planner.SurvivalPlanner()

            # (a) _is_soil_lump matches soil/clay/sand lumps and rejects fruit and snow.
            for kind in ("soil", "clay", "sand"):
                self.assertTrue(survival_planner._is_soil_lump(bots.it.visible(items.lump(w, kind))))
            self.assertFalse(survival_planner._is_soil_lump(bots.it.visible(items.fruit(w, poison=False, hue=0.5))))
            self.assertFalse(survival_planner._is_soil_lump(bots.it.visible(items.snow_handful(w))))

            # (b) Teacher chatter (obs["heard"]) does NOT yield in freezing winter (< 2.5C) with no fire in reach.
            adam.warmth = 0.70
            adam.hunger = 0.80
            adam.thirst = 0.80
            adam.energy = 0.80
            obs_w = bots.observe(w, adam)
            obs_w["felt_temp"] = -4.0
            obs_w["heard"] = [["Forza", "cold"]]
            cands_w = adam.brain._candidates(obs_w, random.Random(77))
            idx_w = p.choose_action(adam.brain, obs_w, cands_w, [0.0] * len(cands_w), len(cands_w), random.Random(77))
            self.assertIsNotNone(idx_w)

            # (c) Imminent exhaustion (energy < 0.08) rests even when hunger is 0.08 (< 0.15).
            adam.hunger = 0.08
            adam.thirst = 0.30
            adam.energy = 0.04
            adam.warmth = 0.50
            obs_e = bots.observe(w, adam)
            cands_e = adam.brain._candidates(obs_e, random.Random(78))
            idx_e = p.choose_action(adam.brain, obs_e, cands_e, [0.0] * len(cands_e), len(cands_e), random.Random(78))
            self.assertIsNotNone(idx_e)
            self.assertEqual(cands_e[idx_e][0], ("rest",))


    def test_warm_daylight_stone_hypothesis_testing_uses_own_model_only(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(79, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
            adam.x, adam.y = 8, 8
            s1 = items.stone(w, flint=False)
            s2 = items.stone(w, flint=False)
            adam.hands = [s1, s2]
            adam.hunger = adam.thirst = adam.warmth = adam.energy = adam.health = 0.90
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            p._pounded_reed = True
            obs = bots.observe(w, adam)
            obs["felt_temp"] = 18.0
            obs["light"] = 0.8
            cands = adam.brain._candidates(obs, random.Random(79))

            # When Adam's own model overpredicts flash (0.75) on an under-tested pair, planner tests knocking them.
            fk = learning.wm.OUTCOMES.index("flash")
            high_pred = [0.0] * len(learning.wm.OUTCOMES)
            high_pred[fk] = 0.75
            with patch.object(adam.brain.model, "predict", return_value=high_pred):
                idx = p.choose_action(adam.brain, obs, cands, [0.0] * len(cands), len(cands), random.Random(79))
            self.assertIsNotNone(idx)
            self.assertEqual(cands[idx][0][0], "hit")

            # Once Adam's own model is calibrated (flash=0.10 <= 0.25), planner yields None cleanly.
            low_pred = [0.0] * len(learning.wm.OUTCOMES)
            low_pred[fk] = 0.10
            with patch.object(adam.brain.model, "predict", return_value=low_pred):
                idx2 = p.choose_action(adam.brain, obs, cands, [0.0] * len(cands), len(cands), random.Random(79))
            self.assertIsNone(idx2)

            # _bfs_move_idx returns None cleanly (no NameError) when all moves are blocked even with >=2 stones in reach.
            w.add_item(w.idx(8, 8), items.stone(w, flint=False))
            w.add_item(w.idx(8, 8), items.stone(w, flint=False))
            adam.hands = [None, None]
            obs_blk = bots.observe(w, adam)
            p._blocked = [(8 + dx, 8 + dy) for dx, dy in survival_planner.DIRS8]
            cands_blk = adam.brain._candidates(obs_blk, random.Random(80))
            self.assertIsNone(p._bfs_move_idx(obs_blk, cands_blk, 12, 12, stop_dist=0))


    def test_winter_hearth_places_ember_item_when_no_lit_item_on_fire(self):
        with patch.object(learning, "SURVIVAL_PLANNER", True):
            w = engine.new_world(83, size=16, brain="neural")
            adam = next(b for b in w.bots if b.is_main)
            adam.brain = make_brain(adam)
            for y in range(2, 14):
                for x in range(2, 14):
                    w.ground[w.idx(x, y)] = world_mod.SOIL
                    w.plant[w.idx(x, y)] = world_mod.NO_PLANT
            adam.x, adam.y = 8, 9
            w.fires[w.idx(8, 8)] = 1.0
            st = items.stick(w, 0.9)
            adam.hands = [st, None]
            adam.warmth = 0.85
            adam.hunger = 0.85
            adam.thirst = 0.85
            adam.energy = 0.85
            p = adam.brain.planner = survival_planner.SurvivalPlanner()
            obs = bots.observe(w, adam)
            obs["felt_temp"] = 20.0  # ortho fire -> est_ambient = -5.0 < 2.5 (winter_hearth)
            cands = adam.brain._candidates(obs, random.Random(83))
            idx = p.choose_action(adam.brain, obs, cands, [0.0] * len(cands), len(cands), random.Random(83))
            self.assertIsNotNone(idx)
            self.assertEqual(survival_planner._act_name(cands[idx][0]), "put")

if __name__ == "__main__":
    unittest.main()
