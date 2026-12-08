"""Experience-only Brain v2 survival, fire, and chemistry planner (flag-gated).

Strict fair-play isolation: reads ONLY the agent's public ``obs`` dict and its own
learned memories (``places``, ``fire_looks``, ``feed_looks``, ``stone_spots``, ``skills``,
``model``). Never imports world/physics/chemistry internals or reads private state.
"""
from collections import deque
import math

from . import worldmodel as wm

DIRS8 = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
MAX_BLOCKED = 400
MAX_SPOTS = 16
MAX_BAD_SPOTS = 64
MAX_LOOKS = 24
MAX_RECENT_POS = 48


def _act_name(action):
    return "put" if action[0] == "drop" and len(action) > 2 else action[0]


def _dist(ax, ay, bx, by):
    return max(abs(ax - bx), abs(ay - by))


def _hue_dist(a, b):
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


def _is_hard_stone(f):
    return bool(f and f[0] >= 0.55 and f[2] <= 0.15)


def _is_fire_stone(f, fire_looks, good_hues=None, dud_hues=None):
    """Hard non-burnable stone matching learned spark hues while rejecting known dud hues."""
    if not _is_hard_stone(f):
        return False
    hue = round(f[6], 2)
    if dud_hues and any(_hue_dist(hue, d) <= 0.03 for d in dud_hues):
        return False
    if good_hues:
        return any(_hue_dist(hue, g) <= 0.04 for g in good_hues)
    if not fire_looks:
        return True
    valid_looks = [
        g for g in fire_looks
        if not (dud_hues and any(_hue_dist(round(g[6], 2), d) <= 0.03 for d in dud_hues))
    ]
    if not valid_looks:
        return True
    best = 0.0
    for g in valid_looks:
        dh = _hue_dist(f[6], g[6])
        sim = max(0.0, 1.0 - dh / 0.10) * max(0.0, 1.0 - abs(f[0] - g[0]) / 0.45)
        best = max(best, sim)
    return best > 0.25


def _is_dry_fuel_item(f):
    return bool(f and f[2] > 0.5 and f[3] > 0.55)


def _is_burnable_fuel(f):
    """Any burnable stick/reed/bundle excluding short fruit (f[4] < 0.25)."""
    return bool(f and f[2] > 0.5 and f[4] >= 0.25)


def _is_wearable_item(f):
    return bool(f and f[0] < 0.25 and f[3] > 0.5 and 0.2 <= f[4] < 1.05)


def _not_hot_item(f):
    return bool(f and (len(f) <= 7 or f[7] <= 0.0) and (len(f) <= 8 or f[8] <= 60.0))


def _is_soil_lump(f):
    """Dug ground lump (soil/clay/sand): short, earthy, non-stone, weight >= 0.25 (excludes fruit/snow)."""
    return bool(
        f and len(f) >= 7
        and 0.03 <= f[0] <= 0.45
        and f[2] <= 0.35
        and 0.12 <= f[4] <= 0.20
        and f[5] >= 0.25
        and f[6] <= 0.20
    )


def _look_sig(kind, f):
    """Coarse visual signature from public features only (zero hidden props)."""
    if f is None or not f:
        return None
    if kind == "water":
        waves = round(f[1], 1) if len(f) > 1 else 0.0
        return ["water", waves, round(f[0], 2)]
    if kind == "plant":
        hue = round(f[4], 2) if len(f) > 4 else 0.0
        return ["plant", round(f[0], 1), hue]
    if kind in ("item", "hand") and len(f) > 6:
        return ["item", round(f[0], 1), round(f[2], 1), round(f[6], 2)]
    return None


def _sig_matches(sig, lst):
    return bool(sig and sig in lst)


def _heat_sig(f):
    """Visual signature to track distinct objects/materials heated at a fire."""
    if not f:
        return None
    return f"{round(f[0], 1)}:{round(f[2], 1)}:{round(f[3], 1)}:{round(f[6], 2)}"


def _has_dry_fuel_in_reach(obs):
    for r in obs["reach"]:
        f = r["f"]
        if r["type"] == "item" and f and f[2] > 0.5 and f[3] > 0.6:
            return True
        if r["type"] == "plant" and f and f[2] < 0.5 and f[1] > 0:
            return True
    return False


def _has_lit_on_fire(obs, fire_in_reach):
    """True when a burning (f[7] > 0) or burnable fuel item already sits on a fire tile in reach."""
    if not fire_in_reach:
        return False
    fire_offsets = {(r["dx"], r["dy"]) for r in fire_in_reach}
    return any(
        r["type"] == "item"
        and (r["dx"], r["dy"]) in fire_offsets
        and r["f"]
        and ((len(r["f"]) > 7 and r["f"][7] > 0.0) or _is_burnable_fuel(r["f"]))
        for r in obs["reach"]
    )


class SurvivalPlanner:
    """Multi-step survival, fire, and chemistry controller built purely on public ``obs``."""

    def __init__(self):
        self.water_spots = []
        self.bad_water_spots = []
        self.food_spots = []
        self.fuel_spots = []
        self.item_fuel_spots = []
        self.tree_spots = []
        self.burnable_spots = []
        self.wear_spots = []
        self.stone_spots = []
        self.hearth_spots = []
        self.hollow_spots = []
        self.sick_looks = []
        self.inedible_looks = []
        self.safe_food_looks = []
        self.heated_looks = []
        self.heat_counts = {}
        self.good_stone_hues = []
        self.dud_stone_hues = []
        self.danger_bot_hues = []
        self.stone_pair_hits = {}
        self.recent_puts = []
        self._resting = False
        self._crit_rest = False
        self._fetching_fuel = False
        self._fire_talks = 0
        self._last_fire_talk = -999
        self._pounded_reed = False
        self._reed_hits = 0
        self._skill_yields = 0
        self._blocked = []
        self._fires = []
        self._recent_pos = []
        self._pos_history = []
        self._empty_food_spots = []
        self._empty_water_spots = []
        self._empty_stone_spots = []
        self._wet_fuel_spots = []
        self._no_fuel_tiles = []
        self._dug_chem = []
        self._strike_misses = 0

    def to_dict(self):
        return {
            "water_spots": [list(p) for p in self.water_spots],
            "bad_water_spots": [list(p) for p in self.bad_water_spots],
            "food_spots": [list(p) for p in self.food_spots],
            "fuel_spots": [list(p) for p in self.fuel_spots],
            "item_fuel_spots": [list(p) for p in self.item_fuel_spots],
            "tree_spots": [list(p) for p in self.tree_spots],
            "burnable_spots": [list(p) for p in self.burnable_spots],
            "wear_spots": [list(p) for p in self.wear_spots],
            "stone_spots": [list(p) for p in self.stone_spots],
            "hearth_spots": [list(p) for p in self.hearth_spots],
            "hollow_spots": [list(p) for p in self.hollow_spots],
            "sick_looks": [list(s) for s in self.sick_looks],
            "inedible_looks": [list(s) for s in self.inedible_looks],
            "safe_food_looks": [list(s) for s in self.safe_food_looks],
            "heated_looks": list(self.heated_looks),
            "heat_counts": dict(self.heat_counts),
            "good_stone_hues": list(self.good_stone_hues),
            "dud_stone_hues": list(self.dud_stone_hues),
            "danger_bot_hues": list(self.danger_bot_hues),
            "stone_pair_hits": {str(k): list(v) for k, v in self.stone_pair_hits.items()},
            "recent_puts": [list(p) for p in self.recent_puts],
            "resting": bool(self._resting),
            "crit_rest": bool(self._crit_rest),
            "pounded_reed": bool(self._pounded_reed),
            "fire_talks": int(self._fire_talks),
            "last_fire_talk": int(self._last_fire_talk),
            "reed_hits": int(self._reed_hits),
        }

    @classmethod
    def from_dict(cls, d):
        p = cls()
        if not d:
            return p
        p.water_spots = [list(x) for x in d.get("water_spots", [])]
        p.bad_water_spots = [list(x) for x in d.get("bad_water_spots", [])]
        p.food_spots = [list(x) for x in d.get("food_spots", [])]
        p.fuel_spots = [list(x) for x in d.get("fuel_spots", [])]
        p.item_fuel_spots = [list(x) for x in d.get("item_fuel_spots", [])]
        p.tree_spots = [list(x) for x in d.get("tree_spots", [])]
        p.burnable_spots = [list(x) for x in d.get("burnable_spots", [])]
        p.wear_spots = [list(x) for x in d.get("wear_spots", [])]
        p.stone_spots = [list(x) for x in d.get("stone_spots", [])]
        p.hearth_spots = [list(x) for x in d.get("hearth_spots", [])]
        p.hollow_spots = [list(x) for x in d.get("hollow_spots", [])]
        p.sick_looks = [list(x) for x in d.get("sick_looks", [])]
        p.inedible_looks = [list(x) for x in d.get("inedible_looks", [])]
        p.safe_food_looks = [list(x) for x in d.get("safe_food_looks", [])]
        p.heated_looks = list(d.get("heated_looks", []))
        p.heat_counts = {str(k): int(v) for k, v in d.get("heat_counts", {}).items()}
        p.good_stone_hues = [float(x) for x in d.get("good_stone_hues", [])]
        p.dud_stone_hues = [float(x) for x in d.get("dud_stone_hues", [])]
        p.danger_bot_hues = [float(x) for x in d.get("danger_bot_hues", [])]
        p.stone_pair_hits = {str(k): [int(v[0]), int(v[1])] for k, v in d.get("stone_pair_hits", {}).items() if len(v) >= 2}
        p.recent_puts = [list(x) for x in d.get("recent_puts", [])]
        p._resting = bool(d.get("resting", False))
        p._crit_rest = bool(d.get("crit_rest", False))
        p._pounded_reed = bool(d.get("pounded_reed", False))
        p._fire_talks = int(d.get("fire_talks", 0))
        p._last_fire_talk = int(d.get("last_fire_talk", -999))
        p._reed_hits = int(d.get("reed_hits", 0))
        return p

    @staticmethod
    def _add_spot(lst, pos, limit=MAX_SPOTS):
        pt = [int(pos[0]), int(pos[1])]
        if pt in lst:
            lst.remove(pt)
        lst.append(pt)
        del lst[:-limit]

    @staticmethod
    def _drop_spot(lst, pos):
        pt = [int(pos[0]), int(pos[1])]
        if pt in lst:
            lst.remove(pt)

    @staticmethod
    def _add_look(lst, sig, limit=MAX_LOOKS):
        if sig is None:
            return
        if sig in lst:
            lst.remove(sig)
        lst.append(sig)
        del lst[:-limit]

    def on_dream(self):
        self._fires.clear()
        self._resting = False
        self._crit_rest = False
        self._fetching_fuel = False
        self._last_fire_talk = -999
        self._skill_yields = 0
        self._recent_pos.clear()
        self._pos_history.clear()
        self._empty_food_spots.clear()
        self._empty_water_spots.clear()
        self._empty_stone_spots.clear()
        self._wet_fuel_spots.clear()
        self._no_fuel_tiles.clear()
        self._dug_chem.clear()
        self._strike_misses = 0

    def observe_state(self, obs, fire_looks=None):
        """Update purely local visual memories from current ``obs``."""
        looks = fire_looks or []
        px, py = obs["pos"]
        pt_now = [int(px), int(py)]
        if not self._recent_pos or self._recent_pos[-1] != pt_now:
            self._recent_pos.append(pt_now)
            del self._recent_pos[:-MAX_RECENT_POS]
        if not self._pos_history or self._pos_history[-1] != pt_now:
            self._pos_history.append(pt_now)
            del self._pos_history[:-20]
        if _has_dry_fuel_in_reach(obs):
            self._wet_fuel_spots.clear()
            self._no_fuel_tiles.clear()
        seen_fires = set()
        for v in obs["view"]:
            tx, ty = px + v["dx"], py + v["dy"]
            if v.get("fire", 0.0) > 0.5:
                seen_fires.add((tx, ty))
                self._add_spot(self.hearth_spots, (tx, ty), limit=8)
        view_coords = {(px + v["dx"], py + v["dy"]) for v in obs["view"]}
        self._fires = [tuple(p) for p in self._fires if tuple(p) not in view_coords or tuple(p) in seen_fires]
        for pt in seen_fires:
            if pt not in self._fires:
                self._fires.append(pt)
        del self._fires[:-32]

        wavy_is_sick = any(
            isinstance(s, list) and len(s) >= 2 and s[0] == "water" and s[1] >= 0.2
            for s in self.sick_looks
        )
        for r in obs["reach"]:
            f = r["f"]
            pt = [px + r["dx"], py + r["dy"]]
            if r["type"] == "item":
                if _is_dry_fuel_item(f):
                    self._add_spot(self.fuel_spots, pt)
                    self._add_spot(self.item_fuel_spots, pt, limit=24)
                if _is_burnable_fuel(f):
                    self._add_spot(self.burnable_spots, pt, limit=24)
                if _is_wearable_item(f):
                    self._add_spot(self.wear_spots, pt)
                if _is_fire_stone(f, looks, self.good_stone_hues, self.dud_stone_hues):
                    self._add_spot(self.stone_spots, pt)
                    self._drop_spot(self._empty_stone_spots, pt)
            elif r["type"] == "plant" and f and f[2] < 0.5 and f[1] > 0:
                self._add_spot(self.fuel_spots, pt)
                if f[0] >= 0.9:
                    self._add_spot(self.tree_spots, pt, limit=24)
            elif r["type"] == "plant" and f and f[0] >= 0.9:
                self._add_spot(self.tree_spots, pt, limit=24)
            if r["type"] == "plant" and f and f[3] > 0:
                if not self._is_sick_look("plant", f):
                    self._add_spot(self.food_spots, pt)
                    self._drop_spot(self._empty_food_spots, pt)
            elif r["type"] == "ground" and r["dx"] == 0 and r["dy"] == 0 and f and len(f) > 3 and f[3] >= 0.99:
                self._add_spot(self.hollow_spots, (px, py), limit=8)
            elif r["type"] == "water":
                sig = _look_sig("water", f)
                waves = f[1] if (f and len(f) > 1) else 0.0
                if _sig_matches(sig, self.sick_looks) or (wavy_is_sick and waves >= 0.2):
                    self._add_spot(self.bad_water_spots, pt, limit=MAX_BAD_SPOTS)
                    self._drop_spot(self.water_spots, pt)
                elif waves < 0.2 and pt not in self.bad_water_spots:
                    self._add_spot(self.water_spots, pt)
                    self._drop_spot(self._empty_water_spots, pt)
        # Drop visited fuel/food/wear spots across ALL 9 tiles in reach (empty bare rock/sand omits obs["reach"]).
        reach_tiles = {(px + dx, py + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        has_fuel_at = {(px + r["dx"], py + r["dy"]) for r in obs["reach"]
                       if (r["type"] == "item" and _is_dry_fuel_item(r["f"]))
                       or (r["type"] == "plant" and r["f"] and r["f"][2] < 0.5 and r["f"][1] > 0)}
        has_item_fuel_at = {(px + r["dx"], py + r["dy"]) for r in obs["reach"]
                            if r["type"] == "item" and _is_dry_fuel_item(r["f"])}
        has_burnable_at = {(px + r["dx"], py + r["dy"]) for r in obs["reach"]
                           if r["type"] == "item" and _is_burnable_fuel(r["f"])}
        has_tree_at = {(px + r["dx"], py + r["dy"]) for r in obs["reach"]
                       if r["type"] == "plant" and r["f"] and r["f"][0] >= 0.9}
        has_food_at = {(px + r["dx"], py + r["dy"]) for r in obs["reach"]
                       if r["type"] == "plant" and r["f"] and r["f"][3] > 0}
        has_wear_at = {(px + r["dx"], py + r["dy"]) for r in obs["reach"]
                       if r["type"] == "item" and _is_wearable_item(r["f"])}
        has_stone_at = {(px + r["dx"], py + r["dy"]) for r in obs["reach"]
                        if r["type"] == "item" and _is_fire_stone(r["f"], looks, self.good_stone_hues, self.dud_stone_hues)}
        self.fuel_spots = [p for p in self.fuel_spots if tuple(p) not in reach_tiles or tuple(p) in has_fuel_at]
        self.item_fuel_spots = [p for p in self.item_fuel_spots if tuple(p) not in reach_tiles or tuple(p) in has_item_fuel_at]
        self.burnable_spots = [p for p in self.burnable_spots if tuple(p) not in reach_tiles or tuple(p) in has_burnable_at]
        self.tree_spots = [p for p in self.tree_spots if tuple(p) not in reach_tiles or tuple(p) in has_tree_at]
        self.food_spots = [p for p in self.food_spots if tuple(p) not in reach_tiles or tuple(p) in has_food_at]
        self.wear_spots = [p for p in self.wear_spots if tuple(p) not in reach_tiles or tuple(p) in has_wear_at]
        self.stone_spots = [p for p in self.stone_spots if tuple(p) not in reach_tiles or tuple(p) in has_stone_at]

    def observe_feedback(self, brain, before, action, target, tool, after, y):
        """Learn from actual observed outcome ``y`` and position changes (zero truth access)."""
        if y is None:
            return
        act = _act_name(action)
        bx, by = before["pos"]
        ax, ay = after["pos"]

        # Learn blocked tiles only by bumping into them.
        if act == "move":
            dx, dy = DIRS8[action[1] % 8]
            tgt = (bx + dx, by + dy)
            if (ax, ay) == (bx, by):
                if tgt not in self._blocked:
                    self._blocked.append(tgt)
                    del self._blocked[:-MAX_BLOCKED]
            else:
                self._strike_misses = 0
                if (ax, ay) in self._blocked:
                    self._blocked.remove((ax, ay))

        # Sickness / safe food / water discrimination strictly from personal eating results.
        sick_hit = y[wm.OUTCOMES.index("sick")] > 0.5
        thirst_d = y[wm.BINARY + 1]
        hunger_d = y[wm.BINARY + 0]
        if act == "eat" and target:
            sig = _look_sig(target[0], target[1])
            if sick_hit or (target[0] == "water" and thirst_d < -0.02):
                self._add_look(self.sick_looks, sig)
                self._drop_spot(self.food_spots, (bx, by))
                self.water_spots = [p for p in self.water_spots if _dist(bx, by, p[0], p[1]) > 2]
                if target[0] == "water":
                    for r in before["reach"]:
                        if r["type"] == "water" and _look_sig("water", r["f"]) == sig:
                            self._add_spot(self.bad_water_spots, [bx + r["dx"], by + r["dy"]], limit=MAX_BAD_SPOTS)
            elif target[0] == "water" and thirst_d > 0.05 and not sick_hit:
                self._add_spot(self.water_spots, (bx, by))
            elif hunger_d > 0.05 and not sick_hit:
                self._add_look(self.safe_food_looks, sig)
                self._add_spot(self.food_spots, (bx, by))
            elif (
                hunger_d <= 0.005
                and thirst_d <= 0.005
                and (sig not in self.safe_food_looks or before["needs"][0] < 0.95)
                and not sick_hit
                and sig is not None
                and (target[0] in ("item", "hand") or (target[0] == "plant" and target[1] and abs(target[1][0] - 0.5) >= 0.05))
            ):
                self._add_look(self.inedible_looks, sig, limit=32)
                if sig in self.safe_food_looks:
                    self.safe_food_looks.remove(sig)
                self._drop_spot(self.food_spots, (bx, by))

        # Delayed fire-feed credit (1-4 ticks after put onto fire).
        step_now = brain.steps
        before_fire = sum(r["f"][0] for r in before["reach"] if r["type"] == "fire")
        after_fire = sum(r["f"][0] for r in after["reach"] if r["type"] == "fire")
        if act == "put" and target and target[0] == "fire" and tool is not None:
            self.recent_puts.append([step_now, list(tool[:7])])
            del self.recent_puts[:-4]
        self.recent_puts = [p for p in self.recent_puts if step_now - p[0] <= 4]
        if after_fire > before_fire + 0.05 and self.recent_puts:
            for _, fvec in self.recent_puts:
                brain._remember_feed_look(fvec)
            self.recent_puts.clear()

        # Track heating attempts on items held against fire so we test varied materials (including stick -> charcoal -> ash).
        if act == "hit" and target and target[0] == "fire" and tool is not None:
            hs = _heat_sig(tool)
            is_burn = tool[2] > 0.5
            hs_key = "burnable" if is_burn else hs
            if hs_key:
                self.heat_counts[hs_key] = self.heat_counts.get(hs_key, 0) + 1
                if len(self.heat_counts) > 64:
                    oldest = next(iter(self.heat_counts))
                    del self.heat_counts[oldest]
                changed = y[wm.OUTCOMES.index("changed")] > 0.5
                after_hf = (
                    after["hands"][action[1] % 2]
                    if (len(action) > 1 and isinstance(action[1], int))
                    else None
                )
                still_burnable = is_burn and after_hf is not None and after_hf[2] > 0.15
                done_heating = (self.heat_counts[hs_key] >= (12 if is_burn else 24)) or (changed and not still_burnable)
                if done_heating:
                    for sig in (hs, _heat_sig(after_hf) if after_hf is not None else None, "__burnable__" if is_burn else None):
                        if sig and sig not in self.heated_looks:
                            self.heated_looks.append(sig)
                    del self.heated_looks[:-48]

        # Experience-only spark-hue verification & dud-stone rejection.
        if act == "hit" and _is_hard_stone(tool) and target and target[0] in ("hand", "item") and _is_hard_stone(target[1]):
            h1, h2 = sorted((round(tool[6], 2), round(target[1][6], 2)))
            pk = f"{h1:.2f}:{h2:.2f}"
            flashed = (y[wm.OUTCOMES.index("flash")] > 0.5) or (y[wm.OUTCOMES.index("fire")] > 0.5)
            if y[wm.OUTCOMES.index("fire")] > 0.5:
                self._strike_misses = 0
            else:
                self._strike_misses += 1
            prev = self.stone_pair_hits.get(pk, [0, 0])
            hits_now = prev[0] + 1
            flashes_now = prev[1] + (1 if flashed else 0)
            self.stone_pair_hits[pk] = [hits_now, flashes_now]
            if len(self.stone_pair_hits) > 64:
                oldest = next(iter(self.stone_pair_hits))
                del self.stone_pair_hits[oldest]
            if flashed:
                if flashes_now >= 2:
                    if _hue_dist(h1, h2) <= 0.04:
                        if all(_hue_dist(h1, g) > 0.03 for g in self.good_stone_hues):
                            self.good_stone_hues.append(h1)
                            del self.good_stone_hues[:-8]
                        self.dud_stone_hues = [d for d in self.dud_stone_hues if _hue_dist(d, h1) > 0.04]
                    else:
                        h1_dud = any(_hue_dist(h1, d) <= 0.03 for d in self.dud_stone_hues)
                        h2_dud = any(_hue_dist(h2, d) <= 0.03 for d in self.dud_stone_hues)
                        if h1_dud and not h2_dud and all(_hue_dist(h2, g) > 0.03 for g in self.good_stone_hues):
                            self.good_stone_hues.append(h2)
                            del self.good_stone_hues[:-8]
                        elif h2_dud and not h1_dud and all(_hue_dist(h1, g) > 0.03 for g in self.good_stone_hues):
                            self.good_stone_hues.append(h1)
                            del self.good_stone_hues[:-8]
            elif hits_now >= 10 and flashes_now == 0:
                for hh in (h1, h2):
                    if (
                        not any(_hue_dist(hh, g) <= 0.04 for g in self.good_stone_hues)
                        and all(_hue_dist(hh, d) > 0.02 for d in self.dud_stone_hues)
                    ):
                        self.dud_stone_hues.append(hh)
                        del self.dud_stone_hues[:-16]

        # Track reed pounding (stone hitting long soft reed -> fibre).
        if (
            act == "hit"
            and _is_hard_stone(tool)
            and target
            and target[0] in ("hand", "item")
            and target[1]
            and target[1][0] < 0.3
            and target[1][2] > 0.5
            and target[1][4] >= 1.0
        ):
            self._reed_hits += 1
            if (
                any(h and h[0] < 0.1 and h[2] > 0.5 and 0.4 <= h[4] <= 1.0 for h in after["hands"])
                or self._reed_hits >= 24
            ):
                self._pounded_reed = True

        # Learn dangerous predator/animal hues strictly from sharp non-sick, non-fire health drops.
        if (
            y[wm.BINARY + 4] < -0.04
            and before["sick"] < 0.5
            and not any(v["dx"] == 0 and v["dy"] == 0 and v.get("fire", 0.0) > 0.5 for v in before["view"])
        ):
            for r in before["reach"]:
                f = r["f"]
                if r["type"] == "bot" and f and len(f) > 3 and f[1] < 0.5:
                    bh = round(f[3], 2)
                    if all(_hue_dist(bh, dh) > 0.03 for dh in self.danger_bot_hues):
                        self.danger_bot_hues.append(bh)
                        del self.danger_bot_hues[:-8]

    def _is_oscillating(self):
        if (
            len(self._pos_history) >= 4
            and self._pos_history[-1] == self._pos_history[-3]
            and self._pos_history[-2] == self._pos_history[-4]
        ):
            return True
        if len(self._pos_history) >= 14:
            uniq = {tuple(p) for p in self._pos_history[-14:]}
            if len(uniq) <= 5:
                return True
        return False

    def _bfs_move_idx(self, obs, cands, tx, ty, stop_dist=0):
        """Return candidate index of bounded BFS step toward within `stop_dist` of `(tx, ty)`."""
        px, py = obs["pos"]
        if _dist(px, py, tx, ty) <= stop_dist:
            return None
        if self._is_oscillating():
            ei = self._explore_move_idx(obs, cands)
            if ei is not None:
                self._pos_history = self._pos_history[-1:]
                return ei
        blocked = set(self._blocked) | set(self._fires)
        # Never walk onto currently visible fire tiles (or deep water tiles with waves when walking around lakes).
        for v in obs["view"]:
            vx, vy = px + v["dx"], py + v["dy"]
            if v.get("fire", 0.0) > 0.5:
                blocked.add((vx, vy))
        move_by_dir = {}
        for i, c in enumerate(cands):
            if c[0][0] == "move":
                move_by_dir[c[0][1] % 8] = i

        q = deque()
        seen = {(px, py)}
        best = (_dist(px, py, tx, ty), 10**9, None)
        for d_idx, (dx, dy) in enumerate(DIRS8):
            nx, ny = px + dx, py + dy
            if (nx, ny) not in blocked and d_idx in move_by_dir:
                seen.add((nx, ny))
                q.append((nx, ny, d_idx, 1))
        while q:
            cx, cy, fdir, depth = q.popleft()
            d = _dist(cx, cy, tx, ty)
            if d <= stop_dist:
                return move_by_dir[fdir]
            if (d, depth) < (best[0], best[1]):
                best = (d, depth, fdir)
            if depth >= 14:
                continue
            for dx, dy in DIRS8:
                nx, ny = cx + dx, cy + dy
                if (nx, ny) not in seen and (nx, ny) not in blocked and _dist(nx, ny, px, py) <= 14:
                    seen.add((nx, ny))
                    q.append((nx, ny, fdir, depth + 1))
        if best[2] is not None and best[0] < _dist(px, py, tx, ty):
            return move_by_dir[best[2]]
        # Fallback if target is farther than radius 14: step toward target avoiding known hazards.
        best_i, best_d = None, _dist(px, py, tx, ty) + 1
        for d_idx, ci in move_by_dir.items():
            dx, dy = DIRS8[d_idx]
            nx, ny = px + dx, py + dy
            if (nx, ny) not in blocked:
                nd = _dist(nx, ny, tx, ty)
                if nd < best_d:
                    best_d, best_i = nd, ci
        return best_i

    def _explore_move_idx(self, obs, cands, brain=None):
        """Pick an unblocked non-fire move avoiding recent tiles and bad water (inland bias)."""
        px, py = obs["pos"]
        fire_coords = {(px + v["dx"], py + v["dy"]) for v in obs["view"] if v.get("fire", 0.0) > 0.5}
        blocked = set(self._blocked) | set(self._fires) | fire_coords
        bad_water = {tuple(p) for p in self.bad_water_spots}
        recent = {tuple(p) for p in self._recent_pos}
        recent_bad = self.bad_water_spots[-8:]
        best_i, best_score = None, -1e9
        for i, c in enumerate(cands):
            if c[0][0] != "move":
                continue
            dx, dy = DIRS8[c[0][1] % 8]
            nx, ny = px + dx, py + dy
            if (nx, ny) in blocked or (nx, ny) in bad_water:
                continue
            score = 0.0
            if (nx, ny) not in recent:
                score += 10.0
            elif [nx, ny] != (self._recent_pos[-2] if len(self._recent_pos) >= 2 else None):
                score += 2.0
            if recent_bad:
                min_bw = min(_dist(nx, ny, bx, by) for bx, by in recent_bad)
                score += min(6, min_bw) * 0.5
            if brain is not None and hasattr(brain, "_region") and hasattr(brain, "visits"):
                v_cnt = brain.visits.get(brain._region(nx, ny), 0)
                score += max(0.0, 4.0 - 0.05 * v_cnt)
            if score > best_score:
                best_score, best_i = score, i
        return best_i

    @staticmethod
    def _find_cand(cands, pred):
        for i, c in enumerate(cands):
            if pred(c):
                return i
        return None

    def _safe_move(self, obs, cands, totals, brain=None):
        """Apply hazard avoidance against stepping onto fires, dud/sick spam, or unprovoked bot hits."""
        px, py = obs["pos"]
        fire_coords = {(px + v["dx"], py + v["dy"]) for v in obs["view"] if v.get("fire", 0.0) > 0.5}
        suppress_fire_skill = bool(
            brain is not None
            and getattr(brain, "fire_on_purpose", 0) >= 14
            and obs["needs"][2] >= 0.72
            and obs["felt_temp"] >= 8.0
        )
        skill_keys = getattr(brain, "_skill_keys", []) if brain is not None else []
        for i, c in enumerate(cands):
            act, target, tool = c[0], c[3], c[4]
            if act[0] == "move":
                dx, dy = DIRS8[act[1] % 8]
                if (px + dx, py + dy) in fire_coords:
                    totals[i] -= 100.0
            elif act[0] == "eat" and target:
                if target[0] == "fire":
                    totals[i] -= 100.0
                elif self._is_sick_look(target[0], target[1]):
                    totals[i] -= 50.0
                elif target[0] == "ground" or _sig_matches(_look_sig(target[0], target[1]), self.inedible_looks):
                    totals[i] -= 10.0
                elif target[0] == "water" and obs["needs"][1] > 0.72:
                    totals[i] -= 10.0
                elif target[0] == "plant" and target[1] and len(target[1]) > 3 and target[1][3] <= 0.0 and obs["needs"][0] >= 0.25:
                    totals[i] -= 10.0
                elif target[0] in ("plant", "item", "hand") and obs["needs"][0] > 0.72:
                    totals[i] -= 10.0
            elif act[0] == "hit" and target:
                if target[0] == "fire":
                    if tool is None or (tool[4] < 0.6 and len(tool) > 8 and tool[8] > 65.0):
                        totals[i] -= 100.0
                elif target[0] == "bot":
                    totals[i] -= 50.0
                elif target[0] in ("hand", "item") and _is_hard_stone(tool) and _is_hard_stone(target[1]):
                    h_tool = round(tool[6], 2)
                    h_tgt = round(target[1][6], 2)
                    if self.dud_stone_hues and (
                        any(_hue_dist(h_tool, d) <= 0.03 for d in self.dud_stone_hues)
                        or any(_hue_dist(h_tgt, d) <= 0.03 for d in self.dud_stone_hues)
                    ):
                        totals[i] -= 15.0
            elif suppress_fire_skill and act[0] == "skill" and act[1] < len(skill_keys):
                out = brain.skills.get(skill_keys[act[1]], {}).get("outcome")
                if out in ("fire", "flash"):
                    totals[i] -= 25.0

    def _step_ortho_to_fire(self, obs, cands, fire_in_reach):
        """Step orthogonally adjacent (+25C vs +16.7C diagonal) to a fire already in reach."""
        if not fire_in_reach or any(abs(r["dx"]) + abs(r["dy"]) == 1 for r in fire_in_reach):
            return None
        px, py = obs["pos"]
        fire_coords = {(px + v["dx"], py + v["dy"]) for v in obs["view"] if v.get("fire", 0.0) > 0.5}
        fire_pts = [(px + r["dx"], py + r["dy"]) for r in fire_in_reach]
        for i, c in enumerate(cands):
            if c[0][0] != "move":
                continue
            dx, dy = DIRS8[c[0][1] % 8]
            nx, ny = px + dx, py + dy
            if (nx, ny) in fire_coords or (nx, ny) in self._blocked:
                continue
            if any(abs(nx - fx) + abs(ny - fy) == 1 for fx, fy in fire_pts):
                return i
        return None

    def _step_off_fire(self, obs, cands):
        px, py = obs["pos"]
        on_fire = any(v["dx"] == 0 and v["dy"] == 0 and v.get("fire", 0.0) > 0.5 for v in obs["view"])
        if not on_fire:
            return None
        fire_coords = {(px + v["dx"], py + v["dy"]) for v in obs["view"] if v.get("fire", 0.0) > 0.5}
        for i, c in enumerate(cands):
            if c[0][0] == "move":
                dx, dy = DIRS8[c[0][1] % 8]
                if (px + dx, py + dy) not in fire_coords and (px + dx, py + dy) not in self._blocked:
                    return i
        return None

    def _step_away_from_fire(self, obs, cands):
        """Step away from an overheating fire on warm/hot days to prevent heatstroke."""
        px, py = obs["pos"]
        fire_pts = [(px + v["dx"], py + v["dy"]) for v in obs["view"] if v.get("fire", 0.0) > 0.5]
        if not fire_pts:
            return None
        fire_coords = set(fire_pts)
        cur_d2 = min((px - fx) ** 2 + (py - fy) ** 2 for fx, fy in fire_pts)
        best_i, best_d2 = None, cur_d2
        for i, c in enumerate(cands):
            if c[0][0] != "move":
                continue
            dx, dy = DIRS8[c[0][1] % 8]
            nx, ny = px + dx, py + dy
            if (nx, ny) in fire_coords or (nx, ny) in self._blocked:
                continue
            nd2 = min((nx - fx) ** 2 + (ny - fy) ** 2 for fx, fy in fire_pts)
            if nd2 > best_d2:
                best_d2, best_i = nd2, i
        return best_i

    def _is_sick_look(self, kind, f):
        """Hue-tolerant check against learned sick water, plants, and aging/rotten food items."""
        if not f:
            return False
        if kind == "water":
            return _sig_matches(_look_sig("water", f), self.sick_looks)
        if kind in ("plant", "item", "hand"):
            if kind == "plant" and len(f) > 3 and f[3] <= 0.0:
                return False
            hue = round(f[4], 2) if (kind == "plant" and len(f) > 4) else (round(f[6], 2) if len(f) > 6 else None)
            if hue is None:
                return False
            return any(
                isinstance(s, list) and s and s[0] in ("plant", "item") and _hue_dist(hue, s[-1]) <= 0.04
                for s in self.sick_looks
            )
        return False

    def _step_away_from_angry_bot(self, obs, cands):
        """Step away from any adjacent angry bot/animal (f[4] > 0.5) or learned predator hue."""
        px, py = obs["pos"]
        angry = [
            (px + r["dx"], py + r["dy"])
            for r in obs["reach"]
            if r["type"] == "bot"
            and r["f"]
            and len(r["f"]) > 4
            and (
                r["f"][4] > 0.5
                or (r["f"][1] < 0.5 and any(_hue_dist(round(r["f"][3], 2), dh) <= 0.05 for dh in self.danger_bot_hues))
            )
        ]
        if not angry:
            return None
        fire_coords = {(px + v["dx"], py + v["dy"]) for v in obs["view"] if v.get("fire", 0.0) > 0.5}
        cur_d2 = min((px - ax) ** 2 + (py - ay) ** 2 for ax, ay in angry)
        best_i, best_d2 = None, cur_d2
        for i, c in enumerate(cands):
            if c[0][0] != "move":
                continue
            dx, dy = DIRS8[c[0][1] % 8]
            nx, ny = px + dx, py + dy
            if (nx, ny) in fire_coords or (nx, ny) in self._blocked:
                continue
            nd2 = min((nx - ax) ** 2 + (ny - ay) ** 2 for ax, ay in angry)
            if nd2 > best_d2:
                best_d2, best_i = nd2, i
        return best_i

    def _pick_food_in_reach(self, obs, cands):
        # Prefer safe known bush or held food first; fall back to unknown fruit; avoid sick_looks and grass last.
        best_i, best_rank = None, -1
        for i, c in enumerate(cands):
            if c[0][0] != "eat" or not c[3]:
                continue
            kind, f = c[3]
            sig = _look_sig(kind, f)
            if kind == "fire" or kind == "water" or self._is_sick_look(kind, f) or _sig_matches(sig, self.inedible_looks):
                continue
            rank = -1
            if kind == "plant" and f and f[3] > 0:
                rank = 4 if _sig_matches(_look_sig("plant", f), self.safe_food_looks) else 3
            elif kind == "hand" and f is not None and f[2] < 0.9:
                # Items in hand that look like fruit/food (not stone)
                rank = 3 if _sig_matches(_look_sig("item", f), self.safe_food_looks) else (2 if f[0] < 0.3 else -1)
            elif kind == "item" and f is not None and f[0] < 0.3:
                rank = 2 if _sig_matches(_look_sig("item", f), self.safe_food_looks) else 1
            elif kind == "plant" and f and abs(f[0] - 0.2) < 0.05 and f[2] > 0.4 and obs["needs"][0] < 0.38:
                # Emergency grass grazing before starvation when bushes are bare.
                rank = 0
            if rank > best_rank:
                best_rank, best_i = rank, i
        return best_i

    def _pick_water_in_reach(self, obs, cands):
        # Prefer verified non-sick water with waves == 0 (fresh lake/river over wavy ocean).
        best_i, best_rank = None, -1
        for i, c in enumerate(cands):
            if c[0][0] != "eat" or not c[3] or c[3][0] != "water":
                continue
            f = c[3][1]
            if _sig_matches(_look_sig("water", f), self.sick_looks):
                continue
            waves = f[1] if (f and len(f) > 1) else 0.0
            rank = 2 if waves < 0.2 else 1
            if rank > best_rank:
                best_rank, best_i = rank, i
        return best_i

    def _fire_skill_index(self, brain, cands, n_plain):
        keys = getattr(brain, "_skill_keys", [])
        best_i, best_rank = None, -1
        for i in range(n_plain, len(cands)):
            c = cands[i]
            if c[0][0] != "skill":
                continue
            k_idx = c[0][1]
            if k_idx >= len(keys):
                continue
            sk = brain.skills.get(keys[k_idx], {})
            out = sk.get("outcome")
            if out not in ("fire", "flash"):
                continue
            recipe = sk.get("recipe", [])
            hit_steps = [s for s in recipe if s.get("act") == "hit"]
            if not hit_steps:
                continue
            valid = True
            for step in hit_steps:
                t = step.get("t")
                tool = step.get("tool")
                if not (t and len(t) >= 2 and t[0] in ("hand", "item") and t[1] is True and tool and tool[0] is True):
                    valid = False
                    break
                if self.dud_stone_hues:
                    t_hue = t[-1] if isinstance(t[-1], (int, float)) and not isinstance(t[-1], bool) else None
                    tool_hue = tool[-1] if isinstance(tool[-1], (int, float)) and not isinstance(tool[-1], bool) else None
                    if (
                        (t_hue is not None and any(_hue_dist(t_hue, d) <= 0.03 for d in self.dud_stone_hues))
                        or (tool_hue is not None and any(_hue_dist(tool_hue, d) <= 0.03 for d in self.dud_stone_hues))
                    ):
                        valid = False
                        break
            if not valid:
                continue
            if (
                hasattr(brain, "_match")
                and recipe
                and any(c[0][0] == "hit" for c in cands[:n_plain])
                and brain._match(recipe[0], cands) is None
            ):
                continue
            rank = 2 if out == "fire" else 1
            if len(recipe) == 1 and recipe[0].get("t", [None])[0] == "hand":
                rank += 1
            if rank > best_rank:
                best_rank, best_i = rank, i
        return best_i

    def _drop_spare_hand(self, obs, cands, fire_looks):
        hands = obs["hands"]
        for h in (1, 0):
            if hands[h] is not None and not _is_fire_stone(hands[h], fire_looks, self.good_stone_hues, self.dud_stone_hues):
                idx = self._find_cand(cands, lambda c, hh=h: c[0] == ("drop", hh))
                if idx is not None:
                    return idx
        return self._find_cand(cands, lambda c: c[0] == ("drop", 1))

    def _feed_fire_in_reach(self, obs, cands, fire_looks, allow_drop=True):
        """Feed an adjacent fire from hands or in-reach burnable fuel/trees."""
        flammable = lambda f: bool(f and f[2] > 0.5 and f[3] > 0.6)
        for pred in (flammable, _is_dry_fuel_item, _is_burnable_fuel):
            for h in (0, 1):
                hf = obs["hands"][h]
                if hf and pred(hf):
                    put_i = self._find_cand(
                        cands,
                        lambda c, hh=h: _act_name(c[0]) == "put" and c[0][1] == hh and c[3] and c[3][0] == "fire",
                    )
                    if put_i is not None:
                        return put_i
        for pred in (flammable, _is_dry_fuel_item, _is_burnable_fuel):
            grab_fuel = self._find_cand(
                cands,
                lambda c, p=pred: c[0][0] == "grab" and c[3] and c[3][0] == "item"
                and p(c[3][1]) and _not_hot_item(c[3][1]),
            )
            if grab_fuel is not None:
                return grab_fuel
        # Prefer 100%-yield grass (f[0]~0.2) or reeds (f[0]~0.7) (dry first) over 10%-yield trees (f[0]>=0.9).
        for dry_only in (True, False):
            grab_soft = self._find_cand(
                cands,
                lambda c, d=dry_only: c[0][0] == "grab" and c[3] and c[3][0] == "plant" and c[3][1]
                and (abs(c[3][1][0] - 0.2) < 0.05 or abs(c[3][1][0] - 0.7) < 0.05)
                and (not d or c[3][1][2] < 0.5),
            )
            if grab_soft is not None:
                return grab_soft
        grab_tree = self._find_cand(
            cands,
            lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "plant" and c[3][1] and c[3][1][0] >= 0.9,
        )
        if grab_tree is not None:
            return grab_tree
        if allow_drop and all(h is not None for h in obs["hands"]) and any(
            (r["type"] == "item" and _is_burnable_fuel(r["f"]) and _not_hot_item(r["f"]))
            or (r["type"] == "plant" and r["f"] and (r["f"][0] >= 0.9 or abs(r["f"][0] - 0.2) < 0.05 or abs(r["f"][0] - 0.7) < 0.05))
            for r in obs["reach"]
        ):
            return self._drop_spare_hand(obs, cands, fire_looks)
        return None

    def _fire_talk_idx(self, brain, obs, cands, fire_in_reach):
        """Say or ask about an adjacent safe strong fire on a cool-down so Adam practices 'fire'."""
        if (
            not fire_in_reach
            or obs["felt_temp"] > 42.0
            or obs["needs"][2] < 0.60
            or min(obs["needs"][0], obs["needs"][1], obs["needs"][3]) < 0.45
            or brain.steps <= 20
            or self._fire_talks >= 10
            or brain.steps - self._last_fire_talk < 24
            or max(r["f"][0] for r in fire_in_reach) < 0.70
        ):
            return None
        act_i = self._find_cand(cands, lambda c: c[0][0] == "say" and c[3] and c[3][0] == "fire")
        if act_i is None:
            act_i = self._find_cand(cands, lambda c: c[0][0] == "ask" and c[3] and c[3][0] == "fire")
        if act_i is not None:
            self._fire_talks += 1
            self._last_fire_talk = brain.steps
            return act_i
        return None

    def _chem_by_fire_idx(self, brain, obs, cands, allow_drop=False):
        """Return chemistry action index beside a live fire (reed pound or heating reactant)."""
        needs = obs["needs"]
        pxy = tuple(obs["pos"])
        if min(needs[:4]) >= 0.65 and needs[4] >= 0.80 and obs["sick"] < 0.5 and not self._pounded_reed:
            sh = next((h for h in (0, 1) if _is_hard_stone(obs["hands"][h])), None)
            rh = next(
                (
                    h for h in (0, 1)
                    if h != sh and obs["hands"][h] and obs["hands"][h][0] < 0.3
                    and obs["hands"][h][2] > 0.5 and obs["hands"][h][4] >= 1.0
                ),
                None,
            )
            if sh is not None and rh is not None:
                pound_i = self._find_cand(cands, lambda c: c[0] == ("hit", sh, rh))
                if pound_i is not None:
                    return pound_i
        if min(needs[:4]) >= 0.60 and needs[4] >= 0.78 and obs["sick"] < 0.5 and obs["fear"] <= 0.15:
            for prefer_nonburn in (True, False):
                for h in (0, 1):
                    hf = obs["hands"][h]
                    if hf is None or (hf[2] <= 0.5) != prefer_nonburn:
                        continue
                    if hf[4] < 0.6 and len(hf) > 8 and hf[8] > 65.0:
                        continue
                    if _is_fire_stone(hf, brain.fire_looks, self.good_stone_hues, self.dud_stone_hues) and len(self.heated_looks) < 6:
                        continue
                    hs = _heat_sig(hf)
                    if hs and hs not in self.heated_looks and (hf[2] <= 0.5 or "__burnable__" not in self.heated_looks):
                        heat_i = self._find_cand(
                            cands,
                            lambda c, hh=h: c[0][0] == "hit" and c[0][1] == hh and c[3] and c[3][0] == "fire",
                        )
                        if heat_i is not None:
                            return heat_i
            if any(h is None for h in obs["hands"]) and len(self.heated_looks) < 6:
                grab_plant_chem = self._find_cand(
                    cands,
                    lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "plant" and c[3][1]
                    and (c[3][1][3] > 0 or abs(c[3][1][0] - 0.7) < 0.05),
                )
                if grab_plant_chem is not None:
                    return grab_plant_chem
                grab_reactant = self._find_cand(
                    cands,
                    lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "item"
                    and _not_hot_item(c[3][1])
                    and not _is_fire_stone(c[3][1], brain.fire_looks, self.good_stone_hues, self.dud_stone_hues)
                    and not _is_hard_stone(c[3][1])
                    and _heat_sig(c[3][1]) not in self.heated_looks
                    and (not _is_burnable_fuel(c[3][1]) or "__burnable__" not in self.heated_looks),
                )
                if grab_reactant is not None:
                    return grab_reactant
                if "__burnable__" not in self.heated_looks:
                    grab_tree_chem = self._find_cand(
                        cands,
                        lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "plant" and c[3][1] and c[3][1][0] >= 0.9,
                    )
                    if grab_tree_chem is not None:
                        return grab_tree_chem
                if list(pxy) not in self._dug_chem:
                    grab_ground = self._find_cand(
                        cands,
                        lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "ground",
                    )
                    if grab_ground is not None:
                        self._add_spot(self._dug_chem, pxy, limit=8)
                        return grab_ground
            elif (
                allow_drop
                and len(self.heated_looks) < 6
                and min(needs[:4]) >= 0.65
                and needs[4] >= 0.80
                and obs["sick"] < 0.5
                and all(h is not None for h in obs["hands"])
            ):
                has_reactant = any(
                    (
                        r["type"] == "item"
                        and _not_hot_item(r["f"])
                        and not _is_fire_stone(r["f"], brain.fire_looks, self.good_stone_hues, self.dud_stone_hues)
                        and not _is_hard_stone(r["f"])
                        and _heat_sig(r["f"]) not in self.heated_looks
                    )
                    or (
                        r["type"] == "plant"
                        and r["f"]
                        and (
                            r["f"][3] > 0
                            or abs(r["f"][0] - 0.7) < 0.05
                            or (r["f"][0] >= 0.9 and "__burnable__" not in self.heated_looks)
                        )
                    )
                    for r in obs["reach"]
                )
                has_ground_chem = list(pxy) not in self._dug_chem and any(r["type"] == "ground" for r in obs["reach"])
                if has_reactant or has_ground_chem:
                    return self._drop_spare_hand(obs, cands, brain.fire_looks)
        return None

    def _stone_hypothesis_idx(self, brain, obs, cands, n_plain):
        """Experience-only hypothesis-testing: knock an under-tested hard-stone pair when
        Adam's own world model still predicts flash > 0.25 and no flash has been observed."""
        model = getattr(brain, "model", None)
        if model is None or not hasattr(model, "predict"):
            return None
        from .learning import model_inputs
        fk = wm.OUTCOMES.index("flash")
        best_i, best_p = None, 0.25
        for i in range(n_plain):
            c = cands[i]
            act, target, tool = c[0], c[3], c[4]
            if act[0] != "hit" or not target or target[0] not in ("hand", "item"):
                continue
            if not (_is_hard_stone(tool) and _is_hard_stone(target[1])):
                continue
            h1, h2 = sorted((round(tool[6], 2), round(target[1][6], 2)))
            pk = f"{h1:.2f}:{h2:.2f}"
            hits_now, flashes_now = self.stone_pair_hits.get(pk, [0, 0])
            if flashes_now > 0 or hits_now >= 16:
                continue
            pred_f = float(model.predict("hit", model_inputs("hit", target, tool, obs=obs))[fk])
            if pred_f > best_p:
                best_p, best_i = pred_f, i
        if best_i is not None:
            return best_i
        if any(h is None for h in obs["hands"]):
            reach_stones = [r for r in obs["reach"] if r["type"] == "item" and _is_hard_stone(r["f"])]
            if len(reach_stones) >= 2:
                for i in range(n_plain):
                    c = cands[i]
                    if c[0][0] != "grab" or not c[3] or c[3][0] != "item" or not _is_hard_stone(c[3][1]):
                        continue
                    f_a = c[3][1]
                    ha = round(f_a[6], 2)
                    for rb in reach_stones:
                        hb = round(rb["f"][6], 2)
                        h1, h2 = sorted((ha, hb))
                        pk = f"{h1:.2f}:{h2:.2f}"
                        hits_now, flashes_now = self.stone_pair_hits.get(pk, [0, 0])
                        if flashes_now > 0 or hits_now >= 16:
                            continue
                        if float(model.predict("hit", model_inputs("hit", ("item", rb["f"]), f_a, obs=obs))[fk]) > 0.25:
                            return i
        return None

    def choose_action(self, brain, obs, cands, totals, n_plain, rng):
        """Return index into ``cands`` when survival/fire/chemistry needs guidance, else ``None``."""
        self.observe_state(obs, brain.fire_looks)
        self._safe_move(obs, cands, totals, brain)

        # 0. Immediate hazard reflex: step off any fire tile, dodge angry bots, or drop burning-hot short item.
        step_off = self._step_off_fire(obs, cands)
        if step_off is not None:
            return step_off
        dodge_i = self._step_away_from_angry_bot(obs, cands)
        if dodge_i is not None:
            return dodge_i
        for h in (0, 1):
            hf = obs["hands"][h]
            if hf and hf[4] < 0.6 and len(hf) > 8 and hf[8] > 68.0:
                drop_i = self._find_cand(cands, lambda c, hh=h: c[0] == ("drop", hh))
                if drop_i is not None:
                    return drop_i

        fire_in_reach = [r for r in obs["reach"] if r["type"] == "fire"]
        ortho_fire = any(abs(r["dx"]) + abs(r["dy"]) == 1 for r in fire_in_reach)
        est_ambient = obs["felt_temp"] - (25.0 if ortho_fire else 16.7)
        winter_hearth = bool(fire_in_reach) and (est_ambient < 2.5)
        has_lit_on_fire = _has_lit_on_fire(obs, fire_in_reach)
        if fire_in_reach and (obs["felt_temp"] > 44.0 or (obs["felt_temp"] > 38.0 and obs["needs"][2] < 0.55)):
            cool_i = self._step_away_from_fire(obs, cands)
            if cool_i is not None:
                return cool_i

        ambient = est_ambient if fire_in_reach else obs["felt_temp"]
        # Yield cleanly when a nearby speaker/teacher talks in safe non-winter ambient (>= 2.5C) only,
        # so winter hearth upkeep, fuel fetch, and fire-starting are never interrupted by teacher chatter.
        if (
            obs.get("heard")
            and ambient >= 2.5
            and obs["needs"][2] >= 0.60
            and min(obs["needs"][0], obs["needs"][1], obs["needs"][3]) >= 0.35
            and obs["needs"][4] >= 0.50
        ):
            return None

        # Let an already-started fire/flash multi-step skill finish (capped to prevent lockout when fuel/stones missing).
        if getattr(brain, "plan", None) and getattr(brain, "plan_key", None):
            active_sk = brain.skills.get(brain.plan_key, {})
            if (
                active_sk.get("outcome") in ("fire", "flash")
                and self._skill_yields < 4
                and _has_dry_fuel_in_reach(obs)
                and min(obs["needs"][:2]) >= 0.40
                and obs["needs"][3] >= 0.24
            ):
                self._skill_yields += 1
                return None
        self._skill_yields = 0

        needs = obs["needs"]
        hunger, thirst, warmth, energy, health = needs
        if energy < 0.24:
            self._crit_rest = True
        elif energy >= 0.48:
            self._crit_rest = False
        if energy < 0.35:
            self._resting = True
        elif energy >= 0.78:
            self._resting = False

        px, py = obs["pos"]
        pxy = (px, py)
        cold_active = (
            (ambient < 15.0 and warmth < 0.48)
            or (ambient < 2.5 and warmth < 0.85)
            or (not fire_in_reach and obs["felt_temp"] < 3.0 and warmth < 0.85)
            or (ambient < 0.0 and warmth < 0.92 and min(hunger, thirst) >= 0.45)
        )
        if fire_in_reach and (cold_active or winter_hearth):
            thirst_nav = 0.30 if warmth >= 0.86 else 0.24
            hunger_nav = 0.24 if warmth >= 0.86 else 0.20
        elif ambient < 2.5:
            thirst_nav = 0.25 if warmth < 0.55 else 0.38
            hunger_nav = 0.22 if warmth < 0.55 else 0.28
        else:
            thirst_nav = 0.55
            hunger_nav = 0.55

        # 1a. Immediate 1-tick in-reach hydration/food requires zero walking and relieves urgent need.
        in_reach_thresh = 0.25 if (not fire_in_reach and cold_active and warmth < 0.22) else 0.55
        if thirst < in_reach_thresh and energy >= 0.12:
            wi = self._pick_water_in_reach(obs, cands)
            if wi is not None:
                return wi
        if hunger < in_reach_thresh and energy >= 0.12:
            fi = self._pick_food_in_reach(obs, cands)
            if fi is not None:
                return fi

        # 1b. Feed a dying winter hearth before resting so rest hysteresis never lets the fire go out.
        if fire_in_reach and (cold_active or winter_hearth) and energy >= 0.14 and min(thirst, hunger) >= 0.20:
            max_fire_now = max(r["f"][0] for r in fire_in_reach)
            if max_fire_now < (0.80 if winter_hearth else 0.50) or (winter_hearth and not has_lit_on_fire):
                feed_now = self._feed_fire_in_reach(obs, cands, brain.fire_looks, allow_drop=(max_fire_now < (0.80 if winter_hearth else 0.55)))
                if feed_now is not None:
                    return feed_now

        # Rest hysteresis BEFORE walking so energy never drains to 0 or stutters around 0.24.
        freezing_open = (not fire_in_reach) and ambient < 0.0 and warmth < 0.12
        if (
            (energy < 0.08 and min(thirst, hunger) >= 0.03)
            or (self._crit_rest and min(thirst, hunger) >= 0.15 and (not freezing_open or energy < 0.26))
            or (obs["sick"] > 0.5 and min(hunger, thirst, warmth) >= 0.35)
            or (
                self._resting
                and energy < 0.65
                and min(thirst, hunger) >= 0.24
                and (warmth >= 0.24 or bool(fire_in_reach))
                and not freezing_open
            )
        ):
            ri = self._find_cand(cands, lambda c: c[0] == ("rest",))
            if ri is not None:
                return ri

        # 1c. Hydration & Hunger navigation (feed dying winter fire before departing).
        if (
            (thirst < thirst_nav or hunger < hunger_nav)
            and fire_in_reach
            and (cold_active or winter_hearth)
            and min(thirst, hunger) >= 0.15
        ):
            max_fire_dep = max(r["f"][0] for r in fire_in_reach)
            if max_fire_dep < 0.95 or (winter_hearth and not has_lit_on_fire):
                feed_i = self._feed_fire_in_reach(obs, cands, brain.fire_looks, allow_drop=(max_fire_dep < (0.80 if winter_hearth else 0.55)))
                if feed_i is not None:
                    return feed_i

        if thirst < thirst_nav:
            wi = self._pick_water_in_reach(obs, cands)
            if wi is not None:
                return wi
            # No safe drinkable water is in reach here: evict nearby water spots and mark transient empty shore.
            self.water_spots = [p for p in self.water_spots if _dist(px, py, p[0], p[1]) > 1]
            for p in brain.places[1]:
                if _dist(px, py, p[0], p[1]) <= 1 and list(p) not in self._empty_water_spots:
                    self._add_spot(self._empty_water_spots, p, limit=32)
            bad_set = {tuple(p) for p in self.bad_water_spots} | {tuple(p) for p in self._empty_water_spots}
            calm_view = [
                [px + v["dx"], py + v["dy"]]
                for v in obs["view"]
                if v.get("water", 0.0) > 0.5 and v.get("waves", 0.0) < 0.2
                and _dist(px, py, px + v["dx"], py + v["dy"]) > 1
                and (px + v["dx"], py + v["dy"]) not in bad_set
            ]
            targets = [p for p in self.water_spots if tuple(p) not in bad_set] + calm_view
            if not targets:
                targets = [
                    p for p in brain.places[1]
                    if _dist(px, py, p[0], p[1]) > 2 and tuple(p) not in bad_set
                ]
            if not targets:
                targets = [
                    [px + v["dx"], py + v["dy"]]
                    for v in obs["view"]
                    if v.get("water", 0.0) > 0.5
                    and _dist(px, py, px + v["dx"], py + v["dy"]) > 1
                    and (px + v["dx"], py + v["dy"]) not in bad_set
                ]
            if targets:
                tx, ty = min(targets, key=lambda p: _dist(px, py, p[0], p[1]))
                mi = self._bfs_move_idx(obs, cands, tx, ty, stop_dist=1)
                if mi is not None:
                    return mi
            ei = self._explore_move_idx(obs, cands)
            if ei is not None:
                return ei

        if hunger < hunger_nav:
            fi = self._pick_food_in_reach(obs, cands)
            if fi is not None:
                return fi
            self.food_spots = [p for p in self.food_spots if _dist(px, py, p[0], p[1]) > 1]
            for p in brain.places[0]:
                if _dist(px, py, p[0], p[1]) <= 1 and list(p) not in self._empty_food_spots:
                    self._add_spot(self._empty_food_spots, p, limit=32)
            empty_set = {tuple(p) for p in self._empty_food_spots}
            targets = list(self.food_spots) or [
                p for p in brain.places[0]
                if _dist(px, py, p[0], p[1]) > 1 and tuple(p) not in empty_set
            ]
            if targets:
                tx, ty = min(targets, key=lambda p: _dist(px, py, p[0], p[1]))
                mi = self._bfs_move_idx(obs, cands, tx, ty, stop_dist=1)
                if mi is not None:
                    return mi
            ei = self._explore_move_idx(obs, cands)
            if ei is not None:
                return ei

        visible_fires = [[px + v["dx"], py + v["dy"]] for v in obs["view"] if v.get("fire", 0.0) > 0.5]
        if self._fetching_fuel and (
            any(_is_burnable_fuel(h) for h in obs["hands"])
            or warmth < 0.42
            or energy < 0.25
            or min(hunger, thirst) < 0.25
            or (not visible_fires and not self._fires)
        ):
            self._fetching_fuel = False

        # 2. Clothing & Fire / Winter Warmth Management (prep clothing in cool autumn < 14C before winter rain).
        want_wear = (cold_active or (ambient < 14.0 and min(hunger, thirst, energy) >= 0.45)) and not _is_wearable_item(obs.get("worn"))
        if want_wear:
            for h in (0, 1):
                hf = obs["hands"][h]
                if _is_wearable_item(hf) or (cold_active and obs.get("worn") is None and hf and hf[0] < 0.25 and 0.2 <= hf[4] < 1.05):
                    w_i = self._find_cand(cands, lambda c, hh=h: c[0] == ("wear", hh))
                    if w_i is not None:
                        return w_i
            grab_wear = self._find_cand(
                cands,
                lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "item"
                and _is_wearable_item(c[3][1]) and _not_hot_item(c[3][1]),
            )
            if grab_wear is not None:
                return grab_wear
            grab_wear_plant = self._find_cand(
                cands,
                lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "plant" and c[3][1]
                and abs(c[3][1][0] - 0.2) < 0.05
                and (c[3][1][2] < 0.5 or (cold_active and obs.get("worn") is None)),
            )
            if grab_wear_plant is not None:
                return grab_wear_plant
            if all(h is not None for h in obs["hands"]) and any(
                r["type"] == "item" and _is_wearable_item(r["f"]) and _not_hot_item(r["f"]) for r in obs["reach"]
            ):
                drop_i = self._drop_spare_hand(obs, cands, brain.fire_looks)
                if drop_i is not None:
                    return drop_i
            if self.wear_spots and not fire_in_reach and warmth >= 0.45:
                tx, ty = min(self.wear_spots, key=lambda p: _dist(px, py, p[0], p[1]))
                if 1 < _dist(px, py, tx, ty) <= 8:
                    mi = self._bfs_move_idx(obs, cands, tx, ty, stop_dist=1)
                    if mi is not None:
                        return mi

        if fire_in_reach and (cold_active or winter_hearth or health < 0.85) and obs["felt_temp"] <= 42.0:
            ortho = self._step_ortho_to_fire(obs, cands, fire_in_reach)
            if ortho is not None:
                return ortho
            max_fire = max(r["f"][0] for r in fire_in_reach)
            # Dig wind-shielded hollow beside warm winter fire BEFORE chemistry so soil lumps get dropped and hollow completes.
            if (cold_active or winter_hearth) and max_fire >= 0.70 and warmth >= 0.65 and energy >= 0.50:
                here_ground = next(
                    (r for r in obs["reach"] if r["type"] == "ground" and r["dx"] == 0 and r["dy"] == 0),
                    None,
                )
                if here_ground and here_ground["f"] and len(here_ground["f"]) > 3 and here_ground["f"][3] < 0.99:
                    for h in (0, 1):
                        hf = obs["hands"][h]
                        if _is_soil_lump(hf):
                            drop_l = self._find_cand(cands, lambda c, hh=h: c[0] == ("drop", hh))
                            if drop_l is not None:
                                return drop_l
                    if winter_hearth and max_fire >= 0.82 and all(h is not None for h in obs["hands"]):
                        drop_h = self._drop_spare_hand(obs, cands, brain.fire_looks)
                        if drop_h is not None:
                            return drop_h
                    if any(h is None for h in obs["hands"]):
                        grab_g = self._find_cand(
                            cands,
                            lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "ground",
                        )
                        if grab_g is not None:
                            return grab_g
            # Run chemistry promptly on a hot strong hearth (>= 0.92) before topping fire up.
            if max_fire >= 0.92:
                chem_i = self._chem_by_fire_idx(brain, obs, cands, allow_drop=(not winter_hearth))
                if chem_i is not None:
                    return chem_i
            # Keep fire strong (< 0.96) using dry fuel first, then damp burnable sticks/grass/reeds (rain-safe).
            if max_fire < 0.96 or (winter_hearth and not has_lit_on_fire):
                feed_i = self._feed_fire_in_reach(obs, cands, brain.fire_looks, allow_drop=(max_fire < 0.96))
                if feed_i is not None:
                    return feed_i
                if (0.45 if winter_hearth else 0.30) <= max_fire < (0.86 if winter_hearth else 0.84) and warmth >= 0.50 and energy >= 0.40 and min(hunger, thirst) >= 0.30:
                    fire_coords = {(px + v["dx"], py + v["dy"]) for v in obs["view"] if v.get("fire", 0.0) > 0.5}
                    cand_fuel = (
                        list(self.burnable_spots)
                        + list(self.tree_spots)
                        + list(self.item_fuel_spots)
                        + list(self.fuel_spots)
                        + [
                            [px + v["dx"], py + v["dy"]]
                            for v in obs["view"]
                            if (v.get("plant", 0.0) >= 0.9 or v.get("things", 0.0) > 0)
                        ]
                    )
                    near_fuel = [
                        p for p in cand_fuel
                        if 1 < _dist(px, py, p[0], p[1]) <= 6 and tuple(p) not in fire_coords
                    ]
                    if near_fuel:
                        if all(h is not None for h in obs["hands"]) and not any(_is_burnable_fuel(h) for h in obs["hands"]):
                            drop_i = self._drop_spare_hand(obs, cands, brain.fire_looks)
                            if drop_i is not None:
                                return drop_i
                        tx, ty = min(near_fuel, key=lambda p: _dist(px, py, p[0], p[1]))
                        mi = self._bfs_move_idx(obs, cands, tx, ty, stop_dist=1)
                        if mi is not None:
                            self._fetching_fuel = True
                            return mi


            # Run safe personal chemistry beside the strong fire before settling in to rest.
            if max_fire >= 0.60:
                chem_i = self._chem_by_fire_idx(brain, obs, cands, allow_drop=(not winter_hearth))
                if chem_i is not None:
                    return chem_i
            # Carry/dry one backup long burnable stick at strong winter hearth so hands hold relight fuel in winter rain.
            if winter_hearth and max_fire >= 0.84 and warmth >= 0.65 and energy >= 0.50:
                for h in (0, 1):
                    hf = obs["hands"][h]
                    if hf and _is_burnable_fuel(hf) and hf[4] >= 0.6 and hf[3] <= 0.65 and (len(hf) <= 7 or hf[7] <= 0.0):
                        heat_i = self._find_cand(
                            cands,
                            lambda c, hh=h: c[0][0] == "hit" and c[0][1] == hh and c[3] and c[3][0] == "fire",
                        )
                        if heat_i is not None:
                            return heat_i
                if any(h is None for h in obs["hands"]) and not any(
                    _is_dry_fuel_item(h) or (h is not None and len(h) > 7 and h[7] > 0.0) for h in obs["hands"]
                ):
                    grab_bk = self._find_cand(
                        cands,
                        lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "item"
                        and _is_burnable_fuel(c[3][1])
                        and (len(c[3][1]) <= 7 or c[3][1][7] <= 0.0)
                        and (len(c[3][1]) <= 8 or c[3][1][8] <= 60.0),
                    )
                    if grab_bk is None:
                        grab_bk = self._find_cand(
                            cands,
                            lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "plant" and c[3][1] and c[3][1][0] >= 0.9,
                        )
                    if grab_bk is not None:
                        return grab_bk
            talk_i = self._fire_talk_idx(brain, obs, cands, fire_in_reach)
            if talk_i is not None:
                return talk_i
            if warmth < 0.88 or energy < 0.78 or (winter_hearth and (warmth < 0.92 or obs["felt_temp"] < 20.0)):
                ri = self._find_cand(cands, lambda c: c[0] == ("rest",))
                if ri is not None:
                    return ri

        if self._fetching_fuel and not fire_in_reach:
            grab_f = self._find_cand(
                cands,
                lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "item"
                and _is_burnable_fuel(c[3][1])
                and (len(c[3][1]) <= 7 or c[3][1][7] <= 0.0)
                and (len(c[3][1]) <= 8 or c[3][1][8] <= 60.0),
            )
            if grab_f is not None:
                return grab_f
            for dry_only in (True, False):
                grab_soft = self._find_cand(
                    cands,
                    lambda c, d=dry_only: c[0][0] == "grab" and c[3] and c[3][0] == "plant" and c[3][1]
                    and (abs(c[3][1][0] - 0.2) < 0.05 or abs(c[3][1][0] - 0.7) < 0.05)
                    and (not d or c[3][1][2] < 0.5),
                )
                if grab_soft is not None:
                    return grab_soft
            grab_t = self._find_cand(
                cands,
                lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "plant" and c[3][1] and c[3][1][0] >= 0.9,
            )
            if grab_t is not None:
                return grab_t
            ref_fires = visible_fires or list(self._fires)
            fx, fy = min(ref_fires, key=lambda p: _dist(px, py, p[0], p[1]))
            fetch_cands = [
                p for p in (
                    list(self.burnable_spots)
                    + list(self.item_fuel_spots)
                    + list(self.fuel_spots)
                    + list(self.tree_spots)
                    + [[px + v["dx"], py + v["dy"]] for v in obs["view"]
                       if v.get("plant", 0.0) >= 0.2 or v.get("things", 0.0) > 0]
                )
                if _dist(fx, fy, p[0], p[1]) <= 6 and _dist(px, py, p[0], p[1]) > 1
            ]
            if fetch_cands:
                tx, ty = min(fetch_cands, key=lambda p: _dist(px, py, p[0], p[1]))
                mi = self._bfs_move_idx(obs, cands, tx, ty, stop_dist=1)
                if mi is not None:
                    return mi
            self._fetching_fuel = False

        # Walk adjacent to a visible or remembered fire when cold or proactively returning to a winter hearth.
        if (
            not fire_in_reach
            and not self._fetching_fuel
            and (visible_fires or self._fires)
            and (cold_active or (obs["felt_temp"] < 2.5 and (warmth < 0.90 or (thirst >= 0.42 and hunger >= 0.28))))
        ):
            fire_targets = visible_fires or list(self._fires)
            if fire_targets:
                tx, ty = min(fire_targets, key=lambda p: _dist(px, py, p[0], p[1]))
                mi = self._bfs_move_idx(obs, cands, tx, ty, stop_dist=1)
                if mi is not None:
                    return mi

        # Start fire when cold OR when purposefully practicing a fire skill while cold/cool.
        need_fire = (not fire_in_reach and (cold_active or (warmth < 0.85 and brain.fire_on_purpose < 14 and obs["felt_temp"] < 12.0)))
        can_light = (hunger >= 0.40 and thirst >= 0.40) or (warmth < 0.45 and hunger >= 0.22 and thirst >= 0.22)
        if need_fire and can_light:
            spark_hands = [
                h for h in (0, 1)
                if _is_fire_stone(obs["hands"][h], brain.fire_looks, self.good_stone_hues, self.dud_stone_hues)
            ]
            hard_hands = [h for h in (0, 1) if _is_hard_stone(obs["hands"][h])]
            if len(spark_hands) == 0:
                grab_spark = self._find_cand(
                    cands,
                    lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "item"
                    and _is_fire_stone(c[3][1], brain.fire_looks, self.good_stone_hues, self.dud_stone_hues),
                )
                if grab_spark is not None:
                    return grab_spark
                # Free a non-spark hand (e.g. if holding dud stones or sticks) so Adam can pick up a spark stone.
                if all(h is not None for h in obs["hands"]):
                    drop_i = self._drop_spare_hand(obs, cands, brain.fire_looks)
                    if drop_i is not None:
                        return drop_i
                for p in brain.stone_spots:
                    if _dist(px, py, p[0], p[1]) <= 1 and list(p) not in self._empty_stone_spots:
                        self._add_spot(self._empty_stone_spots, p, limit=32)
                empty_stone_set = {tuple(p) for p in self._empty_stone_spots}
                stone_targets = [p for p in self.stone_spots if tuple(p) not in empty_stone_set] or [
                    p for p in brain.stone_spots
                    if _dist(px, py, p[0], p[1]) > 1 and tuple(p) not in empty_stone_set
                ]
                if not stone_targets:
                    stone_targets = [
                        [px + v["dx"], py + v["dy"]]
                        for v in obs["view"]
                        if v.get("things", 0) > 0
                        and _dist(0, 0, v["dx"], v["dy"]) > 1
                        and (px + v["dx"], py + v["dy"]) not in empty_stone_set
                    ]
                if stone_targets:
                    tx, ty = min(stone_targets, key=lambda p: _dist(*pxy, p[0], p[1]))
                    mi = self._bfs_move_idx(obs, cands, tx, ty, stop_dist=1)
                    if mi is not None:
                        return mi
                ei = self._explore_move_idx(obs, cands)
                if ei is not None:
                    return ei
            elif len(hard_hands) < 2:
                grab_hard = self._find_cand(
                    cands,
                    lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "item"
                    and _is_fire_stone(c[3][1], brain.fire_looks, self.good_stone_hues, self.dud_stone_hues),
                )
                if grab_hard is None:
                    grab_hard = self._find_cand(
                        cands,
                        lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "item" and _is_hard_stone(c[3][1]),
                    )
                if grab_hard is not None:
                    return grab_hard
                if all(h is not None for h in obs["hands"]) and any(
                    r["type"] == "item" and _is_hard_stone(r["f"]) for r in obs["reach"]
                ):
                    drop_i = self._drop_spare_hand(obs, cands, brain.fire_looks)
                    if drop_i is not None:
                        return drop_i
                for p in brain.stone_spots:
                    if _dist(px, py, p[0], p[1]) <= 1 and list(p) not in self._empty_stone_spots:
                        self._add_spot(self._empty_stone_spots, p, limit=32)
                empty_stone_set = {tuple(p) for p in self._empty_stone_spots}
                stone_targets = [p for p in self.stone_spots if tuple(p) not in empty_stone_set] or [
                    p for p in brain.stone_spots
                    if _dist(px, py, p[0], p[1]) > 1 and tuple(p) not in empty_stone_set
                ]
                if not stone_targets:
                    stone_targets = [
                        [px + v["dx"], py + v["dy"]]
                        for v in obs["view"]
                        if v.get("things", 0) > 0
                        and _dist(0, 0, v["dx"], v["dy"]) > 1
                        and (px + v["dx"], py + v["dy"]) not in empty_stone_set
                    ]
                if stone_targets:
                    tx, ty = min(stone_targets, key=lambda p: _dist(*pxy, p[0], p[1]))
                    mi = self._bfs_move_idx(obs, cands, tx, ty, stop_dist=1)
                    if mi is not None:
                        return mi
                ei = self._explore_move_idx(obs, cands)
                if ei is not None:
                    return ei
            else:
                if _has_dry_fuel_in_reach(obs):
                    # If stuck missing >= 10 strikes on a lone corner dry tile, step 1 tile closer to center the 3x3 zone.
                    dry_pts = [
                        (px + r["dx"], py + r["dy"])
                        for r in obs["reach"]
                        if (r["type"] == "item" and r["f"] and r["f"][2] > 0.5 and r["f"][3] > 0.6)
                        or (r["type"] == "plant" and r["f"] and r["f"][2] < 0.5 and r["f"][1] > 0)
                    ]
                    if self._strike_misses >= 8 and len(dry_pts) <= 2:
                        tx, ty = dry_pts[0]
                        if (tx, ty) != (px, py):
                            mi = self._bfs_move_idx(obs, cands, tx, ty, stop_dist=0)
                            if mi is not None:
                                self._strike_misses = 0
                                return mi
                    has_dry_item = any(
                        r["type"] == "item" and r["f"] and r["f"][2] > 0.5 and r["f"][3] > 0.6
                        for r in obs["reach"]
                    )
                    if self._strike_misses >= 14 and not has_dry_item:
                        self._add_spot(self._no_fuel_tiles, [px, py], limit=48)
                        self._strike_misses = 0
                        ei = self._explore_move_idx(obs, cands, brain=brain)
                        if ei is not None:
                            return ei
                    sk_i = self._fire_skill_index(brain, cands, n_plain)
                    if sk_i is not None:
                        return sk_i
                    hit_i = self._find_cand(cands, lambda c: c[0] in (("hit", 0, 1), ("hit", 1, 0)))
                    if hit_i is not None:
                        return hit_i
                else:
                    self._add_spot(self._no_fuel_tiles, [px, py], limit=48)
                    for r in obs["reach"]:
                        if r["type"] == "plant":
                            self._add_spot(self._wet_fuel_spots, [px + r["dx"], py + r["dy"]], limit=48)
                        elif r["type"] == "item":
                            self._add_spot(self._no_fuel_tiles, [px + r["dx"], py + r["dy"]], limit=48)
                    wet_set = {tuple(p) for p in self._wet_fuel_spots}
                    no_fuel_set = {tuple(p) for p in self._no_fuel_tiles}
                    self.item_fuel_spots = [p for p in self.item_fuel_spots if _dist(px, py, p[0], p[1]) > 1]
                    self.fuel_spots = [p for p in self.fuel_spots if _dist(px, py, p[0], p[1]) > 1 and tuple(p) not in wet_set]
                    item_targets = [p for p in self.item_fuel_spots if tuple(p) not in no_fuel_set]
                    fuel_targets = item_targets or [p for p in self.fuel_spots if tuple(p) not in no_fuel_set]
                    if not fuel_targets:
                        thing_views = [
                            [px + v["dx"], py + v["dy"]]
                            for v in obs["view"]
                            if v.get("things", 0.0) > 0
                            and _dist(0, 0, v["dx"], v["dy"]) > 1
                            and (px + v["dx"], py + v["dy"]) not in no_fuel_set
                        ]
                        tree_views = [
                            [px + v["dx"], py + v["dy"]]
                            for v in obs["view"]
                            if v.get("plant", 0.0) >= 0.9
                            and _dist(0, 0, v["dx"], v["dy"]) > 1
                            and (px + v["dx"], py + v["dy"]) not in wet_set
                            and (px + v["dx"], py + v["dy"]) not in no_fuel_set
                        ]
                        plant_views = [
                            [px + v["dx"], py + v["dy"]]
                            for v in obs["view"]
                            if v.get("plant", 0.0) >= 0.2
                            and _dist(0, 0, v["dx"], v["dy"]) > 1
                            and (px + v["dx"], py + v["dy"]) not in wet_set
                            and (px + v["dx"], py + v["dy"]) not in no_fuel_set
                        ]
                        fuel_targets = thing_views or tree_views or plant_views
                    if fuel_targets:
                        tx, ty = min(fuel_targets, key=lambda p: _dist(*pxy, p[0], p[1]))
                        mi = self._bfs_move_idx(obs, cands, tx, ty, stop_dist=1)
                        if mi is not None:
                            return mi
                    ei = self._explore_move_idx(obs, cands, brain=brain)
                    if ei is not None:
                        return ei

        # Proactive rain-safe dry-tinder carry in late autumn/winter (< 8C) when a hand is free.
        if (
            not fire_in_reach
            and ambient < 8.0
            and min(hunger, thirst, energy) >= 0.45
            and warmth >= 0.50
            and any(h is None for h in obs["hands"])
            and not any(_is_dry_fuel_item(h) for h in obs["hands"])
        ):
            grab_dry_bk = self._find_cand(
                cands,
                lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "item"
                and _is_dry_fuel_item(c[3][1]) and _not_hot_item(c[3][1]),
            )
            if grab_dry_bk is not None:
                return grab_dry_bk

        # 3. Safe Personal Chemistry beside live fire, plus fire-free reed->fibre craft in safe states.
        if fire_in_reach:
            chem_i = self._chem_by_fire_idx(brain, obs, cands, allow_drop=(not winter_hearth))
            if chem_i is not None:
                return chem_i
            talk_i = self._fire_talk_idx(brain, obs, cands, fire_in_reach)
            if talk_i is not None:
                return talk_i
        elif (
            not self._pounded_reed
            and not cold_active
            and warmth >= 0.65
            and min(hunger, thirst, energy) >= 0.60
            and health >= 0.80
            and obs["sick"] < 0.5
        ):
            sh = next((h for h in (0, 1) if _is_hard_stone(obs["hands"][h])), None)
            rh = next(
                (
                    h for h in (0, 1)
                    if h != sh and obs["hands"][h] and obs["hands"][h][0] < 0.3
                    and obs["hands"][h][2] > 0.5 and obs["hands"][h][4] >= 1.0
                ),
                None,
            )
            if sh is not None and rh is not None:
                pound_i = self._find_cand(cands, lambda c: c[0] == ("hit", sh, rh))
                if pound_i is not None:
                    return pound_i
            if sh is not None and any(h is None for h in obs["hands"]):
                grab_reed = self._find_cand(
                    cands,
                    lambda c: c[0][0] == "grab" and c[3] and c[3][0] == "plant"
                    and c[3][1] and abs(c[3][1][0] - 0.7) < 0.05,
                )
                if grab_reed is not None:
                    return grab_reed
        if (
            not fire_in_reach
            and not cold_active
            and ambient >= 10.0
            and obs.get("light", 0.0) >= 0.40
            and warmth >= 0.65
            and min(hunger, thirst, energy) >= 0.65
            and health >= 0.80
            and obs["sick"] < 0.5
            and obs["fear"] <= 0.15
        ):
            hyp_i = self._stone_hypothesis_idx(brain, obs, cands, n_plain)
            if hyp_i is not None:
                return hyp_i
        return None
