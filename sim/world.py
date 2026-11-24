"""The world: map, weather, plants, fire and time. The world rules live here."""
import random

from . import chemistry
from . import items as it
from .noise import fbm
from .water import run_water

TICKS_PER_DAY = 96            # one tick = 15 minutes
DAYS_PER_SEASON = 30
SEASONS = ("spring", "summer", "autumn", "winter")
SEASON_TEMP = (14.0, 25.0, 11.0, -2.0)
FIRE_HEAT = 50.0
WIND_CHILL = 4.0              # cold wind on open ground below 10 degrees (more in storms)
HOLLOW_AT = 5                 # a spot scooped this many times is a hollow (out of the wind)
HOLLOW_WARMTH = 3.0           # a hollow is this much warmer
LOOSE_EARTH = ("sand", "soil", "clay")   # handfuls that blend back into the ground
LOOSE_EARTH_BLENDS = True                # switch, for comparing worlds with/without it
COLD_STORE = 5.0              # below this, fruit lying around ages 4x slower

# Ground types
OCEAN, LAKE, RIVER, SAND, SOIL, CLAY, ROCK = range(7)
GROUND_NAMES = ("ocean", "lake", "river", "sand", "soil", "clay", "rock")
WATER = (OCEAN, LAKE, RIVER)
FRESH = (LAKE, RIVER)
WAVES = {OCEAN: 1.0, LAKE: 0.0, RIVER: 0.0}   # how much the surface moves (seen, not named)
# What a bot sees when it looks at the ground (a rough colour), not a name.
GROUND_LOOK = {
    OCEAN: (0.15, 0.3, 0.6), LAKE: (0.2, 0.4, 0.65), RIVER: (0.25, 0.45, 0.7),
    SAND: (0.85, 0.78, 0.55), SOIL: (0.45, 0.35, 0.2), CLAY: (0.6, 0.35, 0.25),
    ROCK: (0.5, 0.5, 0.5),
}

# Plant types
NO_PLANT, GRASS, BUSH, TREE, REED = range(5)
PLANT_NAMES = ("none", "grass", "bush", "tree", "reed")
PLANT_SIZE = (0.0, 0.2, 0.5, 1.0, 0.7)
# Reeds (Nov 23, Dennis): tall stringy plants that live only on wet ground next to fresh
# water; they sprout there and spread along the water by themselves.
REEDS = True
# Seeds (Nov 23, plant biology): every fruit holds a seed. When fallen fruit has rotted
# away, its seed lies in the ground. It sprouts only on soil or clay (sand rarely) that
# is moist, warm enough and has room and light (no plant already there); in winter it
# waits. A seed that waits too long dies. The young bush is the same kind as its parent
# (poisonous or not). Bushes drop a little fruit by themselves in autumn.
SEEDS = True
SEED_ROT_AWAY = 3          # fruit lying out this many rot-times is gone, leaving its seed
SEED_WAIT_DAYS = 40        # outside winter, a seed lasts this long in the ground
# Drought (Nov 23 fix): before, a plant on ground drier than 0.97 died at once (5% per
# look), so a few dry days wiped out almost every bush and tree (386 -> 42 bushes in 30
# days). Now a plant on very dry ground wilts (loses growth) and dies only when it has
# none left; deep roots last longer (tree slowest), and ground next to fresh water dries
# out half as fast.
WILT = {1: 0.03, 2: 0.003, 3: 0.003, 4: 0.03}      # grass, bush, tree, reed: growth lost per look
GENTLE_DROUGHT = True
# Winter physics (Nov 24, Dennis: "winter physics first"). General rules, no recipes:
#  - Water freezes when its spot is below its freezing point: fresh water at 0, sea water
#    (salty) only below -4. Ice grows on cold nights and thins when it warms (per tile,
#    0..1). Thick ice (0.6+) can be walked on; through ice (0.3+) nobody can drink.
#  - Hitting ice with something hard breaks a hole (that spot's ice is gone) and a piece of
#    ice comes loose. Pieces of ice and handfuls of snow melt away above 0.
#  - Rain falling where it's below 0 is snow: it piles up (0..1) and melts when it warms.
#    A handful of snow can be scooped from a snowy spot. Deep snow is tiring to walk in.
# Off (Nov 24, Dennis: "stop winter for now"; later, once he can speak, put him through a
# winter so he feels it and understands it). Frost weathering still works without it.
WINTER_PHYSICS = False
FREEZE_FRESH = 0.0
FREEZE_SEA = -4.0
WALK_ON_ICE = 0.6
# Frost weathering (Nov 24, Dennis): water freezing in cracks breaks stones off bare rock in
# freezing weather; a loose stone rolls downhill, and a river it reaches carries it
# downstream (spark stones only where the rock gives sparks). This keeps bringing stones
# down from the high rock to the low land and water where he lives.
FROST_WEATHERING = True
FROST_BREAK = 0.0003       # chance per look at a freezing bare-rock tile
FROST_MAX = 600            # stones frost may make in a world (keeps it from filling up)
DRINK_BLOCKED = 0.3
# Life spans and light (same fix): every plant can die of old age (chance per look, about
# its life span on average), and a young tree can't take root where 3+ trees already
# shade the spot. Ground next to fresh water never dries past 0.85 (water just below).
LIFE_DAYS = {1: 90, 2: 360, 3: 720, 4: 180}       # grass, bush, tree, reed
LOOKS_PER_DAY = 12                                # each tile is looked at ~12 times a day
PLANT_FUEL = (0.0, 0.3, 0.6, 1.0, 0.4)

DIRS8 = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
DIRS4 = ((0, -1), (1, 0), (0, 1), (-1, 0))


def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


class World:
    def __init__(self, seed, w=96, h=96):
        self.seed = seed
        self.w, self.h = w, h
        self.rng = random.Random(seed)
        self.tick = 0
        self.weather = "clear"
        self.next_id_value = 1
        n = w * h
        self.height = [0.0] * n
        self.ground = [SOIL] * n
        self.flint = [False] * n          # rock that gives sparks (hidden)
        self.under = [0] * n              # hidden metal underground (0 = none)
        self.plant = [NO_PLANT] * n
        self.growth = [0.0] * n
        self.dry = [0.0] * n
        self.fruit = [0] * n
        self.poison = [False] * n         # poisonous bush species (hidden)
        self.items = {}                   # tile index -> list of items
        self.fires = {}                   # tile index -> fuel left
        self.flashes = set()              # tiles with a spark this tick (anyone nearby sees it)
        self.bots = []
        self.history = []
        self.exams = []                   # physics exam results (exams.py)
        self.bio_exams = []               # biology exam results (bioexams.py)
        self.footsteps = {}               # where the main bot spends time (books.py)
        self.books = {}                   # state of the two books (books.py)
        self.chem_firsts = []             # materials that have existed (chemistry.py)
        self.dug = {}                     # tile index -> how many times it was scooped
        self.seeds = {}                   # tile index -> [plant kind, poison, days waited]
        self.ice = {}                     # water tile -> ice 0..1 (winter physics)
        self.snow = {}                    # land tile -> snow 0..1
        self.winter_level = None          # training island only (sim/training.py)
        self.winter_fails = 0
        self.graduated = 0
        self.sounds = []                  # words said this tick (language.py)
        self.teacher = {}                 # the teacher's record per learner (language.py)
        self.glyphs = {}                  # this world's letter shapes (language.py)
        # Fruit colour per species differs every world, so the bot can't know
        # which colour is safe before it tries.
        self.safe_hue = 0.0
        self.poison_hue = 0.0

    # ---------- helpers ----------
    def new_id(self):
        v = self.next_id_value
        self.next_id_value += 1
        return v

    def idx(self, x, y):
        return y * self.w + x

    def xy(self, i):
        return i % self.w, i // self.w

    def inside(self, x, y):
        return 0 <= x < self.w and 0 <= y < self.h

    def is_rock(self, i):
        return self.ground[i] == ROCK

    def is_sea(self, i):
        return self.ground[i] == OCEAN

    def walkable(self, i):
        if self.ground[i] in (OCEAN, LAKE):
            return WINTER_PHYSICS and self.ice.get(i, 0) >= WALK_ON_ICE      # thick ice holds
        return True

    def log(self, text, who=None, kind="event"):
        self.history.append({"tick": self.tick, "who": who, "kind": kind, "text": text})

    def first_made(self, item, how, who=None):
        """The first fibre, cord, cloth or sheet ever made goes in the history log (as a
        new material, like the chemistry firsts)."""
        seen = getattr(self, "chem_firsts", None)
        if seen is None or item["kind"] in seen:
            return
        seen.append(item["kind"])
        who = who if who is not None else item.get("maker")
        name = next((b.name for b in self.bots if b.id == who), None)
        by = f", by {name}" if name else ""
        self.log(f"Craft: the first {item['kind']} in this world formed (from {how}{by}).",
                 who=who, kind="chemistry")

    # ---------- time ----------
    @property
    def day(self):
        return self.tick // TICKS_PER_DAY

    @property
    def hour(self):
        return (self.tick % TICKS_PER_DAY) * 24.0 / TICKS_PER_DAY

    @property
    def season(self):
        return (self.day // DAYS_PER_SEASON) % 4

    @property
    def year(self):
        return self.day // (DAYS_PER_SEASON * 4)

    def light(self):
        """0 at midnight, 1 at noon."""
        h = self.hour
        if 6 <= h < 18:
            return clamp(1 - abs(h - 12) / 6 + 0.2)
        return 0.05

    def air_temperature(self):
        """Air temperature at sea level right now (no local effects)."""
        daily = -6.0 + 12.0 * clamp(1 - abs(self.hour - 14) / 12)
        return (SEASON_TEMP[self.season] + training.winter_ease(self) + daily
                - (3.0 if self.weather != "clear" else 0.0))

    def temperature(self, i):
        h = self.hour
        daily = -6.0 + 12.0 * clamp(1 - abs(h - 14) / 12)
        t = (SEASON_TEMP[self.season] + training.winter_ease(self) + daily
             - 20.0 * max(0.0, self.height[i] - 0.4))
        if self.weather != "clear":
            t -= 3.0
        if self.ground[i] in WATER:
            t -= 2.0
        return t

    def hollow(self, i):
        return self.dug.get(i, 0) >= HOLLOW_AT

    def wind_chill(self, x, y):
        """Cold wind on open ground. Things lying on the 4 tiles around (sticks, stones,
        lumps: anything solid) block it, one side each; a hollow is out of the wind."""
        i = self.idx(x, y)
        if self.hollow(i):
            return 0.0
        air = self.temperature(i)
        if air >= 10:
            return 0.0
        chill = WIND_CHILL + (3.0 if self.weather == "storm" else 0.0)
        sides = 0
        for dx, dy in DIRS4:
            if self.inside(x + dx, y + dy):
                if any(t["hard"] > 0.2 or t["length"] > 0.5
                       for t in self.items.get(self.idx(x + dx, y + dy), [])):
                    sides += 1
        return chill * (1 - sides / 4)

    def heat_near(self, x, y, radius=2):
        """How much warmer a fire makes it nearby: about +25 degrees right next to one,
        +12 two steps away (like a campfire; was +6 next to one, too weak for winter)."""
        heat = 0.0
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if self.inside(x + dx, y + dy):
                    f = self.fires.get(self.idx(x + dx, y + dy))
                    if f:
                        heat += FIRE_HEAT / (1 + abs(dx) + abs(dy))
        return heat

    # ---------- generation ----------
    @classmethod
    def generate(cls, seed, w=96, h=96):
        world = cls(seed, w, h)
        r = world.rng
        hn = fbm(w, h, seed, octaves=5, base_scale=w / 3)
        mn = fbm(w, h, seed + 7, octaves=3, base_scale=w / 4)
        for y in range(h):
            for x in range(w):
                i = world.idx(x, y)
                dx = abs(x - (w - 1) / 2) / (w / 2)
                dy = abs(y - (h - 1) / 2) / (h / 2)
                edge = max(dx, dy)
                v = 0.15 + hn[i] * 0.9 - max(0.0, edge - 0.7) * 2.5
                world.height[i] = v
                if v < 0.3:
                    g = OCEAN
                elif v < 0.34:
                    g = SAND
                elif v > 0.68:
                    g = ROCK
                elif mn[i] > 0.62 and v < 0.5:
                    g = CLAY
                else:
                    g = SOIL
                world.ground[i] = g
        # Hidden properties: flint and metals underground
        for i in range(w * h):
            if world.ground[i] == ROCK:
                world.flint[i] = r.random() < 0.18
                if r.random() < 0.08:
                    world.under[i] = 1 + r.randrange(3)   # some kind of metal ore
            elif world.ground[i] in (SOIL, CLAY) and r.random() < 0.01:
                world.under[i] = 1 + r.randrange(3)

        # Rivers and lakes are not placed: rain runs downhill and makes them.
        rivers, lakes, pebbles = run_water(world, seed)
        for i in rivers:
            world.ground[i] = RIVER
        for i in lakes:
            world.ground[i] = LAKE
        # Rivers drop the pebbles they wore off the rock upstream.
        for i in sorted(pebbles):
            rock_share, flint_share = pebbles[i]
            if r.random() < min(0.5, 3.0 * rock_share):
                pebble = it.stone(world, r.random() < flint_share)
                pebble["sharp"] *= 0.3            # water rounds them off
                world.add_item(i, pebble)

        # Fruit colours (random per world)
        world.safe_hue = r.random()
        world.poison_hue = (world.safe_hue + 0.25 + 0.5 * r.random()) % 1.0

        # Loose stones and plants
        for i in range(w * h):
            g = world.ground[i]
            if g == ROCK and r.random() < 0.3:
                world.add_item(i, it.stone(world, world.flint[i], ore=world.under[i] > 0))
            elif g in (SAND, SOIL) and r.random() < 0.03:
                world.add_item(i, it.stone(world, r.random() < 0.05))
            if g in (SOIL, CLAY):
                m = mn[i]
                roll = r.random()
                if roll < 0.08 + 0.15 * m:
                    world.set_plant(i, TREE)
                elif roll < 0.18 + 0.15 * m:
                    world.set_plant(i, BUSH)
                    world.poison[i] = r.random() < 0.3
                elif roll < 0.75:
                    world.set_plant(i, GRASS)
            elif g == SAND and r.random() < 0.1:
                world.set_plant(i, GRASS)
        if REEDS:
            for i in range(w * h):
                if world.ground[i] in (SOIL, CLAY, SAND) and world.by_fresh_water(i) and r.random() < 0.4:
                    world.set_plant(i, REED)
        return world

    def _freeze(self, i, wet):
        """Ice on water, snow on land: one look at one tile (~12 a day)."""
        t = self.temperature(i)
        if not WINTER_PHYSICS:                           # only frost breaking stones off rock
            if FROST_WEATHERING and t < 0 and self.ground[i] == ROCK and self.rng.random() < FROST_BREAK \
                    and getattr(self, "frost_stones", 0) < FROST_MAX:
                self._frost_break(i)
            return
        if self.ground[i] in WATER:
            fp = FREEZE_SEA if self.ground[i] == OCEAN else FREEZE_FRESH
            ice = self.ice.get(i, 0.0)
            if t < fp:
                ice = min(1.0, ice + 0.03 * (fp - t) / 4)
            elif ice:
                ice -= 0.04 * (t - fp) / 4 + 0.01
            if ice > 0.001:
                self.ice[i] = ice
            elif i in self.ice:
                del self.ice[i]
            return
        if FROST_WEATHERING and t < 0 and self.ground[i] == ROCK and self.rng.random() < FROST_BREAK \
                and getattr(self, "frost_stones", 0) < FROST_MAX:
            self._frost_break(i)
        sn = self.snow.get(i, 0.0)
        if wet and t < 0:
            sn = min(1.0, sn + 0.08)                      # it snows instead of raining
        elif sn and (t > 0 or i in self.fires):
            sn -= 0.03 * max(t, 2) / 4 + 0.005
        if sn > 0.001:
            self.snow[i] = sn
        elif i in self.snow:
            del self.snow[i]

    def _frost_break(self, i):
        """A stone breaks off rock i, rolls downhill and may be carried by a river."""
        stone = it.stone(self, self.flint[i])
        rolled = carried = 0
        while rolled < 8 and carried < 30:
            x, y = self.xy(i)
            nbrs = [self.idx(x + dx, y + dy) for dx, dy in DIRS8 if self.inside(x + dx, y + dy)]
            j = min(nbrs, key=lambda k: self.height[k])
            if self.ground[i] == RIVER:              # the river carries it downstream
                if self.ground[j] == OCEAN:
                    return                           # lost to the sea
                if self.ground[j] == LAKE or self.height[j] >= self.height[i]:
                    break                            # the river slows: it settles here
                i, carried = j, carried + 1
                stone["sharp"] *= 0.9                # water rounds it off
                continue
            if self.height[j] >= self.height[i] - 0.004 or self.ground[j] in (OCEAN, LAKE):
                break                                # flat enough: it stops rolling
            i, rolled = j, rolled + 1
        self.add_item(i, stone)
        self.frost_stones = getattr(self, "frost_stones", 0) + 1
        if self.frost_stones == 1:
            x, y = self.xy(i)
            self.log(f"Frost broke the first stone off the rock; it came to rest at ({x},{y}).",
                     kind="frost")

    def _shade(self, i):
        x, y = self.xy(i)
        return sum(1 for dx, dy in DIRS8 if self.inside(x + dx, y + dy)
                   and self.plant[self.idx(x + dx, y + dy)] == TREE)

    def near_water(self, i):
        """by_fresh_water, remembered for a day (water moves slowly)."""
        day = self.tick // TICKS_PER_DAY
        cache = getattr(self, "_near_cache", None)
        if cache is None or cache[0] != day:
            cache = (day, {})
            self._near_cache = cache
        v = cache[1].get(i)
        if v is None:
            v = cache[1][i] = self.by_fresh_water(i)
        return v

    def by_fresh_water(self, i):
        x, y = self.xy(i)
        for dx, dy in DIRS8:
            if self.inside(x + dx, y + dy) and self.ground[self.idx(x + dx, y + dy)] in FRESH:
                return True
        return False

    # ---------- things on tiles ----------
    def set_plant(self, i, kind):
        self.plant[i] = kind
        self.growth[i] = 0.5 + 0.5 * self.rng.random() if kind else 0.0
        self.dry[i] = 0.2 * self.rng.random()
        self.fruit[i] = self.rng.randrange(4) if kind == BUSH else 0

    def add_item(self, i, item):
        self.items.setdefault(i, []).append(item)

    def remove_item(self, i, item):
        lst = self.items.get(i)
        if lst and item in lst:
            lst.remove(item)
            if not lst:
                del self.items[i]

    def ignite(self, i, cause=None):
        """Try to start a fire on tile i. Returns True if it caught."""
        if i in self.fires:
            return True
        fuel = 0.0
        if self.plant[i] and self.dry[i] > 0.5:
            fuel += PLANT_FUEL[self.plant[i]] * self.growth[i]
        for item in self.items.get(i, []):
            if it.is_flammable(item):
                fuel += 0.3
        if fuel <= 0:
            return False
        self.fires[i] = fuel
        return True

    # ---------- one tick of the world rules ----------
    def step_world(self):
        r = self.rng
        self.tick += 1
        self.flashes = set()
        self.sounds = []
        self._weather()
        self._plants(r)
        self._fires(r)
        self._items()
        self._settle_ground()
        if SEEDS and self.tick % TICKS_PER_DAY == TICKS_PER_DAY // 2:
            self._seeds(r)

    def _weather(self):
        r = self.rng
        s = self.season
        rain_chance = (0.004, 0.002, 0.005, 0.003)[s]
        if self.weather == "clear":
            if r.random() < rain_chance:
                self.weather = "storm" if (s == 1 and r.random() < 0.4) else "rain"
        elif r.random() < 0.02:
            self.weather = "clear"
        if self.weather == "storm" and r.random() < 0.02:
            i = r.randrange(self.w * self.h)
            if self.ignite(i):
                if not any(e["kind"] == "lightning_fire" for e in self.history):
                    x, y = self.xy(i)
                    self.log(f"Lightning struck at ({x},{y}) and started a fire.",
                             kind="lightning_fire")

    def _plants(self, r):
        n = self.w * self.h
        wet = self.weather != "clear"
        dry_rate = (0.003, 0.008, 0.004, 0.001)[self.season]
        for _ in range(n // 8):
            i = r.randrange(n)
            k = self.plant[i]
            if WINTER_PHYSICS or FROST_WEATHERING:
                self._freeze(i, wet)
            if wet:
                self.dry[i] = clamp(self.dry[i] - 0.2)
            else:
                near = GENTLE_DROUGHT and self.near_water(i)
                self.dry[i] = clamp(self.dry[i] + dry_rate * (4 if near else 8), 0.0, 0.85 if near else 1.0)
            if k == REED and not self.near_water(i):
                self.plant[i] = NO_PLANT              # the water it lived by is gone
                continue
            if k:
                if self.season != 3 and self.dry[i] < 0.8:
                    self.growth[i] = clamp(self.growth[i] + 0.02)
                if GENTLE_DROUGHT:
                    if r.random() < 1 / (LIFE_DAYS[k] * LOOKS_PER_DAY):
                        self.plant[i] = NO_PLANT              # old age
                        self.growth[i] = 0.0
                        continue
                    if self.dry[i] > 0.9:
                        self.growth[i] -= WILT[k]                 # wilting
                        if self.growth[i] <= 0:
                            self.plant[i] = NO_PLANT
                            self.growth[i] = 0.0
                            continue
                elif self.dry[i] > 0.97 and r.random() < 0.05:
                    self.plant[i] = NO_PLANT
                    continue
                if k == BUSH and self.season in (0, 1) and self.fruit[i] < 5 and r.random() < 0.05:
                    self.fruit[i] += 1
                if SEEDS and k == BUSH and self.season == 2 and self.fruit[i] > 0 and r.random() < 0.006:
                    x, y = self.xy(i)                   # ripe fruit falls next to the bush
                    dx, dy = r.choice(DIRS8)
                    if self.inside(x + dx, y + dy):
                        self.fruit[i] -= 1
                        hue = self.poison_hue if self.poison[i] else self.safe_hue
                        self.add_item(self.idx(x + dx, y + dy), it.fruit(self, self.poison[i], hue))
                if k == TREE and r.random() < (0.0015 if GENTLE_DROUGHT else 0.01):   # (more trees live now)
                    x, y = self.xy(i)
                    dx, dy = r.choice(DIRS8)
                    if self.inside(x + dx, y + dy):
                        self.add_item(self.idx(x + dx, y + dy), it.stick(self, self.dry[i]))
                # spread (bushes only by the seeds in their fruit, when seeds are on;
                # nothing spreads in winter)
                if r.random() < 0.03 and not (SEEDS and k == BUSH) and not (SEEDS and self.season == 3):
                    x, y = self.xy(i)
                    dx, dy = r.choice(DIRS8)
                    if self.inside(x + dx, y + dy):
                        j = self.idx(x + dx, y + dy)
                        if self.plant[j] == NO_PLANT and self.ground[j] in (SOIL, CLAY, SAND):
                            child = k if (k == GRASS or r.random() < 0.2) else GRASS
                            if child == TREE and GENTLE_DROUGHT and self._shade(j) >= 3:
                                child = GRASS                 # too dark under the trees
                            if k == REED:
                                if not self.by_fresh_water(j):
                                    continue
                                child = REED
                            self.set_plant(j, child)
                            self.growth[j] = 0.1
                            if child == BUSH:
                                self.poison[j] = self.poison[i]
            elif self.ground[i] in (SOIL, CLAY) and r.random() < 0.002 \
                    and not (SEEDS and (self.season == 3 or self.dry[i] > 0.6)):   # not in winter or dust
                self.set_plant(i, REED if REEDS and self.by_fresh_water(i) else GRASS)
                self.growth[i] = 0.1

    def _fires(self, r):
        if not self.fires:
            return
        wet = self.weather != "clear"
        for i, fuel in list(self.fires.items()):
            fuel -= 0.15 if wet else 0.02
            x, y = self.xy(i)
            for dx, dy in DIRS4:
                if self.inside(x + dx, y + dy):
                    j = self.idx(x + dx, y + dy)
                    if j not in self.fires and self.plant[j] and r.random() < 0.05 * self.dry[j]:
                        self.ignite(j)
            if any(item["lit"] > 0 for item in self.items.get(i, [])):
                fuel = max(fuel, 0.05)   # things burning on the tile keep the fire going
            if fuel <= 0:
                del self.fires[i]
                self.plant[i] = NO_PLANT
                self.growth[i] = 0.0
            else:
                self.fires[i] = fuel

    def _seeds(self, r):
        """Once a day at noon: seeds in the ground sprout, wait, or die."""
        for i, (kind, poison, waited) in list(self.seeds.items()):
            if self.season == 3:
                continue                                  # winter: they wait, asleep
            ground_ok = self.ground[i] in (SOIL, CLAY) or (self.ground[i] == SAND and r.random() < 0.3)
            moist = self.dry[i] < 0.5
            warm = self.temperature(i) > 6
            room = self.plant[i] == NO_PLANT and i not in self.fires
            if ground_ok and moist and warm and room and r.random() < 0.3:
                del self.seeds[i]
                self.set_plant(i, kind)
                self.fruit[i] = 0
                self.growth[i] = 0.05
                self.poison[i] = poison
                if not any(e["kind"] == "first_sprout" for e in self.history):
                    x, y = self.xy(i)
                    self.log(f"Biology: the first seed sprouted, at ({x},{y}): a young bush grew "
                             "where fallen fruit had rotted.", kind="first_sprout")
                continue
            waited += 1
            if waited > SEED_WAIT_DAYS:
                del self.seeds[i]                         # it waited too long and died
            else:
                self.seeds[i] = [kind, poison, waited]

    def _settle_ground(self):
        if self.dug and self.tick % (6 * TICKS_PER_DAY) == 0:
            for i in list(self.dug):
                self.dug[i] -= 1
                if self.dug[i] <= 0:
                    del self.dug[i]

    def _items(self):
        """Things on the ground: rot, rain, and chemistry (heat, burning, ...)."""
        wet = self.weather != "clear"
        soak = self.tick % 24 == 0
        air = self.air_temperature()
        r = self.rng
        for i, lst in list(self.items.items()):
            fire = chemistry.fire_temperature(self, i) if i in self.fires else None
            for item in list(lst):
                if item["food"] > 0:
                    item["age"] += 0.25 if air < COLD_STORE else 1   # the cold keeps food
                    it.ripen(item)
                    if SEEDS and item.get("seed") and item["age"] > SEED_ROT_AWAY * it.ROT_TICKS \
                            and item["lit"] <= 0 and item["heat"] < 60:
                        # It has rotted away; the seed inside is left in the ground.
                        self.remove_item(i, item)
                        if self.ground[i] not in WATER and i not in self.seeds:
                            self.seeds[i] = [BUSH, bool(item["poison"]), 0]
                        continue
                    if item["was"] in ("meat", "fish") and item["age"] > SEED_ROT_AWAY * it.ROT_TICKS \
                            and item["lit"] <= 0 and item["heat"] < 60:
                        self.remove_item(i, item)          # rotted away
                        continue
                if soak:
                    chemistry.weather(item, wet)
                    if it.settle(item):
                        self.first_made(item, "dried pressed reeds")
                    # Dead plant stuff lying around slowly rots away (about 2 months).
                    if (item["was"] in ("stick", "grass", "reed") and item["lit"] <= 0 and item["heat"] < 60
                            and r.random() < 1 / 240):     # (burning or hot things don't rot)
                        self.remove_item(i, item)
                        continue
                    # A dropped handful of loose earth blends back into the ground (about
                    # 10 days); fired clay and hot things don't.
                    if (LOOSE_EARTH_BLENDS and item["was"] in LOOSE_EARTH and not item["fused"] and item["heat"] < 60
                            and self.ground[i] > 2 and r.random() < 1 / 40):
                        self.remove_item(i, item)
                        continue
                if (WINTER_PHYSICS and item["was"] in ("ice", "snow") and fire is None
                        and self.temperature(i) > 0 and r.random() < it.MELT[item["was"]]):
                    self.remove_item(i, item)    # melted away into the ground
                    continue
                if fire is None and item["lit"] <= 0 and item["heat"] < 40:
                    item["heat"] = air          # just sits at air temperature
                    continue
                if not chemistry.step(self, item, air, fire):
                    self.remove_item(i, item)
                    continue
                if item["lit"] > 0 and i not in self.fires:
                    self.ignite(i)

    # ---------- saving ----------
    def to_dict(self):
        state = self.rng.getstate()
        return {
            "seed": self.seed, "w": self.w, "h": self.h, "tick": self.tick,
            "weather": self.weather, "next_id": self.next_id_value,
            "rng": [state[0], list(state[1]), state[2]],
            "height": self.height, "ground": self.ground, "flint": self.flint,
            "under": self.under, "plant": self.plant, "growth": self.growth,
            "dry": self.dry, "fruit": self.fruit, "poison": self.poison,
            "items": {str(k): v for k, v in self.items.items()},
            "fires": {str(k): v for k, v in self.fires.items()},
            "safe_hue": self.safe_hue, "poison_hue": self.poison_hue,
            "bots": [b.to_dict() for b in self.bots],
            "history": self.history,
            "exams": self.exams, "bio_exams": self.bio_exams, "footsteps": self.footsteps, "books": self.books,
            "chem_firsts": self.chem_firsts, "teacher": self.teacher, "glyphs": self.glyphs,
            "dug": {str(k): v for k, v in self.dug.items()},
            "seeds": {str(k): v for k, v in self.seeds.items()},
            "ice": {str(k): round(v, 3) for k, v in self.ice.items()},
            "animals": [a.to_dict() for a in getattr(self, "animals", []) if a.alive],
            "animal_log": getattr(self, "animal_log", []),
            "animal_deaths": getattr(self, "animal_deaths", {}),
            "carrion": {str(k): v for k, v in getattr(self, "carrion", {}).items()},
            "frost_stones": getattr(self, "frost_stones", 0),
            "snow": {str(k): round(v, 3) for k, v in self.snow.items()},
            "winter_level": self.winter_level, "winter_fails": self.winter_fails,
            "graduated": self.graduated,
        }

    @classmethod
    def from_dict(cls, d):
        from .bots import Bot
        world = cls(d["seed"], d["w"], d["h"])
        world.tick, world.weather = d["tick"], d["weather"]
        world.next_id_value = d["next_id"]
        s = d["rng"]
        world.rng.setstate((s[0], tuple(s[1]), s[2]))
        for key in ("height", "ground", "flint", "under", "plant", "growth",
                    "dry", "fruit", "poison", "safe_hue", "poison_hue", "history"):
            setattr(world, key, d[key])
        world.items = {int(k): v for k, v in d["items"].items()}
        world.fires = {int(k): v for k, v in d["fires"].items()}
        world.bots = [Bot.from_dict(b) for b in d["bots"]]
        world.exams = d.get("exams", [])
        world.bio_exams = d.get("bio_exams", [])
        world.footsteps = d.get("footsteps", {})
        world.books = d.get("books", {})
        world.chem_firsts = d.get("chem_firsts", [])
        world.teacher = d.get("teacher", {})
        world.glyphs = d.get("glyphs", {})
        world.dug = {int(k): v for k, v in d.get("dug", {}).items()}
        world.seeds = {int(k): v for k, v in d.get("seeds", {}).items()}
        world.ice = {int(k): v for k, v in d.get("ice", {}).items()}
        from . import animals
        world.animals = [animals.Animal.from_dict(a) for a in d.get("animals", [])]
        world.animal_log = d.get("animal_log", [])
        world.animal_deaths = d.get("animal_deaths", {})
        world.carrion = {int(k): v for k, v in d.get("carrion", {}).items()}
        world.frost_stones = d.get("frost_stones", 0)
        animals.reindex(world)
        world.snow = {int(k): v for k, v in d.get("snow", {}).items()}
        world.winter_level = d.get("winter_level")
        world.winter_fails = d.get("winter_fails", 0)
        world.graduated = d.get("graduated", 0)
        return world


from . import training  # noqa: E402  (winter levels on the training island)
