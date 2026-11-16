"""The world: map, weather, plants, fire and time. The world rules live here."""
import random

from . import items as it
from .noise import fbm

TICKS_PER_DAY = 96            # one tick = 15 minutes
DAYS_PER_SEASON = 30
SEASONS = ("spring", "summer", "autumn", "winter")
SEASON_TEMP = (14.0, 25.0, 11.0, -2.0)

# Ground types
OCEAN, LAKE, RIVER, SAND, SOIL, CLAY, ROCK = range(7)
GROUND_NAMES = ("ocean", "lake", "river", "sand", "soil", "clay", "rock")
WATER = (OCEAN, LAKE, RIVER)
FRESH = (LAKE, RIVER)
# What a bot sees when it looks at the ground (a rough colour), not a name.
GROUND_LOOK = {
    OCEAN: (0.15, 0.3, 0.6), LAKE: (0.2, 0.4, 0.65), RIVER: (0.25, 0.45, 0.7),
    SAND: (0.85, 0.78, 0.55), SOIL: (0.45, 0.35, 0.2), CLAY: (0.6, 0.35, 0.25),
    ROCK: (0.5, 0.5, 0.5),
}

# Plant types
NO_PLANT, GRASS, BUSH, TREE = range(4)
PLANT_NAMES = ("none", "grass", "bush", "tree")
PLANT_SIZE = (0.0, 0.2, 0.5, 1.0)
PLANT_FUEL = (0.0, 0.3, 0.6, 1.0)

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
        self.bots = []
        self.history = []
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

    def walkable(self, i):
        return self.ground[i] not in (OCEAN, LAKE)

    def log(self, text, who=None, kind="event"):
        self.history.append({"tick": self.tick, "who": who, "kind": kind, "text": text})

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

    def temperature(self, i):
        h = self.hour
        daily = -6.0 + 12.0 * clamp(1 - abs(h - 14) / 12)
        t = SEASON_TEMP[self.season] + daily - 20.0 * max(0.0, self.height[i] - 0.4)
        if self.weather != "clear":
            t -= 3.0
        if self.ground[i] in WATER:
            t -= 2.0
        return t

    def heat_near(self, x, y, radius=2):
        heat = 0.0
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if self.inside(x + dx, y + dy):
                    f = self.fires.get(self.idx(x + dx, y + dy))
                    if f:
                        heat += 12.0 / (1 + abs(dx) + abs(dy))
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
        world._make_rivers(4)
        for _ in range(2):
            land = [i for i in range(w * h) if world.ground[i] in (SOIL, CLAY)]
            if land:
                world._make_lake(r.choice(land), 2)

        # Hidden properties: flint and metals underground
        for i in range(w * h):
            if world.ground[i] == ROCK:
                world.flint[i] = r.random() < 0.18
                if r.random() < 0.08:
                    world.under[i] = 1 + r.randrange(3)   # some kind of metal ore
            elif world.ground[i] in (SOIL, CLAY) and r.random() < 0.01:
                world.under[i] = 1 + r.randrange(3)

        # Fruit colours (random per world)
        world.safe_hue = r.random()
        world.poison_hue = (world.safe_hue + 0.25 + 0.5 * r.random()) % 1.0

        # Loose stones and plants
        for i in range(w * h):
            g = world.ground[i]
            if g == ROCK and r.random() < 0.3:
                world.add_item(i, it.stone(world, world.flint[i]))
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
        return world

    def _make_rivers(self, count):
        r = self.rng
        sources = [i for i in range(self.w * self.h)
                   if self.height[i] > 0.6 and self.ground[i] != OCEAN]
        for _ in range(count):
            if not sources:
                return
            cur = r.choice(sources)
            seen = set()
            for _ in range(400):
                if self.ground[cur] in (OCEAN, LAKE):
                    break
                self.ground[cur] = RIVER
                seen.add(cur)
                x, y = self.xy(cur)
                options = [self.idx(x + dx, y + dy) for dx, dy in DIRS4
                           if self.inside(x + dx, y + dy) and self.idx(x + dx, y + dy) not in seen]
                if not options:
                    break
                nxt = min(options, key=lambda j: self.height[j])
                if self.height[nxt] > self.height[cur] + 0.01:
                    self._make_lake(cur, 2)   # water pools in a dip
                    break
                cur = nxt

    def _make_lake(self, center, radius):
        cx, cy = self.xy(center)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                x, y = cx + dx, cy + dy
                if self.inside(x, y) and dx * dx + dy * dy <= radius * radius + 1:
                    i = self.idx(x, y)
                    if self.ground[i] != OCEAN:
                        self.ground[i] = LAKE
                        self.plant[i] = NO_PLANT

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
        self._weather()
        self._plants(r)
        self._fires(r)
        self._items()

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
            if wet:
                self.dry[i] = clamp(self.dry[i] - 0.2)
            else:
                self.dry[i] = clamp(self.dry[i] + dry_rate * 8)
            if k:
                if self.season != 3 and self.dry[i] < 0.8:
                    self.growth[i] = clamp(self.growth[i] + 0.02)
                if self.dry[i] > 0.97 and r.random() < 0.05:
                    self.plant[i] = NO_PLANT
                    continue
                if k == BUSH and self.season in (0, 1) and self.fruit[i] < 5 and r.random() < 0.05:
                    self.fruit[i] += 1
                if k == TREE and r.random() < 0.01:
                    x, y = self.xy(i)
                    dx, dy = r.choice(DIRS8)
                    if self.inside(x + dx, y + dy):
                        self.add_item(self.idx(x + dx, y + dy), it.stick(self, self.dry[i]))
                # spread
                if r.random() < 0.03:
                    x, y = self.xy(i)
                    dx, dy = r.choice(DIRS8)
                    if self.inside(x + dx, y + dy):
                        j = self.idx(x + dx, y + dy)
                        if self.plant[j] == NO_PLANT and self.ground[j] in (SOIL, CLAY, SAND):
                            child = k if (k == GRASS or r.random() < 0.2) else GRASS
                            self.set_plant(j, child)
                            self.growth[j] = 0.1
                            if child == BUSH:
                                self.poison[j] = self.poison[i]
            elif self.ground[i] in (SOIL, CLAY) and r.random() < 0.002:
                self.set_plant(i, GRASS)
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
            if fuel <= 0:
                del self.fires[i]
                self.plant[i] = NO_PLANT
                self.growth[i] = 0.0
                for item in list(self.items.get(i, [])):
                    if item["burn"] > 0.3:
                        self.remove_item(i, item)
            else:
                self.fires[i] = fuel

    def _items(self):
        wet = self.weather != "clear"
        for i, lst in list(self.items.items()):
            for item in list(lst):
                if item["food"] > 0:
                    item["age"] += 1
                if wet:
                    item["dry"] = clamp(item["dry"] - 0.01)
                elif item["burn"] > 0:
                    item["dry"] = clamp(item["dry"] + 0.001)
                if item["lit"] > 0:
                    item["lit"] -= 1
                    self.ignite(i)
                    if item["lit"] <= 0:
                        self.remove_item(i, item)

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
        return world
