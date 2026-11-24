"""Animals (Nov 24, Dennis: "then animals"): biology part 2.

Three kinds of creature, all following the same general rules (no scripted behaviour
toward Adam, no hand-placed herds after the world is made):

  grazer  eats grass where it stands (not under deep snow), runs from hunters and from
          anyone big coming close.
  hunter  eats grazers: when hungry it goes after the nearest one and tries to catch it;
          a starving hunter may bite whoever is next to it, and anything that hits it
          may get bitten back.
  fish    lives in lakes and rivers; under ice it can't be reached.

Every creature gets hungry, ages, and dies of hunger, old age or being caught. Grazers
and hunters breed in spring and summer when grown, fed and near another of their kind;
fish when there's room in the water. The young get their parents' traits (size, speed,
wariness, colour) averaged, with small random differences. Nobody decides who lives:
hunters catch the slow and careless, big bodies need more food, so the traits of each
kind can drift over generations by themselves (natural selection, not scripted).

A creature whose body fails from a blow leaves meat and a hide where it fell. Raw meat
carries something that makes you sick (hidden), which heat breaks down (the same
chemistry rule that makes poison fruit safe when cooked). A hide is soft and warm worn.

Adam senses creatures as "someone" (the same senses as other bots: health, size, colour),
can hit them, and can try to grab a fish from water next to him.
"""
from . import items as it
from .world import BUSH, DIRS8, GRASS, LAKE, NO_PLANT, RIVER, TICKS_PER_DAY, TREE, WATER

ANIMALS = True             # on (Nov 24, HISTORY 78): balanced over 4 years, no harm to Adam
KINDS = ("grazer", "hunter", "fish")
START = {"grazer": 1 / 30, "hunter": 1 / 700, "fish": 1 / 25}      # per suitable tile
STEP_EVERY = 2                                    # each creature acts every 2 ticks
LIFE_DAYS = {"grazer": 240, "hunter": 360, "fish": 150}
ADULT_DAYS = {"grazer": 25, "hunter": 50, "fish": 15}
BURN_DAYS = {"grazer": 6, "hunter": 16, "fish": 40}  # days from full to empty, size 1
WINTER_BURN = {"grazer": 1.2, "hunter": 0.6, "fish": 0.5}   # hunters and fish slow down in the cold
MATE_RANGE = {"grazer": 2, "hunter": 8, "fish": 0}         # how far they find a mate
CROWD = {"grazer": 4, "hunter": 2, "fish": 2}   # no breeding with this many of its kind close by
CROWD_RANGE = {"grazer": 3, "hunter": 8, "fish": 3}   # ...within this many tiles (hunters: territory)
COVER = 0.3                # catch chance x this when the grazer stands among bushes or trees
CATCH_BASE = 0.12          # how often a hunt at close range succeeds (before speed/wariness)
HUNT_BELOW = 0.6           # hunters hunt when their energy is below this
# (Tuned Nov 24, HISTORY 76: territory + cover + these keep all three kinds alive in waves.)
HUNTERS_FISH = True        # a hungry hunter with no grazer in sight fishes at the water's edge
SEEK_MATES = True          # in spring/summer a well-fed hunter heads for the nearest other hunter
MATE_SEARCH = 20           # ...if one is within this many tiles
# Newcomers over the sea ice (Nov 24): a small island loses kinds by bad luck; real islands
# get newcomers. In winter, where the sea along the coast is frozen thick (winter physics),
# a grazer or hunter now and then walks in from beyond the map, while its kind is scarce.
ICE_ARRIVALS = True
SCARCE = {"grazer": 30, "hunter": 4}
ARRIVE_CHANCE = 0.08       # per day, per scarce kind, when there's thick sea ice by land
CARRION_DAYS = 10          # a body that died of hunger or age lies this long for scavengers
SEE = {"grazer": 5, "hunter": 10, "fish": 2}
MUTATE = 0.06
HIDE_KEEP = 0.25           # a worn hide: warmth loss x this (cloth 0.26, grass bundle 0.5)


class Animal:
    """A creature with a rule-based body. Looks like 'someone' to Adam."""
    is_main = False
    brain = None

    def __init__(self, aid, kind, x, y, genes, age=0):
        self.id, self.kind, self.x, self.y = aid, kind, x, y
        self.genes = genes
        self.age = age
        self.energy = 0.8
        self.health = 1.0
        self.alive = True
        self.angry = 0            # ticks it stays ready to bite back after being hit
        self.hit_by = None

    @property
    def name(self):
        from . import language
        return language.vocab()["things"].get(self.kind, self.kind)

    def to_dict(self):
        return {"id": self.id, "kind": self.kind, "x": self.x, "y": self.y, "genes": self.genes,
                "age": self.age, "energy": self.energy, "health": self.health, "angry": self.angry}

    @classmethod
    def from_dict(cls, d):
        a = cls(d["id"], d["kind"], d["x"], d["y"], d["genes"], d["age"])
        a.energy, a.health, a.angry = d["energy"], d["health"], d.get("angry", 0)
        return a


def _genes(r, kind):
    hue = {"grazer": 0.09, "hunter": 0.02, "fish": 0.5}[kind]
    return {"size": round(0.8 + 0.4 * r.random(), 3), "speed": round(0.3 + 0.4 * r.random(), 3),
            "wary": round(0.3 + 0.4 * r.random(), 3), "hue": round((hue + 0.04 * r.random()) % 1, 3)}


def _child_genes(r, a, b):
    g = {}
    for k in ("size", "speed", "wary"):
        v = (a[k] + b[k]) / 2 + r.gauss(0, MUTATE)
        g[k] = round(max(0.2, min(2.0 if k == "size" else 1.0, v)), 3)
    g["hue"] = round(((a["hue"] + b["hue"]) / 2 + r.gauss(0, 0.01)) % 1, 3)
    return g


def _lives_on(world, kind, i):
    if kind == "fish":
        return world.ground[i] in (LAKE, RIVER)
    return world.ground[i] not in WATER


def populate(world):
    """At world creation only: a few creatures where each kind can live."""
    if not ANIMALS:
        return
    r = world.rng
    world.animals = []
    for i in range(world.w * world.h):
        for kind in KINDS:
            if _lives_on(world, kind, i) and (kind != "grazer" or world.plant[i] == GRASS) \
                    and r.random() < START[kind]:
                x, y = world.xy(i)
                age = r.randrange(ADULT_DAYS[kind] * TICKS_PER_DAY, 2 * ADULT_DAYS[kind] * TICKS_PER_DAY)
                world.animals.append(Animal(world.new_id(), kind, x, y, _genes(r, kind), age))
    reindex(world)
    world.animal_log = []


def reindex(world):
    world.animal_at = {}
    for a in getattr(world, "animals", []):
        if a.alive:
            world.animal_at.setdefault(world.idx(a.x, a.y), []).append(a)


def at(world, i):
    return [a for a in getattr(world, "animal_at", {}).get(i, []) if a.alive]


def _dist(a, x, y):
    return max(abs(a.x - x), abs(a.y - y))


def _move(world, a, dx, dy):
    x, y = a.x + dx, a.y + dy
    if not world.inside(x, y):
        return False
    i = world.idx(x, y)
    if a.kind == "fish":
        ok = world.ground[i] in (LAKE, RIVER)
    else:
        # land creatures stay out of deep water; only big ones wade rivers
        ok = world.walkable(i) and (world.ground[i] != RIVER or a.genes["size"] > 1.2)
    if not ok:
        return False
    world.animal_at[world.idx(a.x, a.y)].remove(a)
    a.x, a.y = x, y
    world.animal_at.setdefault(i, []).append(a)
    return True


def _toward(world, a, tx, ty, away=False):
    best, score = None, None
    for dx, dy in DIRS8:
        d = max(abs(a.x + dx - tx), abs(a.y + dy - ty))
        s = -d if away else d
        if score is None or s < score:
            best, score = (dx, dy), s
    if best and not _move(world, a, *best):
        dx, dy = world.rng.choice(DIRS8)
        _move(world, a, dx, dy)


def _wander(world, a):
    r = world.rng
    if a.kind == "grazer":
        food = (GRASS, BUSH, TREE) if a.energy < 0.6 else (GRASS,)
        options = [(dx, dy) for dx, dy in DIRS8 if world.inside(a.x + dx, a.y + dy)
                   and world.plant[world.idx(a.x + dx, a.y + dy)] in food]
        if options and r.random() < 0.7:
            _move(world, a, *r.choice(options))
            return
    dx, dy = r.choice(DIRS8)
    _move(world, a, dx, dy)


def _die(world, a, cause):
    a.alive = False
    i = world.idx(a.x, a.y)
    if a in world.animal_at.get(i, []):
        world.animal_at[i].remove(a)
    if cause == "blow" and a.kind != "fish":
        world.add_item(i, it.meat(world, a.genes["size"]))
        world.add_item(i, it.hide(world, a.genes["size"], a.genes["hue"]))
        if a.hit_by is not None:
            from .bots import first
            hitter = next((b for b in world.bots if b.id == a.hit_by), None)
            if hitter is not None:
                first(world, hitter, f"killed_{a.kind}", f"killed a {a.name}; meat and a hide lay there.")
    if cause in ("hunger", "age") and a.kind == "grazer":
        world.__dict__.setdefault("carrion", {})[i] = [0.35 * a.genes["size"], world.tick]
    stats = world.__dict__.setdefault("animal_deaths", {})
    key = f"{a.kind}:{cause}"
    stats[key] = stats.get(key, 0) + 1


def step(world):
    """All creatures, every tick (each acts every STEP_EVERY ticks)."""
    if not ANIMALS or not getattr(world, "animals", None):
        return
    r = world.rng
    winter = world.season == 3
    born = []
    for a in world.animals:
        if not a.alive:
            continue
        if a.health <= 0:
            _die(world, a, "blow")
            continue
        if (world.tick + a.id) % STEP_EVERY:
            continue
        a.age += STEP_EVERY
        a.angry = max(0, a.angry - STEP_EVERY)
        burn = (STEP_EVERY / (BURN_DAYS[a.kind] * TICKS_PER_DAY) * a.genes["size"]
                * (WINTER_BURN[a.kind] if winter else 1.0))
        a.energy -= burn
        if a.energy <= 0:
            _die(world, a, "hunger")
            continue
        if a.age > LIFE_DAYS[a.kind] * TICKS_PER_DAY * (0.8 + 0.4 * ((a.id * 7919) % 100) / 100):
            _die(world, a, "age")
            continue
        moves = 1 + (r.random() < a.genes["speed"])          # fast ones get a second step
        if a.kind == "grazer":
            _grazer(world, a, moves)
        elif a.kind == "hunter":
            _hunter(world, a, moves)
        else:
            _fish(world, a)
        child = _maybe_breed(world, a)
        if child is not None:
            born.append(child)
    if born:
        for c in born:
            world.animals.append(c)
            world.animal_at.setdefault(world.idx(c.x, c.y), []).append(c)
    if ICE_ARRIVALS and winter and world.tick % TICKS_PER_DAY == TICKS_PER_DAY // 2:
        _arrivals(world)
    if world.tick % (10 * TICKS_PER_DAY) == 0:
        world.animals = [a for a in world.animals if a.alive]
        carrion = getattr(world, "carrion", {})
        for i in [i for i, (_, t) in carrion.items() if world.tick - t > CARRION_DAYS * TICKS_PER_DAY]:
            del carrion[i]                       # rotted away
        census(world)


def _near(world, a, kinds, radius):
    """Creatures of these kinds within `radius` tiles (looks only at nearby tiles)."""
    out = []
    grid = world.animal_at
    for y in range(max(0, a.y - radius), min(world.h, a.y + radius + 1)):
        row = y * world.w
        for x in range(max(0, a.x - radius), min(world.w, a.x + radius + 1)):
            for o in grid.get(row + x, ()):
                if o is not a and o.alive and o.kind in kinds:
                    out.append(o)
    return out


def _grazer(world, a, moves):
    see = int(SEE["grazer"] * (0.5 + a.genes["wary"]))
    threats = [(h.x, h.y) for h in _near(world, a, ("hunter",), see)]
    threats += [(b.x, b.y) for b in world.bots if b.alive and _dist(b, a.x, a.y) <= max(1, see // 2)]
    if a.hit_by is not None and a.angry:
        threats.append((a.x, a.y))
    if threats:
        tx, ty = min(threats, key=lambda p: _dist(a, *p))
        for _ in range(moves):
            _toward(world, a, tx, ty, away=True)
        return
    i = world.idx(a.x, a.y)
    if a.energy < 0.95 and world.plant[i] == GRASS and world.snow.get(i, 0) < 0.5:
        world.growth[i] -= 0.25
        if world.growth[i] <= 0:
            world.plant[i] = NO_PLANT
            world.growth[i] = 0.0
        a.energy = min(1.0, a.energy + 0.12)
        return
    if a.energy < 0.6 and world.plant[i] in (BUSH, TREE) and world.rng.random() < 0.5:
        a.energy = min(1.0, a.energy + 0.04)          # browsing twigs and leaves: poor food
        return
    _wander(world, a)


def _hunter(world, a, moves):
    r = world.rng
    for b in world.bots:                       # bites back, or a starving hunter bites
        if b.alive and _dist(b, a.x, a.y) <= 1 and (a.angry or a.energy < 0.2) and r.random() < 0.3:
            b.health -= 0.06 * a.genes["size"]
            from .bots import first
            first(world, b, "bitten", f"was bitten by a {a.name}.")
            return
    carrion = getattr(world, "carrion", {})
    if a.energy < 0.75 and carrion:
        here = world.idx(a.x, a.y)
        if here in carrion:                      # eats from a body lying here
            a.energy = min(1.0, a.energy + carrion.pop(here)[0])
            return
        near = [i for i in carrion if _dist(a, *world.xy(i)) <= SEE["hunter"]]
        if near:
            i = min(near, key=lambda j: _dist(a, *world.xy(j)))
            for _ in range(moves):
                _toward(world, a, *world.xy(i))
            return
    if a.energy < HUNT_BELOW:
        prey = _near(world, a, ("grazer",), SEE["hunter"])
        if prey:
            g = min(prey, key=lambda p: _dist(p, a.x, a.y))
            if _dist(g, a.x, a.y) <= 1:
                chance = CATCH_BASE + 0.5 * (a.genes["speed"] - g.genes["speed"]) + 0.3 * (0.5 - g.genes["wary"])
                if world.plant[world.idx(g.x, g.y)] in (BUSH, TREE):
                    chance *= COVER                       # hiding among bushes and trees
                if r.random() < max(0.03, min(0.9, chance)):
                    _die(world, g, "caught")
                    a.energy = min(1.0, a.energy + 0.55 * g.genes["size"])
                return
            for _ in range(moves):
                _toward(world, a, g.x, g.y)
            return
        if HUNTERS_FISH:
            fish = _near(world, a, ("fish",), 1)
            if fish:
                if r.random() < 0.08:
                    f = r.choice(fish)
                    _die(world, f, "caught")
                    a.energy = min(1.0, a.energy + 0.25 * f.genes["size"])
                return
            if a.energy < 0.35:                           # hungry: go to the water
                water = [(a.x + dx, a.y + dy) for dx in range(-4, 5) for dy in range(-4, 5)
                         if world.inside(a.x + dx, a.y + dy)
                         and world.ground[world.idx(a.x + dx, a.y + dy)] in (LAKE, RIVER)]
                if water:
                    _toward(world, a, *min(water, key=lambda p: _dist(a, *p)))
                    return
    if (SEEK_MATES and world.season in (0, 1) and a.energy > 0.7
            and a.age >= ADULT_DAYS["hunter"] * TICKS_PER_DAY):
        others = _near(world, a, ("hunter",), MATE_SEARCH)
        if others and min(_dist(o, a.x, a.y) for o in others) > MATE_RANGE["hunter"]:
            o = min(others, key=lambda o: _dist(o, a.x, a.y))
            _toward(world, a, o.x, o.y)
            return
    _wander(world, a)


def _fish(world, a):
    _wander(world, a)
    a.energy = min(1.0, a.energy + 0.002 * (world.season != 3))     # water life feeds it


def _maybe_breed(world, a):
    r = world.rng
    if a.age < ADULT_DAYS[a.kind] * TICKS_PER_DAY or world.season not in (0, 1) or a.energy < 0.7:
        return None
    if r.random() > {"grazer": 0.01, "hunter": 0.012, "fish": 0.006}[a.kind]:
        return None
    if len(_near(world, a, (a.kind,), CROWD_RANGE[a.kind])) >= CROWD[a.kind]:
        return None                        # too crowded: not enough food and room for young
    if a.kind == "fish":
        mate = a
    else:
        mates = [o for o in _near(world, a, (a.kind,), MATE_RANGE[a.kind])
                 if o.age >= ADULT_DAYS[a.kind] * TICKS_PER_DAY]
        if not mates:
            return None
        mate = r.choice(mates)
    a.energy -= 0.3
    child = Animal(world.new_id(), a.kind, a.x, a.y, _child_genes(r, a.genes, mate.genes))
    child.energy = 0.6
    return child


def _arrivals(world):
    from .world import OCEAN
    r = world.rng
    counts = {k: 0 for k in SCARCE}
    for a in world.animals:
        if a.alive and a.kind in counts:
            counts[a.kind] += 1
    for kind, low in SCARCE.items():
        if counts[kind] >= low or r.random() > ARRIVE_CHANCE:
            continue
        ice = [i for i, v in world.ice.items() if v >= 0.6 and world.ground[i] == OCEAN]
        if not ice:
            return
        for _ in range(20):                      # a frozen sea spot next to land
            x, y = world.xy(r.choice(ice))
            land = [(x + dx, y + dy) for dx, dy in DIRS8 if world.inside(x + dx, y + dy)
                    and _lives_on(world, kind, world.idx(x + dx, y + dy))]
            if land:
                lx, ly = r.choice(land)
                a = Animal(world.new_id(), kind, lx, ly, _genes(r, kind),
                           ADULT_DAYS[kind] * TICKS_PER_DAY)
                world.animals.append(a)
                world.animal_at.setdefault(world.idx(lx, ly), []).append(a)
                n = world.__dict__.setdefault("animal_arrivals", {})
                n[kind] = n.get(kind, 0) + 1
                if n[kind] == 1:
                    world.log(f"Animals: a {a.name} came across the sea ice to this island.",
                              kind="animals")
                break


def census(world):
    """Every 10 days, for Dennis: how many of each kind and their average traits."""
    row = {"day": world.tick // TICKS_PER_DAY}
    for kind in KINDS:
        live = [a for a in world.animals if a.alive and a.kind == kind]
        row[kind] = len(live)
        if live:
            for g in ("size", "speed", "wary"):
                row[f"{kind}_{g}"] = round(sum(a.genes[g] for a in live) / len(live), 3)
    log = world.__dict__.setdefault("animal_log", [])
    log.append(row)
    del log[:-400]


def grab_fish(world, bot, fish):
    """Trying to grab a fish out of the water next to him."""
    if fish.kind != "fish" or world.ice.get(world.idx(fish.x, fish.y), 0) >= 0.3:
        return None
    if world.rng.random() < 0.12 * (1.2 - fish.genes["wary"]):
        _die(world, fish, "grabbed")
        return it.fish(world, fish.genes["size"], fish.genes["hue"])
    return None


def describe(world):
    """Population over time, for `python -m sim animals`."""
    rows = getattr(world, "animal_log", [])
    out = []
    for row in rows[::max(1, len(rows) // 24)]:
        parts = []
        for kind in KINDS:
            n = row.get(kind, 0)
            traits = ""
            if n:
                traits = (f" (size {row.get(kind + '_size', 0):.2f}, speed {row.get(kind + '_speed', 0):.2f},"
                          f" wary {row.get(kind + '_wary', 0):.2f})")
            parts.append(f"{n} {kind}s{traits}")
        out.append(f"day {row['day']:>5}: " + "; ".join(parts))
    deaths = getattr(world, "animal_deaths", {})
    if deaths:
        out.append("deaths so far: " + ", ".join(f"{k} {v}" for k, v in sorted(deaths.items())))
    return out

