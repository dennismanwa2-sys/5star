"""Bots: their bodies, needs, senses and the basic actions.

Basic actions given to every bot: move, grab, hit, drop, combine, eat
(plus rest, which is doing nothing). What an action *does* is decided by the
world rules, not by the bot.

Words (language.py): `say` makes one word while looking at a thing,
`ask` looks at a thing and asks for its name; `hear` is a sense: words said
nearby show up in what the bot perceives.

Targets: 0 and 1 are the bot's two hands. 2 and up are things in reach
(its own tile and the 8 tiles around it), in the order given by `reach()`.
"""
from . import chemistry
from . import items as it
from . import training
from . import language
from .dreams import dream_senses
from .world import (DIRS8, FRESH, GROUND_LOOK, WAVES, HOLLOW_AT, HOLLOW_WARMTH, GROUND_NAMES, PLANT_SIZE, TICKS_PER_DAY,
                    SOIL, CLAY, SAND,
                    WATER, BUSH, GRASS, TREE, REED, NO_PLANT, RIVER, OCEAN, LAKE, clamp)

ACTIONS = ("move", "grab", "drop", "hit", "combine", "eat", "rest", "say", "ask", "wear")
DIGGABLE = (SOIL, CLAY, SAND)      # ground he can scoop a handful of
NEEDS = ("hunger", "thirst", "warmth", "energy")
YEAR_TICKS = TICKS_PER_DAY * 120


class Bot:
    def __init__(self, bot_id, name, x, y, brain_kind="random", is_main=False):
        self.id = bot_id
        self.name = name
        self.x, self.y = x, y
        self.age = 0
        self.lifespan = 60 * YEAR_TICKS
        # Needs: 1.0 = fully satisfied, 0.0 = desperate
        self.hunger = self.thirst = self.warmth = self.energy = 1.0
        self.health = 1.0
        self.sick = 0
        self.traits = {}
        self.hands = [None, None]
        self.worn = None       # one thing worn on the body (e.g. a grass bundle)
        self.skill_library = {}
        self.memories = []
        self.firsts = []
        self.recent_actions = []
        self.is_main = is_main
        self.brain_kind = brain_kind
        self.brain_state = {}
        self.alive = True
        self.cause_of_death = None
        self.born_tick = 0
        self.parents = []
        self.life = 1          # which life the main bot is on
        self.lives = []        # past lives: how long each lasted and how it ended
        self.life_start = [x, y]   # where this life began (he wakes here after a bad dream)
        self.dreams = []       # fuzzy memories of bad dreams (see dreams.py)
        self.fear = 0.0        # 0 calm .. 1 terrified
        self.last_ate_hue = None
        self.brain = None  # attached at run time, not saved directly

    def to_dict(self):
        d = {k: v for k, v in self.__dict__.items() if k != "brain"}
        if self.brain is not None:
            d["brain_state"] = self.brain.to_dict()
        return d

    @classmethod
    def from_dict(cls, d):
        b = cls(d["id"], d["name"], d["x"], d["y"])
        for k, v in d.items():
            setattr(b, k, v)
        return b

    def needs(self):
        return [self.hunger, self.thirst, self.warmth, self.energy, self.health]


def spawn_founder(world, name="Adam", brain_kind="learning"):
    r = world.rng
    land = [i for i in range(world.w * world.h)
            if world.walkable(i) and world.ground[i] not in WATER]
    i = r.choice(land)
    x, y = world.xy(i)
    adam = Bot(world.new_id(), name, x, y, brain_kind=brain_kind, is_main=True)
    adam.lifespan = int((50 + 30 * r.random()) * YEAR_TICKS)
    adam.traits = {"curiosity": round(r.random(), 2), "bravery": round(r.random(), 2)}
    adam.born_tick = world.tick
    adam.life_start = [x, y]
    world.bots.append(adam)
    world.log(f"{name} appeared at ({x},{y}). He knows nothing.", who=adam.id, kind="birth")
    return adam


# ---------------- senses ----------------
GROUND_WET_SENSE = True   # Nov 23: he can see how wet the ground under him is
from . import world as world_mod  # noqa: E402  (switches like WINTER_PHYSICS)
from . import animals  # noqa: E402


def reach(world, bot):
    """Everything the bot can touch: [(type, tile, thing)]."""
    out = []
    for dx, dy in ((0, 0),) + DIRS8:
        x, y = bot.x + dx, bot.y + dy
        if not world.inside(x, y):
            continue
        i = world.idx(x, y)
        if (dx, dy) == (0, 0) and world.ground[i] in DIGGABLE:
            out.append(("ground", i, None))
        if world.ground[i] in WATER:
            out.append(("water", i, None))
        if world.plant[i]:
            out.append(("plant", i, None))
        if i in world.fires:
            out.append(("fire", i, None))
        for item in world.items.get(i, []):
            out.append(("item", i, item))
        for other in world.bots:
            if other is not bot and other.alive and (other.x, other.y) == (x, y):
                out.append(("bot", i, other))
        for creature in animals.at(world, i):              # animals are creatures too
            out.append(("bot", i, creature))
    return out


def _thing_features(world, kind, i, thing):
    if kind == "water":
        # flowing?, waves (big open water has waves, a lake is calm), and its colour
        g = world.ground[i]
        ice = world.ice.get(i, 0.0) if world_mod.WINTER_PHYSICS else 0.0
        look = [c + (0.93 - c) * ice for c in GROUND_LOOK[g]]          # ice looks pale
        return [1.0 if g == RIVER else 0.0, WAVES[g] * (1 - ice)] + look + [ice]
    if kind == "plant":
        fruit_hue = 0.0
        if world.fruit[i] > 0:
            fruit_hue = world.poison_hue if world.poison[i] else world.safe_hue
        if training.snow(world):
            return [PLANT_SIZE[world.plant[i]], world.growth[i], 1 - world.dry[i], 0.0, 0.0]
        return [PLANT_SIZE[world.plant[i]], world.growth[i], 1 - world.dry[i],
                world.fruit[i] / 5.0, fruit_hue]
    if kind == "fire":
        # how big it looks: its own fuel plus whatever is burning on it
        burning = sum(1 for t in world.items.get(i, []) if t["lit"] > 0)
        return [min(1.0, world.fires[i] + 0.25 * burning)]
    if kind == "item":
        return it.visible(thing)
    if kind == "bot":
        g = getattr(thing, "genes", None)
        if g is not None:                                  # an animal: its size and colour
            return [thing.health, 0.0, min(1.0, g["size"] / 2), g["hue"], 1.0 if thing.angry else 0.0]
        return [thing.health, 1.0 if thing.is_main else 0.0, 0.5, 0.0, 0.0]
    if kind == "ground":
        return (list(GROUND_LOOK[world.ground[i]]) + [min(1.0, world.dug.get(i, 0) / HOLLOW_AT)]
                + ([1 - world.dry[i]] if GROUND_WET_SENSE else [])    # wet ground looks darker
                + ([world.snow.get(i, 0.0)] if world_mod.WINTER_PHYSICS else []))   # snow lying
    return []


def observe(world, bot, view_radius=7):
    """What the bot senses this tick. Numbers only, no names."""
    if training.fog(world):
        view_radius = min(view_radius, 4)            # winter fog (training island)
    things = reach(world, bot)
    rx = []
    for kind, i, thing in things:
        x, y = world.xy(i)
        rx.append({"type": kind, "dx": x - bot.x, "dy": y - bot.y,
                   "f": _thing_features(world, kind, i, thing)})
    view = []
    for dy in range(-view_radius, view_radius + 1):
        for dx in range(-view_radius, view_radius + 1):
            x, y = bot.x + dx, bot.y + dy
            if not world.inside(x, y):
                continue
            i = world.idx(x, y)
            look = GROUND_LOOK[world.ground[i]]
            view.append({"dx": dx, "dy": dy, "look": look,
                         "water": 1.0 if world.ground[i] in WATER else 0.0,
                         "waves": WAVES.get(world.ground[i], 0.0),
                         "plant": PLANT_SIZE[world.plant[i]],
                         "fire": 1.0 if i in world.fires else 0.0,
                         "flash": 1.0 if i in world.flashes else 0.0,
                         "bot": 1.0 if animals.at(world, i) or any(o is not bot and o.alive and o.x == x and o.y == y
                                           for o in world.bots) else 0.0,
                         "things": len(world.items.get(i, []))})
    return {
        "needs": bot.needs(),
        "sick": 1.0 if bot.sick > 0 else 0.0,
        "fear": bot.fear,
        "dreams": dream_senses(bot),
        "felt_temp": felt_temperature(world, bot),
        "light": world.light(),
        "hands": [it.visible(h) if h else None for h in bot.hands],
        "worn": it.visible(bot.worn) if getattr(bot, "worn", None) else None,
        "reach": rx,
        "view": view,
        "pos": [bot.x, bot.y],          # its sense of where it is
        "heard": language.heard_by(world, bot),
        "curiosity": bot.traits.get("curiosity", 0.5),
    }


def felt_temperature(world, bot):
    i = world.idx(bot.x, bot.y)
    t = world.temperature(i) + world.heat_near(bot.x, bot.y) - world.wind_chill(bot.x, bot.y)
    if world.hollow(i):
        t += HOLLOW_WARMTH
    for h in bot.hands:
        if h and h["lit"] > 0:
            t += 4.0
        elif h and h["heat"] > t:
            t += min(10.0, (h["heat"] - t) / 15)   # a warm thing in the hand warms him
    return t


# ---------------- actions ----------------
def first(world, bot, key, text):
    """Log a bot's first time doing or feeling something."""
    if key not in bot.firsts:
        bot.firsts.append(key)
        world.log(f"{bot.name}: {text}", who=bot.id, kind="first")


def _free_hand(bot):
    for h in (0, 1):
        if bot.hands[h] is None:
            return h
    return None


def _target(bot, things, t):
    """Resolve a target number to ("hand", h, item) or a reach entry."""
    if t in (0, 1):
        return ("hand", t, bot.hands[t])
    k = t - 2
    if 0 <= k < len(things):
        return things[k]
    return None


def apply_action(world, bot, action):
    name = action[0]
    things = reach(world, bot)
    r = world.rng
    bot.recent_actions = (bot.recent_actions + [list(action)])[-12:]

    if name == "move":
        dx, dy = DIRS8[action[1] % 8]
        x, y = bot.x + dx, bot.y + dy
        if world.inside(x, y) and world.walkable(world.idx(x, y)):
            bot.x, bot.y = x, y
            bot.energy -= 0.002 + 0.004 * world.snow.get(world.idx(x, y), 0.0)   # deep snow tires
            if world_mod.WINTER_PHYSICS and world.ground[world.idx(x, y)] in (OCEAN, LAKE):
                first(world, bot, "walked_on_ice", "walked out onto ice.")
            if world.ground[world.idx(x, y)] == RIVER:
                bot.warmth -= 0.01   # wading through a river is cold

    elif name == "grab":
        tgt = _target(bot, things, action[1])
        h = _free_hand(bot)
        if tgt is None or h is None or tgt[0] == "hand":
            return
        kind, i, thing = tgt
        if kind == "item":
            world.remove_item(i, thing)
            bot.hands[h] = thing
        elif kind == "plant":
            p = world.plant[i]
            if p == BUSH and world.fruit[i] > 0:
                world.fruit[i] -= 1
                hue = world.poison_hue if world.poison[i] else world.safe_hue
                bot.hands[h] = it.fruit(world, world.poison[i], hue)
            elif p == GRASS:
                bot.hands[h] = it.grass_bundle(world, world.dry[i])
                world.growth[i] -= 0.3
                if world.growth[i] <= 0:
                    world.plant[i] = NO_PLANT
            elif p == TREE and r.random() < 0.1:
                bot.hands[h] = it.stick(world, world.dry[i])
            elif p == REED:
                bot.hands[h] = it.reed(world, world.dry[i])
                world.growth[i] -= 0.25
                if world.growth[i] <= 0:
                    world.plant[i] = NO_PLANT
        elif kind == "fire":
            bot.health -= 0.05
            first(world, bot, "burned", "touched fire and got burned.")
        elif kind == "bot" and getattr(thing, "kind", None) == "fish":
            caught = animals.grab_fish(world, bot, thing)
            if caught is not None:
                bot.hands[h] = caught
                first(world, bot, "caught_fish", "caught a fish with his hands.")
        elif kind == "ground" and world_mod.WINTER_PHYSICS and world.snow.get(i, 0) >= 0.3:
            bot.hands[h] = it.snow_handful(world)          # a handful of snow, not ground
            world.snow[i] -= 0.3
            first(world, bot, "snow", "scooped up a handful of snow.")
        elif kind == "ground":
            bot.hands[h] = it.lump(world, GROUND_NAMES[world.ground[i]])
            first(world, bot, "dug", "scooped up a handful of ground.")
            world.dug[i] = world.dug.get(i, 0) + 1
            if world.dug[i] == HOLLOW_AT:
                first(world, bot, "hollow", "dug a hollow in the ground.")

    elif name == "drop":
        # Drop what's in a hand: on his own spot, or (with a target) onto/into a
        # thing next to him, e.g. a fire, a bush, water. Where it lands, the world
        # rules take over (a dry stick on a fire burns and keeps the fire going).
        h = action[1] % 2
        item = bot.hands[h]
        if item:
            tile = world.idx(bot.x, bot.y)
            if len(action) > 2:
                tgt = _target(bot, things, action[2])
                if tgt is not None and tgt[0] != "hand":
                    tile = tgt[1]
            bot.hands[h] = None
            world.add_item(tile, item)

    elif name == "hit":
        bot.energy -= 0.003      # hitting is hard work
        _hit(world, bot, things, action[1] % 2, action[2])

    elif name == "combine":
        a, b = bot.hands
        if a and b:
            bot.hands = [it.combined(world, a, b), None]
            first(world, bot, "combined", "held two things together as one.")
            made = bot.hands[0]
            if made["kind"] in ("cord", "cloth"):
                made["maker"] = bot.id
                world.first_made(made, "fibres twisted together", who=bot.id)

    elif name == "eat":
        _eat(world, bot, things, action[1])

    elif name == "rest":
        pass

    elif name == "wear":
        # Put a held thing on his body; whatever he wore before goes into that hand.
        h = action[1] % 2
        if bot.hands[h] is not None:
            bot.hands[h], bot.worn = bot.worn, bot.hands[h]
            first(world, bot, "wore", "put something on his body.")

    elif name == "ask":
        tgt = _target(bot, things, action[1])
        if tgt is not None and not (tgt[0] == "hand" and tgt[2] is None):
            bot.energy -= 0.0005
            language.on_ask(world, bot, tgt)

    elif name == "say":
        word = str(action[1])
        if len(action) > 2 and action[2] == language.EVENT_T:
            tgt = ("event", None, None)                    # about what just happened
        else:
            tgt = _target(bot, things, action[2]) if len(action) > 2 else None
        if tgt is not None and tgt[0] == "hand" and tgt[2] is None:
            tgt = None
        bot.energy -= 0.0005
        language.on_say(world, bot, word, tgt)
        for other in world.bots:          # creatures with their own ears (AI bot)
            if (other is not bot and other.alive and hasattr(other.brain, "hear")
                    and max(abs(other.x - bot.x), abs(other.y - bot.y)) <= language.HEAR_RANGE):
                other.brain.hear(bot.name, word)


def _pound(world, bot, tool, thing):
    """Something hard pounding a stringy thing: wet stems lying side by side mat into one
    flat layer; otherwise the strands come loose (fibre)."""
    if tool is None or tool["hard"] < 0.5 or thing.get("strands", 0) <= 0.5 or thing.get("split") \
            or thing.get("pressed"):
        return
    if world.rng.random() > 0.5:
        return
    if thing.get("layer") and thing["dry"] < 0.5:
        it.press(thing)
        thing["maker"] = bot.id
        world.first_made(thing, "wet reeds pounded together", who=bot.id)
    else:
        it.split(thing)
        thing["maker"] = bot.id
        world.first_made(thing, "a reed pounded with something hard", who=bot.id)


def _strike(world, bot, a, b, tile):
    """Two things hit together. Hard things can chip; some stones spark."""
    r = world.rng
    if a["hard"] > 0.5 and b["hard"] > 0.5 and r.random() < 0.3:
        softer = a if a["hard"] < b["hard"] else b
        softer["sharp"] = clamp(softer["sharp"] + 0.15 * r.random())
        if softer["sharp"] > 0.5:
            first(world, bot, "sharp_edge", "chipped a stone until it had a sharp edge.")
    spark = max(a["sparks"], b["sparks"]) * a["hard"] * b["hard"]
    if r.random() < spark:
        world.flashes.add(tile)
        first(world, bot, "spark", "made a spark by hitting two stones together.")
        caught = False
        for held in (a, b):
            if held is not None and it.is_flammable(held) and held["lit"] <= 0 and r.random() < 0.3:
                held["heat"] = max(held["heat"], chemistry.IGNITE + 40)   # the spark lands on tinder
                caught = True
        x, y = world.xy(tile)
        dx, dy = r.choice(((0, 0),) + DIRS8)
        if world.inside(x + dx, y + dy) and r.random() < 0.35:
            if world.ignite(world.idx(x + dx, y + dy)):
                caught = True
        if caught:
            first(world, bot, "made_fire", "started a fire with his own hands.")
    if a.get("parts") and r.random() < 0.2:
        _fall_apart(world, bot, a)


def _fall_apart(world, bot, item):
    for h in (0, 1):
        if bot.hands[h] is item:
            bot.hands[h] = item["parts"][0]
            world.add_item(world.idx(bot.x, bot.y), item["parts"][1])


def _hit(world, bot, things, h, t):
    r = world.rng
    tool = bot.hands[h]
    tgt = _target(bot, things, t)
    if tgt is None:
        return
    here = world.idx(bot.x, bot.y)
    if tgt[0] == "hand":
        other = tgt[2]
        if tgt[1] == h or tool is None or other is None:
            return
        _pound(world, bot, tool, other)
        _strike(world, bot, tool, other, here)
        return
    kind, i, thing = tgt
    if kind == "water":
        if (world_mod.WINTER_PHYSICS and tool is not None and tool["hard"] > 0.5
                and world.ice.get(i, 0) >= 0.2 and r.random() < 0.5):
            del world.ice[i]                               # a hole in the ice
            world.add_item(here, it.ice_piece(world))
            first(world, bot, "broke_ice", "broke a hole in the ice.")
        return
    if kind == "item":
        if tool is None:
            bot.health -= 0.005 * thing["hard"]
            return
        _pound(world, bot, tool, thing)
        _strike(world, bot, tool, thing, i)
    elif kind == "plant":
        p = world.plant[i]
        strong = tool is not None and (tool["sharp"] > 0.4 or tool["hard"] > 0.7)
        if p == TREE and strong and r.random() < 0.3:
            world.add_item(here, it.stick(world, world.dry[i]))
        elif p == BUSH and world.fruit[i] > 0 and r.random() < 0.3:
            world.fruit[i] -= 1
            hue = world.poison_hue if world.poison[i] else world.safe_hue
            world.add_item(here, it.fruit(world, world.poison[i], hue))
        elif p == GRASS and tool is not None and tool["sharp"] > 0.4:
            world.add_item(here, it.grass_bundle(world, world.dry[i]))
            world.plant[i] = NO_PLANT
    elif kind == "fire":
        if tool is None:
            bot.health -= 0.05
            first(world, bot, "burned", "touched fire and got burned.")
        else:
            # Holding a thing into a fire heats it up (what happens next is chemistry).
            chemistry.heat_toward(tool, chemistry.fire_temperature(world, i), 0.5)
    elif kind == "bot":
        dmg = 0.03
        if tool is not None:
            dmg += 0.1 * tool["hard"] + 0.15 * tool["sharp"] + 0.05 * tool["length"]
        thing.health -= dmg
        if getattr(thing, "genes", None) is not None:      # an animal: it remembers who hit it
            thing.hit_by, thing.angry = bot.id, 40
        first(world, bot, "hit_bot", f"hit {thing.name}.")


def _eat(world, bot, things, t):
    tgt = _target(bot, things, t)
    if tgt is None:
        return
    if tgt[0] == "hand":
        item = tgt[2]
        if item is None:
            return
        if item["food"] > 0:
            bot.hands[tgt[1]] = None
            _consume(world, bot, item)
        elif item["was"] in ("ice", "snow"):
            bot.hands[tgt[1]] = None                       # it melts in his mouth: wet, but cold
            bot.thirst += 0.1 if item["was"] == "ice" else 0.05
            bot.warmth -= 0.04
            first(world, bot, "ate_ice", "put ice or snow in his mouth.")
        return
    kind, i, thing = tgt
    if kind == "water" and world_mod.WINTER_PHYSICS and world.ice.get(i, 0) >= world_mod.DRINK_BLOCKED:
        first(world, bot, "ice_drink", "tried to drink, but the water was hard and cold.")
        return
    if kind == "water":
        if world.ground[i] in FRESH:
            bot.thirst += 0.35
            first(world, bot, "drank", "drank fresh water.")
        else:
            bot.thirst -= 0.1          # salt water makes him thirstier, at once
            bot.sick = max(bot.sick, 20)
            first(world, bot, "salt_water", "drank salt water and felt sick.")
    elif kind == "plant":
        if world.plant[i] == BUSH and world.fruit[i] > 0:
            world.fruit[i] -= 1
            hue = world.poison_hue if world.poison[i] else world.safe_hue
            _consume(world, bot, it.fruit(world, world.poison[i], hue))
        elif world.plant[i] == GRASS:
            bot.hunger += 0.01
    elif kind == "item" and thing["food"] > 0:
        world.remove_item(i, thing)
        _consume(world, bot, thing)
    elif kind == "fire":
        bot.health -= 0.05
        first(world, bot, "burned", "touched fire and got burned.")


def _consume(world, bot, item):
    bot.hunger += item["food"]
    bot.last_ate_hue = item["hue"]
    if item["food"] >= 0.2:
        first(world, bot, "ate_fruit", "ate fruit.")
    if item["poison"] > 0:
        bot.sick = max(bot.sick, 60)
        first(world, bot, "poisoned", "ate poisonous fruit and got sick.")
    elif item["age"] > it.ROT_TICKS:
        bot.sick = max(bot.sick, 30)
        first(world, bot, "rotten", "ate rotten fruit and got sick.")


# ---------------- body ----------------
def update_body(world, bot, action_name):
    night = world.light() < 0.2
    bot.hunger -= 1.0 / (10 * TICKS_PER_DAY)   # starving takes much longer than thirst
    bot.thirst -= 1.0 / (2 * TICKS_PER_DAY)
    if action_name == "rest":
        bot.energy += (1.5 if night else 1.0) / (0.4 * TICKS_PER_DAY)
    else:
        bot.energy -= 1.0 / (1.5 * TICKS_PER_DAY)
    temp = felt_temperature(world, bot)
    target = clamp(1 - abs(temp - 22) / 22)
    rate = 0.03
    w = getattr(bot, "worn", None)
    if w is not None and target < bot.warmth and w["hard"] < 0.5:
        keep = w.get("keep") or 0.5 - 0.06 * min(w.get("woven", 0), it.CLOTH_AT)   # twisted strands / hides hold more in
        rate *= keep if w["dry"] > 0.5 else keep + 0.25       # something soft worn keeps warmth in
    bot.warmth += (target - bot.warmth) * rate
    if world.idx(bot.x, bot.y) in world.fires:
        bot.health -= 0.05
        first(world, bot, "burned", "stood in fire and got burned.")
    here = world.idx(bot.x, bot.y)
    for h in (0, 1):
        item = bot.hands[h]
        if item is None:
            continue
        was_lit = item["lit"] > 0
        if not chemistry.step(world, item, world.temperature(here)):
            bot.hands[h] = None          # burned away to nothing
            continue
        if item["lit"] > 0 and not was_lit:
            first(world, bot, "carried_fire", "is holding something that's burning.")
        if world_mod.WINTER_PHYSICS and item["was"] in ("ice", "snow"):
            bot.warmth -= 0.002                            # cold in the hand
            if world.temperature(here) > 0 and world.rng.random() < it.MELT[item["was"]] * 3:
                bot.hands[h] = None                        # melted away in his hand
                continue
        if item["heat"] > 70 and item["length"] < 0.6:     # long things have a cool end
            bot.health -= 0.004 * min(1.0, (item["heat"] - 70) / 200)
            first(world, bot, "hot_hand", "held something hot and got burned.")
    if bot.sick > 0:
        bot.sick -= 1
        bot.health -= 0.003
        first(world, bot, "sick", "felt sick for the first time.")
    low = [n for n in NEEDS if getattr(bot, n) < 0.05]
    if low:
        bot.health -= 0.004 * len(low)
    elif bot.sick == 0 and min(bot.hunger, bot.thirst, bot.warmth, bot.energy) > 0.5:
        bot.health += 0.001
    for n in NEEDS + ("health",):
        setattr(bot, n, clamp(getattr(bot, n)))
    bot.age += 1

    if bot.health <= 0:
        bot.alive = False
        words = {"hunger": "hunger", "thirst": "thirst", "warmth": "cold",
                 "energy": "exhaustion"}
        cause = ("sickness" if bot.sick > 0 else
                 " and ".join(words[n] for n in low) if low else "injuries")
        bot.cause_of_death = cause
    elif bot.age >= bot.lifespan:
        bot.alive = False
        bot.cause_of_death = "old age"
    if not bot.alive and not bot.is_main:   # the main bot has a bad dream instead
        days = bot.age // TICKS_PER_DAY
        world.log(f"{bot.name} died of {bot.cause_of_death} after {days} days.",
                  who=bot.id, kind="death")
