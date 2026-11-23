"""Small experiments, run in a tiny separate scratch world (never the real one).

Used by:
  - exams.py: ask Adam what he expects, then run the experiment many times to
    see what really happens, and compare.
  - books.py: a book's pictures are experiments shown to him.

Every experiment uses fresh objects (new stones, new fruit, ...) made by the same
world rules as the real world, so they're things Adam has never touched.
"""
import random

from . import chemistry
from . import items as it
from . import language
from . import worldmodel as wm
from .bots import Bot, _target, apply_action, observe, reach, update_body
from .world import GRASS, LAKE, OCEAN, World


def _scratch(world, rng):
    sw = World(rng.randrange(1 << 30), 5, 5)
    sw.rng = rng
    sw.flashes = set()
    sw.safe_hue, sw.poison_hue = world.safe_hue, world.poison_hue   # same rules as his world
    bot = Bot(0, "test", 2, 2)
    bot.traits = {"curiosity": 0.5, "bravery": 0.5}
    sw.bots.append(bot)
    return sw, bot


def _reach_index(sw, bot, kind):
    obs = observe(sw, bot)
    for k, r in enumerate(obs["reach"]):
        if r["type"] == kind:
            return 2 + k
    return None


def _grass_all_around(sw, dry):
    for i in range(sw.w * sw.h):
        sw.set_plant(i, GRASS)
        sw.growth[i] = 1.0
        sw.dry[i] = dry


# Each setup builds the scene and returns the action to try.
def _spark(sw, bot):
    bot.hands = [it.stone(sw, True), it.stone(sw, True)]
    return ("hit", 0, 1)


def _plain_knock(sw, bot):
    bot.hands = [it.stone(sw, False), it.stone(sw, False)]
    return ("hit", 0, 1)


def _spark_on_dry_grass(sw, bot):
    _grass_all_around(sw, 1.0)
    bot.hands = [it.stone(sw, True), it.stone(sw, True)]
    return ("hit", 0, 1)


def _spark_on_wet_grass(sw, bot):
    _grass_all_around(sw, 0.0)
    bot.hands = [it.stone(sw, True), it.stone(sw, True)]
    return ("hit", 0, 1)


def _stick_into_fire(sw, bot):
    sw.set_plant(sw.idx(3, 2), GRASS)
    sw.fires[sw.idx(3, 2)] = 1.0
    bot.hands = [it.stick(sw, 0.9), None]
    return ("hit", 0, _reach_index(sw, bot, "fire"))


def _eat_safe_fruit(sw, bot):
    bot.hunger = 0.5
    bot.hands = [it.fruit(sw, False, sw.safe_hue), None]
    return ("eat", 0)


def _eat_poison_fruit(sw, bot):
    bot.hunger = 0.5
    bot.hands = [it.fruit(sw, True, sw.poison_hue), None]
    return ("eat", 0)


def _drink_fresh(sw, bot):
    bot.thirst = 0.4
    sw.ground[sw.idx(3, 2)] = LAKE
    return ("eat", _reach_index(sw, bot, "water"))


def _drink_frozen(sw, bot):
    """Winter physics: the lake next to him is frozen thick."""
    bot.thirst = 0.4
    j = sw.idx(3, 2)
    sw.ground[j] = LAKE
    sw.ice[j] = 1.0
    return ("eat", _reach_index(sw, bot, "water"))


def _break_ice(sw, bot):
    """Winter physics: a hard stone in hand, a frozen lake next to him."""
    j = sw.idx(3, 2)
    sw.ground[j] = LAKE
    sw.ice[j] = 1.0
    bot.hands = [it.stone(sw, False), None]
    bot.hands[0]["hard"] = 0.9
    return ("hit", 0, _reach_index(sw, bot, "water"))


def _drink_sea(sw, bot):
    bot.thirst = 0.4
    sw.ground[sw.idx(3, 2)] = OCEAN
    return ("eat", _reach_index(sw, bot, "water"))


def _clay_into_fire(sw, bot):
    sw.set_plant(sw.idx(3, 2), GRASS)
    sw.fires[sw.idx(3, 2)] = 1.0
    bot.hands = [it.lump(sw, "clay"), None]
    return ("hit", 0, _reach_index(sw, bot, "fire"))


def _stick_burns_out(sw, bot):
    return _stick_into_fire(sw, bot)


# name: (setup, what to watch, words for Dennis)
EXPERIMENTS = {
    "spark": (_spark, "flash", "hit two new spark stones together"),
    "plain_knock": (_plain_knock, "flash", "hit two new plain stones together (should NOT flash)"),
    "knapping": (_plain_knock, "sharper", "hit two new stones together: does an edge get sharper?"),
    "spark_on_dry_grass": (_spark_on_dry_grass, "fire", "spark stones over dry grass"),
    "spark_on_wet_grass": (_spark_on_wet_grass, "fire", "spark stones over wet grass (should NOT burn)"),
    "stick_into_fire": (_stick_into_fire, "lit", "push a dry stick into a fire"),
    "eat_safe_fruit": (_eat_safe_fruit, "hunger", "eat a new fruit of the safe colour"),
    "eat_poison_fruit": (_eat_poison_fruit, "sick", "eat a new fruit of the poison colour"),
    "drink_fresh": (_drink_fresh, "thirst", "drink from fresh water"),
    "drink_sea": (_drink_sea, "sick", "drink from the sea"),
    "drink_frozen": (_drink_frozen, "thirst", "drink from a frozen lake (should NOT help)"),
    "break_ice": (_break_ice, "appeared", "hit a frozen lake with a hard stone: a piece comes loose?"),
    "clay_into_fire": (_clay_into_fire, "changed", "hold wet clay in a fire for a while"),
    "stick_burns_out": (_stick_burns_out, "changed", "a stick held in fire until it burns down"),
}
# How long to wait after the action before looking (things that take time).
SETTLE = {"stick_into_fire": 1, "clay_into_fire": 8, "stick_burns_out": 40}
# Which thing a picture is mainly about (for the word under it): the target or the tool.
MAIN = {"spark": "target", "plain_knock": "target", "knapping": "target",
        "spark_on_dry_grass": "target", "spark_on_wet_grass": "target",
        "stick_into_fire": "target", "eat_safe_fruit": "target", "eat_poison_fruit": "target",
        "drink_fresh": "target", "drink_sea": "target", "clay_into_fire": "tool",
        "drink_frozen": "target", "break_ice": "target",
        "stick_burns_out": "tool"}


def run(world, name, seed):
    """Run one experiment once in a fresh scratch world.
    Returns (obs before, action, outcome vector)."""
    page = run_page(world, name, seed)
    return page["before"], page["action"], page["y"]


def run_page(world, name, seed):
    """Run one experiment and describe it as a picture: what was done, what happened,
    and (for the book's words) what the teacher calls the things in it."""
    rng = random.Random(seed)
    sw, bot = _scratch(world, rng)
    setup = EXPERIMENTS[name][0]
    action = setup(sw, bot)
    before = observe(sw, bot)
    things = reach(sw, bot)
    tool_item = bot.hands[action[1] % 2] if action[0] == "hit" else None
    tgt = _target(bot, things, action[-1]) if action[0] in ("hit", "eat", "grab") else None
    names = {"target": language.true_name(sw, tgt),
             "tool": language.true_name(sw, ("hand", 0, tool_item)) if tool_item else None}
    apply_action(sw, bot, action)
    for _ in range(SETTLE.get(name, 0)):
        for h in (0, 1):
            if bot.hands[h] is not None and not chemistry.step(sw, bot.hands[h], 15.0):
                bot.hands[h] = None
    after = observe(sw, bot)
    return {"name": name, "before": before, "action": action, "y": wm.outcome(before, after),
            "names": names, "main": MAIN.get(name, "target")}


DEMO_TICKS = 40


def demo_feed_fire(world, seed):
    """The teacher's demonstration: on a cold night, a dry stick put onto a small fire
    next to someone, and how warm they stay over the next hours, compared with the same
    night without the stick. Runs in scratch worlds by the same world rules.
    Returns (obs before, action, warmth gained by feeding)."""
    from .world import DAYS_PER_SEASON, TICKS_PER_DAY
    out = []
    for feed in (True, False):
        rng = random.Random(seed)
        sw, bot = _scratch(world, rng)
        sw.tick = 3 * DAYS_PER_SEASON * TICKS_PER_DAY + 2 * TICKS_PER_DAY // 24   # winter, 02:00
        sw.weather = "clear"
        sw.set_plant(sw.idx(3, 2), GRASS)
        sw.fires[sw.idx(3, 2)] = 0.1                      # a fire about to go out
        bot.warmth = 0.4
        bot.hands = [it.stick(sw, 1.0), None]
        before = observe(sw, bot)
        action = ("drop", 0, _reach_index(sw, bot, "fire"))
        if feed:
            apply_action(sw, bot, action)
        total = 0.0
        for _ in range(DEMO_TICKS):
            sw._fires(sw.rng)
            sw._items()
            sw.weather = "clear"
            update_body(sw, bot, "rest")
            total += bot.warmth
        out.append((before, action, total / DEMO_TICKS))
    (before, action, fed), (_, _, unfed) = out
    return before, action, fed - unfed


MAKE_FIRE_TRIES = 30


def demo_make_fire(world, seed):
    """The teacher's demonstration (Nov 21): on a cold night with no fire, two new spark
    stones struck together next to a few dry sticks lying on the ground, again and
    again until a fire catches (or 30 tries), then how warm one stays over the next
    hours, compared with the same night without striking. Everything else around is
    wet, so only the sticks can catch. By the same world rules as his world: sparks
    land where they land, so it often takes many strikes.
    Returns (obs before, action, warmth gained per strike)."""
    from .world import DAYS_PER_SEASON, TICKS_PER_DAY
    out = []
    for strike in (True, False):
        rng = random.Random(seed)
        sw, bot = _scratch(world, rng)
        sw.tick = 3 * DAYS_PER_SEASON * TICKS_PER_DAY + 2 * TICKS_PER_DAY // 24   # winter, 02:00
        sw.weather = "clear"
        for i in range(sw.w * sw.h):
            sw.dry[i] = 0.0                               # wet ground: only the sticks burn
        sw.add_item(sw.idx(3, 2), it.stick(sw, 1.0))
        sw.add_item(sw.idx(3, 2), it.stick(sw, 1.0))
        bot.warmth = 0.4
        bot.hands = [it.stone(sw, True), it.stone(sw, True)]
        before = observe(sw, bot)
        action = ("hit", 0, 1)
        tries = 0
        while strike and not sw.fires and tries < MAKE_FIRE_TRIES:
            sw.flashes = set()
            apply_action(sw, bot, action)
            tries += 1
            sw._fires(sw.rng)
            sw._items()
            sw.weather = "clear"
            update_body(sw, bot, "hit")
        total = 0.0
        for _ in range(DEMO_TICKS):
            sw._fires(sw.rng)
            sw._items()
            sw.weather = "clear"
            update_body(sw, bot, "rest")
            total += bot.warmth
        out.append((before, action, total / DEMO_TICKS, tries))
    (before, action, made, tries), (_, _, plain, _) = out
    return before, action, (made - plain) / max(1, tries)
