"""Bad dreams: what the main bot experiences instead of dying.

Adam never learns that his body failed. To him, it was a bad dream or a vision:
he wakes up where that life began, with a fuzzy memory of the last moments and
a feeling of fear.

How he reacts is NOT scripted. He gets the memory and the feeling; his brain and
his bravery trait decide what he does with them (avoid, go back, learn, ...).
The rules here only say how fear rises and fades:
  - Fear is strong right after the dream, stronger for less brave Adams.
  - Being near the dream place, or seeing fruit like the last thing he ate,
    brings the fear back.
  - Being near those things without getting hurt slowly takes the fear away
    (faster for braver Adams).
  - Fear also fades a little with time.
"""
from . import items as it
from .world import TICKS_PER_DAY, WATER

NEED_NAMES = ("hunger", "thirst", "warmth", "energy", "health")
CAUSE_WORDS = {"hunger": "hunger", "thirst": "thirst", "warmth": "cold",
               "energy": "exhaustion", "health": "injury"}
NEAR = 2          # tiles: "near the dream place"
CURSED = 3        # this many dreams close together makes a place stand out


def _hue_close(a, b):
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d) < 0.06


def _dist(ax, ay, bx, by):
    return max(abs(ax - bx), abs(ay - by))


def have_dream(world, bot):
    """Called when the main bot's body fails. New body, same brain."""
    needs = dict(zip(NEED_NAMES, bot.needs()))
    worst = min(("hunger", "thirst", "warmth", "energy"), key=lambda n: needs[n])
    memory = {
        "tick": world.tick, "life": bot.life, "x": bot.x, "y": bot.y,
        # What he remembers is fuzzy and in his own senses, never names.
        "held": [it.visible(h) if h else None for h in bot.hands],
        "ate_hue": bot.last_ate_hue,
        "worst": NEED_NAMES.index(worst),
        "was_sick": bot.sick > 0,
        "charge": 1.0,            # how strongly this dream still grips him
        "went_back": False, "avoid_logged": False, "faded_logged": False,
    }
    bot.dreams = (bot.dreams + [memory])[-30:]

    # Things he held stay where his body fell.
    here = world.idx(bot.x, bot.y)
    for h in (0, 1):
        if bot.hands[h] is not None:
            world.add_item(here, bot.hands[h])
    if getattr(bot, "worn", None) is not None:
        world.add_item(here, bot.worn)
        bot.worn = None
    bot.lives.append({"life": bot.life, "days": bot.age // TICKS_PER_DAY,
                      "ticks": bot.age, "cause": bot.cause_of_death,
                      "died_tick": world.tick, "x": bot.x, "y": bot.y})

    # The truth, for Dennis only.
    days = bot.age // TICKS_PER_DAY
    world.log(f"{bot.name}'s body failed from {bot.cause_of_death} at ({bot.x},{bot.y}) "
              f"after {days} days (life {bot.life}). To him it was a bad dream.",
              who=bot.id, kind="dream")

    # Wake up where that life began.
    sx, sy = bot.life_start
    if not world.walkable(world.idx(sx, sy)):
        land = [i for i in range(world.w * world.h)
                if world.walkable(i) and world.ground[i] not in WATER]
        sx, sy = world.xy(world.rng.choice(land))
    bot.x, bot.y = sx, sy
    bot.hunger = bot.thirst = bot.warmth = bot.energy = bot.health = 1.0
    bot.sick = 0
    bot.age = 0
    bot.hands = [None, None]
    bot.recent_actions = []
    bot.alive = True
    bot.cause_of_death = None
    bot.born_tick = world.tick
    bot.life += 1
    bravery = bot.traits.get("bravery", 0.5)
    bot.fear = max(bot.fear, 0.5 + 0.5 * (1 - bravery))
    world.log(f"{bot.name} woke up at ({sx},{sy}) after a bad dream (fear {bot.fear:.1f}).",
              who=bot.id, kind="wake")

    _check_cursed_place(world, bot, memory)


def _check_cursed_place(world, bot, memory):
    close = [d for d in bot.dreams if _dist(d["x"], d["y"], memory["x"], memory["y"]) <= 3]
    if len(close) == CURSED:
        world.log(f"{bot.name} has now had {CURSED} bad dreams around "
                  f"({memory['x']},{memory['y']}). The place stands out to him.",
                  who=bot.id, kind="dream_place")


def _sees_dream_fruit(world, bot, hue, things):
    if hue is None:
        return False
    for h in bot.hands:
        if h and h["weight"] <= 0.15 and _hue_close(h["hue"], hue):
            return True
    for kind, i, thing in things:
        if kind == "item" and thing["weight"] <= 0.15 and _hue_close(thing["hue"], hue):
            return True
        if kind == "plant" and world.fruit[i] > 0:
            fruit_hue = world.poison_hue if world.poison[i] else world.safe_hue
            if _hue_close(fruit_hue, hue):
                return True
    return False


def update_fear(world, bot, things, harmed):
    """Once per tick. `harmed` = his health went down this tick."""
    bravery = bot.traits.get("bravery", 0.5)
    for d in bot.dreams[-6:]:
        if d["charge"] <= 0.1:
            continue
        near_place = _dist(bot.x, bot.y, d["x"], d["y"]) <= NEAR
        near_fruit = _sees_dream_fruit(world, bot, d["ate_hue"], things)
        if near_place or near_fruit:
            bot.fear = min(1.0, bot.fear + 0.03 * d["charge"] * (1 - 0.5 * bravery))
            if near_place and not d["went_back"] and world.tick - d["tick"] > TICKS_PER_DAY // 4:
                d["went_back"] = True
                world.log(f"{bot.name} went back to the place from his dream "
                          f"({d['x']},{d['y']}).", who=bot.id, kind="dream_return")
            if not harmed:
                d["charge"] -= 0.004 * (0.5 + bravery)
                if d["charge"] <= 0.1 and not d["faded_logged"]:
                    d["faded_logged"] = True
                    what = "place" if near_place else "fruit"
                    seen_before = what == "fruit" and any(
                        o is not d and o["faded_logged"] and o["ate_hue"] is not None
                        and d["ate_hue"] is not None and _hue_close(o["ate_hue"], d["ate_hue"])
                        for o in bot.dreams)
                    if not seen_before:
                        world.log(f"{bot.name} faced the {what} from his dream. "
                                  f"It no longer scares him.", who=bot.id, kind="dream_faced")
        elif (not d["went_back"] and not d["avoid_logged"]
              and world.tick - d["tick"] >= 30 * TICKS_PER_DAY):
            d["avoid_logged"] = True
            world.log(f"{bot.name} has stayed away from the place of his dream "
                      f"({d['x']},{d['y']}) for 30 days.", who=bot.id, kind="dream_avoid")
    bot.fear = max(0.0, bot.fear - 0.002 * (0.5 + bravery))


def dream_senses(bot):
    """What the brain can recall of recent dreams (relative to where he is now)."""
    out = []
    for d in bot.dreams[-3:]:
        out.append({"dx": d["x"] - bot.x, "dy": d["y"] - bot.y, "held": d["held"],
                    "ate_hue": d["ate_hue"], "worst": d["worst"],
                    "was_sick": d["was_sick"], "strength": d["charge"]})
    return out
