"""The training island (Dennis, Nov 19): winters that grow with Adam.

A training world is an ordinary world (same rules, same brain) except for winter:
it starts mild, and each time Adam gets through a whole winter in one life, the next
winter is harder. If he fails 3 winters in a row at a level, it eases one level. It
never gets harder than he can just about handle. Once he gets through the hardest
level twice, his brain (a file) can move into the main world:
    python -m sim new --training --save saves/training.json.gz
    python -m sim run --save saves/training.json.gz
    python -m sim move-brain --from saves/training.json.gz --into saves/world.json.gz

Levels (degrees added to winter; normal winter is -2 on average):
  0: +14 (about like autumn)   1: +10   2: +6   3: +3   4: a normal winter
  5: normal + fog in winter (he sees 4 tiles instead of 7)
  6: normal + fog + snow hiding fruit on bushes (it's still there to grab)
The main world never changes: it has no level.
"""
from .world import DAYS_PER_SEASON, TICKS_PER_DAY

WINTER_EASE = (14.0, 10.0, 6.0, 3.0, 0.0, 0.0, 0.0)
FOG_LEVEL = 5
SNOW_LEVEL = 6
TOP = len(WINTER_EASE) - 1
GRADUATE_AFTER = 2          # winters survived at the top level
EASE_AFTER = 3              # failed winters in a row before it eases
YEAR = 4 * DAYS_PER_SEASON * TICKS_PER_DAY
WINTER_LEN = DAYS_PER_SEASON * TICKS_PER_DAY


def start(world):
    world.winter_level = 0
    world.winter_fails = 0
    world.graduated = 0
    world.log("Training island: winters here start mild (level 0) and grow with Adam.",
              kind="training")


def update(world):
    """At the end of each winter: did Adam get through it in one life?"""
    if world.winter_level is None or world.tick == 0 or world.tick % YEAR:
        return
    adam = next((b for b in world.bots if b.is_main), None)
    if adam is None:
        return
    level = world.winter_level
    survived = adam.alive and adam.born_tick <= world.tick - WINTER_LEN
    if survived:
        world.winter_fails = 0
        if level >= TOP:
            world.graduated += 1
            world.log(f"Training island: {adam.name} got through a top-level winter "
                      f"({world.graduated}x).", who=adam.id, kind="training")
            if world.graduated == GRADUATE_AFTER:
                world.log(f"Training island: {adam.name} is ready to move to the main world "
                          f"(python -m sim move-brain).", who=adam.id, kind="training")
        else:
            world.winter_level = level + 1
            world.log(f"Training island: {adam.name} got through a winter at level {level}. "
                      f"Next winter is harder (level {level + 1}).", who=adam.id, kind="training")
    else:
        world.winter_fails += 1
        if world.winter_fails >= EASE_AFTER and level > 0:
            world.winter_level = level - 1
            world.winter_fails = 0
            world.log(f"Training island: {EASE_AFTER} hard winters in a row at level {level}; "
                      f"the next one eases to level {level - 1}.", who=adam.id, kind="training")


def winter_ease(world):
    if world.winter_level is None or world.season != 3:
        return 0.0
    return WINTER_EASE[world.winter_level]


def fog(world):
    return world.winter_level is not None and world.season == 3 and world.winter_level >= FOG_LEVEL


def snow(world):
    return world.winter_level is not None and world.season == 3 and world.winter_level >= SNOW_LEVEL
