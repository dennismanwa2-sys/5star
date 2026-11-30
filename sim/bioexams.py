"""Biology exams (Nov 23): does Adam understand how living things change over days?

Like the physics exams (exams.py), but slow: each question sets up a spot in a tiny
scratch world (fruit lying on wet soil in spring, a bush on dry ground in summer, ...),
asks his slow-change memory (slowmodel.py) what the spot will look like after some days
(read only, never trained), then lets the world rules run those days to see what really
happens. Same rules as his world; the real world is never touched.

Score 100 = his expectations match reality. Two brains to compare with: "newborn" (a
brain that expects nothing to be there) and "no change" (one that expects every spot to
stay as it was). Half the answers are yes and half no, so neither wins by luck.

Time-lapse pictures (teacher demonstrations, allowed by Dennis's table): once a day the
teacher shows him one random scene (any ground, season, wetness, thing, length of time)
and how it looked at the end, like a book picture. His slow memory learns from it like
from a place he came back to. The exam's exact scenes are never shown.
"""
import random

from . import items as it
from . import slowmodel as sm
from .bots import observe
from .experiments import _scratch
from .world import BUSH, CLAY, DAYS_PER_SEASON, GRASS, LAKE, OCEAN, REED, SAND, SOIL, TICKS_PER_DAY

REPEATS = 8
SPRING, SUMMER, AUTUMN, WINTER = range(4)
TIMELAPSE = True                    # the teacher's daily time-lapse picture
TIMELAPSE_HOURS = (8, 14, 20)       # shown three times a day
TIMELAPSE_CHOICES = 1               # scenes the teacher considers before picking one
MATCHED_TIMELAPSE = False           # supplementary specialist-only labs; general lessons retained
MATCHED_PROGRAMS = ('kept_dry', 'uncontrolled', 'kept_wet')
MATCHED_WAITS = (4, 7, 11, 17, 23, 29, 37)  # held-out waits 13/27 stay out of teaching


def _fruit(sw, i):
    sw.add_item(i, it.fruit(sw, False, sw.safe_hue))


def _stone(sw, i):
    sw.add_item(i, it.stone(sw, False))


def _stick(sw, i):
    sw.add_item(i, it.stick(sw, 1.0))


def _bush(sw, i):
    sw.set_plant(i, BUSH)
    sw.fruit[i] = 0
    sw.growth[i] = 1.0


def _reed(sw, i):
    sw.set_plant(i, REED)
    sw.growth[i] = 1.0


def _grass(sw, i):
    sw.set_plant(i, GRASS)
    sw.growth[i] = 1.0


def _nothing(sw, i):
    pass


def _snow(sw, i):
    sw.snow[i] = 1.0


def _ice_next(sw, i):
    j = sw.idx(3, 2)
    if sw.ground[j] in (LAKE, OCEAN):
        sw.ice[j] = 1.0


# name: (ground, season, wet ground?, days, what is put there, water next to it?, watch, words)
QUESTIONS = {
    "fruit_wet_soil_spring": (SOIL, SPRING, True, 30, _fruit, False, "plant",
                              "fruit left on wet soil in spring: a plant here after 30 days? (yes)"),
    "fruit_dry_sand_summer": (SAND, SUMMER, False, 30, _fruit, False, "plant",
                              "fruit left on dry sand in summer: a plant after 30 days? (no)"),
    "fruit_wet_soil_winter": (SOIL, WINTER, True, 25, _fruit, False, "plant",
                              "fruit left on wet soil in winter: a plant after 25 days? (no)"),
    "fruit_lies_spring": (SOIL, SPRING, True, 20, _fruit, False, "things",
                          "fruit left lying in spring: still there after 20 days? (no)"),
    "stone_lies_spring": (SOIL, SPRING, True, 20, _stone, False, "things",
                          "a stone left lying in spring: still there after 20 days? (yes)"),
    "bush_dry_summer": (SOIL, SUMMER, False, 40, _bush, False, "plant",
                        "a bush on dry ground all summer: still there after 40 days? (no)"),
    "bush_wet_summer": (SOIL, SUMMER, True, 40, _bush, False, "plant",
                        "a bush on wet ground all summer: still there after 40 days? (yes)"),
    "bush_wet_spring": (SOIL, SPRING, True, 15, _bush, False, "fruit",
                        "a bush on wet ground in spring: fruit on it after 15 days? (yes)"),
    "reed_away_from_water": (SOIL, SPRING, True, 3, _reed, False, "plant",
                             "a reed with no water nearby: still there after 3 days? (no)"),
    "reed_by_water": (SOIL, SUMMER, True, 20, _reed, True, "plant",
                      "a reed next to a lake in summer: still there after 20 days? (yes)"),
    # Winter physics (Nov 24)
    "lake_winter": (SOIL, WINTER, True, 3, _nothing, True, "ice",
                    "a lake next to him in winter: ice on it after 3 days?"),
    "sea_winter": (SAND, WINTER, True, 3, _nothing, "sea", "ice",
                   "the sea next to him in winter: ice on it after 3 days? (salty)"),
    "lake_ice_spring": (SOIL, SPRING, True, 5, _ice_next, True, "ice",
                        "ice on a lake in spring: still there after 5 days?"),
    "snow_winter": (SOIL, WINTER, True, 4, _snow, False, "snow",
                    "snow lying in winter: still there after 4 days?"),
    "snow_spring": (SOIL, SPRING, True, 4, _snow, False, "snow",
                    "snow lying in spring: still there after 4 days?"),
}


def scene(world, rng, ground, season, wet, days, put, water):
    """Set up one spot, let the world rules run `days`, and see it before and after.
    Returns (look before, look after, days, warm before, warm after)."""
    sw, bot = _scratch(world, rng)
    for i in range(sw.w * sw.h):
        sw.ground[i] = SOIL
        sw.height[i] = 0.2
        sw.dry[i] = 0.1 if wet else 1.0
    i = sw.idx(2, 2)
    sw.ground[i] = ground
    if water:
        sw.ground[sw.idx(3, 2)] = OCEAN if water == "sea" else LAKE
    sw.tick = season * DAYS_PER_SEASON * TICKS_PER_DAY + 9 * TICKS_PER_DAY // 24   # 9 in the morning
    put(sw, i)
    sw.dry[i] = 0.1 if wet else 1.0          # (a new plant starts moist; set it after)
    before = observe(sw, bot)
    for _ in range(days * TICKS_PER_DAY):
        sw.weather = "clear"
        sw.dry[i] = min(sw.dry[i], 0.2) if wet else 1.0     # moist all along, or dry all along
        sw.step_world()
    after = observe(sw, bot)
    return (sm.spot_look(before), sm.spot_look(after), days,
            sm.warmth_of(before["felt_temp"]), sm.warmth_of(after["felt_temp"]))


def run(world, name, seed):
    ground, season, wet, days, put, water, _, _ = QUESTIONS[name]
    return scene(world, random.Random(seed), ground, season, wet, days, put, water)


def take_exam(world, bot):
    brain = bot.brain
    slow = getattr(brain, "slow", None)
    if slow is None:
        return None
    base = world.seed * 104729 + world.tick
    rows = []
    from . import world as world_mod
    for n, (name, q) in enumerate(QUESTIONS.items()):
        if name in WINTER_QUESTIONS and not world_mod.WINTER_PHYSICS:
            continue                                 # no ice or snow in this world
        key, words = q[6], q[7]
        k = sm.CHANGES.index(key)
        real = guess = same = 0.0
        for r in range(REPEATS):
            look0, look1, days, warm0, warm1 = run(world, name, base + 1000 * n + r)
            real += look1[sm.LOOK.index(key)]
            same += look0[sm.LOOK.index(key)]
            guess += slow.predict(sm.inputs(look0, days, warm0, warm1))[k]
        rows.append({"test": name, "words": words, "watch": key, "expected": round(guess / REPEATS, 2),
                     "real": round(real / REPEATS, 2), "no_change": round(same / REPEATS, 2)})
    def score(key):
        return round(100 * (1 - sum(abs(r[key] - r["real"]) for r in rows) / len(rows)))
    result = {"tick": world.tick, "day": world.tick // TICKS_PER_DAY, "score": score("expected"),
              "newborn": round(100 * (1 - sum(r["real"] for r in rows) / len(rows))),
              "no_change": score("no_change"), "returns": slow.checks,
              "shown": getattr(slow, "shown", 0), "rows": rows}
    if not hasattr(world, "bio_exams"):
        world.bio_exams = []
    world.bio_exams.append(result)
    world.log(f"Biology exam: {bot.name} scored {result['score']} (a newborn would score "
              f"{result['newborn']}, a brain expecting no change {result['no_change']}; he has "
              f"compared {slow.checks} places he came back to).", who=bot.id, kind="bio_exam")
    return result


# ---------- the teacher's time-lapse pictures ----------
WINTER_QUESTIONS = ("lake_winter", "sea_winter", "lake_ice_spring", "snow_winter", "snow_spring")
THINGS = (_fruit, _fruit, _stone, _stick, _bush, _bush, _reed, _grass, _nothing, _snow, _ice_next)


def matched_lesson(world, ordinal):
    """One deterministic lesson per slot; each three slots share a starting scene.

    Stateless indexing supports restart without losing triad position. Two triads
    balance wet/dry starts and every program, regardless of model or context arm.
    The source world's RNG, tick and saved state are never changed.
    """
    if type(ordinal) is not int or ordinal < 0:
        raise ValueError('Matched lesson ordinal must be a nonnegative integer')
    triad, slot = divmod(ordinal, 3)
    seed = world.seed * 1000003 + 310000000 + triad
    rng = random.Random(seed)
    wet_start = triad % 2 == 0
    setup = {'ground': rng.choice((SOIL, CLAY)), 'season': rng.choice((SPRING, SUMMER)),
             'initial_dry': rng.choice((.1, .2) if wet_start else (.85, 1.)),
             'days': rng.choice(MATCHED_WAITS), 'kind': rng.choice(('fruit', 'bush')),
             'growth': rng.uniform(.45, 1.)}
    programs = list(MATCHED_PROGRAMS)
    rng.shuffle(programs)  # plan/order assigned before any outcome is generated
    program = programs[slot]
    sw, actor = _scratch(world, random.Random(seed))
    for i in range(sw.w * sw.h):
        sw.ground[i], sw.height[i], sw.dry[i] = SOIL, .2, setup['initial_dry']
    i = sw.idx(2, 2)
    sw.ground[i] = setup['ground']
    sw.tick = setup['season'] * DAYS_PER_SEASON * TICKS_PER_DAY + 9 * TICKS_PER_DAY // 24
    (_fruit if setup['kind'] == 'fruit' else _bush)(sw, i)
    if setup['kind'] == 'bush':
        sw.growth[i] = setup['growth']
    sw.dry[i] = setup['initial_dry']
    before = observe(sw, actor)
    look = sm.spot_look(before)
    warm = sm.warmth_of(before['felt_temp'])
    x = sm.inputs(look, setup['days'], warm, warm, program=program)
    for _ in range(setup['days'] * TICKS_PER_DAY):
        sw.weather = 'clear'
        if program == 'kept_wet':
            sw.dry[i] = min(sw.dry[i], .2)
        elif program == 'kept_dry':
            sw.dry[i] = 1.
        sw.step_world()  # uncontrolled moisture follows world rules
    after = sm.spot_look(observe(sw, actor))
    return {'x': x,
            'real': [after[sm.LOOK.index(c)] for c in sm.CHANGES],
            'days': setup['days'], 'program': program, 'setup': setup,
            'triad': triad, 'slot': slot}


def timelapse(world, bot):
    """Once a day: the teacher shows him how one random spot changed over some days."""
    if not TIMELAPSE or not bot.is_main or bot.brain is None:
        return
    slow = getattr(bot.brain, "slow", None)
    if slow is None or world.tick % TICKS_PER_DAY not in {h * TICKS_PER_DAY // 24 for h in TIMELAPSE_HOURS}:
        return
    ordinal = None
    if MATCHED_TIMELAPSE:
        slots = sorted(h * TICKS_PER_DAY // 24 for h in TIMELAPSE_HOURS)
        if len(slots) != 3 or len(set(slots)) != 3:
            raise ValueError('Matched teaching requires three distinct daily lesson slots')
        ordinal = (world.tick // TICKS_PER_DAY) * 3 + slots.index(world.tick % TICKS_PER_DAY)
    rng = random.Random(world.seed * 7 + world.tick)
    exam = {q[:6] for q in QUESTIONS.values()}
    # A good teacher: of a few possible scenes, show the one he'd guess worst.
    best, worst = None, -1.0
    for _ in range(TIMELAPSE_CHOICES):
        while True:
            from . import world as world_mod
            put = rng.choice(THINGS if world_mod.WINTER_PHYSICS else THINGS[:-2])   # no snow/ice
            setup = (rng.choice((SOIL, SOIL, CLAY, SAND)), rng.randrange(4), rng.random() < 0.5,
                     rng.randint(2, 40), put,
                     rng.choice((False, True, True, "sea")) if put in (_reed, _ice_next, _nothing)
                     else (rng.random() < 0.2))
            if setup not in exam:               # never one of the exam's own scenes
                break
        program = 'kept_wet' if setup[2] else 'kept_dry'  # assigned before running the scene
        look0, look1, days, warm0, warm1 = scene(world, rng, *setup)
        # Supplementary mode keeps original general training unconditional;
        # only the matched lab stream trains the separate program heads.
        x = sm.inputs(look0, days, warm0, warm1, program=None if MATCHED_TIMELAPSE else program)
        real = [look1[sm.LOOK.index(c)] for c in sm.CHANGES]
        # Selection stays unconditional so enabling a specialist cannot change lessons.
        base_x = sm.inputs(look0, days, warm0, warm1)
        off = sum(abs(g - y) for g, y in zip(slow.predict(base_x), real))
        if off > worst:
            best, worst = (x, real, days), off
    x, real, days = best
    slow.learn(x, real, counts=False)
    slow.shown = getattr(slow, "shown", 0) + 1
    if slow.shown in (1, 10, 100):
        world.log(f"The teacher showed {bot.name} how a spot changed over {days} days "
                  f"({slow.shown}x so far).", who=bot.id, kind="teacher")
    if ordinal is not None:
        lesson = matched_lesson(world, ordinal)
        slow.learn_conditional(lesson['x'], lesson['real'])
        slow.matched_shown += 1
