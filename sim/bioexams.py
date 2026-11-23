"""Biology exams (Nov 23): does Adam understand how living things change over days?

Like the physics exams (exams.py), but slow: each question sets up a spot in a tiny
scratch world (fruit lying on wet soil in spring, a bush on dry ground in summer, ...),
asks his slow-change memory (slowmodel.py) what the spot will look like after some days
(read only, never trained), then lets the world rules run those days to see what really
happens. Same rules as his world; the real world is never touched.

Score 100 = his expectations match reality. "Newborn" = a brain that expects nothing.
"""
from . import items as it
from . import slowmodel as sm
from .bots import observe
from .experiments import _scratch
from .world import BUSH, DAYS_PER_SEASON, REED, SAND, SOIL, TICKS_PER_DAY

REPEATS = 8
SPRING, SUMMER, AUTUMN, WINTER = range(4)


def _fruit(sw, i):
    sw.add_item(i, it.fruit(sw, False, sw.safe_hue))


def _bush(sw, i):
    sw.set_plant(i, BUSH)
    sw.fruit[i] = 0
    sw.growth[i] = 1.0


def _reed(sw, i):
    sw.set_plant(i, REED)
    sw.growth[i] = 1.0


# name: (ground, season, wet ground?, days, what is put there, what he watches, words)
QUESTIONS = {
    "fruit_wet_soil_spring": (SOIL, SPRING, True, 30, _fruit, "plant",
                              "fruit left on wet soil in spring: a plant here after 30 days?"),
    "fruit_dry_sand_summer": (SAND, SUMMER, False, 30, _fruit, "plant",
                              "fruit left on dry sand in summer: a plant after 30 days? (no)"),
    "fruit_wet_soil_winter": (SOIL, WINTER, True, 25, _fruit, "plant",
                              "fruit left on wet soil in winter: a plant after 25 days? (no)"),
    "fruit_lies_spring": (SOIL, SPRING, True, 20, _fruit, "things",
                          "fruit left lying in spring: still there after 20 days?"),
    "bush_dry_summer": (SOIL, SUMMER, False, 40, _bush, "plant",
                        "a bush on dry ground all summer: still there after 40 days?"),
    "bush_wet_summer": (SOIL, SUMMER, True, 40, _bush, "plant",
                        "a bush on wet ground all summer: still there after 40 days?"),
    "bush_wet_spring": (SOIL, SPRING, True, 15, _bush, "fruit",
                        "a bush on wet ground in spring: fruit on it after 15 days?"),
    "reed_away_from_water": (SOIL, SPRING, True, 3, _reed, "plant",
                             "a reed with no water nearby: still there after 3 days? (no)"),
}


def run(world, name, seed):
    """One question once. Returns (look before, look after, days, warm before, warm after)."""
    import random
    ground, season, wet, days, put, _, _ = QUESTIONS[name]
    sw, bot = _scratch(world, random.Random(seed))
    for i in range(sw.w * sw.h):
        sw.ground[i] = SOIL
        sw.height[i] = 0.2
        sw.dry[i] = 0.1 if wet else 1.0
    i = sw.idx(2, 2)
    sw.ground[i] = ground
    sw.tick = season * DAYS_PER_SEASON * TICKS_PER_DAY + 9 * TICKS_PER_DAY // 24   # 9 in the morning
    put(sw, i)
    before = observe(sw, bot)
    for _ in range(days * TICKS_PER_DAY):
        sw.weather = "clear"
        if wet:
            sw.dry[i] = min(sw.dry[i], 0.2)       # the ground stays moist (rain, a spring)
        else:
            sw.dry[i] = 1.0                       # dry all along
        sw.step_world()
    after = observe(sw, bot)
    return (sm.spot_look(before), sm.spot_look(after), days,
            sm.warmth_of(before["felt_temp"]), sm.warmth_of(after["felt_temp"]))


def take_exam(world, bot):
    brain = bot.brain
    slow = getattr(brain, "slow", None)
    if slow is None:
        return None
    base = world.seed * 104729 + world.tick
    rows = []
    for n, (name, q) in enumerate(QUESTIONS.items()):
        key, words = q[5], q[6]
        k = sm.CHANGES.index(key)
        real = guess = 0.0
        for r in range(REPEATS):
            look0, look1, days, warm0, warm1 = run(world, name, base + 1000 * n + r)
            real += look1[sm.LOOK.index(key)]
            guess += slow.predict(sm.inputs(look0, days, warm0, warm1))[k]
        rows.append({"test": name, "words": words, "watch": key,
                     "expected": round(guess / REPEATS, 2), "real": round(real / REPEATS, 2)})
    err = sum(abs(r["expected"] - r["real"]) for r in rows) / len(rows)
    newborn = sum(abs(r["real"]) for r in rows) / len(rows)
    result = {"tick": world.tick, "day": world.tick // TICKS_PER_DAY, "score": round(100 * (1 - err)),
              "newborn": round(100 * (1 - newborn)), "returns": slow.checks, "rows": rows}
    if not hasattr(world, "bio_exams"):
        world.bio_exams = []
    world.bio_exams.append(result)
    world.log(f"Biology exam: {bot.name} scored {result['score']} (a newborn would score "
              f"{result['newborn']}; he has compared {slow.checks} places he came back to).",
              who=bot.id, kind="bio_exam")
    return result
