"""Extra plant time-lapses: choose conditions before observing the outcome.

Stages are private demonstration worlds, never changes to Adam's island. The
existing world rules produce sprouting, survival, fruit and decay. No answers or
action plans are supplied. Plant, season, moisture and nearby water are covered
systematically; the exact exam configurations are not used.
"""
import itertools
import random

from . import bioexams as bio
from . import slowmodel as sm
from .world import CLAY, SOIL, TICKS_PER_DAY

PLANT_TIMELAPSE = False  # 240-day comparison regressed; experimental code retained (HISTORY 87)
SAMPLING = 'plants'  # 'general' exists only as an equal-dose experimental control
HOURS = (10, 18)
DAYS = (4, 7, 11, 17, 23, 29, 37)  # disjoint from plant exam waits; snow questions also use 4
KINDS = ('fruit', 'bush', 'reed')
PUT = {'fruit': bio._fruit, 'bush': bio._bush, 'reed': bio._reed}


def sample(world, ordinal, seed, sampling='plants'):
    rng = random.Random(seed)
    if sampling == 'plants':
        plan = list(itertools.product(KINDS, range(4), (False, True), (False, True)))
        random.Random(world.seed * 31337 + ordinal // len(plan)).shuffle(plan)
        kind, season, wet, water = plan[ordinal % len(plan)]
        ground, days = rng.choice((SOIL, CLAY)), rng.choice(DAYS)
        growth = rng.uniform(.45, 1.)

        def put(sw, i):
            PUT[kind](sw, i)
            if kind != 'fruit':
                sw.growth[i] = growth

        setup = (ground, season, wet, days, put, water)
    elif sampling == 'general':
        # Same sampling distribution as the existing general teacher; extra dose
        # is separated from plant-focused coverage in the experiment.
        from . import world as world_mod
        while True:
            put = rng.choice(bio.THINGS if world_mod.WINTER_PHYSICS else bio.THINGS[:-2])
            setup = (rng.choice((SOIL, SOIL, CLAY, bio.SAND)), rng.randrange(4),
                     rng.random() < .5, rng.randint(2, 40), put,
                     rng.choice((False, True, True, 'sea'))
                     if put in (bio._reed, bio._ice_next, bio._nothing) else rng.random() < .2)
            if setup not in {q[:6] for q in bio.QUESTIONS.values()}:
                break
        ground, season, wet, days, _, water = setup
        kind, growth = put.__name__.lstrip('_'), None
    else:
        raise ValueError('Unknown plant teacher sampling mode')
    program = 'kept_wet' if wet else 'kept_dry'  # plan chosen before the outcome
    before, after, days, warm0, warm1 = bio.scene(world, rng, *setup)
    return {'x': sm.inputs(before, days, warm0, warm1, program=program),
            'real': [after[sm.LOOK.index(c)] for c in sm.CHANGES],
            'setup': {'kind': kind, 'ground': ground, 'season': season, 'wet': wet,
                      'water': water, 'days': days, 'growth': growth}}


def show(slow, lesson, sampling='plants'):
    slow.learn(lesson['x'], lesson['real'], counts=False)
    slow.shown += 1
    slow.extra_shown += 1
    if sampling == 'plants':
        slow.plant_shown += 1


def timelapse(world, bot):
    if not PLANT_TIMELAPSE or not bot.is_main or not bot.alive or bot.brain is None:
        return
    slow = getattr(bot.brain, 'slow', None)
    if slow is None:
        return
    slots = [h * TICKS_PER_DAY // 24 for h in HOURS]
    phase = world.tick % TICKS_PER_DAY
    if phase not in slots:
        return
    ordinal = world.tick // TICKS_PER_DAY * len(slots) + slots.index(phase)
    lesson = sample(world, ordinal, world.seed * 1000003 + world.tick + 2700000000, SAMPLING)
    show(slow, lesson, SAMPLING)
    if slow.extra_shown in (1, 10, 100, 1000):
        world.log(f'The teacher showed {bot.name} an extra {SAMPLING} time-lapse '
                  f'over {lesson["setup"]["days"]} days ({slow.extra_shown}x).',
                  who=bot.id, kind='teacher')
