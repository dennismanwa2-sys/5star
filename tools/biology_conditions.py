"""Check whether unobserved future watering changes a biology question's answer.

Both scenes start identically. One uses the exam's maintained-moisture rule;
the other lets moisture evolve under the same clear-weather world rules. No
learner is trained. This tests input ambiguity, not the cause of a real score drop.
"""
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import bioexams as bio, slowmodel as sm
from sim.bots import observe
from sim.experiments import _scratch
from sim.world import World, SOIL, TICKS_PER_DAY, DAYS_PER_SEASON


def unwatered(world, seed, question):
    ground, season, wet, days, put, water, watch, _ = question
    assert wet and not water
    sw, bot = _scratch(world, random.Random(seed))
    for i in range(sw.w * sw.h):
        sw.ground[i], sw.height[i], sw.dry[i] = SOIL, .2, .1
    i = sw.idx(2, 2)
    sw.ground[i] = ground
    sw.tick = season * DAYS_PER_SEASON * TICKS_PER_DAY + 9 * TICKS_PER_DAY // 24
    put(sw, i)
    sw.dry[i] = .1
    before = observe(sw, bot)
    for _ in range(days * TICKS_PER_DAY):
        sw.weather = 'clear'
        sw.step_world()
    after = observe(sw, bot)
    return (sm.inputs(sm.spot_look(before), days, sm.warmth_of(before['felt_temp']),
                      sm.warmth_of(after['felt_temp'])),
            sm.spot_look(after)[sm.LOOK.index(watch)])


def run():
    names = ('fruit_wet_soil_spring', 'bush_wet_summer', 'bush_wet_spring')
    rows = []
    for world_seed in (11, 13, 29, 37):
        world = World(world_seed, 5, 5)
        before = copy.deepcopy(world.to_dict())
        for name in names:
            q = bio.QUESTIONS[name]
            for repeat in range(8):
                seed = world_seed * 1000003 + repeat + 920000000
                a, z, days, u, v = bio.run(world, name, seed)
                x, unwatered_y = unwatered(world, seed, q)
                kept_x = sm.inputs(a, days, u, v)
                assert x[:-1] == kept_x[:-1], 'Initial observations and wait must match'
                rows.append({'world_seed': world_seed, 'test': name, 'repeat': repeat,
                             'identical_inputs': x == kept_x,
                             'final_warmth_kept': kept_x[-1], 'final_warmth_unwatered': x[-1],
                             'kept_wet': z[sm.LOOK.index(q[6])],
                             'allowed_to_dry': unwatered_y})
        assert before == world.to_dict()
    return {'pairs': len(rows), 'identical_inputs': sum(r['identical_inputs'] for r in rows),
            'different_outcome_pairs': sum(r['kept_wet'] != r['allowed_to_dry'] for r in rows),
            'identical_inputs_different_outcome': sum(r['identical_inputs'] and
                r['kept_wet'] != r['allowed_to_dry'] for r in rows),
            'rows': rows,
            'caution': 'Initial scene/warmth and wait match; final warmth can differ. '
                       'Count full-input aliases explicitly rather than assuming all match. '
                       'Unobserved future moisture rule differs. Not a learner/survival experiment '
                       'or proof of why the 240-day comparisons differ.'}


if __name__ == '__main__':
    print(json.dumps(run()))
