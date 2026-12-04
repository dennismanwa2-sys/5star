"""Matched, clone-only GPT demonstrations using actual world physics.

The learner sees observations/actions and then real outcomes, never a supplied
physical answer. Only grass dryness changes between the two scratch scenes.
Both predictions are captured before either outcome is exposed to learning.
No action, reward, fire count or reaction is injected into Adam's physical life.
"""
import hashlib
import json
import random

from sim import bots, experiments, items, worldmodel
from sim.learning import act_name, action_parts, model_inputs


def _scene(world, seed, dry):
    rng = random.Random(seed)
    scratch, actor = experiments._scratch(world, rng)
    experiments._grass_all_around(scratch, dry)
    actor.hands = [items.stone(scratch, True), items.stone(scratch, True)]
    action = ('hit', 0, 1)
    before = bots.observe(scratch, actor)
    return scratch, actor, before, action


def controlled_wetness_trial(world, teacher, seed):
    adam = next(b for b in world.bots if b.is_main)
    healthy = adam.alive and adam.sick <= 0 and min(adam.needs()) >= teacher.min_need and adam.fear <= teacher.max_fear
    if teacher.stopped or not healthy:
        if not healthy:
            teacher.stopped = True
        return {'action': 'controlled_trial_skipped', 'reason': 'safety_or_latched_stop', 'arms': []}
    if adam.brain is None:
        raise ValueError('Hydrate the clone brain before teaching')
    scenes = [_scene(world, seed, dry) for dry in (1., 0.)]
    comparable = []
    for scratch, actor, before, action in scenes:
        state = scratch.to_dict()
        state.pop('dry')
        comparable.append(json.dumps(state, sort_keys=True))
    if comparable[0] != comparable[1]:
        raise RuntimeError('Variable trial has a confound besides grass dryness')
    common = hashlib.sha256(comparable[0].encode()).hexdigest()
    predictions, inputs = [], []
    # All predictions precede all physical execution and all learner updates.
    for scratch, actor, before, action in scenes:
        target, tool = action_parts(before, action)
        x = model_inputs(act_name(action), target, tool, obs=before)
        inputs.append(x)
        predictions.append(list(adam.brain.model.predict(act_name(action), x)))
    rows = []
    for dry, scene, expected in zip((1., 0.), scenes, predictions):
        scratch, actor, before, action = scene
        bots.apply_action(scratch, actor, action)
        after = bots.observe(scratch, actor)
        actual = list(worldmodel.outcome(before, after))
        rows.append({'grass_dryness': dry, 'before': before, 'action': list(action),
                     'expected_before_either_exposure': expected, 'observed': actual})
    # Existing picture-learning path: no recipes or goal counters are assigned.
    for row in rows:
        adam.brain.see_page(row['before'], row['action'], row['observed'],
                            source='GPT matched grass-wetness demonstration')
    return {'action': 'controlled_variable_trial', 'variable': 'grass_dryness',
            'common_state_excluding_variable_sha256': common,
            'single_factor_verified': True, 'model_input_alias': inputs[0] == inputs[1],
            'outcomes_differ': rows[0]['observed'] != rows[1]['observed'], 'arms': rows,
            'physical_adam_action_forced': False,
            'note': 'Scratch observations only; purposeful fires/reactions must still occur in Adam own life'}


def _heat_scene(world, seed, item_kind, has_fire):
    rng = random.Random(seed)
    scratch, actor = experiments._scratch(world, rng)
    tx, ty = actor.x + 1, actor.y
    ti = scratch.idx(tx, ty)
    if scratch.ground[ti] in (0, 1, 2):
        scratch.ground[ti] = 4
    if has_fire:
        scratch.fires[ti] = 0.85
    if item_kind == 'clay':
        held = items.lump(scratch, 'clay')
    elif item_kind == 'fruit':
        held = items.fruit(scratch, False, scratch.safe_hue)
    else:
        held = items.stick(scratch, 1.0)
    actor.hands = [held, None]
    before = bots.observe(scratch, actor)
    fire_idx = next((k + 2 for k, r in enumerate(before['reach']) if r['type'] == 'fire'), None)
    action = ('hit', 0, fire_idx) if (has_fire and fire_idx is not None) else ('rest',)
    return scratch, actor, before, action


def controlled_heat_trial(world, teacher, seed, item_kind='stick'):
    """Single-factor scratch demonstration: heating a held item in fire vs resting in cool air."""
    adam = next(b for b in world.bots if b.is_main)
    healthy = adam.alive and adam.sick <= 0 and min(adam.needs()) >= teacher.min_need and adam.fear <= teacher.max_fear
    if teacher.stopped or not healthy:
        if not healthy:
            teacher.stopped = True
        return {'action': 'controlled_trial_skipped', 'reason': 'safety_or_latched_stop', 'arms': []}
    if adam.brain is None:
        raise ValueError('Hydrate the clone brain before teaching')
    scenes = [_heat_scene(world, seed, item_kind, has_fire) for has_fire in (True, False)]
    comparable = []
    for scratch, actor, before, action in scenes:
        state = scratch.to_dict()
        state.pop('fires', None)
        comparable.append(json.dumps(state, sort_keys=True))
    if comparable[0] != comparable[1]:
        raise RuntimeError('Heat trial has a confound besides fire presence')
    common = hashlib.sha256(comparable[0].encode()).hexdigest()
    predictions, inputs = [], []
    for scratch, actor, before, action in scenes:
        target, tool = action_parts(before, action)
        x = model_inputs(act_name(action), target, tool, obs=before)
        inputs.append(x)
        predictions.append(list(adam.brain.model.predict(act_name(action), x)))
    rows = []
    for has_fire, scene, expected in zip((True, False), scenes, predictions):
        scratch, actor, before, action = scene
        bots.apply_action(scratch, actor, action)
        after = bots.observe(scratch, actor)
        actual = list(worldmodel.outcome(before, after))
        rows.append({'fire_present': has_fire, 'item_kind': item_kind, 'before': before,
                     'action': list(action), 'expected_before_either_exposure': expected, 'observed': actual})
    for row in rows:
        adam.brain.see_page(row['before'], row['action'], row['observed'],
                            source=f'GPT matched fire-heat demonstration ({item_kind})')
    return {'action': 'controlled_variable_trial', 'variable': f'fire_heat_{item_kind}',
            'common_state_excluding_variable_sha256': common,
            'single_factor_verified': True, 'model_input_alias': inputs[0] == inputs[1],
            'outcomes_differ': rows[0]['observed'] != rows[1]['observed'], 'arms': rows,
            'physical_adam_action_forced': False,
            'note': 'Scratch observations only; chemistry reactions must still occur in Adam own life'}
