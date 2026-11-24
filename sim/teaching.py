"""Varied demonstrations: show actions and their actual consequences, not recipes.

Scenes use a private RNG and scratch objects. Materials, water, fuel moisture and
actions are sampled before the outcome is known. Nothing is placed in Adam's world.
The clay/fire combination is withheld for a separate transfer check.
"""
import random

from . import chemistry, experiments, grounding, items, language, properties, worldmodel as wm
from .bots import apply_action, observe
from .world import GRASS, LAKE, OCEAN, SOIL

VARIED_DEMOS = True
EVERY = 48  # two per simulated day, in addition to existing cold-night demonstrations


def example(world, seed, held_out=False):
    rng = random.Random(seed)
    sw, actor = experiments._scratch(world, rng)
    dry = rng.choice((0.0, 1.0))
    for i in range(25):
        sw.ground[i] = SOIL
        sw.set_plant(i, GRASS)
        sw.growth[i], sw.dry[i] = 1.0, dry

    def material(kind):
        if kind == 'stone':
            return items.stone(sw, bool(rng.randrange(2)))
        if kind == 'stick':
            return items.stick(sw, rng.random())
        if kind == 'grass':
            return items.grass_bundle(sw, rng.random())
        if kind == 'fruit':
            poison = bool(rng.randrange(2))
            return items.fruit(sw, poison, sw.poison_hue if poison else sw.safe_hue)
        return items.lump(sw, kind)

    kinds = ('stone', 'stick', 'grass', 'fruit', 'clay', 'sand')
    tool_kind = 'clay' if held_out else rng.choice(kinds)
    target_kind = 'fire' if held_out else rng.choice(('item', 'fire', 'water', 'plant'))
    # Keep a material/target combination out of the DEMONSTRATIONS, including failures.
    if not held_out and tool_kind == 'clay' and target_kind == 'fire':
        target_kind = 'water'
    actor.hunger = actor.thirst = 0.4
    actor.hands = [material(tool_kind), material(rng.choice(kinds))]
    if target_kind == 'item':
        target = 1
    else:
        j = sw.idx(3, 2)
        if target_kind == 'fire':
            sw.fires[j] = 1.0
        elif target_kind == 'water':
            sw.ground[j] = rng.choice((LAKE, OCEAN))
        target = experiments._reach_index(sw, actor, target_kind)
    action_kind = 'hit' if held_out else rng.choice(('hit', 'eat'))
    action = ('hit', 0, target) if action_kind == 'hit' else ('eat', target)
    before = observe(sw, actor)
    names = language.action_names(sw, actor, action)
    apply_action(sw, actor, action)
    # Waiting is a visible part of a demonstration, not an injected chemical answer.
    wait = 8 if held_out else rng.choice((0, 1, 4, 8))
    for _ in range(wait):
        for h in (0, 1):
            if actor.hands[h] is not None and not chemistry.step(sw, actor.hands[h], 15.0):
                actor.hands[h] = None
    return {'before': before, 'action': action, 'y': wm.outcome(before, observe(sw, actor)),
            'roles': names, 'wait': wait, 'tool_kind': tool_kind, 'target_kind': target_kind}


def show(world, bot, page):
    """Name what is shown, then let his existing learning machinery observe it."""
    from .learning import _thing_desc, action_parts
    from .books import sentence
    brain = bot.brain
    target, tool = action_parts(page['before'], page['action'])
    roles = page['roles']
    for word, obj in ((roles[0], ('item', tool) if tool else None), (roles[2], target)):
        if word and obj:
            kind, desc = obj
            # Teacher pictures teach words, but are not encounters on his island.
            brain.words.hear(word, 'item' if kind == 'hand' else kind,
                             _thing_desc(kind, desc), brain.steps)
            brain.see_label(word, language.write(world, word))
            properties.teach(world, brain, kind, desc)
    # Name the visible condition of vegetation in the scene, including failures.
    vegetation = next((r for r in page['before']['reach'] if r['type'] == 'plant'), None)
    if vegetation:
        properties.teach(world, brain, 'plant', vegetation['f'])
    if roles[1]:
        brain.see_label(roles[1], language.write(world, roles[1]))
    shown = {}
    if brain.reading['level'] >= 3:
        caption_page = {'action': page['action'], 'y': page['y'],
                        'names': {'tool': roles[0], 'target': roles[2]}}
        shown['sentence'] = [language.write(world, w) for w in sentence(caption_page)]
    brain.see_page(page['before'], page['action'], page['y'], shown,
                   source='a teacher demonstration')
    if grounding.GROUNDING and brain.reading['level'] >= 3:
        # Check ALL caption roles were decoded; the result word is never an input.
        read = [language.recognize(brain.reading, brain.words, language.write(world, w))[0]
                if w else None for w in roles]
        if read == roles:
            condition = properties.context_word(brain, page['before'], world)
            brain.grounding.learn(read, page['y'], getattr(brain, 'english', None), condition)
    brain.varied_demonstrations = getattr(brain, 'varied_demonstrations', 0) + 1


def demonstrate(world, bot):
    if (not VARIED_DEMOS or not bot.is_main or not bot.alive or world.tick % EVERY
            or not hasattr(bot.brain, 'see_page')):
        return
    page = example(world, world.seed * 1000003 + world.tick + 1700000000)
    show(world, bot, page)
    n = bot.brain.varied_demonstrations
    if n in (1, 10, 100, 1000):
        world.log(f'The teacher showed {bot.name} varied actions and their outcomes ({n}x).',
                  who=bot.id, kind='teacher')
