"""The time loop: one call to step() is one tick."""
import gzip
import json
import os

from .bots import apply_action, observe, reach, update_body, spawn_founder
from .dreams import have_dream, update_fear
from . import animals, bioexams, books, dictionary, exams, language, plant_teaching, teaching, training
from .brains import make_brain
from .world import World


def new_world(seed, size=96, brain="learning"):
    world = World.generate(seed, size, size)
    world.log(f"World created (seed {seed}).", kind="world")
    spawn_founder(world, brain_kind=brain)
    animals.populate(world)
    return world


def step(world):
    world.step_world()
    animals.step(world)
    training.update(world)
    books.update(world)
    for bot in world.bots:
        if not bot.alive:
            continue
        if bot.brain is None:
            bot.brain = make_brain(bot)
            if bot.is_main and getattr(world, "english", None) is not None:
                bot.brain.english = world.english
        obs = observe(world, bot)
        before = sum(obs["needs"]) - bot.fear
        health_before = bot.health
        action = bot.brain.decide(obs, world.rng)
        names = language.action_names(world, bot, action) if bot.is_main and language.EVERYDAY_WRITING else None
        apply_action(world, bot, action)
        update_body(world, bot, action[0])
        if not bot.alive and bot.is_main:
            # He doesn't know he died: it was a bad dream. It feels terrible.
            have_dream(world, bot)
            bot.brain.feedback(-3.0, observe(world, bot), terminal=True)
            continue
        if bot.alive:
            update_fear(world, bot, reach(world, bot), bot.health < health_before)
        after_obs = observe(world, bot) if bot.alive else obs
        if bot.alive and language.narrate(world, bot, obs, after_obs, names):
            after_obs["heard"] = language.heard_by(world, bot)     # he hears it at once
        reward = (sum(bot.needs()) - bot.fear - before) * 10
        bot.brain.feedback(reward, after_obs)
        _ai_events(world, bot)
        for kind, text in getattr(bot.brain, "word_news", ()):
            world.log(f"{bot.name} {text}", who=bot.id, kind=kind)
        if getattr(bot.brain, "word_news", None):
            bot.brain.word_news.clear()
        if hasattr(bot.brain, "skills"):
            bot.skill_library = bot.brain.skills
        for belief in getattr(bot.brain, "news", ()):
            world.log(f"{bot.name} now expects: {belief}", who=bot.id, kind="belief")
        if getattr(bot.brain, "news", None):
            bot.brain.news.clear()
        books.read(world, bot)
        language.demonstrate(world, bot)
        teaching.demonstrate(world, bot)
        dictionary.look_up(world, bot)
        bioexams.timelapse(world, bot)
        plant_teaching.timelapse(world, bot)
    exams.maybe_exam(world)


def _ai_events(world, bot):
    """What an AI-powered bot planned or said goes in the history log;
    what it says is heard by others nearby."""
    events = getattr(bot.brain, "events", None)
    if not events:
        return
    for kind, text in events:
        if kind == "say":
            world.log(f'{bot.name} said: "{text}"', who=bot.id, kind="say")
            for other in world.bots:
                if other is not bot and other.alive and max(abs(other.x - bot.x), abs(other.y - bot.y)) <= 7:
                    if hasattr(other.brain, "hear"):
                        other.brain.hear(bot.name, text)
        else:
            world.log(f"{bot.name} ({kind.replace('_', ' ')}): {text}", who=bot.id, kind=kind)
    events.clear()


def add_ai_bot(world, name="Nova"):
    """Put an AI-powered bot in the world, a few steps from where Adam wakes up."""
    from .bots import Bot
    from .world import WATER
    adam = next(b for b in world.bots if b.is_main)
    ax, ay = adam.life_start
    r = world.rng
    spots = [world.idx(x, y) for y in range(ay - 10, ay + 11) for x in range(ax - 10, ax + 11)
             if world.inside(x, y) and 5 <= max(abs(x - ax), abs(y - ay))
             and world.walkable(world.idx(x, y)) and world.ground[world.idx(x, y)] not in WATER]
    x, y = world.xy(r.choice(spots))
    bot = Bot(world.new_id(), name, x, y, brain_kind="ai")
    bot.traits = {"curiosity": 0.5, "bravery": 0.5}
    bot.life_start = [x, y]
    bot.born_tick = world.tick
    world.bots.append(bot)
    world.log(f"{name}, a creature with a borrowed (AI-powered) brain, appeared at ({x},{y}).",
              who=bot.id, kind="birth")
    return bot


def add_listener(world, name="Eve"):
    """Put a rule-based bot (a listener for words) a few steps from where Adam wakes."""
    bot = add_ai_bot(world, name)
    bot.brain_kind = "rule"
    bot.brain = None
    world.history[-1]["text"] = (f"{name}, a creature with a simple rule-based brain (a listener), "
                                 f"appeared at ({bot.x},{bot.y}).")
    return bot


def anyone_alive(world):
    return any(b.alive for b in world.bots)


def save(world, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(world.to_dict(), f)
    os.replace(tmp, path)   # never leaves a half-written save behind


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        world = World.from_dict(json.load(f))
    from . import english
    world.english = english.load_for(path)       # his English (trained on the laptop), if any
    return world

