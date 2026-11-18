"""The time loop: one call to step() is one tick."""
import gzip
import json
import os

from .bots import apply_action, observe, reach, update_body, spawn_founder
from .dreams import have_dream, update_fear
from . import books, exams
from .brains import make_brain
from .world import World


def new_world(seed, size=96, brain="learning"):
    world = World.generate(seed, size, size)
    world.log(f"World created (seed {seed}).", kind="world")
    spawn_founder(world, brain_kind=brain)
    return world


def step(world):
    world.step_world()
    books.update(world)
    for bot in world.bots:
        if not bot.alive:
            continue
        if bot.brain is None:
            bot.brain = make_brain(bot)
        obs = observe(world, bot)
        before = sum(obs["needs"]) - bot.fear
        health_before = bot.health
        action = bot.brain.decide(obs, world.rng)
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
        reward = (sum(bot.needs()) - bot.fear - before) * 10
        bot.brain.feedback(reward, after_obs)
        for belief in getattr(bot.brain, "news", ()):
            world.log(f"{bot.name} now expects: {belief}", who=bot.id, kind="belief")
        if getattr(bot.brain, "news", None):
            bot.brain.news.clear()
        books.read(world, bot)
    exams.maybe_exam(world)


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
        return World.from_dict(json.load(f))
