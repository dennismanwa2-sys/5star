"""Cameras: record what's around Adam so Dennis can watch it later as a video.

A camera doesn't change anything in the world; it only looks. Every frame keeps the
tiles around Adam (ground, plants, fires, things lying there, hollows), Adam himself
(what he holds and wears, his needs, how warm he feels) and what he just did.

  frames = []
  frames.append(camera.frame(world, adam))       # whenever you like
  camera.save(frames, "saves/camera.json.gz")
  python tools/render_camera.py saves/camera.json.gz out.gif     (needs: pip install pillow)
"""
import gzip
import json

from .bots import felt_temperature
from .world import SEASONS, TICKS_PER_DAY

RADIUS = 8


def _thing(t):
    if t is None:
        return None
    return {"was": t.get("was"), "kind": t.get("kind"), "lit": t["lit"] > 0}


def frame(world, bot, radius=RADIUS):
    tiles = []
    for dy in range(-radius, radius + 1):
        row = []
        for dx in range(-radius, radius + 1):
            x, y = bot.x + dx, bot.y + dy
            if not world.inside(x, y):
                row.append(None)
                continue
            i = world.idx(x, y)
            items = world.items.get(i, [])
            row.append([world.ground[i], world.plant[i], 1 if i in world.fires else 0,
                        len(items), sum(1 for t in items if t.get("was") == "stick"),
                        min(5, world.dug.get(i, 0)), 1 if world.fruit[i] > 0 else 0,
                        round(world.height[i], 3)])
        tiles.append(row)
    act = bot.recent_actions[-1] if bot.recent_actions else None
    return {
        "tick": world.tick, "day": world.day, "season": SEASONS[world.season],
        "hour": int(world.hour), "weather": world.weather,
        "level": getattr(world, "winter_level", None),
        "life": bot.life, "alive": bot.alive, "tiles": tiles,
        "needs": [round(v, 3) for v in bot.needs()],
        "felt": round(felt_temperature(world, bot), 1),
        "air": round(world.air_temperature(), 1),
        "hands": [_thing(h) for h in bot.hands], "worn": _thing(getattr(bot, "worn", None)),
        "action": list(act) if act else None,
    }


def save(frames, path):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(frames, f)


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def days(frames):
    return (frames[-1]["tick"] - frames[0]["tick"]) / TICKS_PER_DAY if frames else 0
