"""Is Adam ready for a partner? Dennis's checklist, read from a save.

  python -m sim ready                 the main world
  python -m sim ready a.gz b.gz ...   several islands: a check passes when it passes
                                      on at least 3 of every 4 islands (75%)

A sim year is 120 days (4 seasons x 30 days).
"""
from .world import TICKS_PER_DAY, DAYS_PER_SEASON

YEAR_DAYS = 4 * DAYS_PER_SEASON
MUST_KNOW = ("water", "fire", "stick")

CHECKS = (
    ("year", "Survives a full year incl. winter", f"a life of {YEAR_DAYS}+ days"),
    ("fire", "Makes fire on purpose", "fire with a skill 10+ times"),
    ("exam", "Passes the physics exams", "latest exam score 75+"),
    ("reactions", "Has found a few reactions", "3+ new materials made in his own hands"),
    ("dreams", "Not stuck in bad dreams", f"fewer than 3 bad dreams in the last {YEAR_DAYS} days"),
    ("words", "Has words to share", "12+ learned words, incl. " + ", ".join(MUST_KNOW)),
    ("steady", "Holds up over time", f"fewer than 3 bad dreams in each of the last 2 years"),
)


def _dreams_between(bot, start, end):
    return sum(1 for life in bot.lives if start < life.get("died_tick", 0) <= end)


def check(world):
    """One world -> {key: (status, detail)}; status is True, False or None (too early)."""
    from .brains import make_brain
    bot = next(b for b in world.bots if b.is_main)
    brain = bot.brain or make_brain(bot)
    year = YEAR_DAYS * TICKS_PER_DAY
    out = {}

    lengths = [life["ticks"] for life in bot.lives] + [world.tick - bot.born_tick]
    longest = max(lengths) // TICKS_PER_DAY
    out["year"] = (longest >= YEAR_DAYS, f"longest life {longest} days")

    times = getattr(brain, "fire_on_purpose", 0)
    out["fire"] = (times >= 10, f"{times} times")

    if world.exams:
        score = world.exams[-1]["score"]
        out["exam"] = (score >= 75, f"score {score} (a newborn: {world.exams[-1]['newborn']})")
    else:
        out["exam"] = (None, "no exam yet (first one on day 30)")

    made = sorted({e["text"].split("the first ")[1].split(" in this world")[0]
                   for e in world.history if e.get("kind") == "chemistry" and e.get("who") == bot.id})
    out["reactions"] = (len(made) >= 3, f"{len(made)}: {', '.join(made) or 'none'}")

    if world.tick >= year:
        n = _dreams_between(bot, world.tick - year, world.tick)
        out["dreams"] = (n < 3, f"{n} in the last {YEAR_DAYS} days")
    else:
        out["dreams"] = (None, f"world is younger than {YEAR_DAYS} days")

    rec = world.teacher.get(str(bot.id), {})
    learned = sorted(w for w, r in rec.items() if r.get("learned"))
    missing = [w for w in MUST_KNOW if w not in learned]
    detail = f"{len(learned)} learned" + (f", missing {', '.join(missing)}" if missing else "")
    out["words"] = (len(learned) >= 12 and not missing, detail)

    if world.tick >= 2 * year:
        a = _dreams_between(bot, world.tick - 2 * year, world.tick - year)
        b = _dreams_between(bot, world.tick - year, world.tick)
        out["steady"] = (a < 3 and b < 3, f"{a} then {b} bad dreams")
    else:
        out["steady"] = (None, f"world is younger than {2 * YEAR_DAYS} days")
    return out


def _mark(status):
    return {True: "PASS", False: "not yet", None: "too early"}[status]


def report(worlds, names):
    results = [check(w) for w in worlds]
    lines = []
    for key, title, mark in CHECKS:
        if len(results) == 1:
            status, detail = results[0][key]
        else:
            known = [r[key][0] for r in results if r[key][0] is not None]
            passed = sum(1 for s in known if s)
            status = None if not known else passed * 4 >= 3 * len(results)
            detail = f"passes on {passed} of {len(results)} islands"
        lines.append((status, f"{_mark(status):9} {title:36} ({mark}): {detail}"))
    done = sum(1 for s, _ in lines if s)
    out = [f"Ready for a partner? {done} of {len(CHECKS)} checks passed"
           + (f" over {len(worlds)} islands" if len(worlds) > 1 else "") + "."]
    out += ["  " + text for _, text in lines]
    if len(worlds) > 1:
        out.append("Per island:")
        for name, r in zip(names, results):
            out.append(f"  {name}: " + ", ".join(f"{k} {_mark(v[0])}" for k, v in r.items()))
    out.append("Ready when all 7 pass." if done < len(CHECKS) else "All checks pass: Adam is ready.")
    return "\n".join(out)
