"""Physics exams: does Adam understand his world, or just remember objects?

Every EXAM_DAYS sim days, Adam's brain is asked what it expects from experiments
with things he has never touched (new stones, new fruit, ...). Then each
experiment is run many times in a scratch world to see what really happens.
His guesses are only read, never trained, so the exam doesn't teach him anything,
and nothing in the real world changes.

Score: 100 = his expectations match reality exactly. "Newborn" = what a brain
that expects nothing at all would score, for comparison.
"""
from . import experiments as ex
from . import worldmodel as wm
from .world import TICKS_PER_DAY

EXAM_DAYS = 30
BIO_EXAMS = True       # Nov 23: biology exams (bioexams.py) on the same days
REPEATS = 30


def _expected(brain, before, action, key):
    from .learning import act_name, action_parts, model_inputs
    target, tool = action_parts(before, action)
    act = act_name(action)
    x = model_inputs(act, target, tool)
    return brain.model.predict(act, x)[wm.OUTCOMES.index(key)]


def take_exam(world, bot):
    brain = bot.brain
    if brain is None or not hasattr(brain, "model"):
        return None
    base = world.seed * 7919 + world.tick
    rows = []
    from . import world as world_mod
    for n, (name, (_, key, words)) in enumerate(ex.EXPERIMENTS.items()):
        if name in ("drink_frozen", "break_ice") and not world_mod.WINTER_PHYSICS:
            continue                                 # no ice in this world
        k = wm.OUTCOMES.index(key)
        real, guess = 0.0, 0.0
        for r in range(REPEATS):
            before, action, y = ex.run(world, name, base + 1000 * n + r)
            real += y[k]
            guess += _expected(brain, before, action, key)
        real /= REPEATS
        guess /= REPEATS
        rows.append({"test": name, "words": words, "watch": key,
                     "expected": round(guess, 2), "real": round(real, 2)})
    err = sum(abs(r["expected"] - r["real"]) for r in rows) / len(rows)
    newborn = sum(abs(r["real"]) for r in rows) / len(rows)
    result = {"tick": world.tick, "day": world.tick // TICKS_PER_DAY,
              "score": round(100 * (1 - err)), "newborn": round(100 * (1 - newborn)),
              "rows": rows}
    world.exams.append(result)
    best = max(rows, key=lambda r: (r["real"] > 0.05) * (1 - abs(r["expected"] - r["real"])))
    world.log(f"Physics exam: {bot.name} scored {result['score']} "
              f"(a newborn would score {result['newborn']}). Closest guess: "
              f"{best['words']} → expected {best['expected']:.0%}, real {best['real']:.0%}.",
              who=bot.id, kind="exam")
    return result


def maybe_exam(world):
    if world.tick % (EXAM_DAYS * TICKS_PER_DAY) != 0:
        return
    from . import bioexams
    for bot in world.bots:
        if bot.is_main and bot.alive:
            take_exam(world, bot)
            if BIO_EXAMS:
                bioexams.take_exam(world, bot)
