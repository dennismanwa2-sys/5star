"""Adam's own understanding of how the world works (his "physics").

Before every action, his brain automatically guesses what will happen. Afterwards
it checks what really happened and adjusts. I (Claude) built the habit of
guessing and checking. The guesses themselves start blank and come only from
his own experience: no world rule is written anywhere he can see.

What he can guess about is only what he can notice:
  did something end up in or out of his hand, did something appear or
  disappear nearby, was there a flash, did a fire start, did an edge get
  sharper, did the thing he holds start glowing, did he feel sick, and did
  each of his needs get better or worse.

He guesses from what things look like (hard, sharp, colour, size, ...), not
from what they are, so what he learns about one dark hard stone carries over to
another dark hard stone he has never touched. That carry-over is what lets us
test later whether he understands physics or just memorised objects.

The knowledge book is his memory of his experiments, written in words for
Dennis: "hit hard orange thing with hard orange thing -> a flash (40%, tried 52x)".
"""
import math

ACTS = ("move", "rest", "drop", "combine", "grab", "eat", "hit", "say", "ask", "put", "wear")
# "put" = drop a held thing onto a thing next to him (drop with a target)
OUTCOMES = ("held", "appeared", "vanished", "flash", "fire", "sharper", "lit", "sick", "changed",
            "heard", "hunger", "thirst", "warmth", "energy", "health")
BINARY = 10                      # the first 10 outcomes are yes/no, the rest are amounts
# What things look like to him (shared with learning.py)
TYPES = ("none", "hand", "water", "plant", "item", "bot", "fire", "ground")
DESC = len(TYPES) + 10           # a target: its type + up to 10 numbers about its looks
ITEM = 10                        # a held/lying thing: hard, sharp, burn, dry, length, weight, hue(2), glow, warmth
LEARN_RATE = 0.1
SALIENCE = 5.0          # a surprising thing that DID happen sticks this much harder
MEMORY_SIZE = 300       # how many surprising experiences it keeps to replay
COLOURS = ("red", "orange", "yellow", "green", "teal", "blue", "purple", "pink")

YES_WORDS = {"held": "it ends up in or out of his hand", "appeared": "something new appears",
             "vanished": "something disappears", "flash": "a flash", "fire": "a fire starts",
             "sharper": "an edge gets sharper", "lit": "the thing he holds starts glowing",
             "sick": "he feels sick", "changed": "the thing he holds changes",
             "heard": "he hears a word"}
BETTER = {"hunger": "less hungry", "thirst": "less thirsty", "warmth": "warmer",
          "energy": "more rested", "health": "healthier"}
WORSE = {"hunger": "hungrier", "thirst": "thirstier", "warmth": "colder",
         "energy": "more tired", "health": "hurt"}
# Discoveries worth a line in the history log when he becomes fairly sure of them.
NEWSWORTHY = ("flash", "fire", "sharper", "lit", "sick", "changed")


def _sig(z):
    if z < -30:
        return 0.0
    if z > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


ENV = 2                          # surrounding sensory context: [dry_fuel_nearby, moisture_nearby]


def inputs(target_desc, tool_desc, env_desc=None):
    """What he notices about an action: target, tool, how they pair up, and nearby moisture."""
    x = [1.0] + list(target_desc) + list(tool_desc)
    feats = target_desc[len(TYPES):]               # the target's looks (not its type)
    x += [a * b for a in feats for b in tool_desc]
    x += (list(env_desc or ()) + [0.0] * ENV)[:ENV]
    return [(i, max(-1.0, min(1.0, v))) for i, v in enumerate(x) if v]


N_IN = 1 + DESC + ITEM + 10 * ITEM + ENV


def outcome(before, after):
    """What actually happened, as he can notice it."""
    def held(o):
        return tuple(h is not None for h in o["hands"])

    def fires(o):
        return sum(1 for v in o["view"] if v["fire"])

    # Only something he was ALREADY holding can "get sharper" or "start glowing"
    # (picking up a sharp thing doesn't count).
    def changed(prop):
        if held(before) != held(after):
            return False                  # grabbed, dropped or combined: not the same thing
        for hb, ha in zip(before["hands"], after["hands"]):
            if hb is not None and ha is not None and ha[prop] > hb[prop] + 0.01:
                return True
        return False

    def transformed():
        # Something he was holding (still in the same hand) looks or weighs different now.
        # If what's in his hands changed (grab, drop, combine), that's not a change in a thing.
        if held(before) != held(after):
            return False
        for hb, ha in zip(before["hands"], after["hands"]):
            if hb is not None and ha is not None:
                if (abs(ha[0] - hb[0]) > 0.05 or abs(ha[5] - hb[5]) > 0.1 * max(hb[5], 0.01)
                        or min(abs(ha[6] - hb[6]), 1 - abs(ha[6] - hb[6])) > 0.03):
                    return True
        return False

    y = [float(held(before) != held(after)),
         float(len(after["reach"]) > len(before["reach"])),
         float(len(after["reach"]) < len(before["reach"])),
         float(any(v.get("flash") for v in after["view"])),
         float(fires(after) > fires(before)),
         float(changed(1)),
         float(changed(7)),
         float(after["sick"] > before["sick"]),
         float(transformed()),
         float(bool(after.get("heard")))]
    for k in range(5):
        d = (after["needs"][k] - before["needs"][k]) * 10
        y.append(max(-1.0, min(1.0, d)))
    return y


# ---------- words for Dennis (Adam never sees these) ----------
def describe(kind, f):
    if kind is None:
        return None
    if kind in ("item", "hand"):
        if f is None:
            return None
        hard, sharp, burn, dry, length, weight, hue, glow = f[:8]
        warm = f[8] if len(f) > 8 else 15.0
        words = ["hard" if hard > 0.5 else "soft"]
        if warm > 60:
            words.append("hot")
        if sharp > 0.5:
            words.append("sharp")
        if burn > 0.5:
            words.append("dry woody" if dry > 0.6 else "woody")
        if glow > 0:
            words.append("glowing")
        if length > 0.6:
            words.append("long")
        elif weight < 0.15:
            words.append("tiny")
        words.append(COLOURS[int(hue * 8) % 8])
        return " ".join(words) + " thing"
    if kind == "plant":
        size = f[0]
        name = "grass" if size < 0.3 else "bush" if size < 0.6 else "reed" if size < 0.8 else "tree"
        if f[3] > 0:
            return f"{name} with {COLOURS[int(f[4] * 8) % 8]} fruit"
        return name
    if kind == "water":
        if f and f[0]:
            return "flowing water"
        return "wavy water" if f and len(f) > 1 and f[1] > 0.5 else "still water"
    if kind == "fire":
        return "fire"
    if kind == "ground":
        return "the ground underfoot"
    if kind == "bot":
        return "someone"
    return kind


class WorldModel:
    def __init__(self):
        self.w = {a: [[0.0] * N_IN for _ in OUTCOMES] for a in ACTS}
        self.book = {}          # experiment -> {"n": tries, "c": yes counts, "d": need totals}
        self.known = []         # beliefs already announced in the history log
        self.error = 0.5        # running average of how wrong his guesses are
        self.calls = {"flash": [0, 0], "fire": [0, 0]}   # [predicted right, happened]
        self.memories = []      # surprising experiences [act, x, y], replayed while resting

    def to_dict(self):
        return {"w": self.w, "book": self.book, "known": self.known,
                "error": self.error, "calls": self.calls,
                "memories": [[a, [list(p) for p in x], y] for a, x, y in self.memories]}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        if d:
            m.w, m.book, m.known = d["w"], d["book"], d["known"]
            # Saves from before "heard"/say/ask existed: make room for them.
            for a in ACTS:
                m.w.setdefault(a, [[0.0] * N_IN for _ in OUTCOMES])
                if len(m.w[a]) == len(OUTCOMES) - 1:
                    m.w[a].insert(OUTCOMES.index("heard"), [0.0] * N_IN)
                for wk in m.w[a]:
                    if len(wk) < N_IN:
                        wk.extend([0.0] * (N_IN - len(wk)))
            for e in m.book.values():
                while len(e["c"]) < BINARY:
                    e["c"].append(0)
            m.error, m.calls = d["error"], d["calls"]
            m.memories = [[a, [tuple(p) for p in x], y] for a, x, y in d.get("memories", [])]
        return m

    def predict(self, act, x):
        out = []
        for k, wk in enumerate(self.w[act]):
            z = sum(wk[i] * v for i, v in x)
            out.append(_sig(z) if k < BINARY else max(-1.0, min(1.0, z)))
        return out

    def learn(self, act, x, y, replay=False):
        """Compare the guess with what happened; nudge toward the truth.
        Returns how surprised he was (0 = exactly as expected, 1 = totally wrong)."""
        p = self.predict(act, x)
        norm = sum(v * v for _, v in x) or 1.0
        surprise = 0.0
        vivid = False
        for k, wk in enumerate(self.w[act]):
            err = y[k] - p[k]
            surprise += abs(err)
            step = LEARN_RATE * err / norm
            if k < BINARY and y[k] > 0.5 and p[k] < 0.5:
                step *= SALIENCE          # "that happened?!" sticks harder
                vivid = True
            for i, v in x:
                wk[i] += step * v
        if replay:
            return 0.0
        if vivid:
            self.memories.append([act, x, y])
            del self.memories[:-MEMORY_SIZE]
        for name in ("flash", "fire"):
            k = OUTCOMES.index(name)
            if y[k] > 0.5:
                self.calls[name][1] += 1
                if p[k] > 0.5:
                    self.calls[name][0] += 1
        surprise /= len(OUTCOMES)
        self.error += 0.001 * (surprise - self.error)
        return surprise

    def replay(self, rng, count):
        """Go over surprising memories again (brains do this, especially at rest)."""
        for _ in range(min(count, len(self.memories))):
            act, x, y = self.memories[rng.randrange(len(self.memories))]
            self.learn(act, x, y, replay=True)

    # ---------- the knowledge book ----------
    def record(self, act, target, tool, y):
        """Write the experiment in his book. Returns newly confident beliefs."""
        key = act
        if target:
            key += " " + target
        if act in ("hit", "combine"):
            key += " with " + (tool or "bare hand")
        if act == "put":
            key = f"put {tool or 'nothing'} onto {target or 'nothing'}"
        e = self.book.get(key)
        if e is None:
            e = self.book[key] = {"n": 0, "c": [0] * BINARY, "d": [0.0] * 5}
        e["n"] += 1
        for k in range(BINARY):
            e["c"][k] += int(y[k] > 0.5)
        for k in range(5):
            e["d"][k] += y[BINARY + k]
        news = []
        if e["n"] >= 6:
            for k, name in enumerate(OUTCOMES[:BINARY]):
                rate = e["c"][k] / e["n"]
                tag = f"{key}|{name}"
                if name in NEWSWORTHY and rate >= 0.4 and tag not in self.known:
                    self.known.append(tag)
                    news.append(f"{key} → {YES_WORDS[name]} ({rate:.0%} of {e['n']} tries)")
        return news

    def beliefs(self, limit=40, min_tries=5):
        """The book in words, most certain and best-tested first."""
        rows = []
        for key, e in self.book.items():
            n = e["n"]
            if n < min_tries:
                continue
            effects = []
            plain = True       # only "it moved in/out of his hand" kind of facts
            for k, name in enumerate(OUTCOMES[:BINARY]):
                rate = e["c"][k] / n
                if rate >= 0.25:
                    effects.append((rate, f"{YES_WORDS[name]} ({rate:.0%})"))
                    if name not in ("held", "appeared", "vanished"):
                        plain = False
            for k, name in enumerate(OUTCOMES[BINARY:]):
                avg = e["d"][k] / n
                if avg >= 0.1:
                    effects.append((min(1.0, avg), f"{BETTER[name]} (avg {avg:+.2f})"))
                elif avg <= -0.15:
                    effects.append((min(1.0, -avg), f"{WORSE[name]} (avg {avg:+.2f})"))
                if abs(avg) >= 0.1:
                    plain = False
            if effects:
                effects.sort(reverse=True)
                strength = effects[0][0] * (0.1 if plain else 1.0)   # discoveries first
                rows.append((strength * math.log(1 + n), key, n, [t for _, t in effects]))
        rows.sort(reverse=True)
        return [{"what": key, "tries": n, "then": then} for _, key, n, then in rows[:limit]]

    def skill_report(self):
        out = {"guess_error": round(self.error, 3), "experiments": len(self.book)}
        for name, (right, happened) in self.calls.items():
            out[f"{name}_seen"] = happened
            out[f"{name}_predicted"] = right
        return out
