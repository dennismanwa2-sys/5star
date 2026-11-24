"""Words: the teacher, word memory, and reading.

THE TEACHER (Dennis's voice in the world, words from words.json)
  - Only answers `ask`: says the name of the thing asked about. Never names
    things on its own, never repeats a word over and over.
  - A correct use = the learner `say`s the right word while looking at the
    right thing. After LEARN_AFTER correct uses the word is learned and the
    teacher stops saying it.
  - Spaced repetition: if a learned word hasn't been used for REVIEW_AFTER and
    the learner calls that thing something else, the teacher says the right word
    ONCE to refresh it.
  - After a correct use of a not-yet-learned word, the teacher says the praise
    word ("yes" in words.json; null switches it off).

WORD MEMORY (inside Adam's own brain; grounding)
  - Links each word to what the thing looked like to him when he heard it, in
    his own senses (colour, hardness, size...). Not a label Claude gives him.
  - Saved the first time he hears it. Each word tracks how often he's heard and
    used it and when he last did. It fades unless used; practice makes it fade
    more slowly. A fading word can come out wrong.

READING (inside Adam's own brain)
  - Each world has its own letter shapes. He only sees shapes.
  - He links shapes to sounds by noticing the same shapes keep turning up
    under pictures of things whose word he knows. Simplification: in this world
    one letter makes one sound.
  - Then he can sound out written words he's never seen, and words he knows
    from his word memory mean something to him.
"""
import json
import math
import os
import random

from .world import FRESH, GROUND_NAMES, PLANT_NAMES, TICKS_PER_DAY

VOCAB_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "words.json")
LEARN_AFTER = 3
REVIEW_AFTER = 15 * TICKS_PER_DAY
HEAR_RANGE = 7
FADE = 2 * TICKS_PER_DAY          # base time for a word to fade (in his own steps)
_vocab = None


def vocab():
    global _vocab
    if _vocab is None:
        with open(VOCAB_FILE, encoding="utf-8") as f:
            _vocab = json.load(f)
    return _vocab


# ---------------- what things are called (world side) ----------------
def true_name(world, tgt):
    """The teacher's word for a thing. tgt as from bots._target()."""
    if tgt is None:
        return None
    things = vocab()["things"]
    kind = tgt[0]
    if kind in ("hand", "item"):
        item = tgt[2]
        if item is None:
            return None
        return things.get(item["kind"])
    i = tgt[1]
    if kind == "water":
        if world.ice.get(i, 0) >= 0.5:
            return things.get("ice")                       # frozen water is called ice
        return things.get("fresh water" if world.ground[i] in FRESH else "sea")
    if kind == "plant":
        p = PLANT_NAMES[world.plant[i]]
        return things.get("grass plant" if p == "grass" else p)
    if kind == "fire":
        return things.get("fire")
    if kind == "ground":
        if world.snow.get(i, 0) >= 0.5:
            return things.get("snow")                      # snow lying on it
        return things.get(GROUND_NAMES[world.ground[i]])
    if kind == "bot":
        return tgt[2].name                # creatures are called by their names
    return None


# ---------------- sounds ----------------
def make_sound(world, x, y, who, word, to=None, about=None):
    s = {"x": x, "y": y, "who": who, "word": word, "to": to, "about": about}
    if EVERYDAY_WRITING and who == "teacher":
        s["written"] = write(world, word)              # the teacher shows it written, too
    world.sounds.append(s)


def heard_by(world, bot):
    out = []
    for s in world.sounds:
        if s["who"] == bot.id:
            continue
        if s["to"] is not None:
            if s["to"] == bot.id:
                out.append({"word": s["word"], "from": "teacher" if s["who"] == "teacher" else "someone",
                            "about": s.get("about"), "written": s.get("written")})
        elif max(abs(s["x"] - bot.x), abs(s["y"] - bot.y)) <= HEAR_RANGE:
            out.append({"word": s["word"], "from": "teacher" if s["who"] == "teacher" else "someone"})
    return out


# ---------------- the teacher names what happens (Nov 23) ----------------
# Like a parent talking to a toddler: right after something happens to him (a spark, a
# fire, getting sick or hurt, getting full, ...), the teacher says the word for it, until
# he has learned that word. He can say an event word back about what just happened; the
# teacher judges it like a thing word (3 right uses = learned, praise before that).
NARRATE = True
EVENT_WINDOW = 3           # ticks after an event that "what just happened" still means it
EVENT_ORDER = ("fire", "flash", "sick", "health", "lit", "sharper", "changed",
               "hunger", "thirst", "warmth")
EVENT_T = 99               # the say target meaning "what just happened"


def event_look(y):
    """What just happened, as numbers he can sense (the same for world and brain)."""
    from . import worldmodel as wm
    o = wm.OUTCOMES.index
    return [y[o("flash")], y[o("fire")], y[o("sharper")], y[o("lit")], y[o("sick")], y[o("changed")],
            1.0 if y[o("hunger")] > 0.2 else 0.0, 1.0 if y[o("thirst")] > 0.2 else 0.0,
            1.0 if y[o("warmth")] > 0.2 else 0.0, 1.0 if y[o("health")] < -0.2 else 0.0]


def event_word(y):
    """The teacher's word for the main thing that just happened, or None."""
    look = event_look(y)
    on = dict(zip(("flash", "fire", "sharper", "lit", "sick", "changed",
                   "hunger", "thirst", "warmth", "health"), look))
    words = vocab().get("events", {})
    for e in EVENT_ORDER:
        if on.get(e, 0) > 0.5 and words.get(e):
            return words[e]
    return None


# Everyday writing (Nov 24, Dennis: "work on reading"). Before, he only ever saw writing
# while holding a book (0-11 days in 240 on 4 islands). Now, like labels a parent points
# to: whenever the teacher says a word or a name comes to his mind, he also sees it
# written in this world's letters; and from reading level 3, after something happens
# because of what he did, a short written sentence about it (like a book page's).
# He still has to work out which shape goes with which sound himself.
EVERYDAY_WRITING = True
SENTENCE_EVERY = 12        # at most one everyday sentence per this many ticks


def action_names(world, bot, action):
    """What his action is done with and to, in the teacher's words (before it happens)."""
    from .bots import _target, reach
    v = vocab()
    tool = bot.hands[action[1] % 2] if action[0] in ("hit", "drop") and len(action) > 1 else None
    tgt = None
    if action[0] in ("hit", "eat", "grab") and len(action) > 1:
        tgt = _target(bot, reach(world, bot), action[-1])
    elif action[0] == "drop" and len(action) > 2:
        tgt = _target(bot, reach(world, bot), action[2])
    return [true_name(world, ("hand", 0, tool)) if tool else None,
            v["actions"].get(action[0]), true_name(world, tgt) if tgt else None]


def everyday_sentence(world, bot, names, y):
    """From reading level 3: a short written sentence about what just happened."""
    brain = bot.brain
    if not EVERYDAY_WRITING or not bot.is_main or not hasattr(brain, "see_sentence"):
        return
    if brain.reading["level"] < 3 or world.tick - getattr(bot, "last_sentence", -10 ** 9) < SENTENCE_EVERY:
        return
    word = event_word(y)
    if not word or not names:
        return
    words = [w for w in names + [word] if w]
    if len(words) < 2:
        return
    bot.last_sentence = world.tick
    brain.see_sentence([write(world, w) for w in words], y)


def narrate(world, bot, before, after, names=None):
    """After his own action: the teacher names what just happened (until it's learned)."""
    if not NARRATE or not bot.is_main:
        return False
    from . import worldmodel as wm
    y = wm.outcome(before, after)
    from . import grounding
    grounding.observe(world, bot, names, y, before)
    everyday_sentence(world, bot, names, y)
    word = event_word(y)
    if not word:
        return False
    bot.last_event = [world.tick, word]
    rec = _record(world, bot, word)
    if rec["learned"]:
        return False
    rec["taught"] += 1
    make_sound(world, bot.x, bot.y, "teacher", word, to=bot.id, about="event")
    return True


# ---------------- the teacher ----------------
def _record(world, bot, word):
    return world.teacher.setdefault(str(bot.id), {}).setdefault(
        word, {"correct": 0, "learned": False, "last": world.tick, "refreshed": False, "taught": 0})


def on_ask(world, bot, tgt):
    name = true_name(world, tgt)
    if not name:
        return
    rec = _record(world, bot, name)
    if rec["learned"]:
        return                           # learned: the teacher stops saying it
    rec["taught"] += 1
    make_sound(world, bot.x, bot.y, "teacher", name, to=bot.id)


def on_say(world, bot, word, tgt):
    make_sound(world, bot.x, bot.y, bot.id, word)          # everyone nearby hears it
    if tgt is not None and tgt[0] == "event":              # "what just happened"
        ev = getattr(bot, "last_event", None)
        name = ev[1] if ev and world.tick - ev[0] <= EVENT_WINDOW else None
    else:
        name = true_name(world, tgt)
    if not name:
        return
    if word == name:
        rec = _record(world, bot, name)
        rec["correct"] += 1
        rec["last"] = world.tick
        rec["refreshed"] = False
        if not rec["learned"]:
            if rec["correct"] >= LEARN_AFTER:
                rec["learned"] = True
                world.log(f"{bot.name} learned the word '{name}' (used it right {rec['correct']} times). "
                          f"The teacher stops saying it.", who=bot.id, kind="word_learned")
            elif vocab().get("praise"):
                make_sound(world, bot.x, bot.y, "teacher", vocab()["praise"], to=bot.id)
        return
    rec = world.teacher.get(str(bot.id), {}).get(name)
    if rec and rec["learned"] and world.tick - rec["last"] > REVIEW_AFTER and not rec["refreshed"]:
        rec["refreshed"] = True
        make_sound(world, bot.x, bot.y, "teacher", name, to=bot.id)
        days = (world.tick - rec["last"]) // TICKS_PER_DAY
        world.log(f"Teacher reminded {bot.name}: '{name}' (he called it '{word}'; "
                  f"he hadn't used it for {days} days).", who=bot.id, kind="word_review")


# ---------------- word memory (Adam's own) ----------------
def _looks(desc, ntypes):
    return desc[ntypes:]


def _similar(a, b):
    d = sum((x - y) ** 2 for x, y in zip(a, b))
    return math.exp(-d / 0.5)


class WordMemory:
    def __init__(self, ntypes):
        self.ntypes = ntypes
        self.words = {}

    def to_dict(self):
        return self.words

    @classmethod
    def from_dict(cls, d, ntypes):
        m = cls(ntypes)
        m.words = d or {}
        return m

    def strength(self, word, now):
        c = getattr(self, "_st_cache", None)            # speed only: once per word per tick
        if c is not None and c[0] == now and word in c[1]:
            return c[1][word]
        if c is None or c[0] != now:
            c = self._st_cache = (now, {})
        c[1][word] = v = self._strength(word, now)
        return v

    def _strength(self, word, now):
        e = self.words[word]
        span = FADE * (1 + e["used"] + 0.5 * e["heard"])
        return math.exp(-max(0, now - e["last"]) / span)

    def knows(self, word):
        return bool(self.words.get(word, {}).get("senses"))

    def hear(self, word, kind, desc, now):
        """Returns True the first time he ever hears this word."""
        e = self.words.get(word)
        new = e is None
        if new:
            e = self.words[word] = {"senses": {}, "heard": 0, "used": 0, "last": now, "first": now}
        if kind is not None and desc is not None:
            looks = _looks(desc, self.ntypes)
            s = e["senses"].get(kind)
            if s is None:
                e["senses"][kind] = {"proto": list(looks), "n": 1}
            else:
                n = min(s["n"] + 1, 50)
                s["proto"] = [p + (v - p) / n for p, v in zip(s["proto"], looks)]
                s["n"] = n
        e["heard"] += 1
        e["last"] = now
        self._st_cache = None
        return new

    def use(self, word, now):
        """Returns True the first time he ever says this word."""
        e = self.words[word]
        first = e["used"] == 0
        e["used"] += 1
        e["last"] = now
        self._st_cache = None
        return first

    def recall(self, kind, desc, now, rng=None):
        """Which word does this thing bring to mind? (word, strength) or None.
        A fading word comes out noisier, so it can be the wrong one."""
        looks = _looks(desc, self.ntypes)
        best, best_score = None, 0.3
        for word, e in self.words.items():
            s = e["senses"].get(kind)
            if not s:
                continue
            sim = _similar(s["proto"], looks)
            st = self.strength(word, now)
            score = sim * (0.5 + 0.5 * st)
            if rng is not None:
                score += rng.gauss(0.0, 0.25 * (1 - st))
            if score > best_score:
                best, best_score = word, score
        if best is None:
            return None
        return best, self.strength(best, now)

    def summary(self, now, limit=40):
        rows = []
        for word, e in self.words.items():
            rows.append({"word": word, "heard": e["heard"], "used": e["used"],
                         "strength": round(self.strength(word, now), 2),
                         "means": sorted(e["senses"]) or ["(only a sound so far)"]})
        rows.sort(key=lambda r: -r["used"] - r["heard"])
        return rows[:limit]


# ---------------- letters (world side) ----------------
def glyphs(world):
    """This world's letter shapes: each letter gets a shape number, different per world."""
    if not world.glyphs:
        letters = list("abcdefghijklmnopqrstuvwxyz")
        shapes = list(range(100, 126))
        random.Random(world.seed * 7 + 3).shuffle(shapes)
        world.glyphs = dict(zip(letters, shapes))
    return world.glyphs


def write(world, word):
    g = glyphs(world)
    return [g[c] for c in word.lower() if c in g]


# ---------------- reading (Adam's own) ----------------
def new_reading():
    return {"level": 0, "captions": 0, "letters": {}, "sight": {}, "read": [],
            "sentences": 0, "comp": [], "events": {}, "text_words": 0, "text_known": 0}


def letter_guess(reading, g):
    counts = reading["letters"].get(str(g))
    if not counts:
        return None
    sound, n = max(counts.items(), key=lambda kv: kv[1])
    if n >= 3 and n / sum(counts.values()) >= 0.8:
        return sound
    return None


def letters_known(reading):
    return sum(1 for g in reading["letters"] if letter_guess(reading, g))


def learn_caption(reading, written, spoken):
    """He sees a written word under a picture of a thing whose word he knows."""
    reading["captions"] += 1
    key = "-".join(map(str, written))
    sight = reading["sight"].setdefault(key, {})
    sight[spoken] = sight.get(spoken, 0) + 1
    if len(written) == len(spoken):
        for g, sound in zip(written, spoken):
            c = reading["letters"].setdefault(str(g), {})
            c[sound] = c.get(sound, 0) + 1


def recognize(reading, memory, written):
    """Try to read a written word. Returns (sound, how) or (None, None)."""
    key = "-".join(map(str, written))
    sight = reading["sight"].get(key)
    if sight:
        word, n = max(sight.items(), key=lambda kv: kv[1])
        if n >= 3:
            return word, "by sight"
    sounds = [letter_guess(reading, g) for g in written]
    if written and None not in sounds:
        return "".join(sounds), "by sounding it out"
    return None, None


DEMO_EVERY = 48           # at most one demonstration every ~12 hours
DEMO_WHEN_WARMTH = 0.5    # ...and only while he's cold
DEMO_MAKE_FIRE = True     # Nov 21: every other demonstration shows a fire being made


def demonstrate(world, bot):
    """The teacher (Dennis, Nov 19) sometimes SHOWS him something, like a book picture:
    a dry stick put onto a small fire on a cold night, or (every other time, Nov 21) two
    spark stones struck by dry sticks until a fire catches, and how much warmer it kept
    the one who did it. He only watches; copying it is his choice."""
    if not bot.is_main or bot.brain is None or not hasattr(bot.brain, "watch"):
        return
    if bot.warmth >= DEMO_WHEN_WARMTH or world.tick % DEMO_EVERY:
        return
    from . import experiments
    make = DEMO_MAKE_FIRE and (world.tick // DEMO_EVERY) % 2 == 1
    if make:   # Nov 21: every other time, how a fire is made (spark stones by dry sticks)
        before, action, gain = experiments.demo_make_fire(world, world.tick)
    else:
        before, action, gain = experiments.demo_feed_fire(world, world.tick)
    bot.brain.watch(before, action, gain)
    shown = "spark stones being struck by dry sticks" if make else "a stick being put onto a fire"
    n = getattr(bot.brain, "watched_by", {}).get("hit" if make else "put", bot.brain.watched)
    if n in (1, 10, 100):
        world.log(f"The teacher showed {bot.name} {shown} ({n}x so far).", who=bot.id, kind="teacher")
