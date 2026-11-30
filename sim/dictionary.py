"""The world dictionary (Nov 23, Dennis): names come to him when he sees things; what a
word MEANS he writes himself.

World side: when Adam has a thing within reach, its name (from words.json, Dennis's
language for this world) comes to mind by itself, the way a dictionary would look it up:
at most one name every LOOKUP_EVERY ticks, and the same name again only after a day.
The name is linked to what the thing looks like to him (his word memory), exactly as if
the teacher had answered "what's that?", but without him asking. He still has to SAY a
word correctly to learn it, so the teacher stays the judge.

His side: under each name, an entry of his own. It starts empty ("seen 3 times"). Every
time he does something to a thing he calls by that name (in his own word memory: his
guess of the name, which can be wrong), what happened goes under that name: "ate it:
hunger better 9 times, sick 2 times". If he only ever avoids a thing, nothing but
"seen" is ever written. No definitions are given: no Earth knowledge, only his own.
"""
from . import language
from . import worldmodel as wm

DICTIONARY = True
LOOKUP_EVERY = 8              # ticks between lookups (one name at a time)
LOOKUP_AGAIN = 96             # the same name comes up again only after about a day
WHERE_KEPT = 4                # places he remembers seeing each named thing
EVENTS = ("flash", "fire", "sharper", "lit", "sick", "changed")
NEEDS = ("hunger", "thirst", "warmth", "energy", "health")


def _tally_outcome(d, y):
    d["times"] += 1
    for name in EVENTS:
        if y[wm.OUTCOMES.index(name)] > 0.5:
            d[name] = d.get(name, 0) + 1
    for name in NEEDS:
        v = y[wm.OUTCOMES.index(name)]
        if v > 0.2:
            d[name + " better"] = d.get(name + " better", 0) + 1
        elif v < -0.2:
            d[name + " worse"] = d.get(name + " worse", 0) + 1


class Dictionary:
    def __init__(self):
        self.entries = {}         # word -> {"seen", "first", "last_lookup", "did": {act: {...}}}

    def to_dict(self):
        return self.entries

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.entries = d or {}
        return m

    def _entry(self, word, now):
        e = self.entries.get(word)
        if e is None:
            e = self.entries[word] = {"seen": 0, "first": now, "last_lookup": -10 ** 9, "did": {},
                                      "where": []}
        return e

    def due(self, word, now):
        e = self.entries.get(word)
        return e is None or now - e["last_lookup"] >= LOOKUP_AGAIN

    def looked_up(self, word, now, pos=None):
        e = self._entry(word, now)
        e["seen"] += 1
        e["last_lookup"] = now
        if pos is not None:                       # where he saw it (his sense of place)
            where = e.setdefault("where", [])
            if list(pos) in where:
                where.remove(list(pos))
            where.append(list(pos))
            del where[:-WHERE_KEPT]
        return e["seen"] == 1

    def helped(self, word, need):
        """How often doing something to this thing made `need` better, by his notes."""
        e = self.entries.get(word)
        if not e:
            return 0
        return sum(d.get(need + " better", 0) for d in e["did"].values())

    def note(self, word, act, y, now, tool_word=None):
        """What happened when he did `act` to a thing he calls `word`."""
        e = self._entry(word, now)
        d = e["did"].setdefault(act, {"times": 0})
        _tally_outcome(d, y)
        if tool_word is not None:
            w = e.setdefault("with", {}).setdefault(f"{act} with {tool_word}", {"times": 0})
            _tally_outcome(w, y)
        return d["times"] == 1


def look_up(world, bot):
    """World side, every tick: maybe a name comes to his mind for a thing in reach."""
    if not DICTIONARY or not bot.is_main or world.tick % LOOKUP_EVERY:
        return
    brain = bot.brain
    if brain is None or not hasattr(brain, "dictionary"):
        return
    from .bots import _thing_features, reach
    from .learning import _thing_desc
    now = brain.steps
    for kind, i, thing in reach(world, bot):
        if kind == "ground" or (kind == "bot" and not hasattr(thing, "genes")):
            continue                                   # (animals get names; people don't here)
        word = language.true_name(world, (kind, i, thing))
        if not word or not brain.dictionary.due(word, now):
            continue
        desc = _thing_desc(kind, _thing_features(world, kind, i, thing))
        brain.look_up(word, kind, desc, world.xy(i),
                      language.write(world, word) if language.EVERYDAY_WRITING else None)
        return


# ---------- for Dennis ----------
def describe(entries, word_memory=None):
    """His dictionary in plain words, most-used entries first."""
    acts = {"eat": "ate/drank it", "hit": "hit it", "grab": "picked it up", "put": "put something on it",
            "drop": "dropped it", "combine": "held it together with something", "wear": "wore it",
            "say": "said its name", "ask": "asked about it"}
    lines = []
    rows = sorted(entries.items(), key=lambda kv: -sum(d["times"] for d in kv[1]["did"].values()) - kv[1]["seen"])
    for word, e in rows:
        learned = ""
        if word_memory is not None and word in word_memory.words:
            learned = f", heard {word_memory.words[word]['heard']}x, said {word_memory.words[word]['used']}x"
        lines.append(f"{word}  (seen {e['seen']} times{learned})")
        if not e["did"]:
            lines.append("    nothing written: he has never done anything with it")
        for act, d in sorted(e["did"].items(), key=lambda kv: -kv[1]["times"]):
            what = ", ".join(f"{k} {v}x" for k, v in sorted(d.items(), key=lambda kv: -kv[1])
                             if k != "times")
            lines.append(f"    {acts.get(act, act)} {d['times']}x" + (f": {what}" if what else ": nothing noticeable"))
    return lines
