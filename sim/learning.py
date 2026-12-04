"""The learning brain (version 1).

What it gets each tick: the same numbers every brain gets (needs, fear, what it
sees and touches, its own position). Afterwards it feels whether each need got
better or worse. Nothing tells it what water, fruit or fire are.

How it learns (reinforcement learning):
  - It has a separate sense per feeling ("heads"): hunger, thirst, warmth,
    energy, health, calm (less fear) and curiosity. Each head learns, from
    experience only, which actions make ITS feeling better soon, e.g. the
    thirst head may learn that "eating" the blue thing helps.
  - To choose, it asks every head about every possible action and weighs the
    answers by how urgent each feeling is right now. Very thirsty means the
    thirst head gets the biggest say. It mostly picks the best, and sometimes
    tries something random (more often if it's curious).
  - After acting, each head compares its guess with what really happened and
    nudges its numbers toward the truth. The credit also flows back along the
    recent path ("traces"), so a long walk that ends at water gets credit too.
    These numbers ARE the brain. Learning = changing them.
  (Separate heads per reward: "Hybrid Reward Architecture", van Seijen et al. 2017.)

Two built-in abilities (not knowledge):
  - Place memory: it remembers where a need suddenly got better and can sense
    which direction those places are. Animals have this too.
  - Guessing (world model, worldmodel.py): before every action it guesses what
    will happen, then checks. Being surprised feels interesting (curiosity,
    scaled by the curiosity trait), so it is drawn to experiments it can't
    predict yet, like hitting stones together. Being somewhere new does too.

This is a small brain (under 1,000 numbers). It's a start: a bigger neural
network can replace it later with the same decide/feedback methods.
"""
import math
import operator

from . import language
from . import slowmodel
from . import dictionary
from . import grounding
from . import properties
from . import worldmodel as wm
from .brain_base import Brain

TYPES, DESC, ITEM = wm.TYPES, wm.DESC, wm.ITEM   # what targets and things look like
# Aftermath memory: after a noticed event, how each need goes over the next hours,
# compared with usual; that learned worth is felt the moment the event happens.
AFTER_EVENTS = ("sick", "fire", "flash", "lit", "fire_grew")
AFTER_TICKS = 48          # about 12 hours
AFTER_WEIGHT = 0.5
# Instinct (Dennis, Nov 19): when a need is urgent, places/things that helped it before
# pull at him a little. A pull he can ignore, never a plan.
INSTINCT = 0.5
EXPECT_SENSE = False            # his own guesses as a sense when choosing: off (tested Nov 19: no better, 2-3x slower)
MOVE = 16                       # what a direction looks like
STATE = 6                       # a little about its situation: bias, dark, sick, cold, fear, dry fuel
OLD_STATE = 5                   # brains saved before Nov 21 had no "dry fuel" sense
# Dry fuel within reach (Nov 21, HISTORY 61): how many dry burnable things lie on his tile and
# the 8 around it (where a spark can land). He could already see each one; this is that
# summed up for every choice, so "is there anything here a spark could light?" can matter.
# Off: on 4 islands it gave 90 bad dreams vs 59 without, and island 13 stopped using spark
# stones (0 fires vs 8). Off is bit-identical to before; the slot stays (always 0).
FUEL_SENSE = False
# Fire-stone instinct (Nov 21, HISTORY 62): when he's cold, things that look like what he
# has seen make a spark or fire (his own strikes, or the teacher's demonstration) pull at
# his hand, and places where he saw such things pull at his feet. Learned looks, not a
# built-in colour; a pull he can ignore, never a plan.
STONE_PULL = True
LOOKS_KEPT = 8                  # looks of things that made sparks/fire he remembers
STONE_SPOTS = 6                 # places where such things lay
# Fire-feeding instinct (Nov 22, HISTORY 64): when he's cold and a fire is next to him,
# things that look like what he has seen go onto a fire and keep it going (his own puts,
# or the teacher's demonstration) pull at him: putting a held one onto the fire, and
# picking one up. Learned looks again; a pull he can ignore, never a plan.
# Off: on 4 islands 66 vs 57 bad dreams, fire with a skill 25 vs 40; on 2 of them it never
# changed anything (he was hardly ever cold next to a fire with fuel at hand).
FEED_PULL = False
# Slow-change memory (Nov 23, slowmodel.py): spots he stood on are remembered; coming back
# a day or more later he guesses how they've changed, then sees. A wrong guess is
# interesting (curiosity), like the fast world model.
SLOW_MEMORY = True
SLOW_JOY = 1.0
TICKS_PER_DAY = 96
# Reasons to learn words (Nov 23, Dennis: "persuade him to start learning words"). Abilities
# and motives, never a script:
#  - Praise feels good: the teacher's praise after a correct word is a small good feeling
#    (like a child enjoying being understood).
#  - A word recalls a place: when hunger, thirst or cold is pressing, a word he knows well
#    whose thing helped that need before (his own dictionary notes) comes to mind, and the
#    places he saw that thing pull at him a little. Words he hardly knows don't come to
#    mind; saying and hearing a word keeps it strong.
# Off (HISTORY 70): on 6 islands he asked 73% more but learned fewer words (50 vs 55).
WORD_REASONS = False
PRAISE_JOY = 1.0
WORD_RECALL_STRENGTH = 0.4
BLOCKS = {"move": MOVE, "rest": 1, "drop": DESC, "combine": 2 * ITEM,
          "grab": DESC, "eat": DESC, "hit": DESC + ITEM,
          "ask": DESC + 1, "say": DESC + 1,       # new blocks go at the end (old saves still fit)
          "skill": 15, "put": DESC + ITEM,
          "expect": 7, "wear": DESC,
          "worn": 3}                              # what he's wearing: something?, dry?, soft?                            # his own guess of what an action will do
SKILL_OUTCOMES = ("flash", "fire", "sharper", "lit", "changed")
NEED_NAMES = ("hunger", "thirst", "warmth", "energy", "health")
OUTCOME_KINDS = SKILL_OUTCOMES + NEED_NAMES          # what a skill can be "for"
# How much a need must improve in one tick for a place to be remembered (per need:
# warmth comes back slowly, so a small gain already counts).
PLACE_GAIN = (0.05, 0.05, 0.004, 0.05, 0.01)
HELP_WINDOW = 24          # how long after using a skill he notices what it did for him
COMBO_WINDOW = 8          # how soon after a skill a next step counts as part of a bigger one
MAX_RECIPE = 6
SKILL_ACTS = ("grab", "hit", "combine", "drop", "eat", "put")   # steps a skill is made of
NEW_WORD_JOY = 2.0                # hearing a brand-new word is interesting (curiosity)
LEVEL_WORDS = {1: "started seeing words under the pictures",
               2: "started noticing that letter shapes go with sounds",
               3: "can sound out words; started reading short sentences",
               4: "started reading the real book text"}
DIRS8 = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
NEEDS = 5                       # hunger, thirst, warmth, energy, health
HEADS = ("hunger", "thirst", "warmth", "energy", "health", "calm", "curiosity")
MEMORY_PER_NEED = 8
GAMMA = 0.95
LAMBDA = 0.9                    # how far back along its recent path credit flows
LEARN_RATE = 0.2
ALPHA = LEARN_RATE * (1 - GAMMA * LAMBDA)
CURIOSITY_SCALE = 0.2
# The "getting better" drive (Dennis, Nov 21): getting better at a skill feels good (its
# recent success rate rising above its long-run rate). Says nothing about WHICH skill: any
# improvement counts, and once a skill is mastered the joy fades (learning progress,
# Oudeyer & Kaplan). A built-in drive like curiosity, never a plan.
MASTERY = False   # off (Nov 21 test, HISTORY 57): no better across 3 islands; code stays
MASTERY_JOY = 3.0              # times CURIOSITY_SCALE, per unit of progress
MASTERY_FAST, MASTERY_SLOW = 0.3, 0.05   # how fast "lately" and "in the long run" follow

OFFSETS = {}
_o = 0
for _name, _size in BLOCKS.items():
    OFFSETS[_name] = _o
    _o += _size + STATE
N_WEIGHTS = _o


def layout_map(old_state=OLD_STATE):
    """Where each number of a brain saved with `old_state` situation senses goes now
    (the new senses get fresh zeros, so the same brain makes the same choices)."""
    m, o = [], 0
    for name, size in BLOCKS.items():
        base = OFFSETS[name]
        m.extend(range(base, base + size + old_state))
        o += size + old_state
    return m


def remap(vec, old_state=OLD_STATE):
    m = layout_map(old_state)
    vec = list(vec) + [0.0] * (len(m) - len(vec))     # saves from before new blocks existed
    out = [0.0] * N_WEIGHTS
    for i, v in zip(m, vec):
        out[i] = v
    return out


def _hue(h):
    return [math.sin(2 * math.pi * h), math.cos(2 * math.pi * h)]


def _item_desc(f):
    # visible props: hard, sharp, burn, dry, length, weight, hue, lit, heat
    if f is None:
        return [0.0] * ITEM
    hard, sharp, burn, dry, length, weight = f[:6]
    warm = f[8] if len(f) > 8 else 15.0
    # Senses saturate: a very long, heavy or hot thing just feels "long"/"heavy"/"hot".
    return ([hard, sharp, burn, dry, length / (1 + length), weight / (1 + weight)]
            + _hue(f[6]) + [min(1.0, f[7] / 30.0), max(0.0, min(1.0, (warm - 15.0) / 300.0))])


def _thing_desc(kind, f):
    onehot = [1.0 if t == kind else 0.0 for t in TYPES]
    if kind in ("item", "hand"):
        feats = _item_desc(f)
    elif kind == "plant":   # size, growth, green, fruit, fruit hue
        feats = list(f[:4]) + (_hue(f[4]) if f[3] > 0 else [0.0, 0.0])
    else:
        feats = list(f or [])
    feats = (feats + [0.0] * 10)[:10]
    return onehot + feats


def _dry_fuel(obs):
    n = 0
    for r in obs["reach"]:
        f = r["f"]
        if r["type"] == "item" and f and f[2] > 0.5 and f[3] > 0.6:
            n += 1                                   # burns and is dry
        elif r["type"] == "plant" and f and f[2] < 0.5 and f[1] > 0:
            n += 1                                   # a plant that has dried out
    return min(1.0, n / 2)


def _state(obs):
    temp = obs["felt_temp"]
    return [1.0, 1 - obs["light"], obs["sick"], max(0.0, min(1.0, (15 - temp) / 20)), obs["fear"],
            _dry_fuel(obs) if FUEL_SENSE else 0.0]


def _urges(obs):
    """How much each head gets a say right now."""
    n = obs["needs"]
    u = [0.05 + 3 * (1 - n[k]) ** 2 for k in range(4)]   # hunger, thirst, warmth, energy
    u.append(1.0 + 2 * (1 - n[4]))                        # health always matters
    u.append(obs["fear"])                                 # calm
    u.append(0.3 * obs["curiosity"])                      # curiosity
    return u


def _cos(ax, ay, bx, by):
    la, lb = math.hypot(ax, ay), math.hypot(bx, by)
    if la == 0 or lb == 0:
        return 0.0
    return (ax * bx + ay * by) / (la * lb)


def act_name(action):
    """His own name for an action: a drop onto something next to him is a "put"."""
    return "put" if action[0] == "drop" and len(action) > 2 else action[0]


def action_parts(obs, action):
    """What an action touches and what it's done with: (target, tool)."""
    hands = obs["hands"]
    targets = [("hand", hands[0]), ("hand", hands[1])] + [(r["type"], r["f"]) for r in obs["reach"]]
    name = action[0]
    if name == "hit":
        t = action[2]
        return (targets[t] if t < len(targets) else None), hands[action[1] % 2]
    if name == "wear":
        t = action[1] % 2
        return targets[t], None
    if name == "drop" and len(action) > 2:
        t = action[2]
        return (targets[t] if t < len(targets) else None), hands[action[1] % 2]
    if name in ("grab", "eat", "drop"):
        t = action[1]
        return (targets[t] if t < len(targets) else None), None
    if name == "combine":
        return targets[0], hands[1]
    return None, None


def _env_features(obs):
    if obs is None:
        return [0.0, 0.0]
    m = properties.nearby_moisture(obs)
    return [_dry_fuel(obs), 0.0 if m is None else m]


def model_inputs(act, target, tool, obs=None, env_desc=None):
    """What the guessing brain notices about an action."""
    if act == "move" or not target:
        tdesc = [0.0] * DESC
    else:
        kind, f = target
        tdesc = _thing_desc(kind, f) if (kind != "hand" or f is not None) else [0.0] * DESC
    env = env_desc if env_desc is not None else _env_features(obs)
    return wm.inputs(tdesc, _item_desc(tool), env)


class LearningBrain(Brain):
    kind = "learning"

    def __init__(self):
        self.w = [[0.0] * N_WEIGHTS for _ in HEADS]
        self.trace = [{} for _ in HEADS]
        self.places = [[] for _ in range(NEEDS)]   # where each need got better
        self.model = wm.WorldModel()               # its own guesses about how the world works
        self.news = []                             # new beliefs for the history log
        self.words = language.WordMemory(len(TYPES))   # word memory (grounding)
        self.reading = language.new_reading()
        self.grounding = grounding.Grounding()
        self.properties = properties.PropertyWords()
        self.skills = {}                           # skill library: step-chains that worked
        self.pictures = []                         # patterns from book pictures he has seen
        self.picture_sources = {}                 # where an observed pattern was shown
        self.recent = []                           # his last few actions, described
        self.recent_steps = []                     # ...and in a form he can repeat
        self.plan = []                             # steps left of a skill he's using
        self.plan_key = None
        self.plan_check = None                     # skill whose last step he just did
        self.fire_on_purpose = 0
        self.tracking = None                       # [skill, ticks left, need changes]
        self.after_skill = None                    # [skill, ticks left] for bigger skills
        self.event_worth = {}                      # event -> what it was worth to each need
        self.after_windows = []                    # [event, ticks left, need sums]
        self.need_trend = [0.0] * NEEDS            # how needs usually change per tick
        self.watched = 0                           # demonstrations seen
        self.watched_by = {}                       # ...per kind: {"put": n, "hit": n}
        self.slow = slowmodel.SlowModel()          # how places change over days
        self.dictionary = dictionary.Dictionary()  # names that came to him + his own notes
        self.fire_looks = []                       # looks of things that made sparks/fire
        self.stone_spots = []                      # where such things lay
        self.feed_looks = []                       # looks of things that kept a fire going
        self.hypotheses = []                       # Level 4 book claims queued to test hands-on
        self.word_news = []                        # (kind, text) for the history log
        self.visits = {}                           # how often it has been in each area
        self.steps = 0
        self.pending = None      # [features, head rewards, terminal] waiting for the next guess
        self.last = None         # [features, obs, action, target type, target, tool]

    def hear(self, speaker, text):
        """Record a spoken conversational utterance heard from a nearby bot."""
        chat = getattr(self, "heard_chat", [])
        self.heard_chat = (chat + [{"speaker": str(speaker), "text": str(text), "step": int(self.steps)}])[-12:]

    # ---------- saving ----------
    def to_dict(self):
        d = {"w": self.w, "state_size": STATE, "places": self.places, "model": self.model.to_dict(),
             "visits": self.visits, "words": self.words.to_dict(), "reading": self.reading,
             "grounding": self.grounding.to_dict(),
             "properties": self.properties.to_dict(),
             "varied_demonstrations": getattr(self, 'varied_demonstrations', 0),
             "picture_sources": self.picture_sources,
             "skills": self.skills, "pictures": self.pictures, "recent": self.recent,
             "recent_steps": self.recent_steps, "plan": self.plan, "plan_key": self.plan_key,
             "plan_check": self.plan_check, "fire_on_purpose": self.fire_on_purpose,
             "tracking": self.tracking, "after_skill": self.after_skill,
             "event_worth": self.event_worth, "after_windows": self.after_windows,
             "need_trend": self.need_trend, "watched": self.watched,
             "watched_by": self.watched_by, "slow": self.slow.to_dict(),
             "dictionary": self.dictionary.to_dict(),
             "word_recalled": getattr(self, "word_recalled", {}),
             "event_seen": getattr(self, "event_seen", None),
             "fire_looks": self.fire_looks, "stone_spots": self.stone_spots,
             "feed_looks": self.feed_looks, "hypotheses": self.hypotheses,
             "steps": self.steps, "pending": self.pending, "last": self.last,
             "trace": [{str(k): v for k, v in t.items()} for t in self.trace]}
        if getattr(self, "heard_chat", None):
            d["heard_chat"] = list(self.heard_chat)
        return d

    @classmethod
    def from_dict(cls, d):
        b = cls()
        if d and isinstance(d.get("w", [None])[0], list):
            b.w = d["w"]
            if d.get("state_size", OLD_STATE) != STATE:
                b.w = [remap(wk, d.get("state_size", OLD_STATE)) for wk in b.w]
            b.places = d["places"]
            b.model = wm.WorldModel.from_dict(d.get("model"))
            b.words = language.WordMemory.from_dict(d.get("words"), len(TYPES))
            b.reading = d.get("reading") or language.new_reading()
            b.grounding = grounding.Grounding.from_dict(d.get("grounding"))
            b.properties = properties.PropertyWords.from_dict(d.get('properties'))
            b.varied_demonstrations = d.get('varied_demonstrations', 0)
            b.skills = d.get("skills", {})
            b.pictures = [tuple(p) for p in d.get("pictures", [])]
            b.picture_sources = d.get('picture_sources', {})
            b.recent = d.get("recent", [])
            b.recent_steps = d.get("recent_steps", [])
            b.plan = d.get("plan", [])
            b.plan_key = d.get("plan_key")
            b.plan_check = d.get("plan_check")
            b.fire_on_purpose = d.get("fire_on_purpose", 0)
            b.tracking = d.get("tracking")
            b.after_skill = d.get("after_skill")
            b.event_worth = d.get("event_worth", {})
            b.after_windows = d.get("after_windows", [])
            b.need_trend = d.get("need_trend", [0.0] * NEEDS)
            b.watched = d.get("watched", 0)
            b.watched_by = d.get("watched_by", {})
            b.slow = slowmodel.SlowModel.from_dict(d.get("slow"))
            b.dictionary = dictionary.Dictionary.from_dict(d.get("dictionary"))
            b.word_recalled = d.get("word_recalled", {})
            b.event_seen = d.get("event_seen")
            b.fire_looks = d.get("fire_looks", [])
            b.stone_spots = d.get("stone_spots", [])
            b.feed_looks = d.get("feed_looks", [])
            b.hypotheses = [dict(h) for h in d.get("hypotheses", [])]
            if d.get("heard_chat"):
                b.heard_chat = [dict(m) for m in d["heard_chat"]]
            for wk in b.w:                         # saves from before new blocks existed
                wk.extend([0.0] * (N_WEIGHTS - len(wk)))
            b.visits = d.get("visits", {})
            b.steps = d["steps"]
            b.pending = d.get("pending")
            b.last = d.get("last")
            b.trace = [{int(k): v for k, v in t.items()} for t in d.get("trace", [{} for _ in HEADS])]
            old = d.get("state_size", OLD_STATE)
            if old != STATE:          # positions remembered in the old layout move too
                m = layout_map(old)
                b.trace = [{m[i]: v for i, v in t.items() if i < len(m)} for t in b.trace]
                for rec in (b.pending, b.last):
                    if rec and rec[0]:
                        rec[0] = [[m[i], v] for i, v in rec[0] if i < len(m)]
        return b

    # ---------- features ----------
    _state_feats = (None, {})          # speed only: the state part, shared by every choice

    @classmethod
    def _features(cls, block, state, desc):
        off = OFFSETS[block]
        out = [(off + j, -1.0 if d < -1.0 else (1.0 if d > 1.0 else d)) for j, d in enumerate(desc) if d]
        st, memo = cls._state_feats
        if st is not state:
            memo = {}
            cls._state_feats = (state, memo)
        off += len(desc)
        tail = memo.get(off)
        if tail is None:
            tail = memo[off] = [(off + j, v) for j, v in enumerate(state) if v]
        return out + tail

    @staticmethod
    def _dot(w, feats):
        return sum(w[i] * v for i, v in feats)

    def _move_descs(self, obs):
        """What each of the 8 directions looks like, in one pass over the view."""
        acc = [[0.0] * 6 for _ in DIRS8]
        total = [0.0] * 8
        nxt = [[0.0, 0.0, 0.0] for _ in DIRS8]
        for v in obs["view"]:
            vx, vy = v["dx"], v["dy"]
            if vx == 0 and vy == 0:
                continue
            dist = max(abs(vx), abs(vy))
            look = v["look"]
            vals = (look[0], look[1], look[2], v["plant"], v["fire"], min(1.0, v["things"]))
            for d, (dx, dy) in enumerate(DIRS8):
                if dist == 1 and (vx, vy) == (dx, dy):
                    nxt[d] = list(look)
                c = _cos(dx, dy, vx, vy)
                if c <= 0.5:
                    continue
                wgt = c / dist
                total[d] += wgt
                a = acc[d]
                for k in range(6):
                    a[k] += wgt * vals[k]
        px, py = obs["pos"]
        nearest = []
        for need in range(NEEDS):
            best, bd = None, 1e9
            for x, y in self.places[need]:
                dd = abs(x - px) + abs(y - py)
                if 0 < dd < bd:
                    best, bd = (x, y), dd
            nearest.append(best)
        out = []
        for d, (dx, dy) in enumerate(DIRS8):
            a = [x / total[d] for x in acc[d]] if total[d] else acc[d]
            mem = [_cos(dx, dy, b[0] - px, b[1] - py) if b else 0.0 for b in nearest]
            dream = sum(dr["strength"] * _cos(dx, dy, dr["dx"], dr["dy"]) for dr in obs["dreams"])
            # How unexplored that way is (curiosity about places).
            region = self._region(px + 3 * dx, py + 3 * dy)
            new = 1.0 / math.sqrt(1 + self.visits.get(region, 0))
            out.append(a + nxt[d] + mem + [dream, new])
        return out

    @staticmethod
    def _region(x, y):
        return f"{x // 3},{y // 3}"

    def _candidates(self, obs, rng=None):
        """Every action it could take now: (action, target type, features, target, tool)."""
        self._expect_cache = {}
        env_vec = _env_features(obs)
        st = _state(obs)
        reach = obs["reach"]
        hands = obs["hands"]
        targets = [("hand", hands[0]), ("hand", hands[1])] + [(r["type"], r["f"]) for r in reach]
        descs = [_thing_desc(k, f) if (k != "hand" or f is not None) else _thing_desc("none", None)
                 for k, f in targets]
        out = []
        for d, desc in enumerate(self._move_descs(obs)):
            out.append((("move", d), "move", self._features("move", st, desc), None, None))
        out.append((("rest",), "rest", self._features("rest", st, [1.0]), None, None))
        for h in (0, 1):
            if hands[h] is not None:
                out.append((("drop", h), "hand", self._features("drop", st, descs[h]),
                            targets[h], None))
                held = _item_desc(hands[h])
                for t in range(2, len(targets)):            # put it onto a thing next to him
                    if targets[t][0] not in ("ground", "bot"):
                        out.append((("drop", h, t), targets[t][0],
                                    self._features("put", st, descs[t] + held), targets[t], hands[h]))
        if hands[0] is not None and hands[1] is not None:
            out.append((("combine",), "hand",
                        self._features("combine", st, _item_desc(hands[0]) + _item_desc(hands[1])),
                        targets[0], hands[1]))
        if hands[0] is None or hands[1] is None:
            for t in range(2, len(targets)):
                out.append((("grab", t), targets[t][0], self._features("grab", st, descs[t]),
                            targets[t], None))
        for t in range(len(targets)):
            if t < 2 and hands[t] is None:
                continue
            out.append((("eat", t), targets[t][0], self._features("eat", st, descs[t]),
                        targets[t], None))
        for h in (0, 1):
            tool = _item_desc(hands[h])
            for t in range(len(targets)):
                if t != h:
                    out.append((("hit", h, t), targets[t][0],
                                self._features("hit", st, descs[t] + tool), targets[t], hands[h]))
        # Words about what just happened (Nov 23): the word it brings to mind.
        ev = getattr(self, "event_seen", None)
        if ev and self.steps - ev[0] <= language.EVENT_WINDOW:
            edesc = [0.0] * len(TYPES) + ev[1]
            recalled = self.words.recall("event", edesc, self.steps, rng)
            if recalled:
                out.append((("say", recalled[0], language.EVENT_T), "event",
                            self._features("say", st, edesc + [recalled[1]]), None, None))
        # Words: ask about a thing, or say the word it brings to mind.
        for t in range(len(targets)):
            kind, f = targets[t]
            if kind == "hand":
                if f is None:
                    continue
                kind = "item"
            recalled = self.words.recall(kind, descs[t], self.steps, rng)
            strength = recalled[1] if recalled else 0.0
            out.append((("ask", t), targets[t][0], self._features("ask", st, descs[t] + [strength]),
                        targets[t], None))
            if recalled:
                out.append((("say", recalled[0], t), targets[t][0],
                            self._features("say", st, descs[t] + [strength]), targets[t], None))
        for h in (0, 1):
            if hands[h] is not None:
                out.append((("wear", h), "hand", self._features("wear", st, descs[h]), targets[h], None))
        # (A "what I'm wearing" sense added to every choice was tried and removed, Nov 19:
        # it confused his learning (26 vs 9 bad dreams). He feels the effect as warmth.)
        return [self._with_expectation(c, env_vec) for c in out]

    EXPECT = ("sick", "fire", "hunger", "thirst", "warmth", "energy", "health")
    _EXPECT_IDX = None

    def _with_expectation(self, c, env_desc=None):
        """Add what his own world model guesses this action will do (feel sick, a fire,
        each need better/worse) as one more sense. Only his own learned guesses; this
        lets a consequence that comes later (sickness, warmth) count when choosing."""
        action, ttype, feats, target, tool = c
        if not EXPECT_SENSE or action[0] in ("say", "ask"):
            return c
        if LearningBrain._EXPECT_IDX is None:
            LearningBrain._EXPECT_IDX = [wm.OUTCOMES.index(n) for n in LearningBrain.EXPECT]
        act = act_name(action)
        key = (act, ttype, id(target[1]) if target else None, id(tool))
        cache = self._expect_cache
        p = cache.get(key)
        if p is None:
            x = model_inputs(act, target, tool, env_desc=env_desc)
            w = self.model.w[act]
            p = []
            for k in LearningBrain._EXPECT_IDX:
                z = sum(w[k][i] * v for i, v in x)
                p.append(wm._sig(z) if k < wm.BINARY else max(-1.0, min(1.0, z)))
            cache[key] = p
        off = OFFSETS["expect"]
        extra = [(off + j, v) for j, v in enumerate(p) if abs(v) > 0.02]
        return (action, ttype, feats + extra, target, tool)

    # ---------- learning ----------
    def _q_values(self, cands):
        """Every head's guess for every choice."""
        return [[self._dot(w, c[2]) for c in cands] for w in self.w]

    def _learn_heads(self, feats, targets, terminal):
        for k in range(len(HEADS)):
            self._learn(k, feats, targets[k], terminal)

    def _learn(self, k, feats, target, terminal, err=None):
        """Nudge head k's numbers toward what really happened.

        The trace remembers which numbers were used recently, so a good (or bad)
        surprise also credits the steps that led up to it, not just the last one.
        """
        w, trace = self.w[k], self.trace[k]
        if err is None:
            err = target - self._dot(w, feats)
        norm = sum(v * v for _, v in feats) or 1.0
        step = max(-1.0, min(1.0, ALPHA * err / norm))
        decay = GAMMA * LAMBDA
        for i in list(trace):
            t = trace[i] * decay
            if -0.02 < t < 0.02:
                del trace[i]
            else:
                trace[i] = t
        for i, v in feats:
            if abs(v) > abs(trace.get(i, 0.0)):
                trace[i] = v
        for i, t in trace.items():
            w[i] += step * t
        if terminal:
            trace.clear()

    # ---------- aftermath memory ----------
    @staticmethod
    def _fire_size(o):
        return sum(r["f"][0] for r in o["reach"] if r["type"] == "fire")

    def _aftermath(self, before, obs, rewards):
        """Events he noticed get the worth he has learned for them, felt at once; and a
        new window starts to learn (again) what this event is worth over the next hours."""
        y = getattr(self, "last_y", None)
        if y is None:
            return
        deltas = [obs["needs"][k] - before["needs"][k] for k in range(NEEDS)]
        for k in range(NEEDS):
            self.need_trend[k] += 0.001 * (deltas[k] - self.need_trend[k])
        done = []
        for w in self.after_windows:
            for k in range(NEEDS):
                w[2][k] += deltas[k] - self.need_trend[k]
            w[1] -= 1
            if w[1] <= 0:
                done.append(w)
        for e, _, sums in done:
            old = self.event_worth.get(e, [0.0] * NEEDS)
            self.event_worth[e] = [max(-2.0, min(2.0, o + 0.1 * (10 * v - o))) for o, v in zip(old, sums)]
        self.after_windows = [w for w in self.after_windows if w[1] > 0]
        events = [n for n in AFTER_EVENTS[:4] if y[wm.OUTCOMES.index(n)] > 0.5]
        if not events and self._fire_size(obs) > self._fire_size(before) + 0.1 \
                and len([r for r in obs["reach"] if r["type"] == "fire"]) == \
                len([r for r in before["reach"] if r["type"] == "fire"]):
            events.append("fire_grew")
        for e in events:
            worth = self.event_worth.get(e)
            if worth:
                for k in range(NEEDS):
                    rewards[k] += AFTER_WEIGHT * worth[k]
            if len(self.after_windows) < 20:
                self.after_windows.append([e, AFTER_TICKS, [0.0] * NEEDS])

    # ---------- instinct ----------
    def _instinct(self, obs, cands, totals):
        """When thirst, hunger or cold is urgent, places that helped it before (and for
        cold, fires he can see close by) pull at him a little."""
        px, py = obs["pos"]
        pulls = []
        for k in (0, 1):
            u = max(0.0, 0.5 - obs["needs"][k]) * 2
            if u <= 0:
                continue
            spots = [(x - px, y - py) for x, y in self.places[k]]
            if spots:
                pulls.append((u, min(spots, key=lambda d: max(abs(d[0]), abs(d[1])))))
        # Warmth (k=2): start earlier (0.65) for winter runway; prioritize live visible fires
        # over remembered warm spots and stay beside (not inside) an adjacent fire.
        u_warm = max(0.0, 0.5 - obs["needs"][2]) * 2
        fire_in_reach = any(r["type"] == "fire" for r in obs["reach"])
        if u_warm > 0:
            live_fires = [(v["dx"], v["dy"]) for v in obs["view"] if v.get("fire")]
            if live_fires:
                fx, fy = min(live_fires, key=lambda d: max(abs(d[0]), abs(d[1])))
                fdist = max(abs(fx), abs(fy))
                if fdist <= 1 and obs["needs"][0] >= 0.35 and obs["needs"][1] >= 0.35:
                    for i, c in enumerate(cands):
                        act = c[0]
                        if act[0] == "move":
                            mx, my = DIRS8[act[1] % 8]
                            nd = max(abs(fx - mx), abs(fy - my))
                            if (mx, my) == (fx, fy) or nd > 1:
                                totals[i] -= INSTINCT * u_warm * 1.2
                        elif act[0] == "rest":
                            totals[i] += INSTINCT * u_warm * 0.6
                else:
                    pulls.append((u_warm * 1.2, (fx, fy)))
            elif self.places[2]:
                spots = [(x - px, y - py) for x, y in self.places[2]]
                pulls.append((u_warm, min(spots, key=lambda d: max(abs(d[0]), abs(d[1])))))
            if not fire_in_reach:
                for i, c in enumerate(cands):
                    if c[0][0] == "skill" and c[0][1] < len(getattr(self, "_skill_keys", ())) and self.skills.get(self._skill_keys[c[0][1]], {}).get("outcome") == "fire":
                        totals[i] += INSTINCT * u_warm * 0.9
        # Calm, healthy curiosity near an existing fire: gently nudge testing a cool held item
        # against the fire so chemistry (charcoal, dried clay, cooked fruit) can be discovered.
        if fire_in_reach and min(obs["needs"]) >= 0.55 and obs["fear"] <= 0.15:
            for i, c in enumerate(cands):
                act, target, tool = c[0], c[3], c[4]
                if act[0] == "hit" and target and target[0] == "fire" and tool is not None:
                    if tool[7] <= 0 and tool[8] < 80:
                        totals[i] += INSTINCT * 0.25
        # Thirst: any water pulls (seen, or in reach to drink); what's worth drinking
        # he still has to learn (sea water makes him thirstier).
        u = max(0.0, 0.5 - obs["needs"][1]) * 2
        if u > 0:
            seen = [(v["dx"], v["dy"]) for v in obs["view"]
                    if v.get("water") and (v["dx"], v["dy"]) != (0, 0)]
            if seen and not any(r["type"] == "water" for r in obs["reach"]):
                pulls.append((u, min(seen, key=lambda d: max(abs(d[0]), abs(d[1])))))
            for i, c in enumerate(cands):
                if c[0][0] == "eat" and c[1] == "water":
                    totals[i] += INSTINCT * u
        if STONE_PULL:
            self._stone_pull(obs, cands, totals, pulls)
        if FEED_PULL:
            self._feed_pull(obs, cands, totals)
        if WORD_REASONS:
            self._word_pull(obs, pulls)
        self._hypothesis_pull(obs, cands, totals)
        for u, (dx, dy) in pulls:
            for i, c in enumerate(cands):
                if c[0][0] != "move":
                    continue
                mx, my = DIRS8[c[0][1] % 8]
                if dx == 0 and dy == 0:
                    totals[i] -= INSTINCT * u * 0.5        # already there: moving away pulls back
                else:
                    totals[i] += INSTINCT * u * _cos(mx, my, dx, dy)

    def _word_pull(self, obs, pulls):
        """A pressing need brings a well-known word to mind, and with it a place."""
        px, py = obs["pos"]
        for k, need in ((0, "hunger"), (1, "thirst"), (2, "warmth")):
            u = max(0.0, 0.4 - obs["needs"][k]) * 2.5
            if u <= 0:
                continue
            best, score = None, 0
            for word, e in self.dictionary.entries.items():
                if not e.get("where") or word not in self.words.words:
                    continue
                if self.words.strength(word, self.steps) < WORD_RECALL_STRENGTH:
                    continue
                h = self.dictionary.helped(word, need)
                if h > score:
                    best, score = word, h
            if best is None:
                continue
            x, y = min(self.dictionary.entries[best]["where"],
                       key=lambda p: max(abs(p[0] - px), abs(p[1] - py)))
            pulls.append((u * 0.5, (x - px, y - py)))
            if not getattr(self, "word_recalled", None):
                self.word_recalled = {}
            if best not in self.word_recalled:
                self.word_recalled[best] = 1
                self.word_news.append(("word_recall", f"felt {need} and the word '{best}' came to "
                                                      "mind, with a place where he'd seen it"))

    @staticmethod
    def _feed_like(looks, f):
        """How much a thing looks like something he has seen keep a fire going (0..1):
        its colour and how burnable it looks."""
        if not f or not looks:
            return 0.0
        best = 0.0
        for g in looks:
            dh = abs(f[6] - g[6]) % 1.0
            dh = min(dh, 1.0 - dh)
            best = max(best, max(0.0, 1 - dh / 0.06) * max(0.0, 1 - abs(f[2] - g[2]) / 0.3))
        return best

    def _remember_feed_look(self, f):
        if not f or any(abs(f[6] - g[6]) < 0.02 and abs(f[2] - g[2]) < 0.1 for g in self.feed_looks):
            return
        self.feed_looks.append(list(f[:7]))
        del self.feed_looks[:-LOOKS_KEPT]

    def _feed_pull(self, obs, cands, totals):
        u = max(0.0, 0.5 - obs["needs"][2]) * 2
        if u <= 0 or not self.feed_looks or not any(r["type"] == "fire" for r in obs["reach"]):
            return
        for i, c in enumerate(cands):
            action, target, tool = c[0], c[3], c[4]
            if action[0] == "drop" and len(action) > 2 and target and target[0] == "fire":
                totals[i] += INSTINCT * u * 1.2 * self._feed_like(self.feed_looks, tool)
            elif action[0] == "grab" and target and target[0] == "item":
                totals[i] += INSTINCT * u * 0.6 * self._feed_like(self.feed_looks, target[1])

    def _fire_like(self, f):
        """How much a thing looks like something he has seen make a spark or fire (0..1)."""
        if not f or not self.fire_looks:
            return 0.0
        best = 0.0
        for g in self.fire_looks:
            dh = abs(f[6] - g[6]) % 1.0
            dh = min(dh, 1.0 - dh)
            best = max(best, max(0.0, 1 - dh / 0.06) * max(0.0, 1 - abs(f[0] - g[0]) / 0.3))
        return best

    def _remember_fire_look(self, f):
        if not f or any(abs(f[6] - g[6]) < 0.02 and abs(f[0] - g[0]) < 0.1 for g in self.fire_looks):
            return
        self.fire_looks.append(list(f[:7]))
        del self.fire_looks[:-LOOKS_KEPT]

    def _stone_pull(self, obs, cands, totals, pulls):
        u = max(0.0, 0.5 - obs["needs"][2]) * 2
        px, py = obs["pos"]
        here = []
        for r in obs["reach"]:
            if r["type"] == "item" and self._fire_like(r["f"]) > 0.5:
                here.append([px + r["dx"], py + r["dy"]])
        for spot in here:                              # remembered even when not cold
            if spot in self.stone_spots:
                self.stone_spots.remove(spot)
            self.stone_spots.append(spot)
        del self.stone_spots[:-STONE_SPOTS]
        reach_tiles = {(px + r["dx"], py + r["dy"]) for r in obs["reach"]}
        self.stone_spots = [s for s in self.stone_spots
                            if tuple(s) not in reach_tiles or s in here]   # gone: forget it
        if u <= 0:
            return
        held = sum(1 for h in obs["hands"] if h and self._fire_like(h) > 0.5)
        if held >= 2:
            if not any(r["type"] == "fire" for r in obs["reach"]):
                for i, c in enumerate(cands):
                    if c[0][0] == "hit" and c[3] and c[3][0] == "hand":
                        totals[i] += INSTINCT * u * 0.9
            return
        for i, c in enumerate(cands):
            if c[0][0] == "grab" and c[3] and c[3][0] == "item":
                totals[i] += INSTINCT * u * self._fire_like(c[3][1])
        if not here and self.stone_spots:
            spot = min(self.stone_spots, key=lambda s: max(abs(s[0] - px), abs(s[1] - py)))
            pulls.append((u * 0.5, (spot[0] - px, spot[1] - py)))

    # ---------- demonstrations ----------
    def watch(self, before, action, warmth_gain):
        """The teacher showed him something (Dennis, Nov 19): he sees what was done (a put
        onto a fire, or two stones struck together) and how warm it kept the one who did it. His warmth feeling takes note; whether he
        ever does it himself is up to him."""
        target, tool = action_parts(before, action)
        if target is None:
            return
        desc = _thing_desc(target[0], target[1]) + _item_desc(tool)
        feats = self._features(act_name(action), _state(before), desc)
        self._nudge(HEADS.index("warmth"), feats, 10 * warmth_gain)
        self.watched += 1
        kind = act_name(action)
        self.watched_by[kind] = self.watched_by.get(kind, 0) + 1
        if kind == "put" and target[0] == "fire":
            self._remember_feed_look(tool)
        if kind == "hit":
            self._remember_fire_look(tool)
            if target[0] in ("item", "hand"):
                self._remember_fire_look(target[1])

    def _nudge(self, k, feats, target):
        """One plain step of head k toward a target (no traces): for things he watched."""
        err = target - self._dot(self.w[k], feats)
        norm = sum(v * v for _, v in feats) or 1.0
        step = max(-1.0, min(1.0, LEARN_RATE * err / norm))
        for i, v in feats:
            self.w[k][i] += step * v

    # ---------- using skills ----------
    def _match(self, step, cands):
        # Speed only: the choices sorted by act once per list, each described once.
        idx = getattr(self, "_match_idx", None)
        if idx is None or idx[0] is not cands or idx[1] != len(cands):
            by_act = {}
            for i, c in enumerate(cands):
                by_act.setdefault(act_name(c[0]), []).append([i, c, None])
            idx = self._match_idx = (cands, len(cands), by_act)
        for e in idx[2].get(step["act"], ()):
            if e[2] is None:
                e[2] = self._coarse(e[1][3], e[1][4])
            t, u = e[2]
            if self._same(t, step["t"]) and self._same(u, step["tool"]):
                return e[0]
        return None

    def _skill_candidates(self, st, cands, obs=None):
        out = []
        self._skill_keys = []
        for key, sk in self.skills.items():
            recipe = sk.get("recipe")
            if not recipe:
                continue
            matches = [self._match(step, cands) for step in recipe]
            if all(m is None for m in matches):
                continue                        # nothing of it can be done here
            onehot = [1.0 if sk["outcome"] == o else 0.0 for o in OUTCOME_KINDS]
            track = (sk.get("worked", 0) + 1) / (sk.get("used", 0) + 2)   # his own track record
            # Has this skill helped with what he needs right now? (his own experience)
            helps_now = 0.0
            if obs is not None and sk.get("helps"):
                urg = [(1 - v) ** 2 for v in obs["needs"]]
                helps_now = max(-1.0, min(1.0, sum(h * u for h, u in zip(sk["helps"], urg))))
            desc = [1.0] + onehot + [min(1.0, sk["times"] / 10), 1.0 if matches[-1] is not None else 0.0,
                                     track, helps_now]
            out.append((("skill", len(self._skill_keys)), "skill", self._features("skill", st, desc),
                        None, None))
            self._skill_keys.append(key)
        return out

    def _next_step(self, cands):
        """The next step of the skill he's using that can be done now (skipping ones
        already done). None if the skill can't be finished here."""
        while self.plan:
            step = self.plan.pop(0)
            i = self._match(step, cands)
            if i is not None:
                if not self.plan:
                    self.plan_check = self.plan_key       # that was the last step
                return i
            if not self.plan:
                break                                     # the last step can't be done
        self.plan, self.plan_key = [], None
        return None

    def decide(self, obs, rng):
        cands = self._candidates(obs, rng)
        n_plain = len(cands)
        if not self.plan:
            cands += self._skill_candidates(_state(obs), cands, obs)
        # Every head's guess for every action.
        q = self._q_values(cands)
        self.steps += 1
        urges = _urges(obs)
        totals = [sum(map(operator.mul, urges, col)) for col in zip(*q)]
        self._instinct(obs, cands, totals)
        explore = 0.02 + 0.08 * obs["curiosity"]
        a = self._next_step(cands) if self.plan else None
        if a is None:
            if rng.random() < explore:
                a = rng.randrange(len(cands))
            else:
                best = max(totals)
                a = rng.choice([i for i, v in enumerate(totals) if v >= best - 1e-9])
        if self.pending is not None:
            # Each head checks its last guess against the action he actually takes now
            # (not the best imaginable one, which makes guesses inflate).
            feats, rewards, terminal = self.pending
            self._learn_heads(feats, [rewards[k] + GAMMA * q[k][a] for k in range(len(HEADS))], False)
            self.pending = None
        action, ttype, feats, target, tool = cands[a]
        if action[0] == "skill":
            # He chose to use a saved skill: start its steps (credit goes to the choice).
            key = self._skill_keys[action[1]]
            sk = self.skills[key]
            self.plan, self.plan_key = [dict(s) for s in sk["recipe"]], key
            sk["used"] = sk.get("used", 0) + 1
            self._finish_tracking()
            self.tracking = [key, HELP_WINDOW, [0.0] * NEEDS]
            if sk["used"] == 1:
                self.word_news.append(("skill_used", f"used his skill on purpose for the first "
                                                     f"time: {key}"))
            i = self._next_step(cands[:n_plain])
            if i is None:
                i = max(range(n_plain), key=lambda j: totals[j])
            action, ttype, _, target, tool = cands[i]
        self.last = [feats, obs, list(action), ttype, target, tool]
        # Replay a surprising memory now and then; more while resting.
        self.model.replay(rng, 3 if action[0] == "rest" else 1)
        return action

    def feedback(self, reward, obs, terminal=False):
        """`reward` is only used for the bad dream; each head reads its own feeling."""
        if self.last is None:
            return
        feats, before, action, ttype, target, tool = self.last
        if terminal:
            # The bad dream: only the health head feels it; nothing else is comparable.
            rewards = [0.0] * len(HEADS)
            rewards[4] = reward
            self._learn_heads(feats, rewards, True)
            self.pending = None
            return
        rewards = [(obs["needs"][k] - before["needs"][k]) * 10 for k in range(NEEDS)]
        rewards.append(-(obs["fear"] - before["fear"]) * 10)
        # Guess vs reality: how surprised is it? Surprise feels interesting.
        surprise = self._check_guess(act_name(action), target, tool, before, obs)
        self._aftermath(before, obs, rewards)
        look = language.event_look(self.last_y)
        if any(v > 0.5 for v in look):
            self.event_seen = [self.steps, look]          # what just happened, for a few ticks
        new_words = self._words(action, target, obs)
        self._write_dictionary(act_name(action), target, tool)
        self._update_hypotheses(act_name(action), target, tool)
        progress = self._check_skill()
        self._track_skill()
        self._bigger_skill()
        region = self._region(*obs["pos"])
        v = self.visits.get(region, 0) + 1
        self.visits[region] = v
        slow = self.slow.notice(obs, self.steps, TICKS_PER_DAY) if SLOW_MEMORY else 0.0
        praised = WORD_REASONS and any(h["from"] == "teacher" and h["word"] == language.vocab().get("praise")
                                       for h in obs.get("heard", []))
        rewards.append(CURIOSITY_SCALE * (2.0 * surprise + 0.3 / math.sqrt(v)
                                          + NEW_WORD_JOY * new_words + MASTERY_JOY * progress
                                          + SLOW_JOY * slow + PRAISE_JOY * praised))
        # Place memory: remember where a need suddenly got better.
        for k in range(NEEDS):
            if obs["needs"][k] - before["needs"][k] > PLACE_GAIN[k]:
                mem = self.places[k]
                pos = list(obs["pos"])
                if pos not in mem:
                    mem.append(pos)
                    del mem[:-MEMORY_PER_NEED]
        self.pending = [feats, rewards, False]

    def _check_guess(self, act, target, tool, before, after):
        x = model_inputs(act, target, tool, obs=before)
        y = wm.outcome(before, after)
        surprise = self.model.learn(act, x, y)
        self.last_y = y
        tname = wm.describe(target[0], target[1]) if target else None
        toolname = wm.describe("item", tool) if tool else None
        self.news += self.model.record(act, tname, toolname, y)
        self._remember_skill(act, target, tool, tname, toolname, y)
        if act == "put" and target and target[0] == "fire" and tool \
                and self._fire_size(after) > self._fire_size(before) + 0.1:
            self._remember_feed_look(tool)                 # it went on and the fire grew
        if act == "hit" and (y[wm.OUTCOMES.index("flash")] > 0.5 or y[wm.OUTCOMES.index("fire")] > 0.5):
            self._remember_fire_look(tool)
            if target and target[0] in ("item", "hand"):
                self._remember_fire_look(target[1])
        return surprise

    # ---------- skill library ----------
    @staticmethod
    def _pattern(act, target, tool, outcome):
        return (act, target[0] if target else None, tool is not None, outcome)

    @staticmethod
    def _plain(name):
        """A thing described without its colour (skills are about kinds of things)."""
        if not name:
            return name
        return " ".join(w for w in name.split() if w not in wm.COLOURS)

    @staticmethod
    def _coarse(target, tool):
        """A step in his own terms: kind of thing, hard?, woody?, and its colour."""
        t = None
        if target is not None:
            kind, f = target
            if kind in ("hand", "item") and f is not None:
                t = [kind, f[0] > 0.5, f[2] > 0.5, round(f[6], 3)]
            elif kind not in ("hand", "item"):
                t = [kind, None, None, None]
        u = [tool[0] > 0.5, tool[2] > 0.5, round(tool[6], 3)] if tool is not None else None
        return t, u

    @staticmethod
    def _same(a, b):
        """Same kind of thing: same type/hard/woody, and a similar colour."""
        if a is None or b is None:
            return a is b
        if a[:-1] != b[:-1]:
            return False
        if a[-1] is None or b[-1] is None:
            return a[-1] is b[-1]
        d = abs(a[-1] - b[-1]) % 1.0
        return min(d, 1 - d) < 0.06

    def _remember_skill(self, act, target, tool, tname, toolname, y):
        step = act + (f" {tname}" if tname else "") + (f" with {toolname}" if toolname else "")
        self.recent = (self.recent + [step])[-3:]
        if act in SKILL_ACTS:
            t, u = self._coarse(target, tool)
            self.recent_steps = (self.recent_steps + [{"act": act, "t": t, "tool": u}])[-3:]
        plain = act + (f" {self._plain(tname)}" if tname else "") + \
            (f" with {self._plain(toolname)}" if toolname else "")
        if act not in SKILL_ACTS:
            return              # walking, resting or talking can't be the step that made it
        for name in SKILL_OUTCOMES:
            if y[wm.OUTCOMES.index(name)] <= 0.5:
                continue
            if name == "changed" and not (target and target[0] == "fire"):
                continue        # a change only counts as a skill when heat did it
            key = f"{wm.YES_WORDS[name]} <- {plain}"
            if key in self.skills:
                self.skills[key]["times"] += 1
                continue
            pattern = self._pattern(act, target, tool, name)
            source = ('copied from ' + self.picture_sources.get(repr(pattern), 'a book picture')
                      if pattern in self.pictures else 'his own discovery')
            self.skills[key] = {"steps": list(self.recent), "times": 1, "from": source,
                                "outcome": name, "recipe": self._recipe(),
                                "used": 0, "worked": 0}
            self.word_news.append(("skill", f"saved a skill in his skill library: {key} ({source})"))

    def _recipe(self):
        """The step that did it, plus the grabs just before it that fetched its things."""
        steps = list(self.recent_steps)
        if not steps:
            return []
        last = steps[-1]
        before = [s for s in steps[:-1] if s["act"] == "grab"]
        return before + [last]

    @staticmethod
    def _did(y, outcome):
        v = y[wm.OUTCOMES.index(outcome)]
        return v > 0.05 if outcome in NEED_NAMES else v > 0.5

    def _check_skill(self):
        """Did the skill he just finished do what it did before? Returns how much
        better he's getting at it (the "getting better" drive), 0 if not."""
        key, self.plan_check = self.plan_check, None
        y = getattr(self, "last_y", None)
        if not key or key not in self.skills or y is None:
            return 0.0
        sk = self.skills[key]
        self.after_skill = [key, COMBO_WINDOW]
        ok = 1.0 if self._did(y, sk["outcome"]) else 0.0
        sk["fast"] = sk.get("fast", 0.0) + MASTERY_FAST * (ok - sk.get("fast", 0.0))
        sk["slow"] = sk.get("slow", 0.0) + MASTERY_SLOW * (ok - sk.get("slow", 0.0))
        progress = max(0.0, sk["fast"] - sk["slow"]) if (MASTERY and ok) else 0.0
        if ok:
            sk["worked"] = sk.get("worked", 0) + 1
            if sk["worked"] in (1, 10, 100):
                self.word_news.append(("skill_worked", f"his skill worked on purpose "
                                                       f"({sk['worked']}x): {key}"))
        if y[wm.OUTCOMES.index("fire")] > 0.5:
            self.fire_on_purpose += 1
            if self.fire_on_purpose in (1, 2, 10):
                extra = " (milestone: fire on purpose more than once)" if self.fire_on_purpose == 2 else ""
                self.word_news.append(("milestone", f"made fire on purpose with a skill "
                                                    f"({self.fire_on_purpose}x){extra}"))
        return progress

    def _track_skill(self):
        """What a skill did for his feelings over the next few hours."""
        y = getattr(self, "last_y", None)
        if not self.tracking or y is None:
            return
        self.tracking[1] -= 1
        for k in range(NEEDS):
            self.tracking[2][k] += y[wm.BINARY + k]
        if self.tracking[1] <= 0:
            self._finish_tracking()

    def _finish_tracking(self):
        if not self.tracking:
            return
        key, _, sums = self.tracking
        self.tracking = None
        sk = self.skills.get(key)
        if sk is None:
            return
        n = min(sk.get("helps_n", 0) + 1, 20)
        old = sk.get("helps", [0.0] * NEEDS)
        sk["helps"] = [o + (v - o) / n for o, v in zip(old, sums)]
        sk["helps_n"] = n

    def _bigger_skill(self):
        """Right after a skill, a next step that made a feeling better: save both
        together as one bigger skill (skills built from skills)."""
        if not self.after_skill or self.plan:
            return
        key, left = self.after_skill
        self.after_skill = [key, left - 1] if left > 1 else None
        y = getattr(self, "last_y", None)
        last = act_name(self.last[2]) if self.last else None
        if y is None or last not in SKILL_ACTS or not self.recent_steps or key not in self.skills:
            return
        if self.skills[key].get("from", "").startswith("built from"):
            return                       # one level for now: built skills don't grow further
        # The next step has to use what the skill made or used: a fire, or what's in hand.
        target = self.last[4]
        if not target or target[0] not in ("fire", "hand"):
            return
        gains = [y[wm.BINARY + k] for k in range(NEEDS)]
        k = max(range(NEEDS), key=lambda i: gains[i])
        if gains[k] <= 0.08:
            return
        base = self.skills[key]
        recipe = (base["recipe"] + [self.recent_steps[-1]])[-MAX_RECIPE:]
        step_words = self._plain(self.recent[-1]) if self.recent else last
        new_key = f"{wm.BETTER[NEED_NAMES[k]]} <- [{key}] then {step_words}"
        self.after_skill = None
        if new_key in self.skills:
            self.skills[new_key]["times"] += 1
            return
        self.skills[new_key] = {"steps": base.get("steps", []) + self.recent[-1:], "times": 1,
                                "from": f"built from his skill '{key}'", "outcome": NEED_NAMES[k],
                                "recipe": recipe, "used": 0, "worked": 0}
        self.word_news.append(("skill", f"built a bigger skill from a smaller one: {new_key}"))

    # ---------- words ----------
    def _words(self, action, target, obs):
        """Hear words; remember saying them. Returns how many brand-new words he heard."""
        now = self.steps
        act = action[0]
        kind, desc = None, None
        if target is not None and not (target[0] == "hand" and target[1] is None):
            kind = "item" if target[0] == "hand" else target[0]
            desc = _thing_desc(target[0], target[1])
        if act == "say":
            word = action[1]
            if word in self.words.words and self.words.use(word, now):
                self.word_news.append(("word_said", f"said the word '{word}' for the first time"))
        new = 0
        for h in obs.get("heard", []):
            word = h["word"]
            # An answer to "what's that?" names the thing he asked about.
            # Other words he hears are kept as sounds (linked to what he's looking at
            # only if someone else said them while he looked at something).
            link = (act == "ask") or (h["from"] == "someone" and act != "say")
            k_, d_ = (kind, desc) if link else (None, None)
            if h.get("about") == "event" and self.last_y is not None:
                # The teacher named what just happened: linked to how it felt/looked to him.
                k_, d_ = "event", [0.0] * len(TYPES) + language.event_look(self.last_y)
            if h.get("written"):
                self.see_label(word, h["written"])           # the teacher shows it written
            if self.words.hear(word, k_, d_, now):
                new += 1
                about = f" (asked about {wm.describe(target[0], target[1])})" if act == "ask" and target else ""
                self.word_news.append(("word_heard", f"heard the word '{word}' for the first time{about}"))
        self._update_level()
        return new

    def see_label(self, word, written):
        """He hears/thinks a word and sees it written (everyday writing, language.py)."""
        if not written:
            return
        language.learn_caption(self.reading, written, word)
        w, how = language.recognize(self.reading, self.words, written)
        self._note_read(w, how)
        self._update_level()

    def see_sentence(self, written_words, y):
        """A short written sentence about what just happened (from reading level 3)."""
        self._read({"sentence": written_words}, None, None, y)

    def look_up(self, word, kind, desc, pos=None, written=None):
        """A name came to mind for a thing he sees (dictionary.py): it goes into his word
        memory, linked to how the thing looks to him. Returns True the first time."""
        now = self.steps
        new = self.words.hear(word, kind, desc, now)
        self.see_label(word, written)
        if self.dictionary.looked_up(word, now, pos):
            self.word_news.append(("dictionary", f"looked at something new and its name came to "
                                                 f"mind: '{word}'"))
        return new

    def _write_dictionary(self, act, target, tool=None):
        """What he just did to a thing goes under the name HE gives it (his own guess)."""
        if not dictionary.DICTIONARY or target is None or act in ("say", "ask", "move", "rest"):
            return
        if target[0] == "hand" and target[1] is None:
            return
        tgt_word = self._recall_word(target[0], target[1])
        if not tgt_word:
            return
        tool_word = None
        if act in ("hit", "combine", "put"):
            tool_word = "bare hand" if tool is None else self._recall_word("item", tool)
        if self.dictionary.note(tgt_word, act, self.last_y, self.steps, tool_word=tool_word):
            self.word_news.append(("dictionary", f"wrote under '{tgt_word}' for the first time: "
                                                 f"what happens when he does '{act}' to it"))

    # ---------- Level 4 book hypotheses ----------
    def _recall_word(self, kind, features):
        if features is None:
            return None
        k = "item" if kind == "hand" else kind
        got = self.words.recall(k, _thing_desc(kind, features), self.steps)
        return got[0] if got else None

    def add_hypothesis(self, hyp):
        """Queue an untested readable claim for hands-on testing (returns True if newly added)."""
        if not hyp or not hyp.get("target") or not hyp.get("action") or hyp.get("condition"):
            return False
        out_key = tuple(sorted((o, bool(v)) for o, v in hyp.get("outcomes", ())))
        key = (hyp.get("target"), hyp.get("tool"), hyp.get("action"), None, out_key)
        for existing in self.hypotheses:
            ex_out = tuple(sorted((o, bool(v)) for o, v in existing.get("outcomes", ())))
            if (existing.get("target"), existing.get("tool"), existing.get("action"), existing.get("condition"), ex_out) == key:
                return False
        pending = [h for h in self.hypotheses if h.get("status") == "pending"]
        if len(pending) >= 12:
            return False
        self.hypotheses.append(dict(hyp))
        del self.hypotheses[:-24]
        return True

    def _hypothesis_pull(self, obs, cands, totals):
        """Gentle, winter-safe, in-reach curiosity toward untested Level 4 book claims."""
        from . import books
        if not books.BOOK_EXPERIMENTS:
            return
        pending = [h for h in getattr(self, "hypotheses", ()) if h.get("status") == "pending" and not h.get("condition")]
        if not pending:
            return
        # Only test book hypotheses when warm, fed, hydrated, rested, healthy, and calm;
        # never pull cross-map away from shelter/fire during winter or need/health drops.
        if min(obs["needs"]) < 0.55 or obs["fear"] > 0.15:
            return
        hand_words = [self._recall_word("item", h) for h in obs["hands"] if h is not None]
        for i, c in enumerate(cands):
            act = act_name(c[0])
            tgt_word = self._recall_word(c[3][0], c[3][1]) if c[3] else None
            tool_word = self._recall_word("item", c[4]) if c[4] is not None else None
            best = 0.0
            for h in pending:
                want_tool = h.get("tool")
                need_n = 2 if (want_tool and h.get("target") == want_tool) else 1
                if act == h["action"] and tgt_word == h["target"] and (not want_tool or tool_word == want_tool):
                    best = max(best, INSTINCT * 0.40)
                elif act == "grab" and tgt_word and tgt_word == want_tool and hand_words.count(want_tool) < need_n:
                    best = max(best, INSTINCT * 0.35)
            if best > 0.0:
                totals[i] += best

    def _update_hypotheses(self, act, target, tool):
        pending = [h for h in getattr(self, "hypotheses", ()) if h.get("status") == "pending" and not h.get("condition")]
        if not pending or target is None:
            return
        tgt_word = self._recall_word(target[0], target[1])
        if not tgt_word:
            return
        tool_word = self._recall_word("item", tool) if tool is not None else None
        from . import dialogue
        for h in pending:
            if h["action"] != act or h["target"] != tgt_word:
                continue
            if h.get("tool") and tool_word != h["tool"]:
                continue
            h["tried"] = h.get("tried", 0) + 1
            verdict, times = dialogue.dictionary_verdict(
                self, h["target"], h["action"], h.get("tool"), h.get("outcomes", []),
                require_tool_record=True, condition=h.get("condition"),
            )
            if verdict is not None:
                h["status"] = verdict
                self.word_news.append((
                    "hypothesis",
                    f"tested '{h['claim']}' ({h.get('source', 'book')}): {verdict} ({times} tries)",
                ))

    def see_page(self, before, action, y, page=None, source='a book picture'):
        """Looking at a book page: a picture (like watching someone else do an
        experiment), and, once he's ready, words under it, sentences, or text.
        A surprising picture is interesting."""
        target, tool = action_parts(before, action)
        act = act_name(action)
        surprise = self.model.learn(act, model_inputs(act, target, tool, obs=before), y)
        if self.pending is not None:
            self.pending[1][-1] += CURIOSITY_SCALE * 2.0 * surprise
        for name in SKILL_OUTCOMES:
            if y[wm.OUTCOMES.index(name)] > 0.5:
                pat = self._pattern(act, target, tool, name)
                if pat not in self.pictures:
                    self.pictures = (self.pictures + [pat])[-50:]
                self.picture_sources[repr(pat)] = source
                self.picture_sources = {repr(p): self.picture_sources[repr(p)]
                                        for p in self.pictures if repr(p) in self.picture_sources}
        if page:
            self._read(page, target, tool, y)
        return surprise

    # ---------- reading ----------
    def _note_read(self, word, how):
        if word and self.words.knows(word) and word not in self.reading["read"]:
            self.reading["read"].append(word)
            self.word_news.append(("word_read", f"read the word '{word}' for the first time ({how})"))

    def _read(self, page, target, tool, y):
        R, now = self.reading, self.steps
        if page.get("caption"):
            main = ("item", tool) if page.get("main") == "tool" and tool else target
            if main is not None:
                kind = "item" if main[0] == "hand" else main[0]
                spoken = self.words.recall(kind, _thing_desc(main[0], main[1]), now)
                if spoken:
                    language.learn_caption(R, page["caption"], spoken[0])
            word, how = language.recognize(R, self.words, page["caption"])
            self._note_read(word, how)
        if page.get("sentence"):
            read = [language.recognize(R, self.words, gw) for gw in page["sentence"]]
            words = [w for w, _ in read if w]
            for w, how in read:
                self._note_read(w, how)
            truth = y[:wm.BINARY]
            # Honest test (Nov 24): only the words BEFORE the result count (what was done,
            # with what, to what); the result word itself ("spark") would give it away.
            results = set(language.vocab().get("events", {}).values())
            known = [R["events"][w] for w in words if w in R["events"] and w not in results]
            if known and any(t > 0.5 for t in truth[3:9]):
                # What does he expect from the sentence alone, before the picture? Scored
                # fairly (Nov 24): does the result he expects most (spark, fire, sharper,
                # glow, sick, change) match what really happened?
                guess = [sum(k[1][i] for k in known) / sum(k[0] for k in known) for i in range(wm.BINARY)]
                top = max(range(3, 9), key=lambda i: guess[i])          # flash..changed
                score = 1.0 if truth[top] > 0.5 else 0.0
                R["comp"] = (R["comp"] + [score])[-50:]
            for w in words:
                n, sums = R["events"].get(w, [0, [0.0] * wm.BINARY])
                R["events"][w] = [n + 1, [a + b for a, b in zip(sums, truth)]]
            R["sentences"] += 1
        if page.get("text"):
            for gw in page["text"]:
                w, how = language.recognize(R, self.words, gw)
                R["text_words"] += 1
                eng = getattr(self, "english", None)          # what he learned from stories
                if w and (self.words.knows(w) or (eng is not None and eng.knows(w))):
                    R["text_known"] += 1
                    self._note_read(w, how)
        self._update_level()

    def _update_level(self):
        R = self.reading
        level = R["level"]
        known = [w for w in self.words.words if self.words.knows(w)]
        if level == 0 and known:
            level = 1
        if level == 1 and R["captions"] >= 20:
            level = 2
        if level == 2:
            needed = {c for w in known for c in w}
            if language.letters_known(R) >= max(8, int(0.7 * len(needed))):
                level = 3
        if level == 3 and R["sentences"] >= 50 and len(R["comp"]) >= 30 \
                and sum(R["comp"][-30:]) / 30 >= 0.75:
            level = 4
        while R["level"] < level:
            R["level"] += 1
            self.word_news.append(("reading", f"reading level {R['level']}: {LEVEL_WORDS[R['level']]}"))

    def reading_summary(self):
        R = self.reading
        comp = R["comp"][-30:]
        return {"level": R["level"], "words_read": len(R["read"]),
                "letters_known": language.letters_known(R), "captions_seen": R["captions"],
                "sentences_seen": R["sentences"],
                "sentence_understanding": round(sum(comp) / len(comp), 2) if comp else None,
                "book_words_seen": R["text_words"], "book_words_known": R["text_known"],
                "grounded_examples": self.grounding.examples}
