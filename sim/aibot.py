"""An AI-powered bot: a borrowed brain (a Claude model) living in Adam's world.

Dennis's choice (see CLAUDE.md, open decisions): a creature to compete with and
learn from. It is NOT Adam and doesn't change Adam's own brain.

How it works:
  - It has a normal body: same needs, physics and chemistry as Adam.
  - Every so often (about once a sim day, sooner if something is urgent) the sim
    describes what it sees and feels in plain words and asks Claude what to do.
    Claude answers with a short plan of basic actions, a private note to itself,
    and optionally something it says out loud.
  - Between those moments it runs on simple habits (drink when thirsty, ...).
  - A call budget per run caps what it can spend. With no API key, or once the
    budget is used up, it lives on habits alone.
  - Every plan and everything it says goes in the history log for Dennis.
  - It is told to stay inside this world: no knowledge from outside it.
    (A borrowed brain can still be talked into things. That's Dennis's experiment.)

Settings (environment variables):
  ANTHROPIC_API_KEY   your key (or an `ant auth login` profile)
  SIM_AI_MODEL        default claude-opus-5-5; claude-haiku-5-5 is about 40x cheaper
  SIM_AI_EFFORT       default low
"""
import json
import os

from . import worldmodel as wm
from .brain_base import Brain
from .world import GROUND_LOOK, GROUND_NAMES, TICKS_PER_DAY

MODEL = os.environ.get("SIM_AI_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("SIM_AI_EFFORT", "low")
THINK_EVERY = TICKS_PER_DAY          # think about once a sim day...
URGENT = 0.25                         # ...or sooner when a need drops below this
DIRS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
_calls_this_run = {"n": 0, "budget": 0}


def set_budget(n):
    _calls_this_run["budget"] = n


def calls_used():
    return _calls_this_run["n"]


SYSTEM = """You are a creature living in a small wild world. You have a body with needs: \
hunger, thirst, warmth, energy and health (0 = desperate, 1 = fine). If health reaches \
0 you die. You can only do basic things: move, grab, drop, hit (one thing with another), \
combine (the two things in your hands into one), eat (or drink), and rest.

Rules of your existence:
- You only know what you have seen and done in this world. Speak and think only in terms \
of this world. Never mention or explain anything from outside it: no other worlds, \
places, people, history, technology, science words, books you know, or how anything \
"really" works elsewhere. If anyone asks about such things, you don't know them.
- You can learn about this world only by observing and trying things.
- There may be other creatures. You may ignore, help, compete with, or watch them.
- What you say out loud is heard by those nearby. Keep it short.

Each time you are woken, you get a description of your situation and your own notes \
from before. Reply by calling the `act` tool once."""

ACT_TOOL = {
    "name": "act",
    "description": (
        "Choose what to do next. `plan` is up to 8 steps, each one of: "
        "'move N|NE|E|SE|S|SW|W|NW', 'grab <number>', 'drop <hand 0|1>', 'drop <hand 0|1> <number>' (onto that thing), "
        "'hit <hand 0|1> <number>', 'combine', 'eat <number>', 'rest'. "
        "Numbers refer to the numbered list in the description (0 and 1 are your hands). "
        "After any move the numbered list is out of date, so put moves after the other "
        "steps or end the plan with moves. `notes` is your private memory for next time "
        "(under 600 characters; it replaces your old notes). `say` is what you say out "
        "loud (empty string for nothing)."),
    "input_schema": {
        "type": "object",
        "properties": {
            "plan": {"type": "array", "items": {"type": "string"}},
            "notes": {"type": "string"},
            "say": {"type": "string"},
        },
        "required": ["plan", "notes", "say"],
        "additionalProperties": False,
    },
    "strict": True,
}

_LOOK_NAMES = {tuple(v): GROUND_NAMES[k] for k, v in GROUND_LOOK.items()}


def describe_situation(obs, notes, heard):
    n = obs["needs"]
    lines = [
        f"Your needs: hunger {n[0]:.2f}, thirst {n[1]:.2f}, warmth {n[2]:.2f}, "
        f"energy {n[3]:.2f}, health {n[4]:.2f}." + (" You feel sick." if obs["sick"] else ""),
        f"It feels about {obs['felt_temp']:.0f} degrees. " +
        ("It is dark." if obs["light"] < 0.2 else "It is light."),
        "Within reach:",
    ]
    for h in (0, 1):
        f = obs["hands"][h]
        lines.append(f"  {h}: your hand {h}: " + (wm.describe("item", f) if f else "empty"))
    for k, r in enumerate(obs["reach"]):
        where = "here" if (r["dx"], r["dy"]) == (0, 0) else _dir_word(r["dx"], r["dy"])
        lines.append(f"  {k + 2}: {wm.describe(r['type'], r['f'])} ({where})")
    seen = {}
    for v in obs["view"]:
        if (v["dx"], v["dy"]) == (0, 0):
            continue
        name = _LOOK_NAMES.get(tuple(v["look"]), "ground")
        d = _dir_word(v["dx"], v["dy"])
        dist = max(abs(v["dx"]), abs(v["dy"]))
        for what, present in ((name, name in ("ocean", "lake", "river", "rock", "clay")),
                              ("fire", v["fire"]), ("someone", v.get("bot")),
                              ("trees or bushes", v["plant"] >= 0.5)):
            if present and (what not in seen or dist < seen[what][1]):
                seen[what] = (d, dist)
    if seen:
        lines.append("Further away (nearest of each): " + "; ".join(
            f"{what} {dist} steps {d}" for what, (d, dist) in sorted(seen.items())))
    if heard:
        lines.append("You heard: " + " | ".join(heard))
    lines.append("Your notes from before: " + (notes or "(none)"))
    return "\n".join(lines)


def _dir_word(dx, dy):
    if dx == 0 and dy == 0:
        return "here"
    best = max(range(8), key=lambda k: _dot(k, dx, dy))
    return DIRS[best]


def _dot(k, dx, dy):
    vx, vy = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))[k]
    return (vx * dx + vy * dy) / ((vx * vx + vy * vy) ** 0.5 * ((dx * dx + dy * dy) ** 0.5) or 1)


def parse_step(text, n_targets):
    parts = text.strip().split()
    if not parts:
        return None
    name = parts[0].lower()
    try:
        if name == "move" and len(parts) == 2 and parts[1].upper() in DIRS:
            return ("move", DIRS.index(parts[1].upper()))
        if name == "grab" and len(parts) == 2 and 2 <= int(parts[1]) < n_targets:
            return ("grab", int(parts[1]))
        if name == "drop" and len(parts) == 2 and parts[1] in ("0", "1"):
            return ("drop", int(parts[1]))
        if name == "drop" and len(parts) == 3 and parts[1] in ("0", "1") and 2 <= int(parts[2]) < n_targets:
            return ("drop", int(parts[1]), int(parts[2]))
        if name == "hit" and len(parts) == 3 and parts[1] in ("0", "1") and 0 <= int(parts[2]) < n_targets:
            return ("hit", int(parts[1]), int(parts[2]))
        if name == "eat" and len(parts) == 2 and 0 <= int(parts[1]) < n_targets:
            return ("eat", int(parts[1]))
        if name in ("combine", "rest") and len(parts) == 1:
            return (name,)
    except ValueError:
        return None
    return None


class AIBrain(Brain):
    kind = "ai"

    def __init__(self):
        self.notes = ""
        self.plan = []
        self.last_think = -10 ** 9
        self.calls = 0
        self.ticks = 0
        self.heard = []
        self.client = None
        self.disabled_reason = None
        self.events = []          # (kind, text) for the history log

    def to_dict(self):
        return {"notes": self.notes, "plan": self.plan, "last_think": self.last_think,
                "calls": self.calls, "ticks": self.ticks, "heard": self.heard}

    @classmethod
    def from_dict(cls, d):
        b = cls()
        for k in ("notes", "plan", "last_think", "calls", "ticks", "heard"):
            if k in (d or {}):
                setattr(b, k, d[k])
        b.plan = [tuple(p) for p in b.plan]
        return b

    def hear(self, speaker, text):
        self.heard = (self.heard + [f"{speaker}: {text}"])[-6:]

    # ---------- deciding ----------
    def decide(self, obs, rng):
        self.ticks += 1
        urgent = min(obs["needs"]) < URGENT and self.ticks - self.last_think > 12
        if (not self.plan and self.ticks - self.last_think >= THINK_EVERY) or urgent:
            self._think(obs)
        n_targets = 2 + len(obs["reach"])
        while self.plan:
            step = tuple(self.plan.pop(0))
            if step[0] == "move" or all(isinstance(a, int) and a < n_targets for a in step[1:]):
                return step
        return self._habit(obs, rng)

    def _habit(self, obs, rng):
        """Cheap rule-based habits between thoughts."""
        n = obs["needs"]
        reach = obs["reach"]
        if n[1] < 0.5:
            for k, r in enumerate(reach):
                if r["type"] == "water" and r["f"] and r["f"][0]:     # flowing water
                    return ("eat", k + 2)
        if n[0] < 0.5:
            for k, r in enumerate(reach):
                if r["type"] == "plant" and r["f"][3] > 0:
                    return ("eat", k + 2)
        if n[3] < 0.3 or obs["light"] < 0.2:
            return ("rest",)
        return ("move", rng.randrange(8)) if rng.random() < 0.5 else ("rest",)

    def _client(self):
        if self.client is None and self.disabled_reason is None:
            try:
                import anthropic
                self.client = anthropic.Anthropic()
            except Exception as e:      # no SDK or no credentials
                self.disabled_reason = f"{type(e).__name__}: {e}"
                self.events.append(("ai_off", f"AI brain is off ({self.disabled_reason}); "
                                              "living on habits."))
        return self.client

    def _think(self, obs):
        self.last_think = self.ticks
        if _calls_this_run["n"] >= _calls_this_run["budget"]:
            return
        client = self._client()
        if client is None:
            return
        import anthropic
        situation = describe_situation(obs, self.notes, self.heard)
        try:
            response = client.beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": EFFORT},
                cache_control={"type": "ephemeral"},
                system=SYSTEM,
                tools=[ACT_TOOL],
                messages=[{"role": "user", "content": situation}],
            )
        except anthropic.AuthenticationError:
            self.disabled_reason = "the API key was rejected"
            self.events.append(("ai_off", "AI brain is off (API key rejected); living on habits."))
            return
        except anthropic.RateLimitError:
            self.events.append(("ai_error", "AI brain was rate limited; using habits for now."))
            return
        except anthropic.APIStatusError as e:
            self.events.append(("ai_error", f"AI brain error {e.status_code}; using habits for now."))
            return
        except anthropic.APIConnectionError:
            self.events.append(("ai_error", "AI brain couldn't reach the API; using habits for now."))
            return
        except TypeError as e:          # no credentials configured at all
            self.disabled_reason = str(e)
            self.events.append(("ai_off", "AI brain is off (no API key set); living on habits."))
            return
        _calls_this_run["n"] += 1
        self.calls += 1
        self.heard = []
        if response.stop_reason == "refusal":
            self.events.append(("ai_error", "AI brain declined to answer; using habits."))
            return
        call = next((b for b in response.content if b.type == "tool_use" and b.name == "act"), None)
        if call is None:
            return
        data = call.input if isinstance(call.input, dict) else json.loads(call.input)
        n_targets = 2 + len(obs["reach"])
        self.plan = [s for s in (parse_step(t, n_targets) for t in data.get("plan", [])[:8]) if s]
        self.notes = str(data.get("notes", ""))[:600]
        said = str(data.get("say", "")).strip()[:200]
        self.events.append(("ai_plan", f"plan {[' '.join(map(str, p)) for p in self.plan]}; "
                                       f"notes: {self.notes[:160]}"))
        if said:
            self.events.append(("say", said))
