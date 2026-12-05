"""Local read-only Q&A and sourced-claim verification from Adam's own experience.

No internet calls, no borrowed LLM brain, and no hard-coded physical laws.
Every answer and claim verdict is derived strictly from Adam's saved state:
  - his personal world dictionary (what he saw, tried, and noticed),
  - his fast physics world model evaluated on his learned word prototypes,
  - his shadow text-to-outcome grounding + TinyStories word vectors (if present),
  - his teacher/word memory, books, exams, and live needs.
"""
import re

from . import language
from . import worldmodel as wm
from .world import TICKS_PER_DAY

_TOKEN_RE = re.compile(r"[a-z]+|[.,;!?\n:]")

_ACTION_ALIASES = {
    "hit": "hit", "hits": "hit", "hitting": "hit", "strike": "hit", "striking": "hit",
    "knock": "hit", "knocking": "hit", "smash": "hit",
    "eat": "eat", "eats": "eat", "eating": "eat", "drink": "eat", "drinks": "eat", "drinking": "eat",
    "grab": "grab", "grabs": "grab", "take": "grab", "takes": "grab", "pick": "grab",
    "drop": "drop", "drops": "drop", "put": "put", "puts": "put", "place": "put",
    "combine": "combine", "join": "combine", "mix": "combine",
}

_EVENT_ALIASES = {
    "flash": ("flash", True), "flashes": ("flash", True), "spark": ("flash", True), "sparks": ("flash", True),
    "fire": ("fire", True), "fires": ("fire", True), "burn": ("fire", True), "burns": ("fire", True), "burnt": ("fire", True), "burning": ("fire", True), "flame": ("fire", True),
    "extinguish": ("fire", False), "extinguishes": ("fire", False), "extinguished": ("fire", False),
    "sharp": ("sharper", True), "sharper": ("sharper", True), "sharpen": ("sharper", True), "knap": ("sharper", True),
    "glow": ("lit", True), "glows": ("lit", True), "lit": ("lit", True), "light": ("lit", True), "lights": ("lit", True),
    "sick": ("sick", True), "ill": ("sick", True), "poison": ("sick", True), "poisons": ("sick", True),
    "change": ("changed", True), "changes": ("changed", True), "changed": ("changed", True),
    "melt": ("changed", True), "melts": ("changed", True), "melted": ("changed", True),
    "hunger": ("hunger", True), "full": ("hunger", True), "feed": ("hunger", True), "feeds": ("hunger", True),
    "thirst": ("thirst", True), "quench": ("thirst", True), "quenches": ("thirst", True),
    "hydrate": ("thirst", True), "hydrates": ("thirst", True),
    "warm": ("warmth", True), "warmth": ("warmth", True), "warms": ("warmth", True), "heat": ("warmth", True), "heats": ("warmth", True),
    "cold": ("warmth", False), "chill": ("warmth", False), "chills": ("warmth", False),
    "energy": ("energy", True), "rest": ("energy", True),
    "health": ("health", True), "heal": ("health", True), "heals": ("health", True),
    "hurt": ("health", False), "hurts": ("health", False),
}

_NEGATIONS = frozenset((
    "no", "not", "never", "cannot", "without", "fails",
    "wont", "doesnt", "dont", "cant", "isnt", "arent", "wasnt", "werent",
    "didnt", "couldnt", "wouldnt", "shouldnt", "hasnt", "havent", "aint",
))
_CLAUSE_BREAKS = frozenset((".", ",", ";", ":", "!", "?", "\n", "but", "while", "whereas"))
_WORSE_MARKERS = frozenset(("worse", "bad", "hungrier", "thirstier", "colder"))
_CAUSAL_VERBS = frozenset((
    "make", "makes", "made", "start", "starts", "started", "cause", "causes", "caused",
    "create", "creates", "give", "gives", "produce", "produces", "quench", "quenches",
    "burn", "burns", "burning", "burnt", "spark", "sparks", "poison", "poisons",
    "hurt", "hurts", "melt", "melts", "extinguish", "extinguishes",
))
_GREETING_WORDS = frozenset(("hello", "hi", "hey", "greetings"))
_STOP_WORDS = frozenset(("stop", "enough", "goodbye", "bye", "pause"))
_INVITE_PHRASES = ("what do you want", "what you want to try", "try next", "walk with me", "test small things")
_CONVERSATION_FILLER = frozenset((
    "hello", "hi", "hey", "greetings", "wanderer", "quiet", "watches", "behave",
    "test", "small", "things", "lies", "around", "us", "one", "step", "time",
    "want", "stop", "enough", "pause", "later", "bye", "goodbye", "next", "together",
))
_GRAMMAR_WORDS = frozenset((
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "can", "could", "will", "would", "should", "may", "might",
    "make", "makes", "made", "start", "starts", "started", "cause", "causes", "caused",
    "create", "creates", "give", "gives", "help", "helps", "lead", "leads",
    "produce", "produces", "get", "gets", "try", "please", "check", "claim",
    "with", "using", "into", "onto", "on", "in", "at", "to", "from", "by", "for", "of",
    "and", "or", "but", "while", "whereas", "only", "as", "when", "if", "whether",
    "that", "this", "these", "those", "it", "its",
    "what", "where", "how", "why", "who", "which", "you", "your", "yours", "i", "me", "my", "we",
    "about", "know", "tell", "say", "says", "status", "feeling", "exam", "exams", "score",
    "book", "books", "read", "reading", "really", "actually", "still", "very", "much", "enough",
    "more", "less", "piece", "part",
)) | _CONVERSATION_FILLER


def _normalize_text(text):
    t = (text or "").lower()
    t = re.sub(r"([a-z]+)['’]t\b", r"\1t", t)
    t = re.sub(r"([a-z]+)['’]s\b", r"\1", t)
    return t


def _vocab_tables():
    v = language.vocab()
    things = set(v.get("things", {}).values())
    actions = dict(_ACTION_ALIASES)
    for internal, spoken in v.get("actions", {}).items():
        actions[spoken.lower()] = internal
    events = dict(_EVENT_ALIASES)
    for outcome_key, spoken in v.get("events", {}).items():
        if outcome_key in wm.OUTCOMES:
            default_dir = False if outcome_key == "health" else True
            events.setdefault(spoken.lower(), (outcome_key, default_dir))
    props = {spoken.lower(): prop_key for prop_key, spoken in v.get("properties", {}).items()}
    return things, actions, events, props


def _brain_context(world):
    from .brains import make_brain
    bot = next((b for b in world.bots if b.is_main), None)
    if bot is None:
        return None, None, None
    brain = bot.brain or make_brain(bot)
    english = getattr(world, "english", None) or getattr(brain, "english", None)
    return bot, brain, english


def parse_utterance(text):
    """Extract things, action, condition, expected outcomes, negation, and intent."""
    raw_tokens = _TOKEN_RE.findall(_normalize_text(text))
    tokens = [t for t in raw_tokens if t.isalpha()]
    thing_vocab, action_map, event_map, prop_map = _vocab_tables()

    norm_lower = " ".join(tokens)
    has_causal = any(w in _CAUSAL_VERBS for w in tokens)
    if any(w in tokens for w in ("status", "feeling", "how")) and not any(w in thing_vocab for w in tokens) and not any(w in _GREETING_WORDS for w in tokens):
        intent = "status"
    elif any(w in tokens for w in ("exam", "exams", "score", "book", "books", "read", "reading")) and not any(w in thing_vocab for w in tokens):
        intent = "status"
    elif tokens and tokens[0] == "where" and any(w in thing_vocab for w in tokens):
        intent = "where"
    else:
        intent = None

    found_things = []
    thing_occ = []
    unrecognized = []
    action = None
    condition = None
    outcomes = []
    outcome_specs = []
    clause_neg = False
    clause_worse = False
    any_neg = False
    negated_flags = []
    skip_cond_idx = None

    def _record_outcome(out_name, positive):
        pair = (out_name, positive)
        eff = (not positive) if clause_neg else positive
        if pair not in outcomes:
            outcomes.append(pair)
        if (out_name, eff) not in outcome_specs:
            outcome_specs.append((out_name, eff))
            negated_flags.append(clause_neg)

    # Track preposition hints ('with X' / 'using X' -> tool; 'into/onto/to/on X' -> target).
    prep_tool_idx = None
    prep_target_idx = None
    word_idx = -1
    for r_i, tok in enumerate(raw_tokens):
        if tok in _CLAUSE_BREAKS:
            clause_neg = False
            clause_worse = False
            skip_cond_idx = None
            if not tok.isalpha():
                continue
        word_idx += 1
        idx = word_idx
        matched = False
        if tok in _CLAUSE_BREAKS:
            matched = True
        if tok in _NEGATIONS:
            matched = True
            next_alpha = next((raw_tokens[j] for j in range(r_i + 1, len(raw_tokens)) if raw_tokens[j].isalpha()), None)
            if next_alpha in prop_map and tok in ("no", "not"):
                # "not wet grass" negates the property modifier, not the downstream causal outcome.
                skip_cond_idx = idx + 1
            else:
                clause_neg = True
                any_neg = True
        if tok in prop_map:
            if idx != skip_cond_idx and condition is None:
                condition = prop_map[tok]
            matched = True
        if tok in action_map:
            if action is None:
                action = action_map[tok]
            matched = True
        thing_tok = tok if tok in thing_vocab else (
            tok[:-1]
            if len(tok) > 3 and tok.endswith("s") and tok not in _GRAMMAR_WORDS
            and tok not in action_map and tok not in event_map and tok[:-1] in thing_vocab
            else None
        )
        if thing_tok is not None:
            matched = True
            # 'fire' can name both target fire and the fire outcome; treat leading/object fire contextually.
            if thing_tok == "fire" and idx > 0 and tokens[idx - 1] in ("make", "makes", "start", "starts", "create", "causes", "a", "no", "not"):
                _record_outcome("fire", True)
                continue
            occ_pos = len(thing_occ)
            thing_occ.append((idx, thing_tok))
            if thing_tok not in found_things:
                found_things.append(thing_tok)
            prep = tokens[idx - 2] if idx > 1 and tokens[idx - 1] in ("a", "an", "the") else (tokens[idx - 1] if idx > 0 else None)
            if prep in ("with", "using") and prep_tool_idx is None:
                prep_tool_idx = occ_pos
            elif prep in ("into", "onto", "on", "to") and prep_target_idx is None:
                prep_target_idx = occ_pos
        elif tok in event_map:
            matched = True
            if tok == "full" and not any(w in tokens for w in ("eat", "eats", "eating", "food", "fruit", "hunger", "hungry")):
                continue
            next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else None
            if tok in ("warm", "cold") and next_tok in thing_vocab:
                continue  # adjective modifying a thing ("cold water"), not a causal outcome
            out_name, positive = event_map[tok]
            if out_name in wm.OUTCOMES[wm.BINARY:] and clause_worse:
                positive = False
            _record_outcome(out_name, positive)
        if not matched and tok not in _WORSE_MARKERS and tok not in _GRAMMAR_WORDS and tok not in unrecognized:
            unrecognized.append(tok)
        if tok in _WORSE_MARKERS:
            clause_worse = True

    if len(thing_occ) == 0:
        tool, target = None, None
    elif len(thing_occ) == 1:
        tool, target = None, thing_occ[0][1]
    else:
        if prep_tool_idx is not None:
            tool = thing_occ[prep_tool_idx][1]
            target = next((t for i, (_, t) in enumerate(thing_occ) if i != prep_tool_idx), tool)
        elif prep_target_idx is not None:
            target = thing_occ[prep_target_idx][1]
            tool = next((t for i, (_, t) in enumerate(thing_occ) if i != prep_target_idx), target)
        elif action in ("hit", "combine", "put") and ("with" not in tokens):
            # Telegraphic order ("stone hit grass fire") puts tool before action.
            act_pos = next((i for i, t in enumerate(tokens) if action_map.get(t) == action), len(tokens))
            before_act = [t for pos, t in thing_occ if pos < act_pos]
            after_act = [t for pos, t in thing_occ if pos > act_pos]
            if before_act and after_act:
                tool, target = before_act[0], after_act[0]
            else:
                target, tool = thing_occ[0][1], thing_occ[1][1]
        else:
            target, tool = thing_occ[0][1], thing_occ[1][1]

    only_rest_marker = (
        outcomes == [("energy", True)] and "rest" in tokens and "energy" not in tokens and not has_causal
    )
    if intent is None:
        if (outcomes and not only_rest_marker) or (has_causal and (found_things or outcomes)):
            intent = "claim"
        elif any(w in _GREETING_WORDS for w in tokens):
            intent = "greeting"
        elif any(w in _STOP_WORDS for w in tokens) or ("rest" in tokens and not found_things):
            intent = "stop_chat"
        elif any(p in norm_lower for p in _INVITE_PHRASES):
            intent = "invite"
        elif outcomes:
            intent = "claim"
        elif action and target:
            intent = "action_query"
        elif target:
            intent = "about"
        else:
            intent = "unknown"
    if intent in ("greeting", "stop_chat", "invite"):
        outcomes = []
        outcome_specs = []

    negated = all(negated_flags) if negated_flags else any_neg
    return {
        "intent": intent,
        "things": found_things,
        "target": target,
        "tool": tool,
        "action": action,
        "condition": condition,
        "outcomes": outcomes,
        "outcome_specs": outcome_specs,
        "negated": negated,
        "unrecognized": unrecognized,
        "tokens": tokens,
    }


def _unknown_words(brain, parsed, world, allow_english_filler=False, english=None):
    words = getattr(brain, "words", None)
    teacher = world.teacher.get(str(next(b.id for b in world.bots if b.is_main)), {})
    unlearned = []
    for u in parsed.get("unrecognized", []):
        if allow_english_filler and english is not None and english.knows(u):
            continue
        unlearned.append(u)
    for w in parsed["things"] + ([parsed["condition"]] if parsed["condition"] else []):
        known_in_world = bool(teacher.get(w, {}).get("learned"))
        known_in_mem = bool(words and words.knows(w))
        if not (known_in_world or known_in_mem) and w not in unlearned:
            unlearned.append(w)
    return unlearned


def _outcome_score(outcome_name, positive, row_dict):
    """Normalized directional evidence [-1, +1] from one dictionary action record."""
    n = row_dict.get("times", 0)
    if n <= 0:
        return None
    if outcome_name in wm.OUTCOMES[:wm.BINARY]:
        hits = row_dict.get(outcome_name, 0)
        rate = hits / n
        raw = 2.0 * rate - 1.0  # >0 when rate > 50%, negative when mostly absent
        # Slight positive bias when rare high-salience events happen repeatedly (e.g. spark 30%)
        if hits >= 2 and rate >= 0.25:
            raw = max(raw, 0.45)
        elif (outcome_name == "sick" and hits >= 2 and rate >= 0.04
              and row_dict.get("hunger better", 0) <= hits * 2
              and row_dict.get("thirst better", 0) <= hits * 2):
            # Sickness lasts 20-60 ticks once triggered, so repeated actions while already sick
            # cannot re-trigger the 0->1 onset counter in worldmodel.outcome. Guard against
            # mostly-healthy foods (e.g. 33/35 nutritious fruit + 2/35 rotten).
            raw = max(raw, 0.35)
        return raw if positive else -raw
    better = row_dict.get(f"{outcome_name} better", 0) / n
    worse = row_dict.get(f"{outcome_name} worse", 0) / n
    net = better - worse
    # Repeated attempts with zero positive gain symmetrically contradict positive / support negated need claims.
    if better == 0.0 and n >= 5:
        zero_ev = max(-1.0, min(2.0 * net, -min(0.7, 0.25 + 0.05 * n)))
        return zero_ev if positive else -zero_ev
    return max(-1.0, min(1.0, 2.0 * net)) if positive else max(-1.0, min(1.0, -2.0 * net))


def _dictionary_evidence(brain, parsed, require_tool_record=False):
    d_obj = getattr(brain, "dictionary", None)
    entries = getattr(d_obj, "entries", {}) if d_obj else {}
    target = parsed["target"]
    if not target or target not in entries:
        return None
    entry = entries[target]
    did = entry.get("did", {})
    with_map = entry.get("with", {})
    act = parsed["action"]
    tool = parsed["tool"]
    if act:
        if tool and (require_tool_record or any(k.startswith(f"{act} with ") for k in with_map)):
            key = f"{act} with {tool}"
            rec = with_map.get(key)
            if not rec or rec.get("times", 0) == 0:
                return {"seen": entry.get("seen", 0), "where": entry.get("where", []), "times": 0, "record": {}, "action": key}
            return {"seen": entry.get("seen", 0), "where": entry.get("where", []), "times": rec["times"], "record": rec, "action": key}
        rec = did.get(act)
        if not rec or rec.get("times", 0) == 0:
            return {"seen": entry.get("seen", 0), "where": entry.get("where", []), "times": 0, "record": {}, "action": act}
        return {"seen": entry.get("seen", 0), "where": entry.get("where", []), "times": rec["times"], "record": rec, "action": act}
    total_times = sum(r.get("times", 0) for r in did.values())
    merged = {"times": total_times}
    for r in did.values():
        for k, v in r.items():
            if k != "times":
                merged[k] = merged.get(k, 0) + v
    return {"seen": entry.get("seen", 0), "where": entry.get("where", []), "times": total_times, "record": merged, "action": "any"}


def _model_score(outcome_name, val, want_pos):
    if outcome_name in wm.OUTCOMES[:wm.BINARY]:
        return (2.0 * val - 1.0) if want_pos else (1.0 - 2.0 * val)
    scaled = max(-1.0, min(1.0, 2.5 * val))
    return scaled if want_pos else -scaled


def _proto_desc(words_mem, word):
    entry = words_mem.words.get(word) if words_mem else None
    senses = entry.get("senses", {}) if entry else {}
    if not senses:
        return None, None
    kind, info = max(senses.items(), key=lambda kv: kv[1].get("n", 0))
    onehot = [1.0 if t == kind else 0.0 for t in wm.TYPES]
    looks = list(info.get("proto", []))
    desc = (onehot + looks + [0.0] * wm.DESC)[:wm.DESC]
    tool_vec = (looks + [0.0] * wm.ITEM)[:wm.ITEM]
    return desc, tool_vec


def _worldmodel_evidence(brain, parsed):
    model = getattr(brain, "model", None)
    words_mem = getattr(brain, "words", None)
    act = parsed["action"]
    target = parsed["target"]
    if model is None or words_mem is None or act not in wm.ACTS or not target:
        return None
    tgt_desc, _ = _proto_desc(words_mem, target)
    if tgt_desc is None:
        return None
    tool_vec = [0.0] * wm.ITEM
    if parsed["tool"]:
        _, tool_proto = _proto_desc(words_mem, parsed["tool"])
        if tool_proto is None:
            return None
        tool_vec = tool_proto
    has_weights = any(v != 0.0 for wk in model.w.get(act, ()) for v in wk)
    if not (getattr(model, "book", None) or has_weights):
        return None
    pred = model.predict(act, wm.inputs(tgt_desc, tool_vec))
    return {name: round(float(pred[i]), 3) for i, name in enumerate(wm.OUTCOMES)}


def _grounding_evidence(brain, english, parsed):
    g = getattr(brain, "grounding", None)
    if g is None or english is None or g.examples <= 0 or not parsed["action"] or not parsed["target"]:
        return None
    pred = g.predict([parsed["tool"], parsed["action"], parsed["target"]], english, condition=parsed["condition"])
    if pred is None:
        return None
    return {name: round(float(pred[i]), 3) for i, name in enumerate(wm.OUTCOMES)}


def verify_claim(world, claim, source=None, require_known_words=False, allow_english_filler=False):
    """Compare a plain-English science claim against Adam's learned observations."""
    bot, brain, english = _brain_context(world)
    if bot is None or brain is None:
        return {"claim": claim, "source": source, "verdict": "untested", "confidence": 0.0,
                "evidence": {}, "reply": "No learning brain is present here yet."}

    parsed = parse_utterance(claim)
    unknown = _unknown_words(brain, parsed, world, allow_english_filler=allow_english_filler, english=english) if require_known_words else []
    if unknown:
        return {
            "claim": claim, "source": source, "parsed": parsed, "unknown_words": unknown,
            "verdict": "untested", "confidence": 0.0, "evidence": {},
            "reply": f"I don't know the word(s) {', '.join(unknown)} well enough yet to judge that.",
        }

    if not parsed["target"] or not parsed["outcomes"]:
        return {
            "claim": claim, "source": source, "parsed": parsed, "unknown_words": [],
            "verdict": "untested", "confidence": 0.0, "evidence": {},
            "reply": "I couldn't tell which world thing and result that claim is asking about.",
        }

    dict_ev = None if parsed["condition"] else _dictionary_evidence(brain, parsed)
    wm_ev = None if parsed["condition"] else _worldmodel_evidence(brain, parsed)
    gr_ev = _grounding_evidence(brain, english, parsed)

    has_direct = (dict_ev is not None and dict_ev["times"] >= 3) or (wm_ev is not None)
    scores = []
    notes = []
    specs = parsed.get("outcome_specs") or [
        (name, (not pos) if parsed["negated"] else pos) for name, pos in parsed["outcomes"]
    ]
    for outcome_name, want_pos in specs:
        # 1. Dictionary evidence (unconditioned only; requires >= 3 direct trials; modest sample smoothing for 0-hit rare binaries)
        if dict_ev and dict_ev["times"] >= 3:
            s = _outcome_score(outcome_name, want_pos, dict_ev["record"])
            if s is not None:
                dict_w = 1.2
                if outcome_name in wm.OUTCOMES[:wm.BINARY] and dict_ev["record"].get(outcome_name, 0) == 0 and dict_ev["times"] < 8:
                    dict_w = 1.2 * (dict_ev["times"] / 8.0)
                scores.append((dict_w, s))
                if outcome_name in wm.OUTCOMES[:wm.BINARY]:
                    cnt = dict_ev["record"].get(outcome_name, 0)
                    notes.append(f"dictionary {parsed['target']} ({dict_ev['action']} {dict_ev['times']}x): {outcome_name} {cnt}x")
                else:
                    b = dict_ev["record"].get(f"{outcome_name} better", 0)
                    w = dict_ev["record"].get(f"{outcome_name} worse", 0)
                    notes.append(f"dictionary {parsed['target']} ({dict_ev['action']} {dict_ev['times']}x): {outcome_name} better {b}x, worse {w}x")
        # 2. World model prediction from Adam's own learned sensory prototypes (unconditioned only)
        if wm_ev is not None:
            v = wm_ev[outcome_name]
            scores.append((1.0, _model_score(outcome_name, v, want_pos)))
            notes.append(f"world-model guess for {outcome_name}: {v:.2f}")
        # 3. Text-to-outcome grounding (full weight for wet/dry conditions or sparse prior gap; gently weighted otherwise)
        if gr_ev is not None:
            v = gr_ev[outcome_name]
            gr_weight = 1.0 if (parsed["condition"] or not has_direct) else 0.35
            scores.append((gr_weight, _model_score(outcome_name, v, want_pos)))
            notes.append(f"grounding guess for {outcome_name}: {v:.2f}")

    if not scores:
        return {
            "claim": claim, "source": source, "parsed": parsed, "unknown_words": unknown,
            "verdict": "untested", "confidence": 0.0,
            "evidence": {"dictionary": dict_ev, "worldmodel": wm_ev, "grounding": gr_ev},
            "reply": f"I haven't tested '{parsed['target']}'"
                     + (f" with {parsed['action']}" if parsed["action"] else "")
                     + " enough yet to check that claim.",
        }

    mean_score = sum(w * s for w, s in scores) / sum(w for w, _ in scores)
    has_pos = any(s > 0.2 for _, s in scores)
    has_neg = any(s < -0.2 for _, s in scores)
    if has_pos and has_neg and abs(mean_score) < 0.25:
        verdict = "mixed"
    elif mean_score >= 0.2:
        verdict = "supported"
    elif mean_score <= -0.2:
        verdict = "contradicted"
    else:
        verdict = "mixed"

    src_prefix = f"[Source: {source}] " if source else ""
    lead = {
        "supported": "Supported by my observations",
        "contradicted": "My observations contradict that",
        "mixed": "My observations are mixed on that",
    }[verdict]
    return {
        "claim": claim, "source": source, "parsed": parsed, "unknown_words": unknown,
        "verdict": verdict, "confidence": round(min(1.0, abs(mean_score)), 3),
        "evidence": {"dictionary": dict_ev, "worldmodel": wm_ev, "grounding": gr_ev},
        "reply": f"{src_prefix}{lead}: {'; '.join(notes)}.",
    }


def _status_reply(world, bot, brain, english):
    days = world.tick // TICKS_PER_DAY
    rec = world.teacher.get(str(bot.id), {})
    n_words = sum(1 for r in rec.values() if r.get("learned"))
    r_level = brain.reading["level"] if hasattr(brain, "reading") else 0
    last_bio = world.bio_exams[-1]["score"] if getattr(world, "bio_exams", None) else None
    last_phys = world.exams[-1]["score"] if getattr(world, "exams", None) else None
    eng_tokens = getattr(english, "tokens", 0) if english is not None else 0
    parts = [
        f"Day {days} (life {bot.life}): {n_words} learned words, reading level {r_level}",
        f"{len(getattr(brain, 'skills', {}))} saved skills",
    ]
    if last_phys is not None:
        parts.append(f"latest physics exam {last_phys}")
    if last_bio is not None:
        parts.append(f"latest biology exam {last_bio}")
    if eng_tokens:
        parts.append(f"English tokens read {eng_tokens:,}")
    return ". ".join(parts) + "."


def _conversational_reply(intent, parsed, world, bot, brain):
    tokens = parsed.get("tokens", ())
    speaker = None
    for i in range(len(tokens) - 2):
        if tokens[i] == "i" and tokens[i + 1] == "am":
            cand = tokens[i + 2]
            if cand not in ("a", "an", "the", "here", "ready"):
                speaker = cand.capitalize()
            break
    who = f" {speaker}" if speaker else ""
    needs = bot.needs()
    low = [n for n, v in zip(("hunger", "thirst", "warmth", "energy", "health"), needs) if v < 0.55]
    if intent == "stop_chat":
        return f"Okay{who}, pausing and resting here."
    if low:
        return f"Hello{who}. Let's pause first — I need {', '.join(low)}."
    rec = world.teacher.get(str(bot.id), {})
    learned = sorted(k for k, r in rec.items() if r.get("learned"))
    pending = [h["claim"] for h in getattr(brain, "hypotheses", ()) if h.get("status") == "pending"]
    if intent == "greeting":
        sample = ", ".join(w for w in learned[:4] if w.islower()) or "stone, water"
        r_lvl = brain.reading.get("level", 0) if hasattr(brain, "reading") else 0
        return (
            f"Hello{who}. I'm on Day {world.tick // TICKS_PER_DAY} (reading level {r_lvl}, "
            f"{len(learned)} learned words like {sample}). Tell me a small test or ask what I know."
        )
    if pending:
        return f"I'm curious to test: {pending[0]}."
    return "I can inspect or test things near us (stone, water, grass, stick) one small step at a time."


def reply(world, text, source=None, require_known_words=False):
    """Read-only local response grounded strictly in Adam's own learned experience."""
    bot, brain, english = _brain_context(world)
    if bot is None or brain is None:
        return {"intent": "unknown", "reply": "No learning brain is present in this world."}

    parsed = parse_utterance(text)
    intent = parsed["intent"]
    if intent == "status":
        return {"intent": "status", "parsed": parsed, "reply": _status_reply(world, bot, brain, english)}
    if intent in ("greeting", "invite", "stop_chat"):
        unknown = _unknown_words(brain, parsed, world, allow_english_filler=True, english=english) if require_known_words else []
        if unknown:
            return {
                "intent": intent, "parsed": parsed, "unknown_words": unknown,
                "reply": f"I don't know {', '.join(unknown)} well enough yet.",
            }
        return {"intent": intent, "parsed": parsed, "reply": _conversational_reply(intent, parsed, world, bot, brain)}

    unknown = _unknown_words(brain, parsed, world) if require_known_words else []
    if unknown:
        return {
            "intent": intent, "parsed": parsed, "unknown_words": unknown,
            "reply": f"I don't know {', '.join(unknown)} well enough yet.",
        }

    if intent == "claim":
        return verify_claim(world, text, source=source, require_known_words=require_known_words)

    target = parsed["target"]
    dict_ev = _dictionary_evidence(brain, parsed) if target else None
    if intent == "where" and target:
        where = dict_ev.get("where", []) if dict_ev else []
        if where:
            coords = ", ".join(f"({x},{y})" for x, y in where)
            return {"intent": "where", "parsed": parsed, "reply": f"I saw {target} at {coords}."}
        return {"intent": "where", "parsed": parsed, "reply": f"I haven't recorded where {target} is yet."}

    if intent in ("about", "action_query") and target:
        bits = []
        if dict_ev:
            bits.append(f"seen {dict_ev['seen']}x")
            if dict_ev["times"] > 0:
                details = ", ".join(
                    f"{k} {v}x" for k, v in sorted(dict_ev["record"].items(), key=lambda kv: -kv[1]) if k != "times"
                )
                act_lbl = dict_ev["action"]
                bits.append(f"tried {act_lbl} {dict_ev['times']}x" + (f" ({details})" if details else ""))
            else:
                bits.append("haven't recorded doing much with it yet")
        gr_ev = _grounding_evidence(brain, english, parsed)
        if gr_ev is not None:
            top = sorted(
                ((abs(v), k, v) for k, v in gr_ev.items() if abs(v) >= 0.25),
                reverse=True,
            )[:3]
            if top:
                bits.append("text-to-outcome guesses: " + ", ".join(f"{k}={v:.2f}" for _, k, v in top))
        if not bits:
            return {"intent": intent, "parsed": parsed, "reply": f"I don't have notes on {target} yet."}
        return {"intent": intent, "parsed": parsed, "reply": f"About {target}: {'; '.join(bits)}."}

    return {
        "intent": "unknown", "parsed": parsed,
        "reply": "Ask me about something in my world (stone, fire, grass, sea, fruit) or give me a claim to check.",
    }


_SENTENCE_SPLIT = re.compile(r"[.!?\n;]+")
_SENTENCE_SPAN = re.compile(r"[^.!?\n;]+(?:[.!?\n;]+|$)")
_BRACKET_NOTE = re.compile(r"\[[^\]]*\]")
_FIRE_PROSE_VERBS = frozenset((
    "burn", "burns", "burning", "burnt", "heat", "heats", "heating",
    "melt", "melts", "melted", "extinguish", "extinguishes", "extinguished",
))
_PROSE_NOUN_MAP = {"charcoal": "coal", "wood": "stick", "woods": "stick", "flame": "fire", "flames": "fire"}


def _active_prose_map(world, brain):
    """Map unambiguous prose terms (charcoal/wood/flame) onto Adam's known world nouns."""
    words_mem = getattr(brain, "words", None)
    main = next((b for b in world.bots if b.is_main), None)
    teacher = world.teacher.get(str(main.id), {}) if main else {}
    known = {w for w in _vocab_tables()[0] if teacher.get(w, {}).get("learned") or (words_mem and words_mem.knows(w))}
    return {k: v for k, v in _PROSE_NOUN_MAP.items() if v in known}


def check_source_text(world, text, source=None, require_known_words=False, allow_english_filler=False):
    """Extract factual outcome claims from an offline passage and check each against Adam's state."""
    cleaned = _BRACKET_NOTE.sub(" ", text or "")
    chunks = [c.strip() for c in _SENTENCE_SPLIT.split(cleaned) if c.strip()]
    results = []
    counts = {"supported": 0, "contradicted": 0, "mixed": 0, "untested": 0}
    for sent in chunks:
        parsed = parse_utterance(sent)
        has_claim = bool(parsed["outcomes"]) and (
            bool(parsed["target"]) or (require_known_words and bool(parsed["unrecognized"]))
        )
        if not has_claim:
            continue
        res = verify_claim(world, sent, source=source, require_known_words=require_known_words,
                           allow_english_filler=allow_english_filler)
        counts[res["verdict"]] += 1
        results.append(res)
    tag = f"[Source: {source}] " if source else ""
    summary = (
        f"{tag}Checked {len(results)} claim(s) from {len(chunks)} sentence(s): "
        f"{counts['supported']} supported, {counts['contradicted']} contradicted, "
        f"{counts['mixed']} mixed, {counts['untested']} untested."
    )
    return {
        "source": source,
        "total_sentences": len(chunks),
        "checked_count": len(results),
        "counts": counts,
        "results": results,
        "summary": summary,
    }


TEST_ACTIONS = ("hit", "eat", "put", "combine")


def dictionary_verdict(brain, target, action, tool, outcome_specs, require_tool_record=False,
                       condition=None, min_negative_trials=8):
    """Evaluate a claim strictly from Adam's own dictionary observations.

    Needs and supported positive events resolve after >= 3 direct trials; refuting a
    binary event (0 hits) requires >= min_negative_trials so stochastic events like
    sparks (~30%) aren't rejected prematurely after 3 misses.
    """
    if condition:
        return None, 0
    ev = _dictionary_evidence(brain, {"target": target, "action": action, "tool": tool},
                              require_tool_record=require_tool_record)
    if not ev or ev["times"] < 3 or not outcome_specs:
        return None, (ev["times"] if ev else 0)
    vals = []
    for name, want_pos in outcome_specs:
        if name in wm.OUTCOMES[:wm.BINARY] and want_pos and ev["record"].get(name, 0) == 0 and ev["times"] < min_negative_trials:
            continue
        s = _outcome_score(name, want_pos, ev["record"])
        if s is not None:
            vals.append(s)
    if not vals:
        return None, ev["times"]
    mean_s = sum(vals) / len(vals)
    if any(s > 0.2 for s in vals) and any(s < -0.2 for s in vals) and abs(mean_s) < 0.25:
        return "mixed", ev["times"]
    if mean_s >= 0.2:
        return "supported", ev["times"]
    if mean_s <= -0.2:
        return "contradicted", ev["times"]
    return "mixed", ev["times"]


def _resolve_prose_action(parsed):
    """Resolve explicit TEST_ACTIONS or infer heat/burn-in-fire -> ('hit', 'fire', item)."""
    act = parsed.get("action")
    tgt = parsed.get("target")
    tool = parsed.get("tool")
    if act is None and "fire" in parsed.get("things", ()) and any(
        t in _FIRE_PROSE_VERBS for t in parsed.get("tokens", ())
    ):
        other = next((t for t in parsed["things"] if t != "fire"), None)
        if other:
            act, tgt, tool = "hit", "fire", other
    if parsed.get("condition") or act not in TEST_ACTIONS or not tgt or not parsed.get("outcome_specs"):
        return None
    if tool == "fire" or (act in ("combine", "put") and not tool):
        return None
    return act, tgt, tool


def extract_experiment_claims(world, text, source=None, require_known_words=True, allow_english_filler=True):
    """Return untested hands-on experiment hypotheses from a readable source passage."""
    _, brain, _ = _brain_context(world)
    if brain is None:
        return []
    active_map = _active_prose_map(world, brain)
    cleaned = _BRACKET_NOTE.sub(" ", text or "")
    hyps = []
    seen = set()
    for m in _SENTENCE_SPAN.finditer(cleaned):
        raw = m.group(0).strip()
        if not raw or "?" in raw:
            continue
        sent = _SENTENCE_SPLIT.sub("", raw).strip()
        if not sent:
            continue
        bridged = re.sub(r"\b[a-z]+\b", lambda mm: active_map.get(mm.group(0), mm.group(0)), sent.lower()) if active_map else sent
        p0 = parse_utterance(bridged)
        resolved = _resolve_prose_action(p0)
        if resolved is None:
            continue
        res = verify_claim(world, bridged, source=source, require_known_words=require_known_words,
                           allow_english_filler=allow_english_filler)
        if res.get("unknown_words"):
            continue
        p = res.get("parsed", {})
        act, tgt, tool = resolved
        cond = p.get("condition")
        verdict, _ = dictionary_verdict(brain, tgt, act, tool, p["outcome_specs"],
                                        require_tool_record=True, condition=cond)
        if verdict is not None:
            continue  # Adam already verified this with his own hands in dictionary
        out_key = tuple(sorted((o, bool(v)) for o, v in p["outcome_specs"]))
        key = (tgt, tool, act, cond, out_key)
        if key in seen:
            continue
        seen.add(key)
        hyps.append({
            "target": tgt,
            "tool": tool,
            "action": act,
            "condition": None,
            "claim": res["claim"],
            "source": source or "book",
            "outcomes": [list(pair) for pair in p["outcome_specs"]],
            "tried": 0,
            "status": "pending",
        })
    return hyps


def meaning_profile(world, word, corpus_path=None, corpus_text=None):
    """Read-only vocabulary depth summary separating grounded meaning from story neighbors."""
    w = (word or "").strip().lower()
    bot, brain, english = _brain_context(world)
    rec = (world.teacher.get(str(bot.id), {}) if bot else {}).get(w, {})
    wm_entry = brain.words.words.get(w, {}) if brain and hasattr(brain, "words") else {}
    dict_entry = brain.dictionary.entries.get(w, {}) if brain and hasattr(brain, "dictionary") else {}

    dict_effects = {}
    for act, counts in dict_entry.get("did", {}).items():
        effs = {k: v for k, v in counts.items() if k != "times" and v > 0}
        dict_effects[act] = {"times": counts.get("times", 0), "effects": effs}

    story_neighbors = []
    if english is not None and w in english.index:
        import numpy as np
        E = english.E / (np.linalg.norm(english.E, axis=1, keepdims=True) + 1e-9)
        near = np.argsort(-(E @ E[english.index[w]]))[1:6]
        story_neighbors = [english.words[j] for j in near if english.words[j] not in ("<unk>", "<s>")]

    from . import crossword
    defs = crossword.extract_definitions([w], corpus_path=corpus_path, corpus_text=corpus_text)
    strength = round(brain.words.strength(w, brain.steps), 2) if brain and w in brain.words.words else 0.0
    return {
        "word": w,
        "teacher_learned": bool(rec.get("learned", False)),
        "correct_uses": int(rec.get("correct", 0)),
        "learn_after": language.LEARN_AFTER,
        "heard": int(wm_entry.get("heard", 0)),
        "said": int(wm_entry.get("used", 0)),
        "strength": strength,
        "world_senses": sorted(wm_entry.get("senses", {}).keys()),
        "dictionary_effects": dict_effects,
        "definition": defs.get(w),
        "story_neighbors": story_neighbors,
        "story_note": "Distributional next-word context neighbors (co-occurring topics, not definitions).",
    }

