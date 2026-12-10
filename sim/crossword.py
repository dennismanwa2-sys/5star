"""Crossword generator, fair-play viewer, SimpleWikipedia clue extractor, and difficulty ladder.

Design rules requested by Dennis:
  1. Strict hidden-key isolation: ``CrosswordView`` exposes only grid geometry,
     currently filled letters, and clues — never the answer key.
  2. Never suppress clever constraint-solving or shortcut discoveries; record
     solve traces and unexpected rescues as reviewable findings.
  3. Escalate difficulty automatically across tiers (5x5 -> 7x7 -> 9x9 -> 11x11)
     as rolling solve rate clears the promotion threshold.
"""
import json
import os
import random
import re

import numpy as np

from . import english as eng_mod

TIERS = {
    1: {"name": "mini_5", "size": 5, "min_len": 3, "max_len": 5, "target_words": 4, "min_freq": 500},
    2: {"name": "standard_7", "size": 7, "min_len": 3, "max_len": 7, "target_words": 6, "min_freq": 200},
    3: {"name": "hard_9", "size": 9, "min_len": 4, "max_len": 9, "target_words": 8, "min_freq": 80},
    4: {"name": "expert_11", "size": 11, "min_len": 4, "max_len": 11, "target_words": 10, "min_freq": 50},
}

_LIST_NOISE = ("such as", "including", "for example", "or other", "and other")
_STOPWORDS = frozenset({
    "the", "and", "that", "this", "for", "with", "from", "into", "are", "was", "were",
    "been", "being", "has", "have", "had", "can", "could", "will", "would", "when",
    "where", "which", "who", "what", "why", "how", "made", "make", "makes", "give",
    "gives", "off", "usually", "often", "type", "kind", "part", "form", "two", "one",
    "not", "but", "they", "their", "its", "more", "most", "very", "also", "some",
    "only", "than", "then", "there", "here", "over", "under", "without", "simple",
    "you", "she", "him", "her", "our", "out", "other", "another", "many", "each",
    "both", "few", "all", "none",
})
_DEF_RE = re.compile(
    r"(?:^|(?<=[.!?]\s)|(?<=\n))(?:(?:a|an|the)\s+)?([a-z]{3,11})\s+(?:is|are)\s+"
    r"(?!called\b|known\b|also\b|located\b|born\b)([^.!?]{12,140}[.!?])",
    re.IGNORECASE,
)


def default_corpus_path():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(root, "data", "english", "SimpleWikipedia.txt")
    return p if os.path.exists(p) else None


def _passes_definition_filter(sent):
    """Shared noise filter rejecting list enumerations, fragments, and disambiguation leads."""
    low = sent.lower().strip()
    if low.count(",") >= 2 or any(noise in low for noise in _LIST_NOISE) or "may refer to" in low:
        return False
    # Reject truncated decimal/initial fragments like 'powered by a 2.' or 'city in the U.'
    # and dangling formula punctuation like ', .' or 'formula .'
    if re.search(r"\b(?:[a-z]|[0-9]+)[.!?]$", low) or re.search(r"(?:[,:;]\s*|\s+)[.!?]$", low):
        return False
    if not re.search(r"\b(?:a|an|the|hot|liquid|solid|gas|force|plant|stone|metal|material|place|tool|energy|burning)\b", low):
        return False
    return bool(re.search(r"\b(?:is|are)\s+(?:a|an|the|any|used|made|one|part|type|kind|chemical|hot|liquid|solid|gas|metal|plant|place|form|important)\b", low))


def _clean_definition_sentence(word, tail):
    """Reject list-like enumerations (e.g. 'fire, flood, or earthquake') in favor of crisp definitions."""
    sent = f"{word} is {tail.strip()}"
    return sent if _passes_definition_filter(sent) else None


def _proper_subject(subject, sentence):
    """Reject named people/places while allowing ordinary sentence capitalization.

    Capitalization alone cannot distinguish Fire from Jena at sentence start.
    Use the original subject plus the definition's entity evidence before masking.
    Ambiguous words (e.g. Heel) may still receive a different, common-noun sense.
    """
    if not subject:
        return True
    if subject.isupper():
        return True
    predicate = re.split(r"\b(?:is|are)\b", sentence, maxsplit=1, flags=re.I)
    if len(predicate) != 2:
        return False
    tail = predicate[1]
    entity = r"\b(?:city|town|village|municipality|parish|province|county|district|capital|surname|given name|family name|actor|actress|politician|singer|footballer|cricketer|biography|spokesman|spokesperson|character|team|doctor|athlete|language|author|writer|poet|fairy|princess|king|queen|movie|film|novel|play|deity|brand|wrestler|ninja|fictional)\b"
    if re.search(entity, tail, re.I):
        return True
    # Nationality plus a person's occupation, or a named geographic location.
    if re.search(r"\b(?:American|British|English|German|French|Scottish|Canadian|Australian)\s+\w+", tail):
        return True
    tail_no_celestial = re.sub(r"\b(?:Earth|Sun|Moon)\b", "", tail)
    if re.search(r"\b[A-Z][A-Za-z]+\b", tail_no_celestial):
        return True
    # Truly lowercase prose subjects (e.g. 'A tree is ...', 'A bed is ...') are
    # not sentence-initial capitalized; once entity and capitalized-tail checks pass, keep them.
    if subject[0].islower():
        return False
    # Sentence-initial capitalization is ambiguous. Keep only explicit generic
    # definitions; abstain on biographies, creative works and taxonomic names.
    generic = r"\b(?:study|substance|material|liquid|solid|gas|metal|mineral|reaction|energy|force|plant|vegetable|fruit|food|animal|organ|body|water|fire|stone|masonry|term|anxiety|electron|chemical|temperature|weather|wind|light|heat|tool|container|device|machine|process|measure|number|shape|sound|color|colour|agreement|text|land|soil|element|compound|mixture|particle|atom|molecule|solution|solvent|fluid|vapor|vapour|vessel|instrument|appliance|vehicle|structure|building|layer|surface|covering|tissue|organism|mammal|bird|fish|reptile|insect|tree|flower|seed|root|stem|leaf|rock|watercourse|stream|pool|lake|landform|area|unit|symbol|sign|expression|sequence|set|collection|group|system|arrangement|component|object|activity|event|situation|condition|trait|feeling|emotion|behavior|behaviour|action|movement|change|method|technique|means|way|serving|digits|digit)\b"
    nominal = re.split(r"\b(?:and|or|but|with|who|that|which|during|because)\b|[,;]", tail, maxsplit=1, flags=re.I)[0]
    adjectives = r'(?:most|common|scientific|physical|chemical|clear|hot|burning|cold|hard|solid|natural|small|large|flat|shallow|thin|dry|white|pure|sweet|important|final|simplest|written|quick|sharp|severe|annual|ceramic|frozen|bright|soft|short|long|onomatopoeic|living|human|electrical|mechanical|domesticated|woody|musical|mathematical|linguistic|transparent|colourless|colorless|invisible|inorganic|organic|basic|simple|round|hollow|flexible|rigid|outer|outside|inner|empty|portable|artificial|broad|narrow)'
    category = generic.removeprefix(r'\b').removesuffix(r'\b')
    prefix = rf'^\s*(?:(?:a|an|the|any)\s+)?(?:{adjectives}\s+)*'
    # The category must be the predicate's head, not an incidental later word
    # (a producer of gas, a tourist place with mild weather, animal rights activist).
    direct = re.search(prefix + category + r'\b', nominal, re.I)
    if (subject.lower() != 'land' and re.search(prefix + r'land\b', nominal, re.I)
            or re.search(prefix + r'number\s+of\b', nominal, re.I)):
        direct = None
    relational = re.search(prefix + rf'(?:type|kind|form|part|piece)\s+of\s+(?:(?:a|an|the)\s+)?(?:{adjectives}\s+)*' + category + r'\b', nominal, re.I)
    functional = re.search(r'^\s*(?:used|made|important)\b', nominal, re.I) and re.search(generic, nominal, re.I)
    return not bool(direct or relational or functional)


_ASCII_ALPHA_TRANS = bytes(c if (65 <= c <= 90 or 97 <= c <= 122) else 32 for c in range(256))


def common_noun_words(snapshot, words):
    """Corpus-wide case evidence; abstain on words used predominantly as names."""
    from collections import Counter

    targets = {w.lower() for w in words if isinstance(w, str) and w.isascii() and w.isalpha() and 3 <= len(w) <= 11}
    if not targets:
        return set()
    counts = Counter()
    n = len(snapshot)
    off = 0
    chunk_size = 16_000_000
    while off < n:
        end = min(n, off + chunk_size)
        if end < n:
            # Back up to a non-ASCII-letter byte so tokens are never split across chunks.
            while end > off and (65 <= snapshot[end - 1] <= 90 or 97 <= snapshot[end - 1] <= 122):
                end -= 1
            if end == off:
                end = min(n, off + chunk_size)
        counts.update(snapshot[off:end].translate(_ASCII_ALPHA_TRANS).split())
        off = end
    targets_b = {w.encode('ascii') for w in targets}
    pair_counts = {}
    for tok, c in counts.items():
        if 3 <= len(tok) <= 11:
            low = tok.lower()
            if low in targets_b:
                pair = pair_counts.setdefault(low, [0, 0])
                pair[0 if tok == low else 1] += c
    return {
        w.decode('ascii') for w, (lower, upper) in pair_counts.items()
        if lower >= 3 and (lower >= upper or (lower >= 20 and lower >= 0.25 * upper))
    }


def article_lead_definitions(snapshot, words):
    """Use only each answer's own article lead, never incidental prose elsewhere."""
    targets = set(words) - _STOPWORDS
    found = {}
    for match in re.finditer(rb'(?m)^([A-Za-z]{3,11})\r?\n([^\r\n]+)', snapshot):
        word = match.group(1).decode('ascii').lower()
        if word not in targets or word in found:
            continue
        lead = match.group(2)[:600].decode('utf-8', errors='ignore')
        lead = re.sub(r'\s*\([^)]*\)', '', lead)
        first = re.match(r'^([^.!?]{12,180}[.!?])', lead)
        if not first:
            continue
        definition = _DEF_RE.match(first.group(1))
        if definition and definition.group(1).lower() == word:
            sentence = _clean_definition_sentence(definition.group(1), definition.group(2))
            if sentence and not _proper_subject(definition.group(1), sentence):
                found[word] = sentence
    return found


def _extract_article_leads(path, targets):
    """Stream exact `Title\\nFirstSentence` matches for small target sets in SimpleWikipedia."""
    found = {}
    need = {w: f"\n{w.capitalize()}\n".encode("ascii") for w in targets if w not in _STOPWORDS}
    tail = b"\n"
    with open(path, "rb") as f:
        while need:
            chunk = f.read(8_000_000)
            if not chunk:
                break
            buf = tail + chunk.replace(b"\r\n", b"\n")
            for w in list(need):
                pos = 0
                while True:
                    idx = buf.find(need[w], pos)
                    if idx == -1:
                        break
                    pos = idx + len(need[w])
                    after = buf[pos:pos + 450].decode("utf-8", errors="ignore")
                    first_line = re.sub(r"\s*\([^)]*\)", "", after.split("\n", 1)[0]).strip()
                    m = re.match(r"^([^.!?]{12,180}[.!?])", first_line)
                    if m:
                        sent = m.group(1).strip()
                        subject = re.match(r"^(?:[Aa]n? |[Tt]he )?([A-Za-z]+)", sent)
                        if (subject and subject.group(1).lower() == w
                                and not _proper_subject(subject.group(1), sent)
                                and _passes_definition_filter(sent)):
                            found[w] = sent
                            del need[w]
                            break
            tail = buf[-512:]
    return found


def extract_definitions(words, corpus_path=None, corpus_text=None, mask_word=False, max_scan_bytes=24_000_000):
    """Extract clean definitional sentences for ``words`` from SimpleWikipedia text or supplied prose.

    Shared helper for both word-meaning inspection (``mask_word=False``) and
    crossword clue generation (``mask_word=True``).
    """
    targets = {w.lower() for w in words if isinstance(w, str) and w.isalpha()}
    found = {}
    if not targets:
        return found

    if corpus_text is not None:
        chunks = [corpus_text]
    else:
        path = corpus_path or default_corpus_path()
        if not path or not os.path.exists(path):
            return found
        if len(targets) <= 12:
            for w, sent in _extract_article_leads(path, targets).items():
                found[w] = re.sub(rf"\b{re.escape(w)}\b", "____", sent, flags=re.IGNORECASE) if mask_word else sent
            if len(found) == len(targets):
                return found
        size = os.path.getsize(path)
        n_slices = min(24, max(1, size // 1_000_000))
        per_slice = max(1, min(size, max_scan_bytes) // n_slices)
        def slices():
            with open(path, "rb") as f:
                for i in range(n_slices):
                    f.seek(int(i * size / n_slices))
                    yield f.read(per_slice).decode("utf-8", errors="ignore")
        chunks = slices()

    for chunk in chunks:
        for m in _DEF_RE.finditer(chunk):
            w = m.group(1).lower()
            if w not in targets or w in found or w in _STOPWORDS:
                continue
            sent = _clean_definition_sentence(m.group(1), m.group(2))
            if sent is not None and _proper_subject(m.group(1), sent):
                continue
            if sent is None:
                continue
            if mask_word:
                sent = re.sub(rf"\b{re.escape(w)}\b", "____", sent, flags=re.IGNORECASE)
            found[w] = sent
            if len(found) == len(targets):
                return found
    return found


def word_clues_from_world(world):
    """Build masked grounded clues from Adam's dictionary and words.json."""
    clues = {}
    if world is None:
        return clues
    adam = next((b for b in world.bots if b.is_main), None)
    brain = getattr(adam, "brain", None) if adam else None
    entries = getattr(getattr(brain, "dictionary", None), "entries", {}) or {}
    for word, e in entries.items():
        if not word.isalpha() or len(word) < 3:
            continue
        notes = []
        for act, d in sorted(e.get("did", {}).items(), key=lambda kv: -kv[1].get("times", 0)):
            effs = [k for k, v in d.items() if k != "times" and v > 0]
            if effs:
                notes.append(f"{act}: {', '.join(effs[:2])}")
        if notes:
            clues[word] = f"(world) ____ — {'; '.join(notes[:2])}"
    return clues


def load_puzzle_pack(path):
    """Load an external crossword JSON pack: list of {'words': [{'word', 'clue'}, ...]}."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class CrosswordView:
    """Strictly fair-play puzzle view: never exposes the hidden answer key."""

    def __init__(self, size, mask, slots, board):
        self.size = size
        self.mask = tuple(tuple(row) for row in mask)
        self.slots = [dict(s) for s in slots]
        self.board = [list(row) for row in board]

    def pattern_for(self, slot):
        r, c, dr, dc = slot["row"], slot["col"], (0 if slot["dir"] == "across" else 1), (1 if slot["dir"] == "across" else 0)
        return "".join(self.board[r + k * dr][c + k * dc] for k in range(slot["length"]))


class CrosswordPuzzle:
    """Holds a generated intersecting puzzle and keeps its solution private from solvers."""

    def __init__(self, size, grid, slots, tier=1, seed=0):
        self.size = size
        self._solution = [list(row) for row in grid]
        self.mask = tuple(tuple("#" if ch == "#" else "." for ch in row) for row in grid)
        self.slots = [dict(s) for s in slots]
        self.tier = tier
        self.seed = seed

    def view(self, board=None):
        """Return a solver-safe CrosswordView with only blanks and any caller-filled letters."""
        blank = [[("#" if ch == "#" else "_") for ch in row] for row in self.mask]
        return CrosswordView(self.size, self.mask, self.slots, board or blank)

    def grade(self, filled_board):
        """Score a candidate board against the hidden solution after solving ends."""
        correct_slots = 0
        details = []
        for s in self.slots:
            dr, dc = (0, 1) if s["dir"] == "across" else (1, 0)
            target = "".join(self._solution[s["row"] + k * dr][s["col"] + k * dc] for k in range(s["length"]))
            guess = "".join(filled_board[s["row"] + k * dr][s["col"] + k * dc] for k in range(s["length"]))
            ok = guess == target
            if ok:
                correct_slots += 1
            details.append({"id": s["id"], "dir": s["dir"], "clue": s["clue"], "guess": guess, "target": target, "ok": ok})
        return {
            "tier": self.tier,
            "seed": self.seed,
            "slots_total": len(self.slots),
            "slots_correct": correct_slots,
            "solved": correct_slots == len(self.slots) and len(self.slots) > 0,
            "accuracy": round(correct_slots / max(1, len(self.slots)), 3),
            "details": details,
        }


def _can_place(grid, word, r, c, dr, dc, require_cross):
    n = len(grid)
    end_r, end_c = r + (len(word) - 1) * dr, c + (len(word) - 1) * dc
    if not (0 <= r < n and 0 <= c < n and 0 <= end_r < n and 0 <= end_c < n):
        return False
    # Ensure cell before start and after end are empty/out of bounds so words do not fuse.
    br, bc = r - dr, c - dc
    ar, ac = end_r + dr, end_c + dc
    if (0 <= br < n and 0 <= bc < n and grid[br][bc] != "#") or (0 <= ar < n and 0 <= ac < n and grid[ar][ac] != "#"):
        return False
    crosses = 0
    pr, pc = dc, dr  # perpendicular unit vector
    for k, ch in enumerate(word):
        rr, cc = r + k * dr, c + k * dc
        cur = grid[rr][cc]
        if cur != "#":
            if cur != ch:
                return False
            crosses += 1
        else:
            for s in (-1, 1):
                nr, nc = rr + s * pr, cc + s * pc
                if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] != "#":
                    return False
    return crosses > 0 if require_cross else True


def generate_crossword(clue_bank, tier=1, seed=0):
    """Pack a genuine intersecting crossword grid from ``{word: clue}`` entries."""
    cfg = TIERS.get(tier, TIERS[1])
    size = cfg["size"]
    rng = random.Random(seed)
    pool = [
        (w.lower(), clue)
        for w, clue in clue_bank.items()
        if w.isalpha() and cfg["min_len"] <= len(w) <= min(size, cfg["max_len"])
    ]
    rng.shuffle(pool)
    grid = [["#"] * size for _ in range(size)]
    placed = []
    if not pool:
        return CrosswordPuzzle(size, grid, placed, tier=tier, seed=seed)

    first_w, first_clue = max(pool[:min(12, len(pool))], key=lambda wc: len(wc[0]))
    pool.remove((first_w, first_clue))
    r0, c0 = size // 2, (size - len(first_w)) // 2
    for k, ch in enumerate(first_w):
        grid[r0][c0 + k] = ch
    placed.append({"id": 1, "dir": "across", "row": r0, "col": c0, "length": len(first_w), "clue": first_clue})

    slot_id = 2
    for w, clue in pool:
        if len(placed) >= cfg["target_words"]:
            break
        opts = []
        for s in placed:
            d = "down" if s["dir"] == "across" else "across"
            dr, dc = (1, 0) if d == "down" else (0, 1)
            sdr, sdc = (0, 1) if s["dir"] == "across" else (1, 0)
            for si in range(s["length"]):
                sr, sc = s["row"] + si * sdr, s["col"] + si * sdc
                letter = grid[sr][sc]
                for wi, wch in enumerate(w):
                    if wch == letter:
                        rr, cc = sr - wi * dr, sc - wi * dc
                        if _can_place(grid, w, rr, cc, dr, dc, require_cross=True):
                            opts.append((d, rr, cc, dr, dc))
        if not opts:
            continue
        d, rr, cc, dr, dc = rng.choice(opts)
        for k, ch in enumerate(w):
            grid[rr + k * dr][cc + k * dc] = ch
        placed.append({"id": slot_id, "dir": d, "row": rr, "col": cc, "length": len(w), "clue": clue})
        slot_id += 1
    return CrosswordPuzzle(size, grid, placed, tier=tier, seed=seed)


def _clue_query_tokens(clue, english_model):
    """Shared non-stopword content query (last CONTEXT tokens, no trailing period)."""
    raw = eng_mod.tokenize(str(clue).replace("____", " "))
    toks = [t for t in raw if t in english_model.index and t != "." and len(t) >= 3 and t not in _STOPWORDS]
    if not toks:
        toks = [t for t in raw if t in english_model.index and t != "."]
    return toks[-eng_mod.CONTEXT:]


def clue_ranker_features(model, clue_ids, pool_ids, targets_mat=None):
    """Seven public, label-free signals for a shared learned clue ranker.

    No clue/answer lookup is stored. Frozen English parameters provide semantic
    and language features; fitting the seven shared coefficients is separate.
    """
    pool = np.asarray(pool_ids, dtype=np.int64)
    if not len(pool):
        return np.empty((0, 7), dtype=np.float64)
    ids = np.asarray(clue_ids, dtype=np.int64)
    vectors = model.concept_targets() if targets_mat is None else targets_mat
    width = model.E.shape[1]
    e, output = vectors[:, :width], vectors[:, width:]
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    output = output / (np.linalg.norm(output, axis=1, keepdims=True) + 1e-9)
    seen = np.maximum(model.seen.astype(np.float64), 1.)
    idf = np.maximum(np.log((seen.max() + 10.) / (seen[ids] + 10.)), .05)

    def cosine(space, selected, weights=None):
        if not len(selected):
            return np.zeros(len(pool))
        query = (space[selected].mean(axis=0) if weights is None else
                 (space[selected] * weights[:, None]).sum(axis=0) / weights.sum())
        query /= np.linalg.norm(query) + 1e-9
        return space[pool] @ query

    context = np.full((1, eng_mod.CONTEXT), model.index[eng_mod.BOS], dtype=np.int64)
    if len(ids):
        context[0, -min(len(ids), eng_mod.CONTEXT):] = ids[-eng_mod.CONTEXT:]
    probabilities = model._forward(context)[2][0, pool]
    maximum = ((e[pool] @ e[ids].T).max(axis=1) if len(ids) else np.zeros(len(pool)))
    return np.stack((cosine(e, ids), cosine(e, ids, idf), cosine(e, ids[:3]), maximum,
                     cosine(output, ids, idf), np.log(probabilities + 1e-9) / 10.,
                     np.log1p(model.seen[pool]) / 10.), axis=1).astype(np.float64)


def clue_bridge_components(model, clue_ids, pool_ids):
    """Separate (forward, backward) frozen-LM bridge associations; no answer list at inference."""
    model.validate_clue_bridge()
    if getattr(model, 'clue_bridge_centers', None) is None:
        raise ValueError("Clue bridge centers are not initialized")
    if len(clue_ids) == 0 or len(pool_ids) == 0:
        return np.zeros((len(pool_ids), 2), dtype=np.float64)
    clue_arr = np.asarray(clue_ids, dtype=np.int64)
    pool_arr = np.asarray(pool_ids, dtype=np.int64)
    hc, oc = model.clue_bridge_centers
    ids = np.concatenate((clue_arr, pool_arr)).tolist()
    hidden = model.clue_hidden_vectors(ids) - hc
    output = model.W2.T[ids] - oc
    hidden /= np.linalg.norm(hidden, axis=1, keepdims=True) + 1e-9
    output /= np.linalg.norm(output, axis=1, keepdims=True) + 1e-9
    n = len(clue_arr)
    idf = np.maximum(np.log((model.seen.max() + 10) / (model.seen[clue_arr] + 10)), .05)
    idf /= idf.sum()
    forward = hidden[n:] @ (output[:n] * idf[:, None]).sum(0)
    backward = output[n:] @ (hidden[:n] * idf[:, None]).sum(0)
    return np.column_stack((forward, backward)).astype(np.float64)


def clue_bridge_scores(model, clue_ids, pool_ids):
    """Bidirectional frozen-LM association; no definition/answer list at inference."""
    model.validate_clue_bridge()
    if getattr(model, 'clue_bridge_centers', None) is None:
        raise ValueError("Clue bridge centers are not initialized")
    if len(clue_ids) == 0 or len(pool_ids) == 0:
        return np.zeros(len(pool_ids), dtype=np.float64)
    return clue_bridge_components(model, clue_ids, pool_ids).sum(axis=1)


def _clue_blank_tokens(clue):
    """Tokenize a clue while preserving ``____`` markers, articles, copulas, and word order."""
    return [
        token
        for part in re.split(r"(____)", str(clue))
        for token in (["____"] if part == "____" else eng_mod.tokenize(part))
    ]


def clue_cloze_prefix_scores(model, clue, cand_ids):
    """Frozen-LM prefix conditional log-prob log P(w | prefix) in nats when prefix is non-empty."""
    cids = np.asarray(cand_ids, dtype=np.int64)
    if len(cids) == 0 or "____" not in str(clue) or getattr(model, "tokens", 0) <= 0:
        return np.zeros(len(cids), dtype=np.float64)
    blank_tokens = _clue_blank_tokens(clue)
    blank_indices = [i for i, t in enumerate(blank_tokens) if t == "____"]
    if not blank_indices or blank_indices[0] == 0:
        return np.zeros(len(cids), dtype=np.float64)
    bos = model.index[eng_mod.BOS]
    prefix_tokens = blank_tokens[:blank_indices[0]][-eng_mod.CONTEXT:]
    prefix_ids = [bos] * (eng_mod.CONTEXT - len(prefix_tokens)) + list(model.ids(prefix_tokens))
    _, _, p_pre = model._forward(np.asarray([prefix_ids], dtype=np.int64))
    return np.log(p_pre[0, cids] + 1e-9).astype(np.float64)


def clue_cloze_scores(model, clue, cand_ids):
    """Frozen-LM generative cloze (post-blank, prefix) log-likelihoods in nats."""
    cids = np.asarray(cand_ids, dtype=np.int64)
    n = len(cids)
    if n == 0 or "____" not in str(clue) or getattr(model, "tokens", 0) <= 0:
        return np.zeros((n, 2), dtype=np.float64)
    blank_tokens = _clue_blank_tokens(clue)
    blank_indices = [i for i, t in enumerate(blank_tokens) if t == "____"]
    if not blank_indices:
        return np.zeros((n, 2), dtype=np.float64)
    bos = model.index[eng_mod.BOS]
    unk = model.index[eng_mod.UNK]
    out = np.zeros((n, 2), dtype=np.float64)
    post_idx = [
        i for i, t in enumerate(blank_tokens)
        if t != "____"
        and any(0 < i - bidx <= eng_mod.CONTEXT for bidx in blank_indices)
        and model.index.get(t, unk) > 1
    ]
    if post_idx:
        k_win = len(post_idx)
        base_ids = np.array(
            [0 if t == "____" else model.index.get(t, unk) for t in blank_tokens],
            dtype=np.int64,
        )
        tgt_arr = base_ids[post_idx]
        batch_ctx = np.empty((n * k_win, eng_mod.CONTEXT), dtype=np.int64)
        bos_pad = np.full(eng_mod.CONTEXT, bos, dtype=np.int64)
        for idx_c, cid in enumerate(cids):
            seq = base_ids.copy()
            seq[blank_indices] = cid
            padded = np.concatenate((bos_pad, seq))
            for j, pi in enumerate(post_idx):
                batch_ctx[idx_c * k_win + j] = padded[pi:pi + eng_mod.CONTEXT]
        post_lls = np.empty(n, dtype=np.float64)
        chunk_cands = 64
        for start in range(0, n, chunk_cands):
            end = min(n, start + chunk_cands)
            _, _, probs = model._forward(batch_ctx[start * k_win:end * k_win])
            probs_3d = probs.reshape(end - start, k_win, -1)
            picked = probs_3d[:, np.arange(k_win), tgt_arr]
            post_lls[start:end] = np.log(picked + 1e-9).mean(axis=1)
        out[:, 0] = post_lls
    if blank_indices[0] > 0:
        out[:, 1] = clue_cloze_prefix_scores(model, clue, cids)
    return out


def _zscore_columns(mat):
    """Standardize each feature column across the full unfiltered slot-length candidate pool."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape[0] == 0:
        return arr
    mu = arr.mean(axis=0, keepdims=True)
    sd = arr.std(axis=0, keepdims=True)
    return np.where(sd > 1e-9, (arr - mu) / (sd + 1e-9), 0.0)


def _lm_syntactic_priors(model):
    """Cached LM syntactic priors (P(is/are|w) and P(w|a/an/the)), pure in-memory forward pass."""
    v = len(model.words)
    if v == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z, z
    key = (
        v,
        int(getattr(model, "tokens", 0)),
        int(getattr(model, "step", 0)),
        float(model.E[0, 0]) if model.E.size else 0.0,
        float(model.W2[0, 0]) if model.W2.size else 0.0,
    )
    cached = getattr(model, "_pos_prior_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    bos = model.index.get(eng_mod.BOS, 0)
    is_id = model.index.get("is")
    are_id = model.index.get("are")
    logp_is = np.zeros(v, dtype=np.float64)
    logp_are = np.zeros(v, dtype=np.float64)
    if is_id is not None or are_id is not None:
        for s in range(0, v, 512):
            e = min(v, s + 512)
            ctx = np.full((e - s, eng_mod.CONTEXT), bos, dtype=np.int64)
            ctx[:, -1] = np.arange(s, e, dtype=np.int64)
            _, _, probs = model._forward(ctx)
            if is_id is not None:
                logp_is[s:e] = np.log(probs[:, is_id] + 1e-9)
            if are_id is not None:
                logp_are[s:e] = np.log(probs[:, are_id] + 1e-9)

    def _after(tok):
        tid = model.index.get(tok)
        if tid is None:
            return np.zeros(v, dtype=np.float64)
        ctx = np.full((1, eng_mod.CONTEXT), bos, dtype=np.int64)
        ctx[0, -1] = tid
        _, _, p_next = model._forward(ctx)
        return np.log(p_next[0] + 1e-9)

    logp_a = _after("a")
    logp_an = _after("an")
    logp_the = _after("the")
    if "a" in model.index and "an" in model.index:
        logp_sing = np.maximum(logp_a, logp_an) + 0.5 * logp_the
    elif "a" in model.index:
        logp_sing = logp_a + 0.5 * logp_the
    elif "an" in model.index:
        logp_sing = logp_an + 0.5 * logp_the
    else:
        logp_sing = logp_the.copy()
    val = (logp_is, logp_are, logp_sing, logp_the)
    model._pos_prior_cache = (key, val)
    return val


def _distributional_clue_features(model, clue_arr, pool_arr):
    """6 compact distributional features (Dirichlet QL fwd/rev + SVD-CSLS) from persisted NPZ arrays."""
    n_pool = len(pool_arr)
    zeros = np.zeros((n_pool, 6), dtype=np.float64)
    if n_pool == 0 or len(clue_arr) == 0 or getattr(model, "dist_cooc_idx", None) is None:
        return zeros
    row_sum = np.asarray(model.dist_row_sum, dtype=np.float64)
    tot_w = float(row_sum.sum())
    if tot_w <= 0.0:
        return zeros
    bg_prob = np.maximum(row_sum / tot_w, 1e-12)
    rows_idx = model.dist_cooc_idx[pool_arr]
    rows_val = model.dist_cooc_val[pool_arr].astype(np.float64, copy=False)
    n_clue = len(clue_arr)
    counts = np.zeros((n_pool, n_clue), dtype=np.float64)
    for j, cid in enumerate(clue_arr):
        hit = rows_idx == int(cid)
        if hit.any():
            counts[:, j] = (rows_val * hit).sum(axis=1)

    idf = np.maximum(np.log((tot_w + 10.0) / (row_sum[clue_arr] + 10.0)), 0.1)
    pos = np.array([1.5 / (1.0 + 0.20 * i) for i in range(n_clue)], dtype=np.float64)
    wt = idf * pos
    wt /= wt.sum() + 1e-9

    p_bg_c = bg_prob[None, clue_arr]
    r_pool = row_sum[pool_arr, None]
    ll_fwd_2k = np.log((counts + 2000.0 * p_bg_c) / (r_pool + 2000.0)) - np.log(p_bg_c)
    ll_fwd_200 = np.log((counts + 200.0 * p_bg_c) / (r_pool + 200.0)) - np.log(p_bg_c)
    ql_fwd_2k = ll_fwd_2k @ wt
    ql_fwd_200 = ll_fwd_200 @ wt
    ql_fwd_max = (ll_fwd_2k * idf[None, :]).max(axis=1)

    p_bg_p = bg_prob[pool_arr, None]
    r_clue = row_sum[None, clue_arr]
    ll_rev_2k = np.log((counts + 2000.0 * p_bg_p) / (r_clue + 2000.0)) - np.log(p_bg_p)
    ql_rev_2k = ll_rev_2k @ wt
    ql_rev_max = (ll_rev_2k * idf[None, :]).max(axis=1)

    u_mat = np.asarray(model.dist_U, dtype=np.float64)
    hub = np.asarray(model.dist_hub, dtype=np.float64)
    q_u = (u_mat[clue_arr] * wt[:, None]).sum(0)
    q_u /= np.linalg.norm(q_u) + 1e-9
    svd_csls = 2.0 * (u_mat[pool_arr] @ q_u) - hub[pool_arr]
    return np.column_stack((ql_fwd_2k, ql_fwd_200, ql_fwd_max, ql_rev_2k, ql_rev_max, svd_csls))


def clue_bridge_joint_features(model, clue_ids, pool_ids, targets_mat=None, projections=None, clue_text=""):
    """Standardized 23-feature bridge matrix over the full unfiltered slot-length candidate pool.

    Features:
      - 3 unprojected position-weighted IDF-mean associations (E@E, H@O, O@H)
      - 3 max-token associations (max E@E, max H@O, max O@H)
      - 1 frequency prior (log1p(seen) / 10)
      - 3 residual-InfoNCE projected mean associations (E->E, O->H, H->O)
      - 3 residual-InfoNCE projected max-token associations (pm E, pm H->O, pm O->H)
      - 2 concept-head associations (concept_U mean and max-token; falls back to concept_targets)
      - 2 LM syntactic frame priors (verb agreement is/are, determiner agreement a/an/the)
      - 6 compact distributional features (Dirichlet QL fwd/rev + 256-dim PPMI-SVD CSLS)
    Every column is z-scored over the full unfiltered length-L universe before crossing filters.
    """
    model.validate_clue_bridge()
    model.validate_distributional()
    if getattr(model, 'clue_bridge_centers', None) is None:
        raise ValueError("Clue bridge centers are not initialized")
    pool_arr = np.asarray(pool_ids, dtype=np.int64)
    n_pool = len(pool_arr)
    if n_pool == 0:
        return np.empty((0, eng_mod.CLUE_BRIDGE_WEIGHT_DIM), dtype=np.float64)
    clue_arr = np.asarray(clue_ids, dtype=np.int64)
    log_seen = np.log1p(model.seen[pool_arr].astype(np.float64)) / 10.0
    logp_is, logp_are, logp_sing, logp_the = _lm_syntactic_priors(model)
    is_plural = bool(re.search(r"____\s+are\b", clue_text or "", re.I))
    pos_verb = logp_are[pool_arr] if is_plural else logp_is[pool_arr]
    pos_det = logp_the[pool_arr] if is_plural else logp_sing[pool_arr]
    if len(clue_arr) == 0:
        zeros = np.zeros((n_pool, eng_mod.CLUE_BRIDGE_WEIGHT_DIM), dtype=np.float64)
        zeros[:, 6] = log_seen
        zeros[:, 15] = pos_verb
        zeros[:, 16] = pos_det
        return _zscore_columns(zeros)

    if projections is not None:
        e_center, proj_e, proj_ho, proj_oh = projections
    else:
        e_center = getattr(model, 'clue_bridge_e_center', None)
        proj_e = getattr(model, 'clue_bridge_proj_e', None)
        proj_ho = getattr(model, 'clue_bridge_proj_ho', None)
        proj_oh = getattr(model, 'clue_bridge_proj_oh', None)
        if any(x is None for x in (e_center, proj_e, proj_ho, proj_oh)):
            raise ValueError("Clue bridge projections are not initialized")

    hc, oc = np.asarray(model.clue_bridge_centers, dtype=np.float64)
    ec = np.asarray(e_center, dtype=np.float64)
    ids = np.concatenate((clue_arr, pool_arr)).tolist()
    hidden = model.clue_hidden_vectors(ids).astype(np.float64) - hc
    output = model.W2.T[ids].astype(np.float64) - oc
    emb = model.E[ids].astype(np.float64) - ec
    hidden /= np.linalg.norm(hidden, axis=1, keepdims=True) + 1e-9
    output /= np.linalg.norm(output, axis=1, keepdims=True) + 1e-9
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9

    n = len(clue_arr)
    seen = np.maximum(model.seen.astype(np.float64), 1.0)
    idf = np.maximum(np.log((seen.max() + 10.0) / (seen[clue_arr] + 10.0)), 0.05)
    pos = np.array([1.5 / (1.0 + 0.20 * i) for i in range(n)], dtype=np.float64)
    wt = idf * pos
    wt /= wt.sum() + 1e-9

    q_o = (output[:n] * wt[:, None]).sum(0)
    q_h = (hidden[:n] * wt[:, None]).sum(0)
    q_e = (emb[:n] * wt[:, None]).sum(0)
    q_o_u = q_o / (np.linalg.norm(q_o) + 1e-9)
    q_h_u = q_h / (np.linalg.norm(q_h) + 1e-9)
    q_e_u = q_e / (np.linalg.norm(q_e) + 1e-9)

    h_pool, o_pool, e_pool = hidden[n:], output[n:], emb[n:]
    u_e = e_pool @ q_e_u
    u_ho = h_pool @ q_o_u
    u_oh = o_pool @ q_h_u
    max_e = (e_pool @ emb[:n].T).max(axis=1)
    max_ho = (h_pool @ output[:n].T).max(axis=1)
    max_oh = (o_pool @ hidden[:n].T).max(axis=1)

    m_e = np.asarray(proj_e, dtype=np.float64)
    m_ho = np.asarray(proj_ho, dtype=np.float64)
    m_oh = np.asarray(proj_oh, dtype=np.float64)
    s_e = e_pool @ (q_e_u @ m_e)
    s_ho = h_pool @ (q_o_u @ m_ho)
    s_oh = o_pool @ (q_h_u @ m_oh)
    pm_e = (e_pool @ (emb[:n] @ m_e).T).max(axis=1)
    pm_ho = (h_pool @ (output[:n] @ m_ho).T).max(axis=1)
    pm_oh = (o_pool @ (hidden[:n] @ m_oh).T).max(axis=1)

    v_mat = (model.concept_targets() if targets_mat is None else targets_mat).astype(np.float64, copy=False)
    u_raw = getattr(model, 'concept_U', None)
    u_mat = u_raw.astype(np.float64, copy=False) if (u_raw is not None and u_raw.shape == v_mat.shape) else v_mat
    u_c = u_mat[clue_arr]
    q_u = (u_c * wt[:, None]).sum(0)
    q_u /= np.linalg.norm(q_u) + 1e-9
    u_cn = u_c / (np.linalg.norm(u_c, axis=1, keepdims=True) + 1e-9)
    v_pool = v_mat[pool_arr]
    s_cu = v_pool @ q_u
    max_cu = (v_pool @ u_cn.T).max(axis=1)

    dist_feats = _distributional_clue_features(model, clue_arr, pool_arr)

    return _zscore_columns(np.column_stack((
        u_e, u_ho, u_oh, max_e, max_ho, max_oh, log_seen,
        s_e, s_ho, s_oh, pm_e, pm_ho, pm_oh, s_cu, max_cu,
        pos_verb, pos_det, dist_feats,
    )))

def _rank_candidates(slot, pattern, english_model, world_words, E_norm=None, W2_norm=None, top_n=40, concept_V=None):
    """Score vocab words matching `pattern` using clue-concept + semantic + generative window scoring."""
    pat_re = re.compile("^" + pattern.replace("_", "[a-z]") + "$")
    prefix = slot["clue"].split("____")[0].strip() if "____" in slot["clue"] else ""
    prefix_content = [t for t in eng_mod.tokenize(prefix) if t not in ("a", "an", "the", ".")]
    trained = getattr(english_model, "tokens", 0) >= 50_000
    raw_clue = eng_mod.tokenize(slot["clue"])
    clue_toks = [
        t for t in raw_clue
        if t in english_model.index and len(t) >= 3 and t not in _STOPWORDS and t != "."
        and (not trained or english_model.knows(t, 5))
    ]
    clue_ids = [english_model.index[t] for t in clue_toks if english_model.index[t] > 1]
    calibration = getattr(english_model, 'clue_ranker_weights', None)
    if calibration is not None:
        calibration = np.asarray(calibration, dtype=np.float64)
        if calibration.shape != (7,) or not np.isfinite(calibration).all():
            raise ValueError('Invalid shared clue-ranker coefficients')
        bridge = getattr(english_model, 'clue_bridge_centers', None) is not None
        pool = [(i, w) for i, w in enumerate(english_model.words) if i > 1
                and len(w) == slot['length'] and w.isalpha() and (bridge or pat_re.match(w))
                and w not in _STOPWORDS and w not in set(raw_clue)
                and (not trained or english_model.knows(w, 50) or w in world_words)]
        if not pool:
            return []
        pool_ids = [i for i, _ in pool]
        if bridge:
            english_model.validate_clue_bridge()
            b_weights = getattr(english_model, 'clue_bridge_weights', None)
            if b_weights is not None:
                joint = clue_bridge_joint_features(
                    english_model, clue_ids, pool_ids, targets_mat=concept_V, clue_text=slot["clue"]
                )
                logits = joint @ np.asarray(b_weights, dtype=np.float64)
            else:
                features = clue_ranker_features(english_model, clue_ids, pool_ids, concept_V)
                association = clue_bridge_scores(english_model, clue_ids, pool_ids)
                logits = features @ calibration + association
            # Calibrated log-probabilities over the full unfiltered length-L universe
            # BEFORE applying pat_re.match(w), preserving cross-slot confidence for A*.
            shifted = logits - logits.max()
            scores = shifted - np.log(np.exp(shifted).sum())
        else:
            features = clue_ranker_features(english_model, clue_ids, pool_ids, concept_V)
            scores = features @ calibration
        return sorted(((float(score), w) for score, (_, w) in zip(scores, pool)
                       if pat_re.match(w)), reverse=True)[:top_n]
    query_toks = _clue_query_tokens(slot["clue"], english_model)
    has_concept_head = getattr(english_model, "concept_U", None) is not None

    next_scores = {}
    if getattr(english_model, "tokens", 0) > 0:
        if prefix_content:
            for w, prob in english_model.next_words(prefix, k=min(len(english_model.words), 400)):
                next_scores[w] = max(next_scores.get(w, 0.0), prob)
        if query_toks and not has_concept_head:
            for w, prob in english_model.next_words(" ".join(query_toks), k=min(len(english_model.words), 600)):
                next_scores[w] = max(next_scores.get(w, 0.0), prob)

    clue_all = set(raw_clue)
    pool = []
    for idx, w in enumerate(english_model.words[2:], start=2):
        if len(w) != slot["length"] or not w.isalpha() or not pat_re.match(w) or w in _STOPWORDS or w in clue_all:
            continue
        if trained and not english_model.knows(w, 50) and w not in world_words:
            continue
        pool.append((idx, w))
    if not pool:
        return []

    pool_ids = np.array([idx for idx, _ in pool], dtype=np.int64)
    if clue_ids and hasattr(english_model, "score_clue_concepts"):
        sem_scores = english_model.score_clue_concepts(clue_ids, pool_ids, targets_mat=concept_V)
    else:
        if E_norm is None:
            E = english_model.E
            E_norm = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        vecs_e = [E_norm[i] for i in clue_ids]
        if vecs_e:
            mean_e = np.mean(vecs_e, axis=0)
            mean_e = mean_e / max(float(np.linalg.norm(mean_e)), 1e-9)
            sem_scores = E_norm[pool_ids] @ mean_e
        else:
            sem_scores = np.zeros(len(pool), dtype=np.float32)

    seen_arr = np.maximum(english_model.seen[pool_ids].astype(np.float32), np.float32(1.0)) if trained else None
    cands = []
    for pos, (idx, w) in enumerate(pool):
        prob = next_scores.get(w, 0.0)
        score = float(sem_scores[pos])
        if prob > 0:
            score += float(2.5 * np.log1p(20.0 * prob))
        if seen_arr is not None:
            score += float(0.15 * np.log1p(seen_arr[pos]))
        if w in world_words:
            score += 0.35
        cands.append((score, w))
    cands.sort(reverse=True)
    shortlisted = cands[:top_n]
    # Generative Bayes re-ranker: P(nearby content tokens in CONTEXT window | blank=w), z-scored across shortlist
    if "____" in slot["clue"] and getattr(english_model, "tokens", 0) > 0 and len(shortlisted) > 1:
        # Preserve every mask: the ordinary tokenizer drops underscores.
        blank_tokens = [token for part in re.split(r'(____)', slot['clue'])
                        for token in (['____'] if part == '____' else eng_mod.tokenize(part))]
        blank_indices = [i for i, t in enumerate(blank_tokens) if t == '____']
        win_idx = [
            i for i, t in enumerate(blank_tokens)
            if any(0 < i - bidx <= eng_mod.CONTEXT for bidx in blank_indices) and t in english_model.index
            and t not in _STOPWORDS and t != "." and len(t) >= 3
        ]
        if win_idx:
            bos = english_model.index[eng_mod.BOS]
            lls, batch_ctx, batch_tgt = [], [], []
            sub = shortlisted[:30]
            for _, w in sub:
                ftoks = [w if t == '____' else t for t in blank_tokens]
                ids = english_model.ids(ftoks)
                ctx, tgt = english_model.windows(ids, bos)
                batch_ctx.append(ctx[win_idx])
                batch_tgt.append(tgt[win_idx])
            all_ctx = np.concatenate(batch_ctx, axis=0)
            _, _, all_p = english_model._forward(all_ctx)
            k_win = len(win_idx)
            for idx_w in range(len(sub)):
                sl = slice(idx_w * k_win, (idx_w + 1) * k_win)
                lls.append(float(np.log(all_p[sl][np.arange(k_win), batch_tgt[idx_w]] + 1e-9).mean()))
            mu = float(np.mean(lls))
            sd = float(np.std(lls)) + 1e-6
            bayes_w = 0.50 if has_concept_head else 0.25
            reranked = [
                (sub[idx_w][0] + bayes_w * (lls[idx_w] - mu) / sd, sub[idx_w][1])
                for idx_w in range(len(sub))
            ]
            reranked.sort(reverse=True)
            return reranked + shortlisted[30:]
    return shortlisted


def solve_crossword(view, english_model, world=None):
    """Fair-play best-first search with fixed clue scores and crossing propagation.

    Scores are computed once per slot, so the objective cannot change with the
    order of crossing assignments. An admissible score bound prioritizes all
    branches; one depth-first root choice cannot consume the entire budget.
    """
    import heapq
    import itertools

    world_words = set()
    if world is not None:
        adam = next((b for b in world.bots if b.is_main), None)
        brain = getattr(adam, 'brain', None) if adam else None
        if brain is not None:
            world_words = set(brain.words.words) | set(brain.dictionary.entries)
    concept_v = english_model.concept_targets() if hasattr(english_model, 'concept_targets') else None
    e_norm = None
    if concept_v is None:
        e = english_model.E
        e_norm = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    slots = view.slots
    cells = []
    domains = []
    for slot in slots:
        dr, dc = (0, 1) if slot['dir'] == 'across' else (1, 0)
        cells.append([(slot['row'] + k * dr, slot['col'] + k * dc) for k in range(slot['length'])])
        pattern = view.pattern_for(slot)
        ranked = _rank_candidates(slot, pattern, english_model, world_words,
                                  E_norm=e_norm, concept_V=concept_v, top_n=120)
        unique = {}
        for score, word in ranked:
            if len(word) == len(pattern) and all(a == '_' or a == b for a, b in zip(pattern, word)):
                unique[word] = max(float(score), unique.get(word, float('-inf')))
        domains.append(tuple(sorted(((s, w) for w, s in unique.items()), reverse=True)))
    crossings = [[] for _ in slots]
    for i in range(len(slots)):
        for j in range(i):
            lookup = {cell: k for k, cell in enumerate(cells[j])}
            for k, cell in enumerate(cells[i]):
                if cell in lookup:
                    q = lookup[cell]
                    crossings[i].append((j, k, q))
                    crossings[j].append((i, q, k))

    def propagate(current):
        current = list(current)
        changed = True
        while changed:
            changed = False
            if any(not d for d in current):
                return None
            for i in range(len(slots)):
                for j, a, b in crossings[i]:
                    support = {word[b] for _, word in current[j]}
                    kept = tuple((s, w) for s, w in current[i] if w[a] in support)
                    if len(kept) != len(current[i]):
                        current[i] = kept
                        changed = True
                        if not kept:
                            return None
        return tuple(current)

    def board_for(assigned):
        board = [list(row) for row in view.board]
        for i, (_, word) in assigned.items():
            for (r, c), ch in zip(cells[i], word):
                board[r][c] = ch
        return board

    def bound(current, assigned):
        return sum(assigned[i][0] if i in assigned else current[i][0][0] for i in range(len(slots)))

    sequence = itertools.count()
    queue = []
    initial = propagate(tuple(domains))
    if initial is not None:
        heapq.heappush(queue, (-bound(initial, {}), 0, next(sequence), initial, {}, set(), []))
    best = None
    best_score = float('-inf')
    partial = {}
    partial_score = float('-inf')
    nodes = backtracks = 0
    best_rescues = []
    while queue and nodes < 4000:
        negative_bound, _, _, current, assigned, used, rescues = heapq.heappop(queue)
        if -negative_bound <= best_score:
            break
        nodes += 1
        score = sum(s for s, _ in assigned.values())
        if (len(assigned), score) > (len(partial), partial_score):
            partial, partial_score = assigned, score
        if len(assigned) == len(slots):
            best, best_score, best_rescues = assigned, score, rescues
            continue
        remaining = [i for i in range(len(slots)) if i not in assigned]
        i = min(remaining, key=lambda n: (len(current[n]),
                    -(current[n][0][0] - current[n][1][0] if len(current[n]) > 1 else 1.0)))
        for s, word in current[i]:
            if word in used:
                continue
            chosen = {**assigned, i: (s, word)}
            next_used = used | {word}
            child = [((s, word),) if j == i else d if j in assigned else
                     tuple((cs, cw) for cs, cw in d if cw not in next_used)
                     for j, d in enumerate(current)]
            child = propagate(child)
            if child is None:
                backtracks += 1
                continue
            child_rescues = rescues
            pattern = CrosswordView(view.size, view.mask, slots, board_for(assigned)).pattern_for(slots[i])
            if pattern.count('_') < len(pattern) and len(current[i]) <= 2:
                child_rescues = rescues + [{'slot': slots[i]['id'], 'pattern': pattern,
                                           'top': current[i][0][1], 'chosen': word}]
            heapq.heappush(queue, (-bound(child, chosen), -len(chosen), next(sequence), child, chosen, next_used, child_rescues))
    if best is not None:
        board = board_for(best)
    else:
        # Preserve honest partial guesses when no complete domain assignment exists.
        board = board_for(partial)
        used = {word for _, word in partial.values()}
        for i, slot in enumerate(slots):
            if i in partial:
                continue
            pattern = CrosswordView(view.size, view.mask, slots, board).pattern_for(slot)
            for _, word in domains[i]:
                if word not in used and all(a == '_' or a == b for a, b in zip(pattern, word)):
                    for (r, c), ch in zip(cells[i], word):
                        board[r][c] = ch
                    used.add(word)
                    break
    return {'board': board, 'completed': best is not None, 'backtracks': backtracks,
            'constraint_rescues': best_rescues, 'search_nodes': nodes,
            'search_budget_exhausted': bool(queue) and nodes >= 4000}


def clue_to_concept_signals(grade):
    """Return masked clue -> answer labels for correctly graded crossword slots."""
    signals = []
    for detail in grade.get("details", ()):
        if not detail.get("ok"):
            continue
        target = str(detail.get("target", "")).lower()
        clue = str(detail.get("clue", ""))
        if not target.isalpha():
            continue
        masked = re.sub(rf"\b{re.escape(target)}\b", "____", clue, flags=re.IGNORECASE)
        if "____" not in masked:
            continue
        signals.append({
            "clue": masked,
            "target": target,
            "tier": int(grade.get("tier", 1)),
            "seed": int(grade.get("seed", 0)),
            "slot_id": detail.get("id"),
            "weight": 1.0,
        })
    return signals


def concept_training_batch(english_model, signals):
    """Build context/target arrays without training or mutating the English model."""
    bos = english_model.index[eng_mod.BOS]
    rows, targets = [], []
    for signal in signals:
        target = str(signal.get("target", "")).lower()
        target_id = english_model.index.get(target, english_model.index[eng_mod.UNK])
        if target_id <= 1:
            continue
        tokens = _clue_query_tokens(signal.get("clue", ""), english_model)
        ids = list(english_model.ids(tokens))
        rows.append([bos] * (eng_mod.CONTEXT - len(ids)) + ids)
        targets.append(target_id)
    return (
        np.asarray(rows, dtype=np.int64).reshape((-1, eng_mod.CONTEXT)),
        np.asarray(targets, dtype=np.int64),
    )


class CrosswordCurriculum:
    """Tracks solve outcomes, auto-hardens tier on mastery, and records findings."""

    def __init__(self, start_tier=1, promote_at=0.75, window=4):
        self.tier = start_tier
        self.promote_at = promote_at
        self.window = window
        self.history = []
        self.findings = []

    def record(self, grade, solve_info):
        # Called after grading: only correct slots become clue-to-concept labels.
        concept_signals = clue_to_concept_signals(grade)
        entry = {
            "tier": self.tier,
            "seed": grade["seed"],
            "solved": grade["solved"],
            "accuracy": grade["accuracy"],
            "backtracks": solve_info["backtracks"],
            "constraint_rescues": solve_info["constraint_rescues"],
            "concept_signals": concept_signals,
        }
        self.history.append(entry)
        if solve_info["constraint_rescues"] or (grade["solved"] and solve_info["backtracks"] == 0):
            self.findings.append({
                "tier": self.tier,
                "seed": grade["seed"],
                "note": "zero-backtrack solve" if solve_info["backtracks"] == 0 else "intersection rescue",
                "rescues": solve_info["constraint_rescues"],
            })
        recent = [h for h in self.history if h["tier"] == self.tier][-self.window:]
        if len(recent) >= self.window:
            solve_rate = sum(1 for h in recent if h["solved"]) / len(recent)
            if solve_rate >= self.promote_at and self.tier < max(TIERS):
                self.tier += 1
                self.findings.append({"note": f"promoted to tier {self.tier} (rolling solve rate {solve_rate:.2f})"})
        return entry
