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
    if re.search(r"\b(?:[a-z]|[0-9]+)[.!?]$", low):
        return False
    if not re.search(r"\b(?:a|an|the|hot|liquid|solid|gas|force|plant|stone|metal|material|place|tool|energy|burning)\b", low):
        return False
    return bool(re.search(r"\b(?:is|are)\s+(?:a|an|the|any|used|made|one|part|type|kind|chemical|hot|liquid|solid|gas|metal|plant|place|form|important)\b", low))


def _clean_definition_sentence(word, tail):
    """Reject list-like enumerations (e.g. 'fire, flood, or earthquake') in favor of crisp definitions."""
    sent = f"{word} is {tail.strip()}"
    return sent if _passes_definition_filter(sent) else None


def _extract_article_leads(path, targets):
    """Stream exact `Title\\nFirstSentence` matches for small target sets in SimpleWikipedia."""
    found = {}
    need = {w: f"\n{w.capitalize()}\n".encode("ascii") for w in targets}
    tail = b""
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
                    after = buf[pos:pos + 320].decode("utf-8", errors="ignore")
                    first_line = after.split("\n", 1)[0].strip()
                    m = re.match(r"^([^.!?]{12,180}[.!?])", first_line)
                    if m:
                        sent = re.sub(r"\s*\(\s*\)", "", m.group(1)).strip()
                        if _passes_definition_filter(sent):
                            found[w] = sent
                            del need[w]
                            break
            tail = buf[-64:]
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
        n_slices = 24
        per_slice = max(1, min(size, max_scan_bytes) // n_slices)
        chunks = []
        with open(path, "rb") as f:
            for i in range(n_slices):
                f.seek(int(i * size / n_slices))
                chunks.append(f.read(per_slice).decode("utf-8", errors="ignore"))

    for chunk in chunks:
        for m in _DEF_RE.finditer(chunk):
            w = m.group(1).lower()
            if w not in targets or w in found or w in _STOPWORDS:
                continue
            sent = _clean_definition_sentence(w, m.group(2))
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


def _rank_candidates(slot, pattern, english_model, world_words, E_norm=None, W2_norm=None, top_n=40):
    """Score vocab words matching `pattern` using aligned clue-concept + E + generative window scoring."""
    pat_re = re.compile("^" + pattern.replace("_", "[a-z]") + "$")
    prefix = slot["clue"].split("____")[0].strip() if "____" in slot["clue"] else ""
    trained = getattr(english_model, "tokens", 0) >= 50_000
    raw_clue = eng_mod.tokenize(slot["clue"])
    clue_toks = [
        t for t in raw_clue
        if t in english_model.index and len(t) >= 3 and t not in _STOPWORDS and t != "."
        and (not trained or english_model.knows(t, 50))
    ]
    query_toks = _clue_query_tokens(slot["clue"], english_model)

    next_scores = {}
    if getattr(english_model, "tokens", 0) > 0:
        if prefix:
            for w, prob in english_model.next_words(prefix, k=min(len(english_model.words), 400)):
                next_scores[w] = max(next_scores.get(w, 0.0), prob)
        if query_toks:
            for w, prob in english_model.next_words(" ".join(query_toks), k=min(len(english_model.words), 600)):
                next_scores[w] = max(next_scores.get(w, 0.0), prob)

    if E_norm is None:
        E = english_model.E
        E_norm = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

    vecs_e = [E_norm[english_model.index[t]] for t in clue_toks if english_model.index[t] > 1]
    mean_e = np.mean(vecs_e, axis=0) if vecs_e else None
    if mean_e is not None:
        mean_e = mean_e / max(float(np.linalg.norm(mean_e)), 1e-9)

    clue_all = set(raw_clue)
    cands = []
    for idx, w in enumerate(english_model.words[2:], start=2):
        if len(w) != slot["length"] or not w.isalpha() or not pat_re.match(w) or w in _STOPWORDS or w in clue_all:
            continue
        if trained and not english_model.knows(w, 50) and w not in world_words:
            continue
        prob = next_scores.get(w, 0.0)
        score = 2.5 * np.log1p(20.0 * prob) if prob > 0 else 0.0
        if mean_e is not None:
            score += float(E_norm[idx] @ mean_e)
        if w in world_words:
            score += 0.35
        cands.append((float(score), w))
    cands.sort(reverse=True)
    shortlisted = cands[:top_n]
    # Generative Bayes re-ranker: P(nearby content tokens in CONTEXT window | blank=w), z-scored across shortlist
    if "____" in slot["clue"] and getattr(english_model, "tokens", 0) > 0 and len(shortlisted) > 1:
        bidx = raw_clue.index("____") if "____" in raw_clue else 0
        win_idx = [
            i for i, t in enumerate(raw_clue)
            if 0 < i - bidx <= eng_mod.CONTEXT and t in english_model.index
            and t not in _STOPWORDS and t != "." and len(t) >= 3
        ]
        if win_idx:
            bos = english_model.index[eng_mod.BOS]
            lls, batch_ctx, batch_tgt = [], [], []
            sub = shortlisted[:30]
            for _, w in sub:
                ftoks = eng_mod.tokenize(slot["clue"].replace("____", w))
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
            reranked = [
                (sub[idx_w][0] + 0.25 * (lls[idx_w] - mu) / sd, sub[idx_w][1])
                for idx_w in range(len(sub))
            ]
            reranked.sort(reverse=True)
            return reranked + shortlisted[30:]
    return shortlisted


def solve_crossword(view, english_model, world=None):
    """Solve a fair-play CrosswordView via clue scoring + best-total-score intersection search."""
    world_words = set()
    if world is not None:
        adam = next((b for b in world.bots if b.is_main), None)
        brain = getattr(adam, "brain", None) if adam else None
        if brain is not None:
            world_words = set(brain.words.words) | set(brain.dictionary.entries)

    E = english_model.E
    E_norm = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    W2 = english_model.W2.T
    W2_norm = W2 / (np.linalg.norm(W2, axis=1, keepdims=True) + 1e-9)
    board = [list(row) for row in view.board]
    cand_cache = {}
    best_board = None
    best_score = float("-inf")
    backtracks = 0
    nodes = 0
    rescues = []

    def backtrack(total_score):
        nonlocal backtracks, nodes, best_board, best_score
        if nodes >= 250:
            return False
        nodes += 1
        unfilled = []
        for s in view.slots:
            cur_view = CrosswordView(view.size, view.mask, view.slots, board)
            pat = cur_view.pattern_for(s)
            if "_" in pat:
                ck = (s["id"], pat)
                cands = cand_cache.get(ck)
                if cands is None:
                    cands = cand_cache[ck] = _rank_candidates(
                        s, pat, english_model, world_words, E_norm=E_norm, W2_norm=W2_norm
                    )
                gap = (cands[0][0] - cands[1][0]) if len(cands) > 1 else (1.0 if cands else -1.0)
                unfilled.append((len(cands), -gap, s, pat, cands))
        if not unfilled:
            if total_score > best_score:
                best_score = total_score
                best_board = [list(r) for r in board]
            return True
        _, _, slot, pat, cands = min(unfilled, key=lambda x: (x[0], x[1]))
        if not cands:
            return False
        dr, dc = (0, 1) if slot["dir"] == "across" else (1, 0)
        if pat.count("_") < slot["length"] and len(cands) <= 2:
            rescues.append({"slot": slot["id"], "pattern": pat, "top": cands[0][1]})
        found_any = False
        for cscore, word in cands[:12]:
            saved = [board[slot["row"] + k * dr][slot["col"] + k * dc] for k in range(slot["length"])]
            for k, ch in enumerate(word):
                board[slot["row"] + k * dr][slot["col"] + k * dc] = ch
            if backtrack(total_score + cscore):
                found_any = True
            else:
                backtracks += 1
            for k, ch in enumerate(saved):
                board[slot["row"] + k * dr][slot["col"] + k * dc] = ch
        return found_any

    solved_all = backtrack(0.0)
    return {
        "board": best_board or board,
        "completed": solved_all,
        "backtracks": backtracks,
        "constraint_rescues": rescues,
    }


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
