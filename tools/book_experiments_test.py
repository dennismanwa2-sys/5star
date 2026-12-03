"""Controlled benchmark for Level 4 book-to-experiment curiosity bridge.

Compares three conditions on identical 48x48 neural islands over N days (e.g. 120):
  - baseline (BOOK_EXPERIMENTS = False)
  - book_experiments (BOOK_EXPERIMENTS = True + field claims ingested at Level 4)
  - random_curiosity (equal-size random unrelated curiosity targets on the same schedule)

Measures:
  1) physics & biology exam scores (broad non-regression check)
  2) bad dreams & survival (safety check)
  3) hands-on dictionary experiment coverage (water/sea/fruit/grass+stone) & claim verification accuracy
  4) hypothesis resolution accuracy across true claims and false claims

python tools/book_experiments_test.py --seeds 11 13 29 37 --days 120
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import books, dialogue, engine


FIELD_CLAIMS = (
    "Eating water quenches thirst. "
    "Eating sea quenches thirst. "
    "Eating sea makes sick. "
    "Eating fruit makes full. "
    "Hitting grass with stone makes fire."
)

RANDOM_CLAIMS = (
    "Eating stone quenches thirst. "
    "Hitting water with stone makes fire. "
    "Eating sand makes warm. "
    "Hitting sand with stick makes sharp."
)

EVAL_CLAIMS = [
    ("Eating water quenches thirst", "supported"),
    ("Eating sea quenches thirst", "contradicted"),
    ("Eating sea makes sick", "supported"),
    ("Eating fruit makes full", "supported"),
    ("Hitting grass with stone makes fire", "contradicted"),
    ("Eating stone quenches thirst", "contradicted"),
]


def _run_one(args):
    seed, days, mode = args
    w = engine.new_world(seed, size=48, brain="neural")
    enabled = mode != "baseline"
    passages = FIELD_CLAIMS if mode == "book_experiments" else (RANDOM_CLAIMS if mode == "random_curiosity" else "")
    injected = False

    with patch.object(books, "BOOK_EXPERIMENTS", enabled):
        for _ in range(days * 96):
            engine.step(w)
            bot = next(b for b in w.bots if b.is_main)
            if enabled and not injected and bot.brain.reading.get("level", 0) >= 4:
                # Try ingesting readable claims once Adam reaches Level 4 (and retry on words learned)
                books.ingest_source(w, passages, source=mode)
                if len(bot.brain.hypotheses) >= 2:
                    injected = True
            elif enabled and w.tick % 240 == 0 and bot.brain.reading.get("level", 0) >= 4:
                books.ingest_source(w, passages, source=mode)

    bot = next(b for b in w.bots if b.is_main)
    br = bot.brain
    dreams = sum(1 for e in w.history if e.get("kind") == "dream")
    phys = w.exams[-1]["score"] if w.exams else None
    bio = w.bio_exams[-1]["score"] if w.bio_exams else None

    dict_trials = 0
    for word, act, tool in (("water", "eat", None), ("sea", "eat", None), ("fruit", "eat", None), ("grass", "hit", "stone")):
        e = br.dictionary.entries.get(word, {})
        if tool and any(k.startswith(f"{act} with ") for k in e.get("with", {})):
            dict_trials += e.get("with", {}).get(f"{act} with {tool}", {}).get("times", 0)
        else:
            dict_trials += e.get("did", {}).get(act, {}).get("times", 0)

    correct = 0
    tested = 0
    for txt, exp in EVAL_CLAIMS:
        r = dialogue.verify_claim(w, txt)
        if r["verdict"] != "untested":
            tested += 1
            if r["verdict"] == exp:
                correct += 1

    hyps = getattr(br, "hypotheses", [])
    resolved = [h for h in hyps if h.get("status") != "pending"]
    pages_seen = sum(s.get("pages_seen", 0) for s in getattr(w, "books", {}).values())
    rs = br.reading_summary()
    return {
        "seed": seed,
        "mode": mode,
        "reading_level": rs["level"],
        "book_pages_seen": pages_seen,
        "text_words": rs["book_words_seen"],
        "text_known": rs["book_words_known"],
        "bad_dreams": dreams,
        "physics": phys,
        "biology": bio,
        "target_dict_trials": dict_trials,
        "hypotheses_total": len(hyps),
        "hypotheses_resolved": len(resolved),
        "claim_tested": tested,
        "claim_correct": correct,
        "claim_accuracy": round(correct / len(EVAL_CLAIMS), 3),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 13, 29, 37])
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    jobs = [(s, args.days, m) for m in ("baseline", "book_experiments", "random_curiosity") for s in args.seeds]
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
            rows = list(ex.map(_run_one, jobs))
    else:
        rows = [_run_one(j) for j in jobs]

    summary = {}
    for m in ("baseline", "book_experiments", "random_curiosity"):
        sub = [r for r in rows if r["mode"] == m]
        phys = [r["physics"] for r in sub if r["physics"] is not None]
        bio = [r["biology"] for r in sub if r["biology"] is not None]
        summary[m] = {
            "mean_dreams": round(sum(r["bad_dreams"] for r in sub) / len(sub), 2),
            "mean_physics": round(sum(phys) / len(phys), 2) if phys else None,
            "mean_biology": round(sum(bio) / len(bio), 2) if bio else None,
            "mean_text_words": round(sum(r["text_words"] for r in sub) / len(sub), 1),
            "mean_target_dict_trials": round(sum(r["target_dict_trials"] for r in sub) / len(sub), 1),
            "mean_hyp_resolved": round(sum(r["hypotheses_resolved"] for r in sub) / len(sub), 2),
            "mean_claim_accuracy": round(sum(r["claim_accuracy"] for r in sub) / len(sub), 3),
        }
    print(json.dumps({"days": args.days, "seeds": args.seeds, "summary": summary, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
