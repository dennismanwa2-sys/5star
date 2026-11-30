"""Balanced claim-verification benchmark on autonomous neural islands (read-only).

Compares trained autonomous 48x48 neural islands against day-0 untrained newborns
and shuffled-dictionary/prototype controls across balanced TRUE vs FALSE claims,
plus an unseen-concept abstention probe with strict word checking.

python tools/dialogue_test.py --seeds 11 13 29 37 --days 60
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import dialogue, engine


# Balanced pairs: each true physics claim paired with a physical falsehood.
CLAIM_PAIRS = [
    ("eating water quenches thirst", "eating sea quenches thirst", True, False),
    ("eating sea makes sick", "eating water makes sick", True, False),
    ("hitting stone with stone makes spark", "hitting water with stone makes spark", True, False),
    ("hitting grass with stone makes fire", "eating stone quenches thirst", True, False),
]

UNSEEN_CLAIMS = [
    "eating unobtanium quenches thirst",
    "hitting mithril with stone makes fire",
]


def _make_shuffled_world(world, seed):
    rng = random.Random(seed + 9999)
    clone = copy.deepcopy(world)
    brain = next(b.brain for b in clone.bots if b.is_main)
    entries = getattr(brain.dictionary, "entries", {})
    keys = list(entries.keys())
    if len(keys) >= 2:
        vals = [entries[k] for k in keys]
        rng.shuffle(vals)
        brain.dictionary.entries = dict(zip(keys, vals))
    w_words = getattr(brain.words, "words", {})
    wkeys = list(w_words.keys())
    if len(wkeys) >= 2:
        wvals = [w_words[k] for k in wkeys]
        rng.shuffle(wvals)
        brain.words.words = dict(zip(wkeys, wvals))
    return clone


def _eval_claims(world):
    before = json.dumps(world.to_dict(), sort_keys=True)
    tested_total = 0
    correct = 0
    wrong = 0
    untested = 0
    per_claim = []
    for t_txt, f_txt, t_exp, f_exp in CLAIM_PAIRS:
        for text, expected_true in ((t_txt, t_exp), (f_txt, f_exp)):
            res = dialogue.verify_claim(world, text, require_known_words=False)
            verdict = res["verdict"]
            want = "supported" if expected_true else "contradicted"
            if verdict == "untested":
                untested += 1
            else:
                tested_total += 1
                if verdict == want:
                    correct += 1
                else:
                    wrong += 1
            per_claim.append({"claim": text, "expected": want, "verdict": verdict, "confidence": res["confidence"]})

    abstains = sum(
        1 for u in UNSEEN_CLAIMS
        if dialogue.verify_claim(world, u, require_known_words=True)["verdict"] == "untested"
    )
    src_passage = (
        "Eating water quenches thirst. Water sits near hills. "
        "Eating sea quenches thirst. Hitting mithril with stone makes fire."
    )
    src_rep = dialogue.check_source_text(world, src_passage, source="OfflineBench", require_known_words=True)
    assert before == json.dumps(world.to_dict(), sort_keys=True), "dialogue mutated world state"
    n_claims = len(CLAIM_PAIRS) * 2
    return {
        "n_claims": n_claims,
        "coverage": round(tested_total / n_claims, 3),
        "accuracy_on_tested": round(correct / tested_total, 3) if tested_total else None,
        "overall_accuracy": round(correct / n_claims, 3),
        "correct": correct,
        "wrong": wrong,
        "untested": untested,
        "strict_abstain_rate": round(abstains / len(UNSEEN_CLAIMS), 3),
        "source_counts": src_rep["counts"],
        "claims": per_claim,
    }


def run_seed(args):
    seed, days = args
    trained = engine.new_world(seed, size=48, brain="neural")
    for _ in range(days * 96):
        engine.step(trained)
    untrained = engine.new_world(seed, size=48, brain="neural")
    shuffled = _make_shuffled_world(trained, seed)
    return {
        "seed": seed,
        "days": days,
        "trained": _eval_claims(trained),
        "untrained": _eval_claims(untrained),
        "shuffled": _eval_claims(shuffled),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 13, 29, 37])
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    jobs = [(s, args.days) for s in args.seeds]
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
            results = list(ex.map(run_seed, jobs))
    else:
        results = [run_seed(j) for j in jobs]

    summary = {}
    for cond in ("trained", "untrained", "shuffled"):
        accs = [r[cond]["overall_accuracy"] for r in results]
        tested_accs = [r[cond]["accuracy_on_tested"] for r in results if r[cond]["accuracy_on_tested"] is not None]
        covs = [r[cond]["coverage"] for r in results]
        absts = [r[cond]["strict_abstain_rate"] for r in results]
        summary[cond] = {
            "mean_overall_accuracy": round(sum(accs) / len(accs), 3),
            "mean_tested_accuracy": round(sum(tested_accs) / len(tested_accs), 3) if tested_accs else None,
            "mean_coverage": round(sum(covs) / len(covs), 3),
            "mean_strict_abstain_rate": round(sum(absts) / len(absts), 3),
        }

    print(json.dumps({"days": args.days, "seeds": args.seeds, "summary": summary, "per_seed": results}, indent=2))


if __name__ == "__main__":
    main()
