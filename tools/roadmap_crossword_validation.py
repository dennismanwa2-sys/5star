"""Paired, tier-aware Crossword validation on baseline-frozen eligible banks.

The training driver's initial broad definition bank did not honor TIERS.min_freq.
Retain those reports as diagnostics; use the configured tier cutoffs for the
actual curriculum gate, without selecting seeds/words based on solving outcomes.
"""
import argparse
import json
import os
from pathlib import Path
import sys

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import crossword, english
from tools.roadmap_english import crossword_eval, sha


def make_banks(model, test):
    result = {}
    for tier in (1, 2, 3):
        cfg = crossword.TIERS[tier]
        result[str(tier)] = {w: clue for w, clue in test.items()
                             if cfg['min_len'] <= len(w) <= cfg['max_len']
                             and int(model.seen[model.index[w]]) >= cfg['min_freq']}
        if len(result[str(tier)]) < 12:
            raise ValueError('Insufficient baseline-eligible test words')
    return result


def evaluate(model, banks):
    rows, rates = [], {}
    for tier in (1, 2, 3):
        score = crossword_eval(model, banks[str(tier)], count=12, tiers=(tier,))
        rows.extend(score['rows']); rates.update(score['solve_rates'])
    return {'rows': rows, 'solve_rates': rates}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default='saves/roadmap-20261204')
    ap.add_argument('--prepare', action='store_true')
    args = ap.parse_args()
    run = Path(args.run).resolve()
    bank_file = run / 'tier-eligible-evaluation-banks.json'
    if args.prepare:
        if bank_file.exists():
            raise FileExistsError('Evaluation banks are already frozen')
        baseline = english.English.load(str(run / 'english-baseline.npz'))
        test = json.loads((run / 'definition-banks.json').read_text())['test']
        banks = make_banks(baseline, test)
        bank_file.write_text(json.dumps(banks, indent=2), encoding='utf-8')
        before = {'stage': 'baseline', 'protocol': 'baseline-frozen TIERS.min_freq eligibility; seeds 901..912',
                  'bank_sha256': sha(bank_file), 'baseline_sha256': sha(run / 'english-baseline.npz'),
                  'bank_sizes': {t: len(b) for t, b in banks.items()}, **evaluate(baseline, banks)}
        (run / 'crossword-tier-aware-before.json').write_text(json.dumps(before, indent=2), encoding='utf-8')
        print(json.dumps(before), flush=True)
        return
    if (run / 'english-training.lock').exists():
        raise RuntimeError('Wait for candidate training to finish')
    original = json.loads((run / 'english-final.json').read_text())
    before = json.loads((run / 'crossword-tier-aware-before.json').read_text())
    if before['bank_sha256'] != sha(bank_file) or before['baseline_sha256'] != sha(run / 'english-baseline.npz'):
        raise RuntimeError('Frozen evaluation bank or baseline changed')
    banks = json.loads(bank_file.read_text())
    candidate_hash = sha(run / 'english-candidate.npz')
    candidate = english.English.load(str(run / 'english-candidate.npz'))
    if candidate.tokens != original['tokens']:
        raise RuntimeError('Candidate checkpoint does not match completed training report')
    after = evaluate(candidate, banks)
    if sha(run / 'english-candidate.npz') != candidate_hash:
        raise RuntimeError('Candidate changed during validation')
    result = {**original, 'validation_protocol': 'tier-aware eligibility fixed from baseline; same seeds before/after',
              'candidate_sha256': candidate_hash,
              'original_broad_bank_crossword': original['crossword'], 'crossword': after,
              'tier_aware_baseline': before}
    result['gates'] = dict(original['gates'])
    result['gates']['tier1_solve_rate_ge_75pct'] = after['solve_rates']['1'] >= .75
    result['promotion_allowed'] = all(result['gates'].values()) and result['protected_hashes_unchanged']
    (run / 'english-final-tier-aware.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
