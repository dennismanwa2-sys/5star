"""Paired, tier-aware Crossword validation on baseline-frozen eligible banks.

The training driver's initial broad definition bank did not honor TIERS.min_freq.
Retain those reports as diagnostics; use the configured tier cutoffs for the
actual curriculum gate, without selecting seeds/words based on solving outcomes.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import crossword, english
from tools.roadmap_english import crossword_eval, sha, source_identity, source_matches, verify_report_binding, verify_original_baseline


def make_banks(model, test):
    result = {}
    for tier in (1, 2, 3):
        cfg = crossword.TIERS[tier]
        result[str(tier)] = {w: clue for w, clue in test.items()
                             if cfg['min_len'] <= len(w) <= cfg['max_len']
                             and not crossword._proper_subject(
                                 w.capitalize(), clue.replace('____', w.capitalize(), 1).replace('____', w))
                             and w in model.index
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


def load_bound_candidate(report, candidate_path, definition_bank):
    # Hash and load the exact same immutable bytes, rather than reopening a live path.
    snapshot = candidate_path.read_bytes()
    digest = hashlib.sha256(snapshot).hexdigest()
    verify_report_binding(report, candidate_path, definition_bank, candidate_sha256=digest)
    return english.English.load(io.BytesIO(snapshot)), digest


def read_bound_json(path, inputs):
    snapshot = path.read_bytes()
    expected = inputs.get(str(path.resolve()))
    if expected is None or hashlib.sha256(snapshot).hexdigest() != expected:
        raise RuntimeError('Frozen validation input snapshot changed: ' + path.name)
    return json.loads(snapshot)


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
                  'definitions_sha256': sha(run / 'definition-banks.json'), 'source': source_identity(),
                  'bank_sizes': {t: len(b) for t, b in banks.items()}, **evaluate(baseline, banks)}
        (run / 'crossword-tier-aware-before.json').write_text(json.dumps(before, indent=2), encoding='utf-8')
        print(json.dumps(before), flush=True)
        return
    if (run / 'english-training.lock').exists():
        raise RuntimeError('Wait for candidate training to finish')
    original = json.loads((run / 'english-final.json').read_text())
    candidate, candidate_hash = load_bound_candidate(
        original, run / 'english-candidate.npz', run / 'definition-banks.json')
    verify_original_baseline(run, original)
    inputs = original['provenance']['inputs']
    before = read_bound_json(run / 'crossword-tier-aware-before.json', inputs)
    if before['bank_sha256'] != sha(bank_file) or before['baseline_sha256'] != sha(run / 'english-baseline.npz'):
        raise RuntimeError('Frozen evaluation bank or baseline changed')
    if (before.get('definitions_sha256') != sha(run / 'definition-banks.json')
            or not source_matches(before.get('source'), source_identity())):
        raise RuntimeError('Frozen bank definitions or source changed')
    banks = read_bound_json(bank_file, inputs)
    if before['bank_sha256'] != inputs[str(bank_file.resolve())]:
        raise RuntimeError('Baseline and candidate evaluation banks differ')
    if candidate.tokens != original['tokens']:
        raise RuntimeError('Candidate checkpoint does not match completed training report')
    after = evaluate(candidate, banks)
    if sha(run / 'english-candidate.npz') != candidate_hash:
        raise RuntimeError('Candidate changed during validation')
    verify_report_binding(original, run / 'english-candidate.npz', run / 'definition-banks.json')
    result = {**original, 'validation_protocol': 'tier-aware eligibility fixed from baseline; same seeds before/after',
              'validation_status': 'tier-aware validation complete',
              'candidate_sha256': candidate_hash,
              'original_broad_bank_crossword': original['crossword'], 'crossword': after,
              'tier_aware_baseline': before}
    result['gates'] = dict(original['gates'])
    result['gates']['tier1_solve_rate_ge_75pct'] = after['solve_rates']['1'] >= .75
    result['gates']['two_hour_training_complete'] = original.get('training_seconds', 0) >= 7200
    result['promotion_allowed'] = all(result['gates'].values()) and result['protected_hashes_unchanged']
    (run / 'english-final-tier-aware.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
