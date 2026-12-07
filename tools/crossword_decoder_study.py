"""Training-family development only; never score official held-out clues here.

This short study is not a two-hour qualification and cannot authorize promotion.
The original baseline may already have seen these words before the T1 protocol.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sim import crossword, english
from tools.roadmap_english import (ORIGINAL_ENGLISH_SHA256, definition_families,
                                   fit_clue_ranker, fit_clue_bridge, holdout_forms, sha, source_identity)


def development_split(training, official_heldout, fold=0, folds=3):
    """Development families are withheld from positives, contexts and negatives."""
    if not isinstance(folds, int) or folds < 2 or not isinstance(fold, int) or not 0 <= fold < folds:
        raise ValueError('Invalid development fold')
    families = definition_families(training)
    development = {word: clue for word, clue in training.items()
                   if int(hashlib.sha256(('n4-development:' + families[word]).encode()).hexdigest()[:8], 16) % folds == fold}
    forbidden = holdout_forms(set(official_heldout) | set(development))
    fit = {word: clue for word, clue in training.items()
           if word not in forbidden and not (set(english.tokenize(clue)) & forbidden)}
    return fit, development, forbidden


def development_tier1_bank(model, development):
    """Use the qualification's unchanged baseline Tier-1 eligibility predicates."""
    cfg = crossword.TIERS[1]
    bank = {word: clue for word, clue in development.items()
            if cfg['min_len'] <= len(word) <= cfg['max_len'] and word in model.index
            and int(model.seen[model.index[word]]) >= cfg['min_freq']
            and not crossword._proper_subject(
                word.capitalize(), clue.replace('____', word.capitalize(), 1).replace('____', word))}
    if len(bank) < 12:
        raise ValueError('Insufficient baseline-eligible Tier-1 development words; use fewer folds')
    return bank


def language_digest(model):
    digest = hashlib.sha256()
    for field in ('E', 'W1', 'b1', 'W2', 'b2', 'seen'):
        digest.update(np.ascontiguousarray(getattr(model, field)).tobytes())
    digest.update(json.dumps([model.words, model.tokens, model.loss, model.step]).encode())
    return digest.hexdigest()


def evaluate_development(model, bank, seeds=range(201, 213)):
    rows = []
    for seed in seeds:
        puzzle = crossword.generate_crossword(bank, tier=1, seed=seed)
        if len(puzzle.slots) < 2:
            raise ValueError('Degenerate development crossword')
        view = puzzle.view()
        result = crossword.solve_crossword(view, model)
        # Capture domains using ONLY the public view BEFORE opening the grader.
        domains = {slot['id']: {word for _, word in crossword._rank_candidates(
            slot, view.pattern_for(slot), model, set(), top_n=120)} for slot in view.slots}
        grade = puzzle.grade(result['board'])
        covered = sum(item['target'] in domains[item['id']] for item in grade['details'])
        rows.append({'seed': seed, 'solved': grade['solved'], 'accuracy': grade['accuracy'],
                     'slots': grade['slots_total'], 'targets_in_domains': covered,
                     'all_targets_in_domains': covered == grade['slots_total'],
                     'search_nodes': result['search_nodes'],
                     'search_budget_exhausted': result['search_budget_exhausted']})
    if not rows:
        raise ValueError('Empty development evaluation')
    return {'solve_rate': sum(row['solved'] for row in rows) / len(rows), 'rows': rows}


def evaluate_retrieval(model, bank):
    """Measure every unique development clue, independent of puzzle sampling.

    Candidate generation sees only a public clue and slot length. Expected
    answers are inspected after ranking, never supplied to the retriever.
    """
    if not bank:
        raise ValueError('Empty retrieval bank')
    rows = []
    for expected, clue in sorted(bank.items()):
        slot = {'length': len(expected), 'clue': clue}
        ranked = crossword._rank_candidates(slot, '_' * slot['length'], model, set(), top_n=120)
        words = [word for _, word in ranked]
        if len(words) > 120 or len(set(words)) != len(words):
            raise ValueError('Retriever exceeded the unique top-120 domain budget')
        rows.append({'word': expected, 'length': slot['length'],
                     'clue_sha256': hashlib.sha256(clue.encode()).hexdigest(),
                     'domain_size': len(words), 'hit': expected in words,
                     'rank': words.index(expected) + 1 if expected in words else None})
    hits = sum(row['hit'] for row in rows)
    return {'hits': hits, 'count': len(rows), 'recall_at_120': hits / len(rows), 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--definitions', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--folds', type=int, default=3)
    parser.add_argument('--clue-bridge', action='store_true')
    args = parser.parse_args()
    baseline, definitions = Path(args.baseline).resolve(), Path(args.definitions).resolve()
    output = Path(args.output).resolve()
    baseline_bytes, definition_bytes = baseline.read_bytes(), definitions.read_bytes()
    baseline_sha = hashlib.sha256(baseline_bytes).hexdigest()
    if baseline_sha != ORIGINAL_ENGLISH_SHA256:
        raise ValueError('Study must start from the original frozen baseline, not a tuned candidate')
    model = english.English.load(io.BytesIO(baseline_bytes))
    banks = json.loads(definition_bytes)
    # The official test CLUE VALUES are deliberately never passed to any learner/evaluator.
    fit, development, forbidden = development_split(banks['train'], set(banks['test']), args.fold, args.folds)
    frozen_bank = development_tier1_bank(model, development)
    before_source = source_identity()
    own_source = sha(Path(__file__))
    language_before = language_digest(model)
    output.mkdir(parents=True, exist_ok=False)
    before = evaluate_development(model, frozen_bank)
    before_retrieval = evaluate_retrieval(model, frozen_bank)
    training = fit_clue_ranker(model, fit, forbidden)
    if args.clue_bridge:
        training['bridge'] = fit_clue_bridge(model, forbidden, definitions=fit)
    after = evaluate_development(model, frozen_bank)
    after_retrieval = evaluate_retrieval(model, frozen_bank)
    if (language_digest(model) != language_before or sha(baseline) != baseline_sha
            or sha(definitions) != hashlib.sha256(definition_bytes).hexdigest()
            or before_source != source_identity() or own_source != sha(Path(__file__))):
        raise RuntimeError('Study inputs, frozen language model or source changed')
    model.save(str(output / 'development-candidate.npz'))
    report = {'status': 'development only; not qualification; no promotion',
              'protocol': 'training-family split; official test clues never scored; baseline exposure unknown',
              'fold': args.fold, 'folds': args.folds, 'fit_count': len(fit),
              'development_count': len(development), 'tier1_development_count': len(frozen_bank),
              'baseline_sha256': baseline_sha, 'definitions_sha256': hashlib.sha256(definition_bytes).hexdigest(),
              'source': before_source, 'study_source_sha256': own_source,
              'language_parameters_unchanged': True, 'input_files_unchanged': True,
              'training': training, 'before': before, 'after': after,
              'before_retrieval': before_retrieval, 'after_retrieval': after_retrieval,
              'retrieval_gate_ge_75pct': after_retrieval['recall_at_120'] >= .75,
              'ready_for_two_hour_qualification': (after['solve_rate'] >= .75
                                                   and after_retrieval['recall_at_120'] >= .75),
              'development_candidate_sha256': sha(output / 'development-candidate.npz')}
    (output / 'development-banks.json').write_text(json.dumps({'fit': fit, 'development': frozen_bank}, indent=2))
    (output / 'study.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
