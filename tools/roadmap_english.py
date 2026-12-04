"""Backup-only two-hour mixed English/concept pass; never promotes automatically."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sim import crossword, english
from tools.train_english import _aligned_random_pos, _read_chunk_windows, TRIES

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def append(path, row):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row) + '\n')


def banks(model, wiki):
    words = [w for w in model.words if w.isalpha() and 3 <= len(w) <= 11]
    definitions = crossword.extract_definitions(words, corpus_path=str(wiki))
    train, test = {}, {}
    for w, sentence in sorted(definitions.items()):
        masked = re.sub(r'\b' + re.escape(w) + r'\b', '____', sentence, flags=re.I)
        if '____' not in masked:
            continue
        dest = test if int(hashlib.sha256(w.encode()).hexdigest()[:8], 16) % 5 == 0 else train
        dest[w] = masked
    if min(len(train), len(test)) < 12:
        raise ValueError('Insufficient disjoint clean definition banks')
    return definitions, train, test


def crossword_eval(model, bank, count=12, tiers=(1, 2, 3)):
    rows = []
    for tier in tiers:
        for seed in range(901, 901 + count):
            puzzle = crossword.generate_crossword(bank, tier=tier, seed=seed)
            if len(puzzle.slots) < 2:
                raise ValueError('Degenerate evaluation crossword')
            result = crossword.solve_crossword(puzzle.view(), model)
            grade = puzzle.grade(result['board'])
            rows.append({'tier': tier, 'seed': seed, 'solved': bool(grade['solved']),
                         'accuracy': float(grade['accuracy']), 'slots': len(puzzle.slots),
                         'backtracks': result['backtracks']})
    return {'rows': rows, 'solve_rates': {
        str(t): sum(r['solved'] for r in rows if r['tier'] == t) / count for t in tiers}}


def evaluate(model, valid, test, full=False):
    faraday = {}
    for name in ('candle', 'forces'):
        tokens = english.tokenize((ROOT / 'books' / (name + '.txt')).read_text(encoding='utf-8'))
        faraday[name] = sum(model.knows(t, 50) for t in tokens) / max(1, len(tokens))
    guesses = {t: [w for w, p in model.next_words(t, 4)] for t in TRIES}
    result = {'tokens': model.tokens, 'vocab': len(model.words), 'loss': model.loss,
              'valid_surprise': model.surprise(valid), 'faraday_known_fraction': faraday,
              'top_guesses': guesses,
              'unk_top_guesses': sum(english.UNK in ws for ws in guesses.values())}
    if full:
        result['crossword'] = crossword_eval(model, test)
        result['gates'] = {
            'valid_surprise_le_3_15': result['valid_surprise'] <= 3.15,
            'zero_unk_top_guesses': result['unk_top_guesses'] == 0,
            'both_faraday_ge_94pct': bool(min(faraday.values()) >= .94),
            'tier1_solve_rate_ge_75pct': result['crossword']['solve_rates']['1'] >= .75}
        result['promotion_allowed'] = all(result['gates'].values())
    return result


def run(args):
    out = Path(args.output).resolve()
    protected = (ROOT / 'saves/world.english.npz').resolve()
    baseline = Path(args.baseline).resolve()
    if out in (protected, baseline) or not out.exists():
        raise ValueError('Output must be an existing disposable candidate, distinct from baseline and live NPZ')
    directory = out.parent
    lock = directory / 'english-training.lock'
    # Exclusive lock prevents accidental concurrent writes to this candidate.
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        start_hashes = {str(p): sha(p) for p in (protected, baseline, ROOT / 'saves/world.json.gz')}
        model = english.English.load(str(out))
        wiki = ROOT / 'data/english/SimpleWikipedia.txt'
        stories = Path(args.stories)
        valid = english.tokenize(Path(args.valid).read_text(encoding='utf-8')[:200_000])
        definitions, train, test = banks(model, wiki)
        (directory / 'definition-banks.json').write_text(json.dumps({'train': train, 'test': test}), encoding='utf-8')
        report = {'stage': 'before', **evaluate(model, valid, test, full=True)}
        append(directory / 'english-reports.jsonl', report)
        print(json.dumps(report), flush=True)
        signals = [{"clue": clue, "target": w} for w, clue in train.items()]
        for seed in range(101, 125):
            puzzle = crossword.generate_crossword(train, tier=1, seed=seed)
            result = crossword.solve_crossword(puzzle.view(), model)
            signals.extend(crossword.clue_to_concept_signals(puzzle.grade(result['board'])))
        cx, cy = crossword.concept_training_batch(model, signals)
        text = '\n'.join(definitions[w] for w in train)
        dx, dy = model.windows(model.ids(english.tokenize(text)), model.index[english.BOS])
        keep = dy != model.index[english.UNK]
        dx, dy = dx[keep], dy[keep]
        if not len(cy):
            append(directory / 'english-reports.jsonl', {'finding': 'No correct training crossword slots; concept arm has no eligible labels'})
        rng = np.random.default_rng(20261204)
        sizes = [wiki.stat().st_size, stories.stat().st_size]
        with open(wiki, 'rb') as wf, open(stories, 'rb') as sf:
            streams = [wf, sf]
            started = time.monotonic()
            end = started + args.hours * 3600
            next_report = started + args.every * 60
            batches = 0
            counts = {'wiki': 0, 'stories': 0, 'definitions': 0, 'concepts': 0}
            while time.monotonic() < end:
                pools = []
                for i, stream in enumerate(streams):
                    pos = _aligned_random_pos(stream, sizes[i], 200_000, rng)
                    _, x, y = _read_chunk_windows(stream, pos, 200_000, model,
                                                model.index[english.BOS], model.index[english.UNK], True)
                    if not len(y):
                        raise ValueError('Empty corpus window')
                    pools.append((x, y))
                # 45% Wiki, 45% stories, 5% definitions, 5% post-grade concepts.
                for _ in range(80):
                    bx, by = [], []
                    for name, x, y, count in [('wiki', *pools[0], 115), ('stories', *pools[1], 115),
                                             ('definitions', dx, dy, 13), ('concepts', cx, cy, 13)]:
                        if not len(y):
                            continue
                        ids = rng.integers(0, len(y), size=count)
                        bx.append(x[ids]); by.append(y[ids]); counts[name] += count
                    x, y = np.concatenate(bx), np.concatenate(by)
                    perm = rng.permutation(len(y))
                    loss = model.train_batch(x[perm], y[perm], lr=args.lr)
                    if not np.isfinite(loss):
                        raise ValueError('Nonfinite training loss; candidate not promoted')
                    batches += 1
                    now = time.monotonic()
                    if now >= next_report or now >= end:
                        model.save(str(out))
                        row = {'stage': 'training', 'elapsed_seconds': now - started, 'batches': batches,
                               'source_examples': dict(counts), **evaluate(model, valid, test)}
                        append(directory / 'english-reports.jsonl', row)
                        print(json.dumps(row), flush=True)
                        next_report += args.every * 60
                    if time.monotonic() >= end:
                        break
        model.save(str(out))
        final = {'stage': 'final', 'training_seconds': time.monotonic() - started,
                 'batches': batches, 'source_examples': counts, **evaluate(model, valid, test, full=True)}
        final['protected_hashes_unchanged'] = all(sha(p) == h for p, h in start_hashes.items())
        final['promotion_allowed'] &= final['protected_hashes_unchanged']
        (directory / 'english-final.json').write_text(json.dumps(final, indent=2), encoding='utf-8')
        append(directory / 'english-reports.jsonl', final)
        print(json.dumps(final), flush=True)
    finally:
        lock.unlink()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--stories', required=True)
    ap.add_argument('--valid', required=True)
    ap.add_argument('--hours', type=float, default=2)
    ap.add_argument('--every', type=float, default=10)
    ap.add_argument('--lr', type=float, default=1e-4)
    run(ap.parse_args())
