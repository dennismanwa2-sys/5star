"""Backup-only two-hour mixed English/concept pass; never promotes automatically."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import subprocess
import time
import tempfile
from contextlib import nullcontext

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sim import crossword, english
from tools.train_english import _aligned_random_pos, TRIES

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_ENGLISH_SHA256 = '63bce9f34810c1b80716cb73b2abe0efaf8d73e8cc78a3307858f7c6672bd923'


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def source_identity():
    paths = ('sim/crossword.py', 'sim/english.py', 'tools/roadmap_english.py',
             'tools/roadmap_crossword_validation.py', 'tools/train_english.py', 'tools/roadmap_audit.py')
    return {'revision': subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'files': {p: sha(ROOT / p) for p in paths}}


def source_matches(recorded, current):
    if not recorded or recorded.get('files') != current.get('files'):
        return False
    if recorded.get('revision') == current.get('revision'):
        return True
    # Notes or unrelated tasks may advance HEAD without changing this experiment's code.
    revision = recorded.get('revision', '')
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        return False
    return subprocess.run(['git', 'cat-file', '-e', revision + '^{commit}'], cwd=ROOT,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def input_identity(paths):
    return {str(Path(p).resolve()): sha(p) for p in paths}


INPUT_ROLES = frozenset(('wiki', 'stories', 'validation', 'baseline', 'starting_candidate', 'definitions',
                         'candle', 'forces', 'tier_banks', 'tier_baseline'))


def input_snapshot(path):
    snapshot = Path(path).read_bytes()
    return snapshot, hashlib.sha256(snapshot).hexdigest()


def freeze_json(path, value):
    snapshot = json.dumps(value, indent=2).encode('utf-8')
    with path.open('xb') as f:
        f.write(snapshot)
    return hashlib.sha256(snapshot).hexdigest()


def freeze_stream(path, directory, snapshot=None):
    """Private open handle: training cannot reopen a replaced source pathname."""
    frozen = tempfile.TemporaryFile(dir=directory)
    digest, size = hashlib.sha256(), 0
    try:
        with (io.BytesIO(snapshot) if snapshot is not None else open(path, 'rb')) as source:
            while chunk := source.read(8_000_000):
                frozen.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        frozen.seek(0)
        return frozen, digest.hexdigest(), size
    except BaseException:
        frozen.close()
        raise


def save_final_snapshot(model, output):
    """Serialize privately, then bind final evaluation to those exact bytes."""
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='final-snapshot-') as tmp:
        path = Path(tmp) / 'candidate.npz'
        model.save(str(path))
        snapshot = path.read_bytes()
        digest = hashlib.sha256(snapshot).hexdigest()
        evaluated_model = english.English.load(io.BytesIO(snapshot))
        os.replace(path, output)
    return evaluated_model, digest


def verify_report_binding(report, candidate, bank_file, candidate_sha256=None):
    """Fail closed before reusing language gates from a completed training run."""
    digest = candidate_sha256 if candidate_sha256 is not None else sha(candidate)
    if report.get('stage') != 'final' or report.get('candidate_sha256') != digest:
        raise RuntimeError('Candidate checkpoint does not match completed training report')
    provenance = report.get('provenance', {})
    if not provenance.get('source') or not source_matches(provenance['source'], source_identity()):
        raise RuntimeError('Training source revision or implementation changed')
    inputs = provenance.get('inputs', {})
    roles = provenance.get('roles', {})
    if (set(roles) != INPUT_ROLES or not all(roles[r] in inputs for r in INPUT_ROLES)
            or roles.get('definitions') != str(Path(bank_file).resolve())
            or roles.get('candle') != str((ROOT / 'books/candle.txt').resolve())
            or roles.get('forces') != str((ROOT / 'books/forces.txt').resolve())
            or len(set(roles.values())) != len(INPUT_ROLES)):
        raise RuntimeError('Training report lacks complete validation input provenance')
    if report.get('starting_candidate_sha256') != inputs[roles['starting_candidate']]:
        raise RuntimeError('Training report lacks starting candidate identity')
    if any(not Path(p).is_file() or sha(p) != digest for p, digest in inputs.items()):
        raise RuntimeError('Training or validation inputs changed')


def verify_original_baseline(run, report):
    roles, inputs = report['provenance']['roles'], report['provenance']['inputs']
    if (inputs[roles['baseline']] != ORIGINAL_ENGLISH_SHA256
            or sha(run / 'english-baseline.npz') != ORIGINAL_ENGLISH_SHA256):
        raise RuntimeError('Eligibility baseline is not the protected original backup')


def append(path, row):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row) + '\n')


def holdout_forms(words):
    """Conservative regular and common irregular noun inflections, not just tokens."""
    irregular = (('child', 'children'), ('person', 'people'), ('man', 'men'), ('woman', 'women'),
                 ('foot', 'feet'), ('tooth', 'teeth'), ('mouse', 'mice'), ('goose', 'geese'),
                 ('ox', 'oxen'), ('die', 'dice'), ('leaf', 'leaves'), ('knife', 'knives'),
                 ('life', 'lives'), ('wife', 'wives'), ('wolf', 'wolves'), ('calf', 'calves'),
                 ('half', 'halves'), ('shelf', 'shelves'), ('loaf', 'loaves'), ('thief', 'thieves'),
                 ('hoof', 'hooves'), ('scarf', 'scarves'), ('dwarf', 'dwarves'),
                 ('analysis', 'analyses'), ('crisis', 'crises'), ('axis', 'axes'),
                 ('bacterium', 'bacteria'), ('fungus', 'fungi'), ('nucleus', 'nuclei'),
                 ('matrix', 'matrices'), ('index', 'indices'), ('medium', 'media'),
                 ('phenomenon', 'phenomena'), ('datum', 'data'))
    bases = {w.lower() for w in words}
    for pair in irregular:
        if bases.intersection(pair):
            bases.update(pair)
    forms = set(bases)
    for word in bases:
        forms.update((word + 's', word + 'es'))
        if word.endswith('y'):
            forms.add(word[:-1] + 'ies')
        if word.endswith('f'):
            forms.add(word[:-1] + 'ves')
        if word.endswith('fe'):
            forms.add(word[:-2] + 'ves')
        if word.endswith('s') and not word.endswith(('ss', 'us', 'is')):
            forms.add(word[:-1])
        if word.endswith('ies'):
            forms.add(word[:-3] + 'y')
        if word.endswith('es') and word[:-2].endswith(('s', 'x', 'z', 'ch', 'sh', 'o')):
            forms.add(word[:-2])
        if re.search(r'(?<![sz])[sz]$', word):
            forms.add(word + word[-1] + 'es')
        if re.search(r'([sz])\1es$', word):
            forms.add(word[:-3])
        # Classical noun plurals: algae/alga, bacteria/bacterium, criteria/criterion,
        # analyses/analysis, matrices/matrix, stomata/stoma, and related forms.
        for ending, replacements in (('ae', ('a',)), ('a', ('ae', 'um', 'on')),
                                     ('um', ('a',)), ('on', ('a',)), ('us', ('i', 'era', 'ora')), ('i', ('us',)),
                                     ('era', ('us',)), ('ora', ('us',)), ('ouse', ('ice',)), ('ice', ('ouse',)),
                                     ('men', ('mina',)), ('mina', ('men',)),
                                     ('is', ('es',)), ('es', ('is',)), ('ices', ('ex', 'ix')),
                                     ('ex', ('ices',)), ('ix', ('ices',)), ('ma', ('mata',)),
                                     ('mata', ('ma',)), ('ves', ('f', 'fe')), ('eau', ('eaux',)),
                                     ('eaux', ('eau',))):
            if word.endswith(ending) and len(word) > len(ending):
                forms.update(word[:-len(ending)] + suffix for suffix in replacements)
    return forms


def definition_families(words):
    parents = {w: w for w in words}
    def root(word):
        while parents[word] != word:
            parents[word] = parents[parents[word]]
            word = parents[word]
        return word
    for word in sorted(parents):
        for alias in holdout_forms({word}) & parents.keys():
            a, b = root(word), root(alias)
            parents[max(a, b)] = min(a, b)
    return {w: root(w) for w in parents}


def filter_concept_signals(signals, heldout):
    forbidden = holdout_forms(heldout)
    return [s for s in signals if s['target'].lower() not in forbidden
            and not (set(english.tokenize(s['clue'])) & forbidden)]


def multiview_concept_windows(model, signals):
    """Build head, tail, and genus clue-to-target LM windows without mutating model."""
    bos = model.index[english.BOS]
    unk = model.index[english.UNK]
    rows, targets = [], []
    for sig in signals:
        target = str(sig.get('target', '')).lower()
        tid = model.index.get(target, unk)
        if tid <= 1:
            continue
        raw = english.tokenize(str(sig.get('clue', '')).replace('____', ' '))
        toks = [t for t in raw if t in model.index and t != '.' and len(t) >= 3 and t not in crossword._STOPWORDS]
        if not toks:
            toks = [t for t in raw if t in model.index and t != '.']
        if not toks:
            continue
        ids = list(model.ids(toks))
        head = ids[:english.CONTEXT]
        rows.append([bos] * (english.CONTEXT - len(head)) + head)
        targets.append(tid)
        if len(ids) > english.CONTEXT:
            tail = ids[-english.CONTEXT:]
            rows.append([bos] * (english.CONTEXT - len(tail)) + tail)
            targets.append(tid)
        if len(ids) > 3:
            genus = ids[:3]
            rows.append([bos] * (english.CONTEXT - len(genus)) + genus)
            targets.append(tid)
    return (
        np.asarray(rows, dtype=np.int64).reshape((-1, english.CONTEXT)),
        np.asarray(targets, dtype=np.int64),
    )


def split_train_calibration(train_definitions, heldout):
    """Split TRAIN definitions into family-disjoint (train_lm, train_cal) sets.

    `train_cal` is held out from LM definition/concept batches and `concept_U`
    so decoder MAP calibration sees genuinely out-of-sample LM and `concept_U`
    features without overfitting or zero-clipping `concept_U`.
    """
    base_forbidden = holdout_forms(heldout)
    clean = {
        w: c for w, c in train_definitions.items()
        if w.lower() not in base_forbidden and not (set(english.tokenize(c)) & base_forbidden)
    }
    fams = definition_families(clean)
    train_cal = {
        w: c for w, c in clean.items()
        if int(hashlib.sha256(('n4-cal:' + fams[w]).encode()).hexdigest()[:8], 16) % 5 < 2
    }
    cal_forbidden = holdout_forms(set(heldout) | set(train_cal))
    train_lm = {
        w: c for w, c in clean.items()
        if w.lower() not in cal_forbidden and not (set(english.tokenize(c)) & cal_forbidden)
    }
    if len(train_cal) < 2 or len(train_lm) < 2:
        return dict(clean), dict(clean)
    return train_lm, train_cal


def wiki_concept_signals(wiki_bytes, model, heldout, max_pairs=8000):
    """Extract zero-leakage (target, clue) lead pairs from SimpleWikipedia for LM concept batches."""
    if not wiki_bytes or max_pairs <= 0:
        return []
    forbidden = holdout_forms(heldout)
    signals = []
    seen_targets = set()
    for match in re.finditer(rb'(?m)^([A-Za-z]{3,11})\r?\n([^\r\n]+)', wiki_bytes):
        w = match.group(1).decode('ascii').lower()
        if w in forbidden or w in seen_targets or not model.knows(w, 50):
            continue
        para = re.sub(r'\s*\([^)]*\)', '', match.group(2)[:450].decode('utf-8', errors='ignore'))
        sent = re.split(r'(?<=[.!?])\s+', para)[0]
        if len(sent) < 12 or len(sent) > 220:
            continue
        toks = english.tokenize(sent)
        if set(toks) & forbidden:
            continue
        masked = re.sub(r'\b' + re.escape(w) + r'\b', '____', sent, flags=re.I)
        signals.append({'target': w, 'clue': masked})
        seen_targets.add(w)
        if len(signals) >= max_pairs:
            break
    return signals


def build_concept_head_dataset(wiki_bytes, model, heldout, rng, max_len=24, extra_signals=()):
    """Build zero-leakage (ctx_ids, ctx_weights, target_ids, candidate_ids) for model.concept_U."""
    forbidden = holdout_forms(heldout)
    candidate_ids = np.array(
        [i for i, w in enumerate(model.words)
         if i >= 2 and w.isalpha() and w not in forbidden and model.knows(w, 50)],
        dtype=np.int64,
    )
    allowed_ids = set(int(i) for i in candidate_ids)
    allowed_words = {model.words[int(i)] for i in candidate_ids
                     if 3 <= len(model.words[int(i)]) <= 11 and model.words[int(i)] not in crossword._STOPWORDS}
    pairs = []
    for match in re.finditer(rb'(?m)^([A-Za-z]{3,11})\r?\n([^\r\n]+)', wiki_bytes):
        w = match.group(1).decode('ascii').lower()
        if w in forbidden or w not in model.index or model.index[w] not in allowed_ids:
            continue
        para = re.sub(r'\s*\([^)]*\)', '', match.group(2)[:900].decode('utf-8', errors='ignore'))
        truncated_para = len(match.group(2)) > 900
        for si, sent in enumerate(re.split(r'(?<=[.!?])\s+', para)[:4]):
            if len(sent) < 12 or len(sent) > 260:
                continue
            if truncated_para and not sent.rstrip().endswith(('.', '!', '?')):
                continue
            toks = english.tokenize(sent)
            if set(toks) & forbidden:
                continue
            cids = [model.index[t] for t in toks if t != w and t in model.index and model.index[t] > 1
                    and t not in crossword._STOPWORDS and t != '.' and len(t) >= 3 and model.knows(t, 5)]
            if len(cids) >= 2:
                pairs.append((model.index[w], cids[:max_len]))
                if si == 0:
                    pairs.append((model.index[w], cids[:max_len]))
    for off in range(0, len(wiki_bytes), 10_000_000):
        chunk_end = min(len(wiki_bytes), off + 2_000_000)
        chunk = wiki_bytes[off:chunk_end].decode('utf-8', errors='ignore')
        sents = re.split(r'(?<=[.!?])\s+|\n+', chunk)
        if off > 0:
            sents = sents[1:]
        if chunk_end < len(wiki_bytes) and sents:
            sents = sents[:-1]
        for sent in sents:
            if len(sent) < 20 or len(sent) > 220:
                continue
            toks = english.tokenize(sent)
            if set(toks) & forbidden:
                continue
            ctoks = [t for t in toks if t in allowed_words]
            if len(ctoks) < 4:
                continue
            ti = int(rng.integers(0, len(ctoks)))
            tw = ctoks[ti]
            others = [model.index[t] for j, t in enumerate(ctoks) if j != ti and t != tw]
            if len(others) >= 3:
                pairs.append((model.index[tw], others[:max_len]))
    for sig in filter_concept_signals(extra_signals, heldout):
        tw = sig['target'].lower()
        if tw in forbidden or tw not in model.index or model.index[tw] not in allowed_ids:
            continue
        toks = english.tokenize(sig['clue'])
        if set(toks) & forbidden:
            continue
        cids = [model.index[t] for t in toks if t != tw and t in model.index and model.index[t] > 1
                and t not in crossword._STOPWORDS and t != '.' and len(t) >= 3 and model.knows(t, 5)]
        if len(cids) >= 1:
            pairs.append((model.index[tw], cids[:max_len]))
            if len(cids) > 3 and max_len >= 3:
                pairs.append((model.index[tw], cids[:min(3, max_len)]))
    seen = np.maximum(model.seen.astype(np.float32), np.float32(1.0))
    idf = np.maximum(
        np.log((seen.max() + np.float32(10.0)) / (seen + np.float32(10.0))),
        np.float32(0.05),
    )
    n = len(pairs)
    ctx_ids = np.zeros((n, max_len), dtype=np.int64)
    ctx_wts = np.zeros((n, max_len), dtype=np.float32)
    tgt_ids = np.zeros(n, dtype=np.int64)
    for idx_p, (wid, cids) in enumerate(pairs):
        length = len(cids)
        ctx_ids[idx_p, :length] = cids
        w = idf[cids] * np.array([1.5 / (1.0 + 0.12 * i) for i in range(length)], dtype=np.float32)
        ctx_wts[idx_p, :length] = w / (w.sum() + np.float32(1e-9))
        tgt_ids[idx_p] = wid
    return ctx_ids, ctx_wts, tgt_ids, candidate_ids


def clue_ranker_examples(model, definitions, heldout):
    """Positive, clue and negative pools all exclude held-out inflection families."""
    forbidden = holdout_forms(heldout)
    vectors = model.concept_targets()
    eligible = [(i, word) for i, word in enumerate(model.words) if i > 1 and word.isalpha()
                and word not in forbidden and word not in crossword._STOPWORDS and model.knows(word, 50)]
    examples = []
    for word, clue in sorted(definitions.items()):
        word = word.lower()
        tokens = english.tokenize(clue)
        if word in forbidden or set(tokens) & forbidden or not model.knows(word, 50):
            continue
        clue_ids = [model.index[t] for t in tokens if t in model.index and len(t) >= 3
                    and t not in crossword._STOPWORDS and model.knows(t, 5) and model.index[t] > 1]
        if not clue_ids:
            continue
        pool = [i for i, candidate in eligible if len(candidate) == len(word) and candidate not in set(tokens)]
        if model.index[word] not in pool or len(pool) < 2:
            continue
        features = crossword.clue_ranker_features(model, clue_ids, pool, vectors)
        examples.append((word, features, pool.index(model.index[word]), tuple(pool), tuple(clue_ids)))
    return examples


def fit_clue_ranker(model, definitions, heldout, steps=600, regularization=.01, learning_rate=.05):
    """Fit seven shared coefficients only. Never update language weights/counts.

    This is an optional research decoder, not a passing qualification claim.
    Its defaults were studied on training-family development data only.
    """
    if not isinstance(steps, int) or steps <= 0 or not np.isfinite(regularization) or regularization < 0:
        raise ValueError('Invalid clue-ranker optimization settings')
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('Invalid clue-ranker learning rate')
    examples = clue_ranker_examples(model, definitions, heldout)
    if len(examples) < 2:
        raise ValueError('Insufficient clean clue-ranker examples')
    weights = np.zeros(7, dtype=np.float64)
    moment, variance = np.zeros(7), np.zeros(7)
    loss = None
    for step in range(1, steps + 1):
        gradient = np.zeros(7)
        loss = 0.
        for _, features, target, _, _ in examples:
            scores = features @ weights
            scores -= scores.max()
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum()
            loss -= float(np.log(probabilities[target] + 1e-9)) / len(examples)
            gradient += (probabilities @ features - features[target]) / len(examples)
        gradient += regularization * weights
        moment = .9 * moment + .1 * gradient
        variance = .999 * variance + .001 * gradient * gradient
        weights -= learning_rate * (moment / (1 - .9 ** step)) / (np.sqrt(variance / (1 - .999 ** step)) + 1e-8)
        if not np.isfinite(weights).all() or not np.isfinite(loss):
            raise ValueError('Nonfinite clue-ranker optimization; no coefficients installed')
    model.clue_ranker_weights = weights
    return {'decoder': 'shared-seven-signal-ranker-v1', 'examples': len(examples), 'steps': steps,
            'regularization': regularization, 'learning_rate': learning_rate, 'training_loss': loss,
            'official_test_clues_used': False}


def _fit_residual_infonce(queries, candidates, targets, reg, steps=60, lr=0.08, scale=8.0):
    """Fit residual contrastive projection M (d x d) shrinking toward I on allowed TRAIN data."""
    q = np.asarray(queries, dtype=np.float32)
    c = np.asarray(candidates, dtype=np.float32)
    c_t = np.ascontiguousarray(c.T)
    dim = q.shape[1]
    eye = np.eye(dim, dtype=np.float32)
    mat = eye.copy()
    moment = np.zeros_like(mat)
    variance = np.zeros_like(mat)
    n = np.float32(q.shape[0])
    sc = np.float32(scale)
    reg32 = np.float32(reg)
    b1, ob1 = np.float32(0.9), np.float32(0.1)
    b2, ob2 = np.float32(0.999), np.float32(0.001)
    c_tgt = c[targets]
    for step in range(1, steps + 1):
        logits = sc * ((q @ mat) @ c_t)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits, out=logits)
        probs /= probs.sum(axis=1, keepdims=True)
        grad = (sc / n) * (q.T @ (probs @ c - c_tgt)) + reg32 * (mat - eye)
        moment *= b1
        moment += ob1 * grad
        variance *= b2
        variance += ob2 * (grad * grad)
        b2_pow = (1.0 - 0.999 ** step) ** 0.5
        lr_t = np.float32(lr * b2_pow / (1.0 - 0.9 ** step))
        eps_t = np.float32(1e-8 * b2_pow)
        mat -= lr_t * moment / (np.sqrt(variance) + eps_t)
        if not np.isfinite(mat).all():
            raise ValueError('Nonfinite residual InfoNCE projection')
    return mat


def _fit_nonneg_map_weights(feature_mats, targets, reg=0.1, steps=200, lr=0.08):
    """Fit non-negative calibrated MAP weights over standardized feature columns."""
    dim = feature_mats[0].shape[1]
    weights = np.full(dim, 0.2, dtype=np.float64)
    moment = np.zeros(dim, dtype=np.float64)
    variance = np.zeros(dim, dtype=np.float64)
    n = len(feature_mats)
    loss = None
    for step in range(1, steps + 1):
        gradient = np.zeros(dim, dtype=np.float64)
        loss = 0.0
        for features, target in zip(feature_mats, targets):
            scores = features @ weights
            scores -= scores.max()
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum()
            loss -= float(np.log(probabilities[target] + 1e-9)) / n
            gradient += (probabilities @ features - features[target]) / n
        gradient += reg * weights
        moment = 0.9 * moment + 0.1 * gradient
        variance = 0.999 * variance + 0.001 * (gradient * gradient)
        weights -= lr * (moment / (1.0 - 0.9 ** step)) / (np.sqrt(variance / (1.0 - 0.999 ** step)) + 1e-8)
        weights = np.maximum(weights, 0.0)
        if not np.isfinite(weights).all() or not np.isfinite(loss):
            raise ValueError('Nonfinite clue-bridge optimization; no coefficients installed')
    return weights, loss


_SUBJ_DEF_RE = re.compile(r"^\s*(?:(?:a|an|the)\s+)?([a-z]{3,11})\s+(?:is|are|was|were)\b", re.I)
_TITLE_PAREN_RE = re.compile(r"^([a-z]{3,11})\s*\([^)]{1,40}\)$", re.I)


def scrub_non_definitional_paragraphs(text, heldout, scrub_clues=()):
    """Remove held-out article lead paragraphs, definitional sentences, and explicit clues."""
    if not text:
        return [], 0, 0
    forbidden = holdout_forms(heldout)
    clue_res = []
    for clue in scrub_clues or ():
        if not isinstance(clue, str):
            continue
        norm_clue = re.sub(r"\s+", " ", clue).strip().lower()
        parts = norm_clue.split("____")
        if sum(len(p.strip()) for p in parts) < 10:
            continue
        pat = r"\S+".join(re.escape(p) for p in parts)
        clue_res.append(re.compile(pat))
    kept = []
    scrubbed_leads = 0
    scrubbed_defs = 0
    skip_next = False
    for line in text.replace("\r\n", "\n").split("\n"):
        s = line.strip()
        if not s:
            skip_next = False
            continue
        if forbidden:
            m_title = _TITLE_PAREN_RE.match(s) if len(s) <= 64 else None
            if (len(s) <= 24 and s.isalpha() and s.lower() in forbidden) or (m_title and m_title.group(1).lower() in forbidden):
                skip_next = True
                scrubbed_leads += 1
                continue
        if skip_next:
            skip_next = False
            continue
        out_sents = []
        for sent in re.split(r"(?<=[.!?])\s+", s):
            if not sent:
                continue
            if forbidden:
                m1 = _SUBJ_DEF_RE.match(sent)
                if m1 and m1.group(1).lower() in forbidden:
                    scrubbed_defs += 1
                    continue
                m2 = crossword._DEF_RE.search(sent)
                if m2 and m2.group(1).lower() in forbidden:
                    scrubbed_defs += 1
                    continue
            if clue_res:
                norm_s = re.sub(r"\s+", " ", sent).strip().lower()
                if any(cre.search(norm_s) for cre in clue_res):
                    scrubbed_defs += 1
                    continue
            out_sents.append(sent)
        if out_sents:
            kept.append(" ".join(out_sents))
    return kept, scrubbed_leads, scrubbed_defs


def fit_distributional_space(model, heldout, wiki_bytes=b"", extra_texts=(), scrub_clues=(),
                             window=15, k_cooc=384, k_svd=256):
    """Build compact zero-leakage ±window distributional stats + PPMI-SVD CSLS persisted on model."""
    for name, val in (("window", window), ("k_cooc", k_cooc), ("k_svd", k_svd)):
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 1:
            raise ValueError(f"Invalid {name} parameter")
    window, k_cooc, k_svd = int(window), int(k_cooc), int(k_svd)
    v = len(model.words)
    if v < 4:
        raise ValueError("Vocabulary too small for distributional space")

    prev_dist = (
        getattr(model, "dist_cooc_idx", None),
        getattr(model, "dist_cooc_val", None),
        getattr(model, "dist_row_sum", None),
        getattr(model, "dist_U", None),
        getattr(model, "dist_hub", None),
    )
    try:
        idx_map = model.index
        dot_id = idx_map.get(".", -1)
        paras = []
        scrubbed_leads = scrubbed_defs = 0
        if wiki_bytes:
            w_text = wiki_bytes.decode("utf-8", errors="ignore") if isinstance(wiki_bytes, (bytes, bytearray)) else str(wiki_bytes)
            p_w, sl, sd = scrub_non_definitional_paragraphs(w_text, heldout, scrub_clues=scrub_clues)
            paras.extend(p_w)
            scrubbed_leads += sl
            scrubbed_defs += sd
        for extra in extra_texts or ():
            if not extra:
                continue
            p_e, sl, sd = scrub_non_definitional_paragraphs(str(extra), heldout, scrub_clues=scrub_clues)
            paras.extend(p_e)
            scrubbed_leads += sl
            scrubbed_defs += sd

        cooc = np.zeros((v, v), dtype=np.float32)
        buf = []
        total_toks = 0

        def _flush(b):
            if len(b) < 2:
                return
            arr = np.asarray(b, dtype=np.int32)
            run_ok = None
            for d in range(1, min(window + 1, len(arr))):
                a, c = arr[:-d], arr[d:]
                ok = (a >= 0) & (c >= 0)
                run_ok = ok if d == 1 else (run_ok[:-1] & ok)
                aa, cc = a[run_ok], c[run_ok]
                if len(aa):
                    w = np.float32(1.0 / (d ** 0.5))
                    np.add.at(cooc, (aa, cc), w)
                    np.add.at(cooc, (cc, aa), w)

        for para in paras:
            ids = [idx_map[t] for t in english.tokenize(para)
                   if t in idx_map and idx_map[t] > 1 and idx_map[t] != dot_id]
            if len(ids) >= 2:
                buf.extend(ids)
                buf.append(-1)
                total_toks += len(ids)
                if len(buf) >= 600_000:
                    _flush(buf)
                    buf.clear()
        _flush(buf)
        del paras, buf

        row_sum = cooc.sum(axis=1).astype(np.float32)
        tot_w = float(row_sum.sum())
        if tot_w <= 0.0:
            raise ValueError("No distributional co-occurrences extracted")

        # Keep top-k_cooc non-stopword context columns per row ranked by C[w, c] / sqrt(row_sum[c]).
        content_mask = np.array([
            i > 1 and i != dot_id and w.isalpha() and len(w) >= 3 and w not in crossword._STOPWORDS
            for i, w in enumerate(model.words)
        ], dtype=bool)
        content_ids = np.flatnonzero(content_mask)
        k_eff = min(k_cooc, max(1, len(content_ids)))
        idx_dtype = np.uint16 if v < 65535 else np.uint32
        dist_cooc_idx = np.full((v, k_eff), v, dtype=idx_dtype)
        dist_cooc_val = np.zeros((v, k_eff), dtype=np.float16)
        if len(content_ids):
            col_scale = np.float32(1.0) / np.sqrt(np.maximum(row_sum[content_ids], np.float32(1.0)))
            for s in range(0, v, 1024):
                e = min(v, s + 1024)
                sub = cooc[s:e][:, content_ids]
                scored = sub * col_scale[None, :]
                if scored.shape[1] > k_eff:
                    top_local = np.argpartition(scored, -k_eff, axis=1)[:, -k_eff:]
                else:
                    top_local = np.broadcast_to(np.arange(scored.shape[1], dtype=np.int64), (e - s, scored.shape[1]))
                rows_ar = np.arange(e - s)[:, None]
                vals = sub[rows_ar, top_local]
                g_ids = content_ids[top_local]
                pos_mask = vals > 0.0
                dist_cooc_idx[s:e] = np.where(pos_mask, g_ids, v).astype(idx_dtype)
                dist_cooc_val[s:e] = np.where(pos_mask, np.minimum(vals, np.float32(65504.0)), np.float32(0.0)).astype(np.float16)

        # In-place Shifted-PPMI (alpha=0.75, shift=log(2)) + randomized SVD (p=0.5).
        col_alpha = np.power(np.maximum(row_sum, np.float32(1e-9)), np.float32(0.75))
        col_prob = (col_alpha / col_alpha.sum()).astype(np.float32)
        row_prob = (np.maximum(row_sum, np.float32(1e-9)) / np.float32(tot_w)).astype(np.float32)
        np.divide(cooc, np.float32(tot_w), out=cooc)
        np.divide(cooc, row_prob[:, None], out=cooc)
        np.divide(cooc, col_prob[None, :], out=cooc)
        np.maximum(cooc, np.float32(1e-12), out=cooc)
        np.log(cooc, out=cooc)
        cooc -= np.float32(np.log(2.0))
        np.maximum(cooc, np.float32(0.0), out=cooc)

        k_svd_eff = min(k_svd, max(2, v - 2))
        ov = min(32, max(0, v - k_svd_eff))
        rng = np.random.default_rng(20261209)
        omega = rng.standard_normal((v, k_svd_eff + ov)).astype(np.float32)
        q_mat, _ = np.linalg.qr(cooc @ omega, mode="reduced")
        for _ in range(2):
            q_mat, _ = np.linalg.qr(cooc.T @ q_mat, mode="reduced")
            q_mat, _ = np.linalg.qr(cooc @ q_mat, mode="reduced")
        u_b, s_vals, _ = np.linalg.svd(q_mat.T @ cooc, full_matrices=False)
        u_svd = (q_mat @ u_b[:, :k_svd_eff]) * np.sqrt(np.maximum(s_vals[:k_svd_eff], np.float32(1e-9)))[None, :]
        u_svd = u_svd.astype(np.float32)
        u_svd /= np.linalg.norm(u_svd, axis=1, keepdims=True) + np.float32(1e-9)
        del cooc, q_mat, omega

        # CSLS hubness penalty over non-heldout reference words.
        forbidden = holdout_forms(heldout)
        ref_ids = np.array([
            i for i, w in enumerate(model.words)
            if i > 1 and w.isalpha() and w not in forbidden and row_sum[i] > 0
        ], dtype=np.int64)
        if len(ref_ids) == 0:
            ref_ids = np.arange(v, dtype=np.int64)
        sub_ref = rng.choice(ref_ids, size=min(4000, len(ref_ids)), replace=False) if len(ref_ids) > 4000 else ref_ids
        k_hub = min(20, len(sub_ref))
        dist_hub = np.zeros(v, dtype=np.float32)
        u_ref = u_svd[sub_ref]
        for s in range(0, v, 2000):
            e = min(v, s + 2000)
            sims = u_svd[s:e] @ u_ref.T
            if sims.shape[1] > k_hub:
                topk = np.partition(sims, -k_hub, axis=1)[:, -k_hub:]
            else:
                topk = sims
            dist_hub[s:e] = topk.mean(axis=1)

        model.dist_cooc_idx = dist_cooc_idx
        model.dist_cooc_val = dist_cooc_val
        model.dist_row_sum = row_sum
        model.dist_U = u_svd.astype(np.float16)
        model.dist_hub = dist_hub
        model.validate_distributional()
    except BaseException:
        (model.dist_cooc_idx, model.dist_cooc_val, model.dist_row_sum,
         model.dist_U, model.dist_hub) = prev_dist
        raise

    return {
        "window": window, "k_cooc": k_eff, "k_svd": k_svd_eff,
        "tokens": total_toks, "nnz_rows": int((row_sum > 0).sum()),
        "scrubbed_leads": scrubbed_leads, "scrubbed_defs": scrubbed_defs,
        "official_test_clues_used": False,
    }


def fit_clue_bridge(model, heldout, definitions=None, steps=60, regularization=.5,
                    learning_rate=.08, reg_e=.5, reg_ho=1.0, scale=8.0, inner_folds=3,
                    calibration_definitions=None):
    """Fit bridge centering stats and optional OOF-stacked residual-InfoNCE MAP bridge on TRAIN data only.

    No clue labels, candidate eligibility bank, or per-word learned table is saved.
    """
    if model.clue_ranker_weights is None:
        raise ValueError('Bidirectional bridge requires the shared clue ranker')
    model.validate_distributional()
    def _is_real(val):
        return isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool) and bool(np.isfinite(val))
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0 or not _is_real(regularization) or regularization < 0:
        raise ValueError('Invalid clue-bridge optimization settings')
    if not _is_real(learning_rate) or learning_rate <= 0:
        raise ValueError('Invalid clue-bridge learning rate')
    if not _is_real(reg_e) or reg_e < 0 or not _is_real(reg_ho) or reg_ho < 0 or not _is_real(scale) or scale <= 0:
        raise ValueError('Invalid clue-bridge projection regularization settings')
    if not isinstance(inner_folds, int) or isinstance(inner_folds, bool) or inner_folds < 1:
        raise ValueError('Invalid clue-bridge inner_folds setting')
    forbidden = holdout_forms(heldout)
    allowed = [i for i, word in enumerate(model.words) if i > 1 and word.isalpha()
               and word not in forbidden and model.knows(word, 50)]
    if len(allowed) < 2:
        raise ValueError('Insufficient allowed bridge reference vocabulary')
    h_allowed = model.clue_hidden_vectors(allowed).astype(np.float64)
    o_allowed = model.W2.T[allowed].astype(np.float64)
    e_allowed = model.E[allowed].astype(np.float64)
    centers = np.stack((h_allowed.mean(0), o_allowed.mean(0))).astype(np.float64)
    e_center = e_allowed.mean(0).astype(np.float64)
    if not np.isfinite(centers).all() or not np.isfinite(e_center).all():
        raise ValueError('Nonfinite clue-bridge centers')
    ref_sha = hashlib.sha256('\n'.join(model.words[i] for i in allowed).encode()).hexdigest()
    if definitions is None:
        model.clue_bridge_centers = centers
        model.clue_bridge_e_center = None
        model.clue_bridge_proj_e = None
        model.clue_bridge_proj_ho = None
        model.clue_bridge_proj_oh = None
        model.clue_bridge_weights = None
        return {'decoder': 'bidirectional-frozen-lm-v1', 'reference_count': len(allowed),
                'reference_words_sha256': ref_sha, 'blend': 1., 'official_test_clues_used': False}

    prev_state = (
        getattr(model, 'clue_bridge_centers', None),
        getattr(model, 'clue_bridge_e_center', None),
        getattr(model, 'clue_bridge_proj_e', None),
        getattr(model, 'clue_bridge_proj_ho', None),
        getattr(model, 'clue_bridge_proj_oh', None),
        getattr(model, 'clue_bridge_weights', None),
    )
    try:
        model.clue_bridge_centers = centers
        model.clue_bridge_e_center = None
        model.clue_bridge_proj_e = None
        model.clue_bridge_proj_ho = None
        model.clue_bridge_proj_oh = None
        model.clue_bridge_weights = None

        a_pos = {idx: pos for pos, idx in enumerate(allowed)}
        h_a = h_allowed - centers[0]
        o_a = o_allowed - centers[1]
        e_a = e_allowed - e_center
        h_a /= np.linalg.norm(h_a, axis=1, keepdims=True) + 1e-9
        o_a /= np.linalg.norm(o_a, axis=1, keepdims=True) + 1e-9
        e_a /= np.linalg.norm(e_a, axis=1, keepdims=True) + 1e-9
        v_mat = model.concept_targets().astype(np.float64)
        v_a = v_mat[allowed]
        u_raw = getattr(model, 'concept_U', None)
        has_concept_u = u_raw is not None and u_raw.shape == v_mat.shape

        eligible = [(i, word) for i, word in enumerate(model.words) if i > 1 and word.isalpha()
                    and word not in forbidden and word not in crossword._STOPWORDS and model.knows(word, 50)]
        by_len = {}
        for i, word in eligible:
            by_len.setdefault(len(word), []).append((i, word))
        seen = np.maximum(model.seen.astype(np.float64), 1.0)

        def _clue_weights(c_arr):
            idf = np.maximum(np.log((seen.max() + 10.0) / (seen[c_arr] + 10.0)), 0.05)
            pos = np.array([1.5 / (1.0 + 0.20 * i) for i in range(len(c_arr))], dtype=np.float64)
            w = idf * pos
            return w / (w.sum() + 1e-9)

        raw_items = []
        extra_ids = []
        extra_seen = set()
        for word, clue in sorted(definitions.items()):
            word = word.lower()
            tokens = english.tokenize(clue)
            if word in forbidden or set(tokens) & forbidden or not model.knows(word, 50):
                continue
            tid = model.index[word]
            if tid not in a_pos:
                continue
            clue_ids = [model.index[t] for t in tokens if t in model.index and len(t) >= 3
                        and t not in crossword._STOPWORDS and model.knows(t, 5) and model.index[t] > 1]
            if not clue_ids:
                continue
            tok_set = set(tokens)
            pool = [i for i, cand in by_len.get(len(word), ()) if cand not in tok_set]
            if tid not in pool or len(pool) < 2:
                continue
            for cid in clue_ids:
                if cid not in a_pos and cid not in extra_seen:
                    extra_seen.add(cid)
                    extra_ids.append(cid)
            raw_items.append((word, clue, tid, clue_ids, pool))

        if extra_ids:
            base_n = len(a_pos)
            for off, cid in enumerate(extra_ids):
                a_pos[cid] = base_n + off
            h_ex = model.clue_hidden_vectors(extra_ids).astype(np.float64) - centers[0]
            o_ex = model.W2.T[extra_ids].astype(np.float64) - centers[1]
            e_ex = model.E[extra_ids].astype(np.float64) - e_center
            h_ex /= np.linalg.norm(h_ex, axis=1, keepdims=True) + 1e-9
            o_ex /= np.linalg.norm(o_ex, axis=1, keepdims=True) + 1e-9
            e_ex /= np.linalg.norm(e_ex, axis=1, keepdims=True) + 1e-9
            h_a = np.vstack((h_a, h_ex))
            o_a = np.vstack((o_a, o_ex))
            e_a = np.vstack((e_a, e_ex))
            v_a = np.vstack((v_a, v_mat[extra_ids]))

        examples = []
        for word, clue, tid, clue_ids, pool in raw_items:
            c_arr = np.asarray(clue_ids, dtype=np.int64)
            p_arr = np.asarray(pool, dtype=np.int64)
            wt = _clue_weights(c_arr)
            c_pos = [a_pos[i] for i in clue_ids]
            q_o = (o_a[c_pos] * wt[:, None]).sum(0)
            q_h = (h_a[c_pos] * wt[:, None]).sum(0)
            q_e = (e_a[c_pos] * wt[:, None]).sum(0)
            q_o_u = q_o / (np.linalg.norm(q_o) + 1e-9)
            q_h_u = q_h / (np.linalg.norm(q_h) + 1e-9)
            q_e_u = q_e / (np.linalg.norm(q_e) + 1e-9)

            h_c_arr = c_arr[:2]
            h_c_pos = c_pos[:2]
            h_wt = _clue_weights(h_c_arr)
            qh_o = (o_a[h_c_pos] * h_wt[:, None]).sum(0)
            qh_h = (h_a[h_c_pos] * h_wt[:, None]).sum(0)
            qh_e = (e_a[h_c_pos] * h_wt[:, None]).sum(0)
            qh_o_u = qh_o / (np.linalg.norm(qh_o) + 1e-9)
            qh_h_u = qh_h / (np.linalg.norm(qh_h) + 1e-9)
            qh_e_u = qh_e / (np.linalg.norm(qh_e) + 1e-9)

            p_pos = [a_pos[i] for i in pool]
            h_p, o_p, e_p = h_a[p_pos], o_a[p_pos], e_a[p_pos]
            u_e = e_p @ q_e_u
            u_ho = h_p @ q_o_u
            u_oh = o_p @ q_h_u
            max_e = (e_p @ e_a[c_pos].T).max(axis=1)
            max_ho = (h_p @ o_a[c_pos].T).max(axis=1)
            max_oh = (o_p @ h_a[c_pos].T).max(axis=1)
            log_seen = np.log1p(model.seen[p_arr].astype(np.float64)) / 10.0
            base_raw = np.column_stack((u_e, u_ho, u_oh, max_e, max_ho, max_oh, log_seen))
            examples.append((word, clue, p_pos, c_pos, c_arr, pool.index(tid), a_pos[tid],
                             q_e_u, q_h_u, q_o_u, qh_e_u, qh_h_u, qh_o_u, base_raw, p_arr))

        if len(examples) < 2:
            raise ValueError('Insufficient clean clue-bridge examples')

        q_e_all = np.stack([ex[7] for ex in examples])
        q_h_all = np.stack([ex[8] for ex in examples])
        q_o_all = np.stack([ex[9] for ex in examples])
        qh_e_all = np.stack([ex[10] for ex in examples])
        qh_h_all = np.stack([ex[11] for ex in examples])
        qh_o_all = np.stack([ex[12] for ex in examples])
        tgt_allowed = np.asarray([ex[6] for ex in examples], dtype=np.int64)

        fams = definition_families({ex[0]: '' for ex in examples})
        buckets = [int(hashlib.sha256(('bridge-inner:' + fams[ex[0]]).encode()).hexdigest()[:8], 16) % inner_folds
                   for ex in examples]
        active_buckets = sorted({b for b in buckets if any(k != b for k in buckets)})

        # Always evaluate the actual trained concept_U (or concept_targets fallback);
        # never discard Wikipedia-trained concept_U with an empty-corpus OOF proxy.
        u_eval = u_raw.astype(np.float64) if has_concept_u else v_mat
        u_eval_n = u_eval / (np.linalg.norm(u_eval, axis=1, keepdims=True) + 1e-9)

        logp_is, logp_are, logp_sing, logp_the = crossword._lm_syntactic_priors(model)

        def _assemble_features(ex_idx, m_e_cur, m_ho_cur, m_oh_cur):
            _, clue_txt, p_pos, c_pos, c_arr, _, _, q_e_u, q_h_u, q_o_u, _, _, _, base_raw, p_arr = examples[ex_idx]
            s_e = e_a[p_pos] @ (q_e_u @ m_e_cur)
            s_ho = h_a[p_pos] @ (q_o_u @ m_ho_cur)
            s_oh = o_a[p_pos] @ (q_h_u @ m_oh_cur)
            pm_e = (e_a[p_pos] @ (e_a[c_pos] @ m_e_cur).T).max(axis=1)
            pm_ho = (h_a[p_pos] @ (o_a[c_pos] @ m_ho_cur).T).max(axis=1)
            pm_oh = (o_a[p_pos] @ (h_a[c_pos] @ m_oh_cur).T).max(axis=1)
            wt = _clue_weights(c_arr)
            q_u = (u_eval[c_arr] * wt[:, None]).sum(0)
            q_u /= np.linalg.norm(q_u) + 1e-9
            s_cu = v_a[p_pos] @ q_u
            max_cu = (v_a[p_pos] @ u_eval_n[c_arr].T).max(axis=1)
            is_plural = bool(re.search(r"____\s+are\b", clue_txt or "", re.I))
            pos_verb = logp_are[p_arr] if is_plural else logp_is[p_arr]
            pos_det = logp_the[p_arr] if is_plural else logp_sing[p_arr]
            dist_feats = crossword._distributional_clue_features(model, c_arr, p_arr)
            return crossword._zscore_columns(np.column_stack((
                base_raw, s_e, s_ho, s_oh, pm_e, pm_ho, pm_oh, s_cu, max_cu,
                pos_verb, pos_det, dist_feats,
            )))

        oof_features = [None] * len(examples)
        if len(active_buckets) >= 2 and len(examples) >= 3:
            for b in active_buckets:
                tr = [i for i, k in enumerate(buckets) if k != b]
                va = [i for i, k in enumerate(buckets) if k == b]
                qe_tr = np.concatenate((q_e_all[tr], qh_e_all[tr]), axis=0)
                qo_tr = np.concatenate((q_o_all[tr], qh_o_all[tr]), axis=0)
                qh_tr = np.concatenate((q_h_all[tr], qh_h_all[tr]), axis=0)
                tg_tr = np.concatenate((tgt_allowed[tr], tgt_allowed[tr]), axis=0)
                m_e_b = _fit_residual_infonce(qe_tr, e_a, tg_tr, reg_e, steps=steps, lr=learning_rate, scale=scale).astype(np.float64)
                m_ho_b = _fit_residual_infonce(qo_tr, h_a, tg_tr, reg_ho, steps=steps, lr=learning_rate, scale=scale).astype(np.float64)
                m_oh_b = _fit_residual_infonce(qh_tr, o_a, tg_tr, reg_ho, steps=steps, lr=learning_rate, scale=scale).astype(np.float64)
                for i in va:
                    oof_features[i] = _assemble_features(i, m_e_b, m_ho_b, m_oh_b)
        else:
            qe_tr = np.concatenate((q_e_all, qh_e_all), axis=0)
            qo_tr = np.concatenate((q_o_all, qh_o_all), axis=0)
            qh_tr = np.concatenate((q_h_all, qh_h_all), axis=0)
            tg_tr = np.concatenate((tgt_allowed, tgt_allowed), axis=0)
            m_e_in = _fit_residual_infonce(qe_tr, e_a, tg_tr, reg_e, steps=steps, lr=learning_rate, scale=scale).astype(np.float64)
            m_ho_in = _fit_residual_infonce(qo_tr, h_a, tg_tr, reg_ho, steps=steps, lr=learning_rate, scale=scale).astype(np.float64)
            m_oh_in = _fit_residual_infonce(qh_tr, o_a, tg_tr, reg_ho, steps=steps, lr=learning_rate, scale=scale).astype(np.float64)
            for i in range(len(examples)):
                oof_features[i] = _assemble_features(i, m_e_in, m_ho_in, m_oh_in)

        if calibration_definitions is not None:
            cal_words = {w.lower() for w in calibration_definitions}
            cal_idx = [i for i, ex in enumerate(examples) if ex[0] in cal_words]
            if len(cal_idx) < 2:
                cal_idx = list(range(len(examples)))
        else:
            cal_idx = list(range(len(examples)))
        cal_features = [oof_features[i] for i in cal_idx]
        cal_targets = [examples[i][5] for i in cal_idx]
        weights, loss = _fit_nonneg_map_weights(cal_features, cal_targets, reg=regularization, steps=max(steps, 160), lr=learning_rate)

        qe_full = np.concatenate((q_e_all, qh_e_all), axis=0)
        qo_full = np.concatenate((q_o_all, qh_o_all), axis=0)
        qh_full = np.concatenate((q_h_all, qh_h_all), axis=0)
        tg_full = np.concatenate((tgt_allowed, tgt_allowed), axis=0)
        proj_e = _fit_residual_infonce(qe_full, e_a, tg_full, reg_e, steps=steps, lr=learning_rate, scale=scale)
        proj_ho = _fit_residual_infonce(qo_full, h_a, tg_full, reg_ho, steps=steps, lr=learning_rate, scale=scale)
        proj_oh = _fit_residual_infonce(qh_full, o_a, tg_full, reg_ho, steps=steps, lr=learning_rate, scale=scale)
    except BaseException:
        (model.clue_bridge_centers, model.clue_bridge_e_center, model.clue_bridge_proj_e,
         model.clue_bridge_proj_ho, model.clue_bridge_proj_oh, model.clue_bridge_weights) = prev_state
        raise

    model.clue_bridge_centers = centers
    model.clue_bridge_e_center = e_center
    model.clue_bridge_proj_e = proj_e
    model.clue_bridge_proj_ho = proj_ho
    model.clue_bridge_proj_oh = proj_oh
    model.clue_bridge_weights = weights
    model.validate_clue_bridge()
    return {'decoder': 'bidirectional-residual-infonce-map-v4', 'reference_count': len(allowed),
            'reference_words_sha256': ref_sha, 'examples': len(examples), 'steps': steps,
            'regularization': regularization, 'reg_e': reg_e, 'reg_ho': reg_ho, 'scale': scale,
            'learning_rate': learning_rate, 'training_loss': loss,
            'weight_dim': english.CLUE_BRIDGE_WEIGHT_DIM, 'official_test_clues_used': False}


def finish_training(model, output, definitions, heldout, started, clue_ranker=False, clue_bridge=False,
                    calibration_definitions=None, dist_wiki_stream=None, dist_extra_texts=(),
                    dist_heldout=None):
    """Freeze the language-phase clock before optional decoder fitting or saving."""
    language_end = time.monotonic()
    language_seconds = language_end - started
    ranker_defs = calibration_definitions if calibration_definitions is not None else definitions
    ranker_report = fit_clue_ranker(model, ranker_defs, heldout) if clue_ranker or clue_bridge else None
    if clue_bridge:
        if dist_wiki_stream is not None:
            dist_wiki_stream.seek(0)
            dist_wiki_bytes = dist_wiki_stream.read()
            d_held = set(dist_heldout) if dist_heldout is not None else (set(heldout) | (set(calibration_definitions) if calibration_definitions else set()))
            cal_clues = tuple(calibration_definitions.values()) if calibration_definitions else ()
            ranker_report['distributional'] = fit_distributional_space(
                model, d_held, wiki_bytes=dist_wiki_bytes, extra_texts=dist_extra_texts,
                scrub_clues=cal_clues,
            )
            del dist_wiki_bytes
        if calibration_definitions is not None:
            ranker_report['bridge'] = fit_clue_bridge(
                model, heldout, definitions=definitions, calibration_definitions=calibration_definitions
            )
        else:
            ranker_report['bridge'] = fit_clue_bridge(model, heldout, definitions=definitions)
    decoder_seconds = time.monotonic() - language_end if clue_ranker or clue_bridge else 0.
    model, digest = save_final_snapshot(model, output)
    timing = {'training_seconds': language_seconds, 'decoder_training_seconds': decoder_seconds,
              'two_hour_training_complete': language_seconds >= 7200}
    return model, digest, ranker_report, timing


def heldout_text_windows(tokens, model, heldout, complete_start=True, complete_end=True):
    """Drop whole sentences containing a held-out answer; never join across drops.

    This prevents new exposure in this pass, not exposure in the original model.
    Random byte chunks also discard their incomplete edge sentences.
    """
    bos, unk = model.index[english.BOS], model.index[english.UNK]
    heldout = holdout_forms(heldout)
    contexts, targets, sentence = [], [], []
    first = True
    for token in list(tokens) + ([None] if complete_end else []):
        if token is not None:
            sentence.append(token)
        if token not in ('.', None):
            continue
        if (not first or complete_start) and sentence and not (set(sentence) & heldout):
            x, y = model.windows(model.ids(sentence), bos)
            keep = y != unk
            contexts.extend(x[keep]); targets.extend(y[keep])
        sentence = []
        first = False
    return (np.asarray(contexts, dtype=np.int64).reshape((-1, english.CONTEXT)),
            np.asarray(targets, dtype=np.int64))


def banks(model, wiki, snapshot=None):
    words = [w for w in model.words if w.isalpha() and 3 <= len(w) <= 11]
    if snapshot is None:
        snapshot, _ = input_snapshot(wiki)
    words = crossword.common_noun_words(snapshot, words)
    definitions = crossword.article_lead_definitions(snapshot, words)
    families = definition_families(definitions)
    train, test = {}, {}
    for w, sentence in sorted(definitions.items()):
        masked = re.sub(r'\b' + re.escape(w) + r'\b', '____', sentence, flags=re.I)
        if '____' not in masked:
            continue
        family = families[w]
        dest = test if int(hashlib.sha256(family.encode()).hexdigest()[:8], 16) % 2 == 0 else train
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


def evaluate(model, valid, test, full=False, book_tokens=None):
    faraday = {}
    for name in ('candle', 'forces'):
        tokens = (book_tokens[name] if book_tokens is not None else
                  english.tokenize((ROOT / 'books' / (name + '.txt')).read_text(encoding='utf-8')))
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
    protected_world = (ROOT / 'saves/world.json.gz').resolve()
    baseline = Path(args.baseline).resolve()
    if out in (protected, protected_world, baseline) or not out.exists():
        raise ValueError('Output must be an existing disposable candidate, distinct from baseline and live NPZ')
    directory = out.parent
    if any((directory / name).exists() for name in (
            'definition-banks.json', 'english-final.json', 'english-reports.jsonl',
            'tier-eligible-evaluation-banks.json', 'crossword-tier-aware-before.json', 'english-start.npz')):
        raise FileExistsError('Use a fresh run directory; existing run artifacts are immutable')
    lock = directory / 'english-training.lock'
    # Exclusive lock prevents accidental concurrent writes to this candidate.
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    frozen_streams = []
    try:
        try:
            os.write(fd, str(os.getpid()).encode())
        finally:
            os.close(fd)
        start_hashes = {str(p): sha(p) for p in (protected, baseline, ROOT / 'saves/world.json.gz')}
        initial_bytes, initial_digest = input_snapshot(out)
        model = english.English.load(io.BytesIO(initial_bytes))
        initial_file = directory / 'english-start.npz'
        with initial_file.open('xb') as f:
            f.write(initial_bytes)
        del initial_bytes
        baseline_bytes, baseline_digest = input_snapshot(baseline)
        baseline_model = english.English.load(io.BytesIO(baseline_bytes))
        del baseline_bytes
        if baseline_digest != start_hashes[str(protected)]:
            raise ValueError('Baseline must be an exact backup of the protected English checkpoint')
        run_source = source_identity()
        wiki = ROOT / 'data/english/SimpleWikipedia.txt'
        stories = Path(args.stories)
        validation = Path(args.valid).resolve()
        valid_bytes, valid_digest = input_snapshot(validation)
        valid = english.tokenize(valid_bytes.decode('utf-8')[:200_000])
        del valid_bytes
        wiki_bytes, wiki_digest = input_snapshot(wiki)
        wiki_stream, training_wiki_digest, wiki_size = freeze_stream(wiki, directory, snapshot=wiki_bytes)
        frozen_streams.append(wiki_stream)
        assert training_wiki_digest == wiki_digest
        definitions, train, test = banks(model, wiki, snapshot=wiki_bytes)
        story_stream, stories_digest, stories_size = freeze_stream(stories, directory)
        frozen_streams.append(story_stream)
        book_tokens, snapshot_hashes = {}, {str(validation): valid_digest, str(wiki.resolve()): wiki_digest}
        for name in ('candle', 'forces'):
            path = ROOT / 'books' / (name + '.txt')
            raw, digest = input_snapshot(path)
            book_tokens[name] = english.tokenize(raw.decode('utf-8'))
            snapshot_hashes[str(path.resolve())] = digest
        definitions_digest = freeze_json(directory / 'definition-banks.json', {'train': train, 'test': test})
        roles = {'wiki': wiki, 'stories': stories, 'validation': validation, 'baseline': baseline,
                 'starting_candidate': initial_file,
                 'definitions': directory / 'definition-banks.json', 'candle': ROOT / 'books/candle.txt',
                 'forces': ROOT / 'books/forces.txt', 'tier_banks': directory / 'tier-eligible-evaluation-banks.json',
                 'tier_baseline': directory / 'crossword-tier-aware-before.json'}
        provenance = {'source': run_source,
                      'roles': {r: str(p.resolve()) for r, p in roles.items()},
                      'inputs': {str(stories.resolve()): stories_digest, str(initial_file): initial_digest}}
        provenance['inputs'].update(snapshot_hashes)
        provenance['inputs'].update({str(baseline): baseline_digest,
                                     str((directory / 'definition-banks.json').resolve()): definitions_digest})
        # Freeze eligible evaluation words and paired baseline results before training.
        from tools.roadmap_crossword_validation import make_banks, evaluate as tier_evaluate
        tier_banks = make_banks(baseline_model, test)
        bank_file = directory / 'tier-eligible-evaluation-banks.json'
        tier_digest = freeze_json(bank_file, tier_banks)
        before = {'stage': 'baseline', 'bank_sha256': tier_digest,
                  'baseline_sha256': baseline_digest, 'definitions_sha256': definitions_digest,
                  'source': run_source, 'bank_sizes': {t: len(b) for t, b in tier_banks.items()},
                  **tier_evaluate(baseline_model, tier_banks)}
        before_digest = freeze_json(directory / 'crossword-tier-aware-before.json', before)
        provenance['inputs'].update({str(bank_file): tier_digest,
                                     str((directory / 'crossword-tier-aware-before.json').resolve()): before_digest})
        verify_report_binding({'stage': 'final', 'candidate_sha256': sha(out),
                               'starting_candidate_sha256': initial_digest, 'provenance': provenance},
                              out, directory / 'definition-banks.json')
        report = {'stage': 'before', **evaluate(model, valid, test, full=True, book_tokens=book_tokens)}
        append(directory / 'english-reports.jsonl', report)
        print(json.dumps(report), flush=True)
        train_lm, train_cal = split_train_calibration(train, set(test))
        lm_heldout = set(test) | set(train_cal)
        signals = [{"clue": clue, "target": w} for w, clue in train_lm.items()]
        for seed in range(101, 125):
            puzzle = crossword.generate_crossword(train_lm, tier=1, seed=seed)
            result = crossword.solve_crossword(puzzle.view(), model)
            signals.extend(crossword.clue_to_concept_signals(puzzle.grade(result['board'])))
        signals = filter_concept_signals(signals, lm_heldout)
        wiki_sigs = wiki_concept_signals(wiki_bytes, model, lm_heldout)
        cx, cy = multiview_concept_windows(model, wiki_sigs + signals)
        text = '\n'.join(definitions[w] for w in train_lm)
        dx, dy = heldout_text_windows(english.tokenize(text), model, lm_heldout)
        rng = np.random.default_rng(20261204)
        ch_ctx, ch_wts, ch_tgt, ch_cands = build_concept_head_dataset(
            wiki_bytes, model, lm_heldout, rng, extra_signals=signals
        )
        del wiki_bytes
        forbidden = holdout_forms(test)
        excluded_outputs = np.asarray([i for i, word in enumerate(model.words) if word in forbidden], dtype=np.int64)
        if not len(cy):
            append(directory / 'english-reports.jsonl', {'finding': 'No correct training crossword slots; concept arm has no eligible labels'})
        sizes = [wiki_size, stories_size]
        with nullcontext(wiki_stream) as wf, nullcontext(story_stream) as sf:
            streams = [wf, sf]
            started = time.monotonic()
            end = started + args.hours * 3600
            next_report = started + args.every * 60
            batches = 0
            windows_seen = 0
            anchor = (model.E.copy(), model.W1.copy(), model.b1.copy(), model.W2.copy(), model.b2.copy())
            concept_v = model.concept_targets()
            counts = {'wiki': 0, 'stories': 0, 'definitions': 0, 'concepts': 0, 'concept_head': 0}
            while time.monotonic() < end:
                pools = []
                for i, stream in enumerate(streams):
                    x = y = None
                    for _attempt in range(16):
                        pos = _aligned_random_pos(stream, sizes[i], 200_000, rng)
                        stream.seek(pos)
                        raw = stream.read(200_000)
                        tokens = english.tokenize(raw.decode('utf-8', errors='ignore').replace('<|endoftext|>', ' . '))
                        x, y = heldout_text_windows(tokens, model, set(test),
                                                   complete_start=pos == 0,
                                                   complete_end=pos + len(raw) == sizes[i])
                        if len(y):
                            break
                    if not len(y):
                        raise ValueError('Empty corpus window')
                    pools.append((x, y))
                # ~46.9% Wiki, ~46.9% stories, ~3.1% definitions, ~3.1% broad multi-view concepts.
                for _ in range(80):
                    bx, by = [], []
                    for name, x, y, count in [('wiki', *pools[0], 120), ('stories', *pools[1], 120),
                                             ('definitions', dx, dy, 8), ('concepts', cx, cy, 8)]:
                        if not len(y):
                            continue
                        ids = rng.integers(0, len(y), size=count)
                        bx.append(x[ids]); by.append(y[ids]); counts[name] += count
                    x, y = np.concatenate(bx), np.concatenate(by)
                    perm = rng.permutation(len(y))
                    loss = model.train_batch(
                        x[perm], y[perm], lr=args.lr, excluded_output_ids=excluded_outputs,
                        anchor=anchor, anchor_reg=3e-3,
                    )
                    if not np.isfinite(loss):
                        raise ValueError('Nonfinite training loss; candidate not promoted')
                    batches += 1
                    now = time.monotonic()
                    if now >= next_report or now >= end:
                        model.save(str(out))
                        row = {'stage': 'training', 'elapsed_seconds': now - started, 'batches': batches,
                               'source_examples': dict(counts), **evaluate(model, valid, test, book_tokens=book_tokens)}
                        append(directory / 'english-reports.jsonl', row)
                        print(json.dumps(row), flush=True)
                        while next_report <= now:
                            next_report += args.every * 60
                    if time.monotonic() >= end:
                        break
                # Dense regularized zero-leakage concept-head InfoNCE steps per outer corpus window.
                if len(ch_tgt) and len(ch_cands) and time.monotonic() < end:
                    if windows_seen % 4 == 0:
                        concept_v = model.concept_targets()
                    frac = min(1.0, max(0.0, (time.monotonic() - started) / max(1.0, end - started)))
                    c_lr = float(6e-4 + 0.5 * (4.0e-3 - 6e-4) * (1.0 + np.cos(np.pi * frac)))
                    b_size = min(256, len(ch_tgt))
                    for _ in range(8):
                        if time.monotonic() >= end:
                            break
                        b_idx = rng.integers(0, len(ch_tgt), size=b_size)
                        c_loss = model.train_concept_batch(
                            ch_ctx[b_idx], ch_wts[b_idx], ch_tgt[b_idx], ch_cands,
                            lr=c_lr, scale=14.0, reg=0.05, k_neg=512, rng=rng, targets_mat=concept_v,
                        )
                        if not np.isfinite(c_loss):
                            raise ValueError('Nonfinite concept head loss; candidate not promoted')
                        counts['concept_head'] += b_size
                windows_seen += 1
        dist_books = tuple(
            (ROOT / f'books/{name}.txt').read_text(encoding='utf-8', errors='ignore')
            for name in ('candle', 'forces') if (ROOT / f'books/{name}.txt').exists()
        )
        model, candidate_hash, ranker_report, timing = finish_training(
            model, out, train, set(test), started, bool(getattr(args, 'clue_ranker', False)),
            bool(getattr(args, 'clue_bridge', False)), calibration_definitions=train_cal,
            dist_wiki_stream=wiki_stream, dist_extra_texts=dist_books,
            dist_heldout=set(test) | set(train_cal))
        final = {'stage': 'final', 'training_seconds': timing['training_seconds'],
                 'decoder_training_seconds': timing['decoder_training_seconds'],
                 'batches': batches, 'source_examples': counts, **evaluate(model, valid, test, full=True, book_tokens=book_tokens)}
        final['candidate_sha256'] = candidate_hash
        final['decoder_training'] = ranker_report
        final['training_config'] = {'hours': args.hours, 'lr': args.lr, 'every_minutes': args.every,
                                    'clue_ranker': bool(getattr(args, 'clue_ranker', False)),
                                    'clue_bridge': bool(getattr(args, 'clue_bridge', False))}
        final['gates']['two_hour_training_complete'] = timing['two_hour_training_complete']
        final['starting_candidate_sha256'] = initial_digest
        final['provenance'] = provenance
        final['holdout_protocol'] = ('Inflection-family-disjoint definition/concept labels; general-text sentences '
                                    'containing any test answer or regular/common irregular inflection excluded from this pass. '
                                    'SHA256 lexical-family split modulo 2, fixed before scoring. '
                                    'Original baseline exposure is unknown; not globally unseen.')
        verify_report_binding(final, out, directory / 'definition-banks.json')
        final['protected_hashes_unchanged'] = all(sha(p) == h for p, h in start_hashes.items())
        # The broad bank is diagnostic; eligibility gates require paired tier validation.
        final['promotion_allowed'] = False
        final['validation_status'] = 'awaiting tier-aware validation'
        (directory / 'english-final.json').write_text(json.dumps(final, indent=2), encoding='utf-8')
        append(directory / 'english-reports.jsonl', final)
        print(json.dumps(final), flush=True)
    finally:
        for stream in frozen_streams:
            stream.close()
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
    ap.add_argument('--clue-bridge', action='store_true', help='Opt-in bidirectional frozen-LM decoder (implies clue-ranker)')
    ap.add_argument('--clue-ranker', action='store_true',
                    help='Fit the experimental shared ranker on clean training definitions; gates unchanged')
    run(ap.parse_args())
