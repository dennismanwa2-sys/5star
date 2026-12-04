"""Checkpoint provenance must fail closed even when token counters coincide."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.roadmap_english import sha, verify_report_binding, heldout_text_windows, save_final_snapshot, INPUT_ROLES, input_snapshot, freeze_stream, holdout_forms, definition_families, source_matches, verify_original_baseline, filter_concept_signals
from tools.roadmap_crossword_validation import make_banks
from tools.roadmap_crossword_validation import load_bound_candidate, read_bound_json


class ReportBindingTests(unittest.TestCase):
    def test_concept_signals_cannot_expose_heldout_words_or_inflections(self):
        from sim import crossword, english
        signals = [{'target': 'rubber', 'clue': '____ is a material called a polymer.'},
                   {'target': 'rubber', 'clue': '____ is made from polymers.', 'slot_id': 3},
                   {'target': 'polymer', 'clue': '____ is a material.'},
                   {'target': 'stone', 'clue': '____ is a hard material.'}]
        clean = filter_concept_signals(signals, {'polymer'})
        self.assertEqual(clean, [signals[-1]])
        model = english.English.from_text(english.tokenize('stone hard material rubber polymer polymers'))
        _, targets = crossword.concept_training_batch(model, clean)
        self.assertEqual([model.words[int(i)] for i in targets], ['stone'])

    def test_audit_requires_complete_and_reproduced_tier_evidence(self):
        import copy
        import json
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from tools import roadmap_crossword_validation as validation
        from tools.roadmap_audit import audit_english
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'books').mkdir()
            roles = {r: str((run / (r + '.txt')).resolve()) for r in INPUT_ROLES}
            roles.update(definitions=str(run / 'definition-banks.json'),
                         tier_banks=str(run / 'tier-eligible-evaluation-banks.json'),
                         tier_baseline=str(run / 'crossword-tier-aware-before.json'))
            for name in ('candle', 'forces'):
                roles[name] = str(run / 'books' / (name + '.txt'))
            roles = {r: str(Path(p).resolve()) for r, p in roles.items()}
            for path in roles.values():
                Path(path).write_text('cat is an animal.')
            (run / 'english-baseline.npz').write_bytes(Path(roles['baseline']).read_bytes())
            candidate = run / 'english-candidate.npz'
            candidate.write_bytes(b'fixture candidate; loading is stubbed, hash verification is real')
            Path(roles['tier_banks']).write_text(json.dumps({'1': {'cat': '____ is an animal.'}}))
            source = {'revision': 'fixture', 'files': {}}
            rows = [{'tier': t, 'seed': s, 'solved': True, 'accuracy': 1.0, 'slots': 2, 'backtracks': 0}
                    for t in (1, 2, 3) for s in range(901, 913)]
            scores = {'rows': rows, 'solve_rates': {'1': 1., '2': 1., '3': 1.}}
            before = {**scores, 'source': source, 'bank_sha256': sha(roles['tier_banks']),
                      'baseline_sha256': sha(roles['baseline']), 'definitions_sha256': sha(roles['definitions'])}
            Path(roles['tier_baseline']).write_text(json.dumps(before))
            language = {'tokens': 10, 'vocab': 3, 'loss': 1., 'valid_surprise': 2.9,
                        'faraday_known_fraction': {'candle': 1., 'forces': 1.},
                        'top_guesses': {'a': ['cat']}, 'unk_top_guesses': 0}
            gates = dict.fromkeys(('valid_surprise_le_3_15', 'zero_unk_top_guesses',
                                  'both_faraday_ge_94pct', 'tier1_solve_rate_ge_75pct', 'two_hour_training_complete'), True)
            report = {**language, 'stage': 'final', 'candidate_sha256': sha(candidate),
                      'starting_candidate_sha256': sha(roles['starting_candidate']),
                      'provenance': {'source': source, 'roles': roles, 'inputs': {p: sha(p) for p in roles.values()}},
                      'validation_protocol': 'tier-aware eligibility fixed from baseline; same seeds before/after',
                      'tier_aware_baseline': before, 'crossword': scores, 'gates': gates,
                      'promotion_allowed': True, 'training_seconds': 7200, 'protected_hashes_unchanged': True}
            report_path = run / 'english-final-tier-aware.json'
            with patch('tools.roadmap_english.ROOT', run), \
                    patch('tools.roadmap_english.ORIGINAL_ENGLISH_SHA256', sha(roles['baseline'])), \
                    patch('tools.roadmap_english.source_identity', return_value=source), \
                    patch('tools.roadmap_crossword_validation.source_identity', return_value=source), \
                    patch('tools.roadmap_english.evaluate', return_value=language), \
                    patch('tools.roadmap_crossword_validation.evaluate', return_value=scores), \
                    patch('tools.roadmap_crossword_validation.load_bound_candidate', return_value=(SimpleNamespace(tokens=10), sha(candidate))), \
                    patch('sim.english.English.load', return_value=object()):
                report_path.write_text(json.dumps(report))
                self.assertEqual(audit_english(run), report)
                for field, value in [('validation_protocol', None), ('tier_aware_baseline', {}),
                                     ('crossword', {'rows': [], 'solve_rates': scores['solve_rates']}),
                                     ('gates', {}), ('valid_surprise', 2.0), ('training_seconds', 1)]:
                    with self.subTest(field=field):
                        altered = copy.deepcopy(report)
                        altered[field] = value
                        report_path.write_text(json.dumps(altered))
                        with self.assertRaises(RuntimeError):
                            audit_english(run)
                # Exercise the actual validator's decision on an otherwise passing,
                # fully bound one-second run, rather than just checking a helper.
                short = {**report, 'training_seconds': 1}
                (run / 'english-final.json').write_text(json.dumps(short))
                with patch('sys.argv', ['validator', '--run', str(run)]), redirect_stdout(io.StringIO()):
                    validation.main()
                checked = json.loads(report_path.read_text())
                self.assertFalse(checked['promotion_allowed'])
                self.assertFalse(checked['gates']['two_hour_training_complete'])

    def test_holdout_rejects_plural_and_irregular_definitions(self):
        from sim import english
        text = ('Polymers are long chains of atoms bonded to each other. An alga is a living organism. '
                'Leaves are green organs. Bodies are living systems. People are animals. Cats run.')
        model = english.English.from_text(english.tokenize(text))
        _, y = heldout_text_windows(english.tokenize(text), model, {'polymer', 'algae', 'leaf', 'body', 'person'})
        self.assertEqual([model.words[int(i)] for i in y], english.tokenize('Cats run.'))
        groups = definition_families({'body', 'bodies', 'knife', 'knives', 'hoof', 'hooves', 'axis', 'axes', 'axe'})
        for a, b in [('body', 'bodies'), ('knife', 'knives'), ('hoof', 'hooves'), ('axis', 'axes'), ('axes', 'axe')]:
            self.assertEqual(groups[a], groups[b])
        for a, b in [('alga', 'algae'), ('stoma', 'stomata'), ('vertebra', 'vertebrae'),
                     ('bacterium', 'bacteria'), ('criterion', 'criteria'), ('matrix', 'matrices'),
                     ('louse', 'lice'), ('genus', 'genera'), ('corpus', 'corpora'), ('stamen', 'stamina')]:
            self.assertIn(a, holdout_forms({b}))
            self.assertIn(b, holdout_forms({a}))
            self.assertEqual(len(set(definition_families({a, b}).values())), 1)
        for a, b in [('quiz', 'quizzes'), ('gas', 'gasses'), ('bus', 'busses')]:
            self.assertIn(a, holdout_forms({b}))
            self.assertIn(b, holdout_forms({a}))
            self.assertEqual(len(set(definition_families({a, b}).values())), 1)
            for singular, plural in ((a, b), (b, a)):
                sentence = f'{plural} is a material. Cats run.'
                m = english.English.from_text(english.tokenize(sentence))
                _, targets = heldout_text_windows(english.tokenize(sentence), m, {singular})
                self.assertEqual([m.words[int(i)] for i in targets], english.tokenize('Cats run.'))

    def test_auditor_source_is_part_of_experiment_identity(self):
        from tools.roadmap_english import source_identity
        with patch('tools.roadmap_english.subprocess.check_output', return_value='1' * 40):
            with patch('tools.roadmap_english.sha', side_effect=lambda p: 'audit A' if p.name == 'roadmap_audit.py' else 'same'):
                before = source_identity()
            with patch('tools.roadmap_english.sha', side_effect=lambda p: 'audit B' if p.name == 'roadmap_audit.py' else 'same'):
                after = source_identity()
        self.assertFalse(source_matches(before, after))

    def test_source_binding_allows_unrelated_commits_but_rejects_changed_code(self):
        recorded = {'revision': '1' * 40, 'files': {'code.py': 'same'}}
        current = {'revision': '2' * 40, 'files': {'code.py': 'same'}}
        from types import SimpleNamespace
        with patch('tools.roadmap_english.subprocess.run', return_value=SimpleNamespace(returncode=0)):
            self.assertTrue(source_matches(recorded, current))
            self.assertFalse(source_matches(recorded, {**current, 'files': {'code.py': 'changed'}}))
        with patch('tools.roadmap_english.subprocess.run', return_value=SimpleNamespace(returncode=1)):
            self.assertFalse(source_matches(recorded, current))

    def test_eligibility_baseline_must_match_expected_original_and_run_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            original = run / 'english-baseline.npz'
            original.write_bytes(b'original')
            other = run / 'other.npz'
            other.write_bytes(b'other')
            report = {'provenance': {'roles': {'baseline': str(other)}, 'inputs': {str(other): sha(other)}}}
            with patch('tools.roadmap_english.ORIGINAL_ENGLISH_SHA256', sha(original)):
                with self.assertRaises(RuntimeError):
                    verify_original_baseline(run, report)

    def test_training_stream_uses_same_frozen_bytes_as_its_digest(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'corpus'
            source.write_bytes(b'corpus A')
            stream, digest, size = freeze_stream(source, tmp)
            try:
                source.write_bytes(b'corpus B')
                self.assertEqual(stream.read(), b'corpus A')
                self.assertEqual(size, len(b'corpus A'))
                self.assertEqual(digest, hashlib.sha256(b'corpus A').hexdigest())
                source.write_bytes(b'corpus A')
                stream.seek(0)
                self.assertEqual(stream.read(), b'corpus A')
            finally:
                stream.close()

    def test_final_snapshot_hash_identifies_evaluated_model_despite_output_replacement(self):
        import os
        from sim import english
        model = english.English.from_text(english.tokenize('fire is hot. water is cold.'))
        other = english.English.from_text(english.tokenize('fire is hot. water is cold.'))
        other.E += 1
        with tempfile.TemporaryDirectory() as tmp:
            output, replacement = Path(tmp) / 'candidate.npz', Path(tmp) / 'replacement.npz'
            other.save(str(replacement))
            other_bytes = replacement.read_bytes()
            real_replace = os.replace
            def swap_after_replace(src, dst):
                real_replace(src, dst)
                if Path(dst) == output:
                    output.write_bytes(other_bytes)
            with patch('tools.roadmap_english.os.replace', side_effect=swap_after_replace):
                evaluated, digest = save_final_snapshot(model, output)
            self.assertTrue((evaluated.E == model.E).all())
            self.assertNotEqual(digest, sha(output))
            with self.assertRaises(RuntimeError):
                verify_report_binding({'stage': 'final', 'candidate_sha256': digest}, output, Path(tmp) / 'bank')

    def test_json_is_parsed_from_the_same_snapshot_that_is_hashed(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / 'bank.json'
            bank.write_text('{"material": "A"}')
            inputs = {str(bank.resolve()): sha(bank)}
            original_read = Path.read_bytes
            def swap_on_read(path):
                snapshot = original_read(path)
                path.write_text('{"material": "B"}')
                return snapshot
            with patch.object(Path, 'read_bytes', swap_on_read):
                self.assertEqual(read_bound_json(bank, inputs), {'material': 'A'})
            with self.assertRaises(RuntimeError):
                read_bound_json(bank, inputs)

    def test_candidate_is_loaded_from_same_bytes_that_are_verified(self):
        import hashlib
        from sim import english
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'candidate.npz'
            path.write_bytes(b'checkpoint A')
            def verify(report, candidate, bank, candidate_sha256=None):
                self.assertEqual(candidate_sha256, hashlib.sha256(b'checkpoint A').hexdigest())
                path.write_bytes(b'checkpoint B')
            def load(snapshot):
                self.assertEqual(snapshot.read(), b'checkpoint A')
                return 'verified model A'
            with patch('tools.roadmap_crossword_validation.verify_report_binding', side_effect=verify), \
                    patch.object(english.English, 'load', side_effect=load):
                model, digest = load_bound_candidate({}, path, Path(tmp) / 'bank')
            self.assertEqual(model, 'verified model A')
            self.assertEqual(digest, hashlib.sha256(b'checkpoint A').hexdigest())

    def test_general_training_excludes_entire_heldout_sentences_and_chunk_edges(self):
        from sim import english
        text = 'cats run. water is a clear liquid that flows. dogs play. birds fly.'
        model = english.English.from_text(english.tokenize(text))
        x, y = heldout_text_windows(english.tokenize(text), model, {'water'})
        words = [model.words[int(i)] for i in y]
        self.assertEqual(words, english.tokenize('cats run. dogs play. birds fly.'))
        self.assertFalse(any(model.index['water'] in row for row in x))
        _, y = heldout_text_windows(english.tokenize('cats run. dogs play. birds fly'), model,
                                    {'water'}, complete_start=False, complete_end=False)
        self.assertEqual([model.words[int(i)] for i in y], english.tokenize('dogs play.'))

    def test_report_binding_rejects_swapped_model_inputs_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            candidate, bank = Path(tmp) / 'candidate', Path(tmp) / 'bank.json'
            candidate.write_bytes(b'checkpoint A')
            bank.write_text('{}')
            source = {'revision': 'abc', 'files': {'code.py': 'digest'}}
            roles = {r: str((Path(tmp) / (r + '.txt')).resolve()) for r in INPUT_ROLES}
            roles['definitions'] = str(bank.resolve())
            (Path(tmp) / 'books').mkdir()
            for name in ('candle', 'forces'):
                roles[name] = str((Path(tmp) / 'books' / (name + '.txt')).resolve())
            for path in roles.values():
                if Path(path) != bank:
                    Path(path).write_text('fixture input')
            report = {'stage': 'final', 'tokens': 10, 'candidate_sha256': sha(candidate),
                      'starting_candidate_sha256': sha(roles['starting_candidate']),
                      'provenance': {'source': source, 'roles': roles,
                                     'inputs': {p: sha(p) for p in roles.values()}}}
            with patch('tools.roadmap_english.source_identity', return_value=source), \
                    patch('tools.roadmap_english.ROOT', Path(tmp)):
                verify_report_binding(report, candidate, bank)
                with self.assertRaises(RuntimeError):
                    verify_report_binding({**report, 'starting_candidate_sha256': None}, candidate, bank)
                for role in INPUT_ROLES:
                    missing = {**report, 'provenance': {**report['provenance'],
                               'inputs': {p: h for p, h in report['provenance']['inputs'].items() if p != roles[role]}}}
                    with self.assertRaises(RuntimeError):
                        verify_report_binding(missing, candidate, bank)
                candidate.write_bytes(b'checkpoint B')
                with self.assertRaises(RuntimeError):
                    verify_report_binding(report, candidate, bank)
                candidate.write_bytes(b'checkpoint A')
                bank.write_text('{"changed": true}')
                with self.assertRaises(RuntimeError):
                    verify_report_binding(report, candidate, bank)
                bank.write_text('{}')
                with self.assertRaises(RuntimeError):
                    verify_report_binding({'stage': 'final', 'tokens': 10}, candidate, bank)
            with patch('tools.roadmap_english.source_identity', return_value={'revision': 'other'}):
                with self.assertRaises(RuntimeError):
                    verify_report_binding(report, candidate, bank)

    def test_text_snapshot_digest_identifies_bytes_parsed_before_replacement(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            text = Path(tmp) / 'valid.txt'
            text.write_bytes(b'fire is hot')
            read = Path.read_bytes
            def replace(path):
                snapshot = read(path)
                path.write_bytes(b'water is cold')
                return snapshot
            with patch.object(Path, 'read_bytes', replace):
                snapshot, digest = input_snapshot(text)
            self.assertEqual(snapshot.decode(), 'fire is hot')
            self.assertEqual(digest, hashlib.sha256(snapshot).hexdigest())
            self.assertNotEqual(digest, sha(text))

    def test_final_audit_rejects_legacy_unbound_report(self):
        import json
        from tools.roadmap_audit import audit_english
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = root / 'english-candidate.npz'
            candidate.write_bytes(b'candidate')
            (root / 'english-final-tier-aware.json').write_text(json.dumps({
                'stage': 'final', 'candidate_sha256': sha(candidate),
                'training_seconds': 7200, 'protected_hashes_unchanged': True}))
            with self.assertRaises(RuntimeError):
                audit_english(root)

    def test_tier_banks_drop_named_places_and_people(self):
        from types import SimpleNamespace
        words = ['cat', 'dog', 'hen', 'cow', 'pig', 'fox', 'bat', 'rat', 'owl', 'ant', 'bee', 'fly',
                 'fire', 'water', 'stone', 'fruit', 'light', 'plant', 'metal', 'cloud', 'river', 'grass',
                 'earth', 'steam', 'heel', 'jena', 'lowe']
        model = SimpleNamespace(index={w: i for i, w in enumerate(words)}, seen=[1000] * len(words))
        clues = {w: '____ is a common animal or natural material.' for w in words}
        clues.update(heel='____ is a former municipality in the Dutch province of Limburg.',
                     jena='____ is a city in Germany.', lowe='____ is an American actor in many movies.')
        for bank in make_banks(model, clues).values():
            self.assertFalse({'heel', 'jena', 'lowe'} & bank.keys())

    def test_make_banks_preserves_double_blank_common_nouns(self):
        from types import SimpleNamespace
        words = ['fire', 'water', 'stone', 'fruit', 'light', 'plant', 'metal', 'cloud',
                 'river', 'grass', 'earth', 'steam', 'seed', 'mold']
        model = SimpleNamespace(index={w: i for i, w in enumerate(words)}, seen=[1000] * len(words))
        clues = {w: '____ is a common animal or natural material.' for w in words}
        clues['seed'] = '____ is the part of a ____ plant which can grow into a new plant.'
        clues['mold'] = '____ is a hollow shape which can harden and take the shape of the ____.'
        banks = make_banks(model, clues)
        self.assertIn('seed', banks['1'])
        self.assertIn('mold', banks['1'])

    def test_concept_head_dataset_excludes_heldout_words_and_inflections(self):
        import numpy as np
        from sim import english
        from tools.roadmap_english import build_concept_head_dataset, holdout_forms
        wiki = (
            b'Stone\nStone is a hard solid mineral found on the ground in mountains and rivers.\n\n'
            b'Leaf\nLeaf is a green plant organ that grows on branches.\n\n'
            b'Water\nWater is a clear liquid that flows past leaves and rocks.\n\n'
            b'Fire\nFire is a hot burning chemical reaction that releases bright light.\n'
        )
        toks = english.tokenize(wiki.decode('utf-8'))
        model = english.English.from_text(toks, size=64)
        model.seen[:] = 100
        heldout = {'leaf'}
        forbidden = holdout_forms(heldout)
        ctx_ids, ctx_wts, tgt_ids, cand_ids = build_concept_head_dataset(
            wiki, model, heldout, np.random.default_rng(0),
            extra_signals=[
                {'target': 'fire', 'clue': '____ burns dry leaves quickly.'},
                {'target': 'stone', 'clue': '____ is a hard mineral on ground.'},
            ],
        )
        self.assertGreater(len(tgt_ids), 0)
        self.assertFalse({model.words[int(i)] for i in cand_ids} & forbidden)
        self.assertFalse({model.words[int(i)] for i in tgt_ids} & forbidden)
        used_ctx = {model.words[int(i)] for i in ctx_ids[ctx_wts > 0]}
        self.assertFalse(used_ctx & forbidden)

    def test_concept_head_dataset_drops_truncated_chunk_edges_and_keeps_positive_idf(self):
        import numpy as np
        from sim import english
        from tools.roadmap_english import build_concept_head_dataset
        # Sentence straddling the 400_000-byte chunk boundary with held-out word 'river' after the cut.
        pad = b'Stone is a hard solid mineral found on ground.\n' * 8510  # ~400 KB
        prefix = pad[:399_960]
        straddle = b'\nStone metal cloud flame bright light flows near river.\n'
        wiki = prefix + straddle + b'Water is a clear cool liquid.\n'
        toks = english.tokenize(wiki[:5000].decode('utf-8') + straddle.decode('utf-8') + 'Water is a clear cool liquid.')
        model = english.English.from_text(toks, size=64)
        # Low-count seen values (50..60) where old log((max+1)/(seen+10)) went negative.
        model.seen[:] = 50
        model.seen[model.index['stone']] = 60
        ctx_ids, ctx_wts, tgt_ids, _ = build_concept_head_dataset(
            wiki, model, {'river'}, np.random.default_rng(0)
        )
        self.assertTrue(np.all(ctx_wts >= 0.0))
        # No row should contain the straddling fragment's tokens ('metal', 'cloud', 'flame', 'bright').
        straddle_ids = {model.index[w] for w in ('metal', 'cloud', 'flame') if w in model.index}
        for row_i in range(len(tgt_ids)):
            row_toks = set(int(i) for i in ctx_ids[row_i][ctx_wts[row_i] > 0])
            self.assertFalse(straddle_ids.issubset(row_toks))
        # score_clue_concepts must stay finite and non-inverted on low-count models.
        cands = np.array([i for i in range(2, len(model.words))], dtype=np.int64)
        sc = model.score_clue_concepts([model.index['stone'], model.index['hard']], cands)
        self.assertTrue(np.all(np.isfinite(sc)))

    def test_audit_english_unmocked_end_to_end_smoke(self):
        import json
        from sim import english
        from tools import roadmap_crossword_validation as validation
        from tools.roadmap_audit import audit_english
        from tools.roadmap_english import ROOT, evaluate, freeze_json, source_identity
        words = ['fire', 'water', 'stone', 'fruit', 'plant', 'metal', 'river', 'grass',
                 'earth', 'cloud', 'flame', 'steam', 'light', 'music']
        prose = ' '.join(f'{w} is a common natural material with heat and light.' for w in words) * 30
        model = english.English.from_text(english.tokenize(prose), size=64)
        model.seen[:] = 1000
        model.tokens = 100000
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            valid_path = run / 'valid.txt'
            valid_path.write_text(prose[:400], encoding='utf-8')
            wiki_path = run / 'wiki.txt'
            wiki_path.write_text(prose[:400], encoding='utf-8')
            stories_path = run / 'stories.txt'
            stories_path.write_text(prose[:400], encoding='utf-8')
            baseline_path = run / 'english-baseline.npz'
            start_path = run / 'english-start.npz'
            candidate_path = run / 'english-candidate.npz'
            model.save(str(baseline_path))
            start_path.write_bytes(baseline_path.read_bytes())
            candidate_path.write_bytes(baseline_path.read_bytes())
            clues = {w: '____ is a common natural material with heat and light.' for w in words}
            def_path = run / 'definition-banks.json'
            def_sha = freeze_json(def_path, {'train': clues, 'test': clues})
            tier_banks = validation.make_banks(model, clues)
            tb_path = run / 'tier-eligible-evaluation-banks.json'
            tb_sha = freeze_json(tb_path, tier_banks)
            src = source_identity()
            before_scores = validation.evaluate(model, tier_banks)
            before = {'stage': 'baseline', 'bank_sha256': tb_sha, 'baseline_sha256': sha(baseline_path),
                      'definitions_sha256': def_sha, 'source': src,
                      'bank_sizes': {t: len(b) for t, b in tier_banks.items()}, **before_scores}
            before_path = run / 'crossword-tier-aware-before.json'
            freeze_json(before_path, before)
            candle_path = (ROOT / 'books/candle.txt').resolve()
            forces_path = (ROOT / 'books/forces.txt').resolve()
            roles = {
                'wiki': str(wiki_path.resolve()), 'stories': str(stories_path.resolve()),
                'validation': str(valid_path.resolve()), 'baseline': str(baseline_path.resolve()),
                'starting_candidate': str(start_path.resolve()), 'definitions': str(def_path.resolve()),
                'candle': str(candle_path), 'forces': str(forces_path),
                'tier_banks': str(tb_path.resolve()), 'tier_baseline': str(before_path.resolve()),
            }
            inputs = {p: sha(p) for p in roles.values()}
            books_tok = {
                'candle': english.tokenize(candle_path.read_text(encoding='utf-8')),
                'forces': english.tokenize(forces_path.read_text(encoding='utf-8')),
            }
            lang = evaluate(model, english.tokenize(valid_path.read_text(encoding='utf-8')), {}, book_tokens=books_tok)
            gates = {
                'valid_surprise_le_3_15': bool(lang['valid_surprise'] <= 3.15),
                'zero_unk_top_guesses': bool(lang['unk_top_guesses'] == 0),
                'both_faraday_ge_94pct': bool(min(lang['faraday_known_fraction'].values()) >= 0.94),
                'tier1_solve_rate_ge_75pct': bool(before_scores['solve_rates']['1'] >= 0.75),
                'two_hour_training_complete': True,
            }
            report = {
                **lang, 'stage': 'final', 'training_seconds': 7205.0, 'protected_hashes_unchanged': True,
                'candidate_sha256': sha(candidate_path), 'starting_candidate_sha256': sha(start_path),
                'provenance': {'source': src, 'roles': roles, 'inputs': inputs},
                'validation_protocol': 'tier-aware eligibility fixed from baseline; same seeds before/after',
                'tier_aware_baseline': before, 'crossword': before_scores, 'gates': gates,
                'promotion_allowed': all(gates.values()),
            }
            (run / 'english-final-tier-aware.json').write_text(json.dumps(report), encoding='utf-8')
            with patch('tools.roadmap_english.ORIGINAL_ENGLISH_SHA256', sha(baseline_path)):
                checked = audit_english(run)
                self.assertEqual(checked['candidate_sha256'], sha(candidate_path))
