import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from sim import crossword, english
from tools.roadmap_english import clue_ranker_examples, fit_clue_ranker, fit_clue_bridge, finish_training, holdout_forms, multiview_concept_windows, split_train_calibration, wiki_concept_signals
from tools.crossword_decoder_study import development_split, development_tier1_bank, evaluate_retrieval, language_digest


class SharedClueRankerTests(unittest.TestCase):
    def test_bridge_uses_only_allowed_references_and_preserves_language(self):
        model = self.model()
        fit_clue_ranker(model, self.definitions(), {'flame'}, steps=3)
        before = language_digest(model)
        with patch.object(model, 'clue_hidden_vectors', wraps=model.clue_hidden_vectors) as hidden:
            fit_clue_bridge(model, {'flame'})
        reference = {model.words[i] for i in hidden.call_args.args[0]}
        self.assertFalse(reference & holdout_forms({'flame'}))
        self.assertEqual(before, language_digest(model))

    def test_bridge_roundtrip_pattern_scores_and_no_corpus_access(self):
        model = self.model()
        fit_clue_ranker(model, self.definitions(), set(), steps=3)
        fit_clue_bridge(model, {'flame'})
        slot = {'length': 5, 'clue': '____ is hard solid mineral.'}
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / 'copy.npz')
            model.save(path)
            restored = english.English.load(path)
        np.testing.assert_array_equal(restored.clue_bridge_centers, model.clue_bridge_centers)
        with patch('builtins.open', side_effect=AssertionError('No corpus access')):
            full = crossword._rank_candidates(slot, '_____', model, set(), top_n=120)
            filtered = crossword._rank_candidates(slot, 's____', model, set(), top_n=120)
            replay = crossword._rank_candidates(slot, '_____', restored, set(), top_n=120)
        self.assertEqual(full, replay)
        self.assertEqual(filtered, [(score, word) for score, word in full if word.startswith('s')])

    def test_bridge_rejects_malformed_state_on_save_and_load(self):
        model = self.model()
        fit_clue_ranker(model, self.definitions(), set(), steps=3)
        for centers in (np.zeros((2, 1)), np.full((2, model.W2.shape[0]), np.nan)):
            model.clue_bridge_centers = centers
            with tempfile.TemporaryDirectory() as temp:
                with self.assertRaises(ValueError):
                    model.save(str(Path(temp) / 'bad.npz'))
        model.clue_bridge_centers = None
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / 'bad.npz')
            model.save(path)
            with np.load(path) as archive:
                payload = dict(archive)
            payload['clue_bridge_centers'] = np.zeros((2, 1))
            np.savez(path, **payload)
            with self.assertRaises(ValueError):
                english.English.load(path)

    def test_retrieval_counts_unique_clues_and_hides_answers_from_ranker(self):
        calls = []
        def rank(slot, pattern, model, world_words, top_n):
            self.assertEqual(set(slot), {'clue', 'length'})
            self.assertEqual(pattern, '_' * slot['length'])
            self.assertEqual(top_n, 120)
            calls.append(slot['clue'])
            return [(1., 'water')]
        with patch.object(crossword, '_rank_candidates', side_effect=rank):
            result = evaluate_retrieval(self.model(), {'stone': 'first clue', 'water': 'second clue'})
        self.assertEqual(len(calls), 2)
        self.assertEqual((result['hits'], result['count'], result['recall_at_120']), (1, 2, .5))
        self.assertEqual([row['rank'] for row in result['rows']], [None, 1])

    def test_retrieval_rejects_empty_banks_duplicates_and_oversized_domains(self):
        model = self.model()
        with self.assertRaises(ValueError):
            evaluate_retrieval(model, {})
        for ranked in ([(1., 'stone'), (0., 'stone')], [(float(i), str(i)) for i in range(121)]):
            with patch.object(crossword, '_rank_candidates', return_value=ranked):
                with self.assertRaises(ValueError):
                    evaluate_retrieval(model, {'stone': 'test clue'})

    def model(self):
        model = english.English.from_text(english.tokenize(
            'stone water flame ember river stream liquid mineral rock heat hot burn hard solid.'))
        model.seen[:] = 1000
        model.tokens = 100000
        return model

    def definitions(self):
        return {'stone': '____ is a hard solid mineral.',
                'water': '____ is liquid in a river.',
                'flame': '____ is hot heat that can burn.'}

    def test_fit_excludes_heldout_targets_contexts_and_negatives(self):
        model = self.model()
        definitions = dict(self.definitions(), ember='____ is heat from flames.')
        examples = clue_ranker_examples(model, definitions, {'flame'})
        forbidden = holdout_forms({'flame'})
        self.assertEqual({row[0] for row in examples}, {'stone', 'water'})
        for _, features, target, pool, clue in examples:
            self.assertTrue(np.isfinite(features).all())
            self.assertFalse({model.words[i] for i in (*pool, *clue)} & forbidden)
            self.assertTrue(0 <= target < len(pool))

    def test_fit_changes_only_shared_coefficients_and_roundtrips_exactly(self):
        model = self.model()
        before = language_digest(model)
        report = fit_clue_ranker(model, self.definitions(), set(), steps=10)
        self.assertEqual(language_digest(model), before)
        self.assertFalse(report['official_test_clues_used'])
        self.assertEqual(model.clue_ranker_weights.shape, (7,))
        self.assertTrue(np.isfinite(model.clue_ranker_weights).all())
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / 'copy.npz')
            model.save(path)
            restored = english.English.load(path)
        np.testing.assert_array_equal(restored.clue_ranker_weights, model.clue_ranker_weights)
        slot = {'length': 5, 'clue': '____ is a hard solid mineral.'}
        self.assertEqual(crossword._rank_candidates(slot, '_____', model, set()),
                         crossword._rank_candidates(slot, '_____', restored, set()))

    def test_training_failure_does_not_install_or_replace_coefficients(self):
        model = self.model()
        model.clue_ranker_weights = np.arange(7, dtype=float)
        before = model.clue_ranker_weights.copy()
        with self.assertRaises(ValueError):
            fit_clue_ranker(model, {'flame': self.definitions()['flame']}, {'flame'})
        np.testing.assert_array_equal(before, model.clue_ranker_weights)

    def test_ranker_respects_pattern_and_never_reads_corpus(self):
        model = self.model()
        fit_clue_ranker(model, self.definitions(), set(), steps=3)
        with patch('builtins.open', side_effect=AssertionError('No inference corpus access')):
            ranked = crossword._rank_candidates({'length': 5, 'clue': '____ releases heat.'},
                                                's____', model, set())
        self.assertTrue(ranked)
        self.assertTrue(all(word.startswith('s') and len(word) == 5 for _, word in ranked))

    def test_empty_clue_features_and_invalid_coefficients(self):
        model = self.model()
        features = crossword.clue_ranker_features(model, [], [model.index['stone']])
        self.assertEqual(features.shape, (1, 7))
        self.assertTrue(np.isfinite(features).all())
        for weights in (np.zeros(6), np.full(7, np.nan)):
            model.clue_ranker_weights = weights
            with self.assertRaises(ValueError):
                crossword._rank_candidates({'length': 5, 'clue': '____ is solid.'}, '_____', model, set())

    def test_legacy_checkpoint_does_not_enable_research_decoder(self):
        model = self.model()
        self.assertIsNone(model.clue_ranker_weights)
        with patch.object(crossword, 'clue_ranker_features', side_effect=AssertionError('Legacy path changed')):
            crossword._rank_candidates({'length': 5, 'clue': '____ is solid.'}, '_____', model, set())

    def test_development_split_keeps_families_together_and_drops_cross_leaks(self):
        training = {'stone': '____ is hard.', 'stones': '____ are hard.',
                    'water': '____ flows.', 'river': '____ carries water.', 'flame': '____ burns.'}
        fit, dev, forbidden = development_split(training, {'ember'})
        self.assertEqual('stone' in dev, 'stones' in dev)
        self.assertFalse(set(fit) & set(dev))
        self.assertFalse(set(fit) & forbidden)
        for clue in fit.values():
            self.assertFalse(set(english.tokenize(clue)) & forbidden)
        self.assertEqual((fit, dev, forbidden), development_split(copy.deepcopy(training), {'ember'}))

    def test_corrupt_saved_coefficients_are_rejected(self):
        model = self.model()
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / 'bad.npz')
            model.save(path)
            with np.load(path) as data:
                payload = {key: data[key] for key in data.files}
            payload['clue_ranker_weights'] = np.full(7, np.inf)
            np.savez(path, **payload)
            with self.assertRaises(ValueError):
                english.English.load(path)

    def test_development_uses_unchanged_tier1_frequency_length_and_proper_filters(self):
        words = ['aa' + chr(97 + i) for i in range(12)] + ['rare', 'longword', 'title']
        model = english.English.from_text(words)
        model.seen[:] = 1000
        model.seen[model.index['rare']] = 499
        definitions = {word: '____ is a solid material.' for word in words}
        definitions['title'] = '____ is an actor.'
        bank = development_tier1_bank(model, definitions)
        self.assertEqual(set(bank), set(words[:12]))
        with self.assertRaises(ValueError):
            development_tier1_bank(model, dict(list(bank.items())[:11]))

    def test_decoder_fitting_and_checkpoint_saving_cannot_satisfy_language_duration_gate(self):
        for language_seconds, expected in ((7190., False), (7200., True)):
            with self.subTest(language_seconds=language_seconds), tempfile.TemporaryDirectory() as temp:
                model = self.model()
                path = Path(temp) / 'candidate.npz'
                with patch('tools.roadmap_english.time.monotonic', side_effect=[language_seconds, language_seconds + 20]), \
                     patch('tools.roadmap_english.fit_clue_ranker', return_value={'decoder': 'test'}):
                    restored, digest, report, timing = finish_training(model, path, {}, set(), 0., True)
                self.assertEqual(timing['training_seconds'], language_seconds)
                self.assertEqual(timing['decoder_training_seconds'], 20.)
                self.assertIs(timing['two_hour_training_complete'], expected)
                self.assertEqual(len(digest), 64)
                self.assertEqual(restored.words, model.words)

    def test_bridge_scores_accepts_ndarray_and_raises_value_error_when_uninitialized(self):
        model = self.model()
        with self.assertRaisesRegex(ValueError, 'Clue bridge centers are not initialized'):
            crossword.clue_bridge_scores(model, [model.index['hard']], [model.index['stone']])
        with self.assertRaisesRegex(ValueError, 'Clue bridge centers are not initialized'):
            crossword.clue_bridge_scores(model, np.array([], dtype=np.int64), np.array([], dtype=np.int64))
        fit_clue_ranker(model, self.definitions(), set(), steps=3)
        fit_clue_bridge(model, {'flame'})
        clue_list = [model.index['hard'], model.index['solid']]
        pool_list = [model.index['stone'], model.index['water']]
        list_scores = crossword.clue_bridge_scores(model, clue_list, pool_list)
        arr_scores = crossword.clue_bridge_scores(
            model, np.array(clue_list, dtype=np.int64), np.array(pool_list, dtype=np.int64)
        )
        np.testing.assert_allclose(arr_scores, list_scores)
        empty = crossword.clue_bridge_scores(
            model, np.array([], dtype=np.int64), np.array(pool_list, dtype=np.int64)
        )
        np.testing.assert_array_equal(empty, np.zeros(len(pool_list), dtype=np.float64))

    def test_joint_bridge_cloze_calibrated_log_probs_pattern_invariance_and_roundtrip(self):
        model = self.model()
        before = language_digest(model)
        fit_clue_ranker(model, self.definitions(), {'flame'}, steps=5)
        report = fit_clue_bridge(model, {'flame'}, definitions=self.definitions(), steps=10)
        self.assertEqual(language_digest(model), before)
        self.assertEqual(model.clue_ranker_weights.shape, (7,))
        self.assertEqual(model.clue_bridge_weights.shape, (english.CLUE_BRIDGE_WEIGHT_DIM,))
        self.assertTrue(np.isfinite(model.clue_bridge_weights).all())
        self.assertFalse(report['official_test_clues_used'])
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / 'joint.npz')
            model.save(path)
            restored = english.English.load(path)
        np.testing.assert_array_equal(restored.clue_bridge_centers, model.clue_bridge_centers)
        np.testing.assert_array_equal(restored.clue_bridge_e_center, model.clue_bridge_e_center)
        np.testing.assert_array_equal(restored.clue_bridge_proj_e, model.clue_bridge_proj_e)
        np.testing.assert_array_equal(restored.clue_bridge_proj_ho, model.clue_bridge_proj_ho)
        np.testing.assert_array_equal(restored.clue_bridge_proj_oh, model.clue_bridge_proj_oh)
        np.testing.assert_array_equal(restored.clue_bridge_weights, model.clue_bridge_weights)
        for clue in ('____ is a hard solid mineral.', 'a ____ is a hard solid mineral.'):
            slot = {'length': 5, 'clue': clue}
            with patch('builtins.open', side_effect=AssertionError('No corpus access')):
                full = crossword._rank_candidates(slot, '_____', model, set(), top_n=120)
                filtered = crossword._rank_candidates(slot, 's____', model, set(), top_n=120)
                replay = crossword._rank_candidates(slot, '_____', restored, set(), top_n=120)
            self.assertEqual(full, replay)
            self.assertEqual(filtered, [(score, word) for score, word in full if word.startswith('s')])
            scores = np.array([score for score, _ in full], dtype=np.float64)
            self.assertTrue((scores <= 1e-12).all())
            self.assertAlmostEqual(float(np.exp(scores).sum()), 1.0, places=6)

    def test_bridge_weights_validation_rollback_and_legacy_npz_compatibility(self):
        model = self.model()
        # Legacy NPZ with no ranker or bridge state
        with tempfile.TemporaryDirectory() as temp:
            legacy_path = str(Path(temp) / 'legacy.npz')
            model.save(legacy_path)
            legacy = english.English.load(legacy_path)
        self.assertIsNone(legacy.clue_ranker_weights)
        self.assertIsNone(legacy.clue_bridge_centers)
        self.assertIsNone(legacy.clue_bridge_weights)

        # Ranker-only NPZ keeps clue_ranker_weights (7,) and bridge fields None
        fit_clue_ranker(model, self.definitions(), set(), steps=3)
        with tempfile.TemporaryDirectory() as temp:
            ranker_path = str(Path(temp) / 'ranker.npz')
            model.save(ranker_path)
            ranker_only = english.English.load(ranker_path)
        self.assertEqual(ranker_only.clue_ranker_weights.shape, (7,))
        self.assertIsNone(ranker_only.clue_bridge_centers)
        self.assertIsNone(ranker_only.clue_bridge_weights)

        # Weights without centers rejected on save and load
        model.clue_bridge_weights = np.zeros(english.CLUE_BRIDGE_WEIGHT_DIM)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                model.save(str(Path(temp) / 'bad.npz'))
        model.clue_bridge_weights = None

        # Fit valid bridge then test malformed weights on save and load
        fit_clue_bridge(model, {'flame'}, definitions=self.definitions(), steps=5)
        saved_centers = model.clue_bridge_centers.copy()
        saved_weights = model.clue_bridge_weights.copy()
        for bad_w in (np.zeros(english.CLUE_BRIDGE_WEIGHT_DIM - 1), np.full(english.CLUE_BRIDGE_WEIGHT_DIM, np.nan)):
            model.clue_bridge_weights = bad_w
            with tempfile.TemporaryDirectory() as temp:
                with self.assertRaises(ValueError):
                    model.save(str(Path(temp) / 'bad_w.npz'))
        model.clue_bridge_weights = saved_weights.copy()
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / 'corrupt_w.npz')
            model.save(path)
            with np.load(path) as archive:
                payload = dict(archive)
            payload['clue_bridge_weights'] = np.full(english.CLUE_BRIDGE_WEIGHT_DIM, np.inf)
            np.savez(path, **payload)
            with self.assertRaises(ValueError):
                english.English.load(path)

        # Partial projection state (missing proj_e) rejected on save
        saved_proj_e = model.clue_bridge_proj_e.copy()
        model.clue_bridge_proj_e = None
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                model.save(str(Path(temp) / 'partial_proj.npz'))
        model.clue_bridge_proj_e = saved_proj_e.copy()

        # Failed bridge optimization rolls back cleanly
        with self.assertRaises(ValueError):
            fit_clue_bridge(model, {'flame'}, definitions={'flame': self.definitions()['flame']}, steps=5)
        np.testing.assert_array_equal(model.clue_bridge_centers, saved_centers)
        np.testing.assert_array_equal(model.clue_bridge_proj_e, saved_proj_e)
        np.testing.assert_array_equal(model.clue_bridge_weights, saved_weights)

    def test_duration_gate_intact_with_clue_bridge_enabled(self):
        for language_seconds, expected in ((7190., False), (7200., True)):
            with self.subTest(language_seconds=language_seconds), tempfile.TemporaryDirectory() as temp:
                model = self.model()
                path = Path(temp) / 'bridge_candidate.npz'
                with patch('tools.roadmap_english.time.monotonic', side_effect=[language_seconds, language_seconds + 25]), \
                     patch('tools.roadmap_english.fit_clue_ranker', return_value={'decoder': 'ranker'}) as mock_ranker, \
                     patch('tools.roadmap_english.fit_clue_bridge', return_value={'decoder': 'bridge'}) as mock_bridge:
                    restored, digest, report, timing = finish_training(
                        model, path, self.definitions(), {'flame'}, 0., clue_ranker=True, clue_bridge=True
                    )
                mock_ranker.assert_called_once()
                mock_bridge.assert_called_once_with(model, {'flame'}, definitions=self.definitions())
                self.assertEqual(timing['training_seconds'], language_seconds)
                self.assertEqual(timing['decoder_training_seconds'], 25.)
                self.assertIs(timing['two_hour_training_complete'], expected)
                self.assertEqual(report['bridge'], {'decoder': 'bridge'})
                self.assertEqual(len(digest), 64)
                self.assertEqual(restored.words, model.words)

    def test_synthetic_intersecting_crossword_solve_and_reload_reproducibility(self):
        sentences = [
            'stone is a hard solid mineral.',
            'rocks are hard solid mineral.',
            'flame is a hot bright fire.',
            'burns are hot bright fire.',
            'an apple is a sweet red fruit.',
            'sweet are a sweet red fruit.',
            'bread is a soft baked food.',
            'baked are soft baked food.',
            'a chair is a wooden seat.',
            'seats are a wooden seat.',
            'an eagle is a large wild bird.',
            'hawks are a large wild bird.',
            'a storm is a strong wind with rain.',
            'gales are a strong wind with rain.',
            'a river is a long flowing stream.',
            'flows are a long flowing stream.',
            'a train is a fast rail vehicle.',
            'rails are a fast rail vehicle.',
            'earth is a round green planet.',
            'orbit are a round green planet.',
            'steel is a strong heavy metal.',
            'melts are a strong heavy metal.',
            'a cloud is a white mist in sky.',
            'mists are a white mist in sky.',
            'a plant is a living green herb.',
            'herbs are a living green herb.',
            'a lake is a calm body of water.',
            'pond are a calm body of water.',
        ]
        toks = english.tokenize(' '.join(sentences * 8))
        model = english.English.from_text(toks, size=200, seed=7)
        bos = model.index[english.BOS]
        ctx, tgt = model.windows(model.ids(toks), bos)
        rng = np.random.default_rng(7)
        for _ in range(50):
            perm = rng.permutation(len(tgt))
            for start in range(0, len(tgt), 64):
                model.train_batch(ctx[perm[start:start + 64]], tgt[perm[start:start + 64]], lr=8e-3)
        model.seen[:] = np.maximum(model.seen, 600)
        model.tokens = 100000

        train_defs = {
            'stone': '____ is a hard solid mineral.',
            'flame': '____ is a hot bright fire.',
            'apple': 'an ____ is a sweet red fruit.',
            'bread': '____ is a soft baked food.',
            'chair': 'a ____ is a wooden seat.',
        }
        eval_defs = {
            'eagle': 'an ____ is a large wild bird.',
            'storm': 'a ____ is a strong wind with rain.',
            'river': 'a ____ is a long flowing stream.',
            'train': 'a ____ is a fast rail vehicle.',
            'earth': '____ is a round green planet.',
            'steel': '____ is a strong heavy metal.',
            'cloud': 'a ____ is a white mist in sky.',
            'plant': 'a ____ is a living green herb.',
            'lake': 'a ____ is a calm body of water.',
        }
        before_digest = language_digest(model)
        fit_clue_ranker(model, train_defs, set(eval_defs), steps=120)
        fit_clue_bridge(model, set(eval_defs), definitions=train_defs, steps=120)
        self.assertEqual(language_digest(model), before_digest)

        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / 'synth.npz')
            model.save(path)
            restored = english.English.load(path)

        solved = 0
        for seed in range(1, 13):
            puzzle = crossword.generate_crossword(eval_defs, tier=2, seed=seed)
            self.assertGreaterEqual(len(puzzle.slots), 2)
            res = crossword.solve_crossword(puzzle.view(), model)
            res_reload = crossword.solve_crossword(puzzle.view(), restored)
            self.assertEqual(res['board'], res_reload['board'])
            grade = puzzle.grade(res['board'])
            solved += int(grade['solved'])
        self.assertGreaterEqual(solved, 10)

    def test_fit_clue_bridge_validates_inner_folds_and_preserves_state(self):
        model = self.model()
        fit_clue_ranker(model, self.definitions(), {'flame'}, steps=3)
        fit_clue_bridge(model, {'flame'}, definitions=self.definitions(), steps=3, inner_folds=1)
        saved_weights = model.clue_bridge_weights.copy()
        for bad_folds in (0, -1, True, False, 1.5, '3'):
            with self.subTest(inner_folds=bad_folds):
                with self.assertRaises(ValueError):
                    fit_clue_bridge(model, {'flame'}, definitions=self.definitions(), steps=3, inner_folds=bad_folds)
        np.testing.assert_array_equal(model.clue_bridge_weights, saved_weights)

    def test_anchor_reg_preserves_excluded_outputs_and_multiview_windows(self):
        model = self.model()
        w2_before = model.W2.copy()
        b2_before = model.b2.copy()
        # Deliberately perturb anchor on frozen column to confirm frozen Adam state stays zero.
        a_w2 = model.W2.copy()
        a_b2 = model.b2.copy()
        frozen = np.asarray([model.index['flame']], dtype=np.int64)
        a_w2[:, frozen] += np.float32(1.0)
        a_b2[frozen] += np.float32(1.0)
        anchor = (model.E.copy(), model.W1.copy(), model.b1.copy(), a_w2, a_b2)
        signals = [{'target': 'stone', 'clue': '____ is a hard solid mineral rock in river stream.'}]
        cx, cy = multiview_concept_windows(model, signals)
        self.assertGreaterEqual(len(cy), 2)
        self.assertTrue((cy == model.index['stone']).all())
        for bad_reg in (-0.1, float('nan'), float('inf'), 1e40, True, False):
            with self.subTest(anchor_reg=bad_reg):
                with self.assertRaises(ValueError):
                    model.train_batch(cx, cy, lr=1e-3, excluded_output_ids=frozen, anchor=anchor, anchor_reg=bad_reg)
        loss = model.train_batch(cx, cy, lr=1e-3, excluded_output_ids=frozen, anchor=anchor, anchor_reg=1e-2)
        self.assertTrue(np.isfinite(loss))
        np.testing.assert_array_equal(model.W2[:, frozen], w2_before[:, frozen])
        np.testing.assert_array_equal(model.b2[frozen], b2_before[frozen])
        for arr in model._adam[3]:
            np.testing.assert_array_equal(arr[:, frozen], np.zeros_like(arr[:, frozen]))
        for arr in model._adam[4]:
            np.testing.assert_array_equal(arr[frozen], np.zeros_like(arr[frozen]))

    def test_fit_clue_bridge_with_trained_concept_u_preserves_concept_u_and_language(self):
        model = self.model()
        model.concept_U = model.concept_targets().copy()
        before_u = model.concept_U.copy()
        before_digest = language_digest(model)
        defs = {
            'stone': '____ is a hard solid mineral.',
            'water': '____ is liquid in a river.',
            'river': '____ is a stream of liquid water.',
            'ember': '____ is hot heat that can burn.',
            'solid': '____ is hard mineral rock.',
            'flame': '____ is hot heat that can burn.',
        }
        fit_clue_ranker(model, defs, {'flame'}, steps=3)
        report = fit_clue_bridge(model, {'flame'}, definitions=defs, steps=5, inner_folds=3)
        self.assertEqual(language_digest(model), before_digest)
        np.testing.assert_array_equal(model.concept_U, before_u)
        self.assertEqual(report['weight_dim'], english.CLUE_BRIDGE_WEIGHT_DIM)

    def test_split_train_calibration_and_wiki_concept_signals_exclude_heldout(self):
        defs = {
            'stone': '____ is a hard solid mineral.',
            'stones': '____ are hard solid minerals.',
            'water': '____ is liquid in a river.',
            'river': '____ is a stream of liquid.',
            'ember': '____ is hot heat that can burn.',
            'solid': '____ is hard mineral rock.',
            'flame': '____ is hot heat from fire.',
        }
        train_lm, train_cal = split_train_calibration(defs, {'flame'})
        held_forb = holdout_forms({'flame'})
        self.assertFalse(set(train_cal) & held_forb)
        for clue in train_cal.values():
            self.assertFalse(set(english.tokenize(clue)) & held_forb)
        self.assertFalse(set(train_lm) & set(train_cal))
        cal_forb = holdout_forms({'flame'} | set(train_cal))
        self.assertFalse(set(train_lm) & cal_forb)
        for clue in train_lm.values():
            self.assertFalse(set(english.tokenize(clue)) & cal_forb)

        model = self.model()
        wiki = (
            b"Stone\nStone is a hard solid mineral rock.\n"
            b"Flame\nFlame is hot heat that can burn.\n"
            b"Water\nWater is liquid in a river near flames.\n"
            b"River\nRiver is a stream of liquid water.\n"
        )
        sigs = wiki_concept_signals(wiki, model, {'flame'})
        targets = {s['target'] for s in sigs}
        self.assertIn('stone', targets)
        self.assertIn('river', targets)
        self.assertNotIn('flame', targets)
        self.assertNotIn('water', targets)

    def test_fit_clue_bridge_uses_trained_concept_u_without_zero_clipping(self):
        model = self.model()
        defs = {
            'stone': '____ is a hard solid mineral.',
            'water': '____ is liquid in a river.',
            'river': '____ is a stream of liquid water.',
            'ember': '____ is hot heat that can burn.',
            'solid': '____ is hard mineral rock.',
            'flame': '____ is hot heat that can burn.',
        }
        v_mat = model.concept_targets().copy()
        # Construct a clean concept_U aligned with targets to verify non-zero s_cu/max_cu weight.
        u_mat = v_mat.copy()
        for w, clue in defs.items():
            if w == 'flame':
                continue
            tid = model.index[w]
            for t in english.tokenize(clue):
                if t in model.index and len(t) >= 3 and t not in crossword._STOPWORDS and t != w:
                    u_mat[model.index[t]] = v_mat[tid]
        model.concept_U = u_mat
        before_u = model.concept_U.copy()
        before_digest = language_digest(model)
        fit_clue_ranker(model, defs, {'flame'}, steps=3)
        report = fit_clue_bridge(model, {'flame'}, definitions=defs, calibration_definitions=defs, steps=5, inner_folds=3)
        self.assertEqual(language_digest(model), before_digest)
        np.testing.assert_array_equal(model.concept_U, before_u)
        self.assertGreater(float(model.clue_bridge_weights[13] + model.clue_bridge_weights[14]), 0.0)
        self.assertEqual(report['weight_dim'], english.CLUE_BRIDGE_WEIGHT_DIM)
