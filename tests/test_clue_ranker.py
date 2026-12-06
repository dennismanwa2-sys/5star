import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from sim import crossword, english
from tools.roadmap_english import clue_ranker_examples, fit_clue_ranker, fit_clue_bridge, finish_training, holdout_forms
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
