"""Tests for sim.crossword and vocabulary meaning depth separation."""
import tempfile
import unittest
from unittest.mock import patch

from sim import crossword, dialogue, engine, english as eng_mod
from sim.brains import make_brain


SAMPLE_PROSE = (
    "Disasters such as fire, flood, or earthquake happen every year. "
    "Fire is a hot burning chemical reaction that releases light and heat. "
    "Water is a clear liquid that people and plants need to drink. "
    "Stone is a hard solid natural mineral found on the ground. "
    "Fruit is a sweet plant food that grows from a flower."
)


class CrosswordAndMeaningTests(unittest.TestCase):
    def test_equal_score_domains_finish_without_breadth_first_starvation(self):
        words = ['aaa' + chr(97 + i) for i in range(26)]
        model = eng_mod.English.from_text(words)
        slots = [{'id': i, 'row': i * 2, 'col': 0, 'dir': 'across', 'length': 4, 'clue': 'fixture'}
                 for i in range(6)]
        board = [list('____########') if i % 2 == 0 else list('############') for i in range(12)]
        view = crossword.CrosswordView(12, board, slots, board)
        with patch.object(crossword, '_rank_candidates', return_value=[(0., word) for word in words]):
            result = crossword.solve_crossword(view, model)
        self.assertTrue(result['completed'])
        self.assertLess(result['search_nodes'], 100)
        self.assertEqual(len({''.join(result['board'][i * 2][:4]) for i in range(6)}), 6)

    def test_corpus_case_evidence_excludes_named_places(self):
        raw = (b'fire water ' * 20 + b'Fire Water ' * 3 +
               b'Mexico Colombia Jordan Oman Iraq Queens Cleveland Williams ' * 20 +
               b'mexico colombia jordan oman iraq queens cleveland williams ')
        words = ['fire', 'water', 'mexico', 'colombia', 'jordan', 'oman', 'iraq', 'queens', 'cleveland', 'williams']
        self.assertEqual(crossword.common_noun_words(raw, words), {'fire', 'water'})
        for word, sentence in [('state', 'State is a large producer of natural gas and food.'),
                               ('town', 'Town is a number of important tourist attractions.')]:
            self.assertEqual(crossword.extract_definitions([word], corpus_text=sentence), {})

    def test_bank_definitions_use_own_article_first_sentence_only(self):
        snapshot = (b'Story\nThe skin is a light blue color with a black tip. Water is a magical character.\n\n'
                    b'Skin\nSkin is the outer layer of the body.\n\n'
                    b'Water\nWater (H2O) is a clear liquid used by living things.\n\n'
                    b'Fire\nFire may refer to many things. Fire is a movie character.\n')
        found = crossword.article_lead_definitions(snapshot, {'skin', 'water', 'fire'})
        self.assertEqual(set(found), {'skin', 'water'})
        self.assertIn('outer layer', found['skin'])
        self.assertNotIn('magical', found['water'])

    def test_proper_nouns_rejected_in_both_extraction_paths(self):
        prose = ('Jena is a city in the middle of Germany. '
                 'Heel is a former municipality in the Dutch province of Limburg. '
                 'Lowe is an American actor in many popular movies. '
                 'Adams is a spokesman for the Irish republican movement. '
                 'Hill is a lesbian in a committed relationship. '
                 'Bubbles is the redhead and differentiates from her sisters by sporting blue as her signature color. '
                 'Hamlet is a 1589 play written by an unknown author. ' + SAMPLE_PROSE)
        prose += " Anderson is a vegan and an animal rights activist. Bermuda is a popular tourist place, with mild weather during winter."
        prose += ' ambulance is a small car and has only ever been driven by Nurse Flood. barber is a duck ninja called Ninja Barber. Plants is a good tool for a heel wrestler to gain heat from the crowd.'
        words = ['jena', 'heel', 'lowe', 'adams', 'hill', 'bubbles', 'hamlet', 'anderson', 'bermuda', 'ambulance', 'barber', 'plants', 'fire', 'water']
        for masked in (False, True):
            defs = crossword.extract_definitions(words, corpus_text=prose, mask_word=masked)
            self.assertEqual(set(defs), {'fire', 'water'})
        with tempfile.TemporaryDirectory() as tmp:
            from pathlib import Path
            path = Path(tmp) / 'wiki.txt'
            path.write_text('\nJena\nJena is a city in Germany.\n\nHeel\n'
                            'Heel is a former municipality in the Dutch province of Limburg.\n'
                            '\nLowe\nLowe is an American actor in many popular movies.\n'
                            '\nFire\nFire is a hot burning chemical reaction that releases heat.\n'
                            '\nWater\nWater is a clear liquid that people drink.\n', encoding='utf-8')
            self.assertEqual(set(crossword.extract_definitions(words, corpus_path=path)), {'fire', 'water'})

    def test_bayes_targets_follow_blank_in_same_token_sequence(self):
        model = eng_mod.English.from_text(eng_mod.tokenize(
            'a bright fire gives heat and light. a bright star gives heat and light. releases heat.'))
        model.tokens = 1
        forward = model._forward
        seen_contexts = []
        def recording_forward(ctx):
            seen_contexts.extend(ctx.tolist())
            return forward(ctx)
        with patch.object(model, '_forward', side_effect=recording_forward), \
                patch.object(model, 'next_words', return_value=[]), \
                patch.object(model, 'knows', return_value=True):
            crossword._rank_candidates({'length': 4, 'clue': 'a bright ____ gives heat and light.'},
                                       '____', model, set())
        # Exact contexts for content targets heat/light (gives is a stopword).
        expected = []
        for answer in ('fire', 'star'):
            ctx, _ = model.windows(model.ids(eng_mod.tokenize(
                f'a bright {answer} gives heat and light.')), model.index[eng_mod.BOS])
            expected.extend(ctx[[4, 6]].tolist())
        self.assertEqual(sorted(seen_contexts), sorted(expected))
        seen_contexts.clear()
        clue = '____ is hot and bright and gives light. ____ releases heat.'
        with patch.object(model, '_forward', side_effect=recording_forward), \
                patch.object(model, 'next_words', return_value=[]):
            crossword._rank_candidates({'length': 4, 'clue': clue}, '____', model, set())
        expected = []
        for answer in ('fire', 'star'):
            ctx, _ = model.windows(model.ids(eng_mod.tokenize(clue.replace('____', answer))), model.index[eng_mod.BOS])
            expected.extend(ctx[[4, 10, 11]].tolist())
        self.assertEqual(sorted(seen_contexts), sorted(expected))
        seen_contexts.clear()
        with patch.object(model, '_forward', side_effect=recording_forward), \
                patch.object(model, 'next_words', return_value=[]):
            crossword._rank_candidates({'length': 4, 'clue': 'a bright ____ gives ____ heat and light.'},
                                       '____', model, set())
        expected = []
        for answer in ('fire', 'star'):
            ctx, _ = model.windows(model.ids(eng_mod.tokenize(
                f'a bright {answer} gives {answer} heat and light.')), model.index[eng_mod.BOS])
            expected.extend(ctx[[5, 7]].tolist())
        self.assertEqual(sorted(seen_contexts), sorted(expected))

    def test_fully_crossed_slots_are_validated_and_scored(self):
        model = eng_mod.English.from_text(eng_mod.tokenize('cow ant hen cat car'))
        slots = [{'id': i, 'row': i, 'col': 0, 'dir': 'across', 'length': 3, 'clue': str(i)}
                 for i in range(3)]
        slots.append({'id': 3, 'row': 0, 'col': 0, 'dir': 'down', 'length': 3, 'clue': 'down'})
        view = crossword.CrosswordView(3, [['.'] * 3 for _ in range(3)], slots, [list('___') for _ in range(3)])
        def rank(slot, pattern, *args, **kwargs):
            return {0: [(1, 'cow')], 1: [(1, 'ant')], 2: [(1, 'hen')],
                    3: [(1, 'cat'), (0, 'car')]}[slot['id']]
        with patch.object(crossword, '_rank_candidates', side_effect=rank):
            self.assertFalse(crossword.solve_crossword(view, model)['completed'])
        filled = crossword.CrosswordView(3, view.mask, slots, [list(w) for w in ('cow', 'ant', 'hen')])
        with patch.object(crossword, '_rank_candidates', side_effect=rank):
            self.assertFalse(crossword.solve_crossword(filled, model)['completed'])
        # Positive completion and higher-score selection when fully crossed slot validates.
        def rank_ok(slot, pattern, *args, **kwargs):
            return {
                0: [(1.0, 'cow')],
                1: [(1.0, 'ant')],
                2: [(1.0, 'ten'), (0.5, 'red')],
                3: [(3.0, 'cat'), (0.2, 'car')],
            }[slot['id']]
        with patch.object(crossword, '_rank_candidates', side_effect=rank_ok):
            res = crossword.solve_crossword(view, model)
            self.assertTrue(res['completed'])
            self.assertEqual(''.join(res['board'][2]), 'ten')

    def test_lowercase_common_nouns_byte0_lead_and_dangling_punctuation(self):
        prose = (
            'A tree is a tall plant with a trunk and branches made of wood. '
            'A bed is an item of furniture that people sleep on. '
            'Air is the invisible gas around Earth. '
            'Carbonate is a salt of carbonic acid with formula , . '
            'Methane is a gas with chemical formula .'
        )
        defs = crossword.extract_definitions(['tree', 'bed', 'air', 'carbonate', 'methane'], corpus_text=prose)
        self.assertEqual(set(defs), {'tree', 'bed', 'air'})
        with tempfile.TemporaryDirectory() as tmp:
            from pathlib import Path
            path = Path(tmp) / 'wiki.txt'
            # Article at byte offset 0 with parenthetical in lead.
            path.write_text('Tree\nA tree (woody plant) is a tall plant with branches made of wood.\n', encoding='utf-8')
            lead = crossword.extract_definitions(['tree'], corpus_path=path)
            self.assertIn('tree', lead)
            self.assertNotIn('woody plant', lead['tree'])

    def test_solve_crossword_preserves_partial_board_and_avoids_duplicate_words(self):
        model = eng_mod.English.from_text(eng_mod.tokenize('cat dog'))
        slots = [
            {'id': 1, 'row': 0, 'col': 0, 'dir': 'across', 'length': 3, 'clue': 'a'},
            {'id': 2, 'row': 2, 'col': 0, 'dir': 'across', 'length': 3, 'clue': 'b'},
        ]
        mask = [['.', '.', '.'], ['#', '#', '#'], ['.', '.', '.']]
        board = [['_', '_', '_'], ['#', '#', '#'], ['_', '_', '_']]
        view = crossword.CrosswordView(3, mask, slots, board)
        # Same word ranked first for both slots: solver must not duplicate 'cat' across both.
        with patch.object(crossword, '_rank_candidates', return_value=[(2.0, 'cat'), (1.0, 'dog')]):
            res = crossword.solve_crossword(view, model)
            self.assertTrue(res['completed'])
            self.assertEqual({''.join(res['board'][0]), ''.join(res['board'][2])}, {'cat', 'dog'})
        # If slot 2 has no valid candidate, best partial board still preserves slot 1.
        def rank_partial(slot, pattern, *args, **kwargs):
            return [(2.0, 'cat')] if slot['id'] == 1 else []
        with patch.object(crossword, '_rank_candidates', side_effect=rank_partial):
            res = crossword.solve_crossword(view, model)
            self.assertFalse(res['completed'])
            self.assertEqual(''.join(res['board'][0]), 'cat')

    def test_extract_definitions_skips_list_noise(self):
        defs = crossword.extract_definitions(["fire", "water", "stone"], corpus_text=SAMPLE_PROSE)
        self.assertIn("fire", defs)
        self.assertNotIn("earthquake", defs["fire"].lower())
        self.assertIn("hot", defs["fire"].lower())
        self.assertIn("liquid", defs["water"].lower())
        self.assertIn("solid", defs["stone"].lower())

    def test_crossword_view_hides_solution_and_curriculum_promotes(self):
        clues = {
            "fire": "a hot ____ that burns fuel",
            "water": "a clear ____ to drink",
            "stone": "a hard solid ____ on the ground",
            "fruit": "sweet plant ____ from trees",
            "stick": "a thin dry wood ____",
        }
        toks = eng_mod.tokenize(SAMPLE_PROSE * 15)
        model = eng_mod.English.from_text(toks)
        # Train briefly so embeddings encode definitional proximity in SAMPLE_PROSE.
        ctx, tgt = model.windows(model.ids(toks), model.index[eng_mod.BOS])
        for _ in range(15):
            model.train_batch(ctx, tgt, lr=5e-3)
        puzzle = crossword.generate_crossword(clues, tier=1, seed=7)
        view = puzzle.view()
        self.assertFalse(hasattr(view, "_solution"))
        self.assertGreater(len(view.slots), 0)
        for row in view.board:
            self.assertTrue(all(ch in ("#", "_") for ch in row))

        solve_info = crossword.solve_crossword(view, model)
        grade = puzzle.grade(solve_info["board"])
        self.assertIn("accuracy", grade)

        front_blank = crossword.generate_crossword(
            {
                "fire": "____ is a hot burning chemical reaction that releases light and heat.",
                "water": "____ is a clear liquid that people and plants need to drink.",
                "stone": "____ is a hard solid natural mineral found on the ground.",
            },
            tier=1,
            seed=19,
        )
        fb_sol = crossword.solve_crossword(front_blank.view(), model)
        fb_grade = front_blank.grade(fb_sol["board"])
        self.assertTrue(fb_sol["completed"])
        self.assertIn("accuracy", fb_grade)
        self.assertIn("solved", fb_grade)

        curr = crossword.CrosswordCurriculum(start_tier=1, promote_at=0.75, window=2)
        # High partial slot accuracy without solving the full puzzle must not promote.
        curr.record({"seed": 1, "solved": False, "accuracy": 0.9}, {"backtracks": 0, "constraint_rescues": []})
        curr.record({"seed": 2, "solved": False, "accuracy": 0.9}, {"backtracks": 0, "constraint_rescues": []})
        self.assertEqual(curr.tier, 1)
        curr.record({"seed": 3, "solved": True, "accuracy": 1.0}, {"backtracks": 0, "constraint_rescues": []})
        curr.record({"seed": 4, "solved": True, "accuracy": 1.0}, {"backtracks": 0, "constraint_rescues": []})
        self.assertEqual(curr.tier, 2)
        self.assertTrue(any("promoted to tier 2" in f.get("note", "") for f in curr.findings))

    def test_article_lead_applies_noise_filter(self):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".txt") as tf:
            tf.write(
                "\nFire\nFire, flood, or earthquake are disasters such as storms.\n"
                "\nFire\nFire is a hot burning chemical reaction that releases heat.\n"
            )
            path = tf.name
        try:
            defs = crossword.extract_definitions(["fire"], corpus_path=path)
            self.assertIn("fire", defs)
            self.assertNotIn("earthquake", defs["fire"].lower())
            self.assertIn("hot", defs["fire"].lower())
        finally:
            import os
            os.remove(path)

    def test_concept_signals_mask_answer_and_ignore_missed_slots(self):
        grade = {
            "tier": 2,
            "seed": 31,
            "details": [
                {"id": 1, "clue": "Fire is hot; fireproof stone stays hard.", "target": "fire", "ok": True},
                {"id": 2, "clue": "____ cools thirst.", "target": "water", "ok": False},
                {"id": 3, "clue": "The word firewood contains fire.", "target": "wood", "ok": True},
            ],
        }
        signals = crossword.clue_to_concept_signals(grade)
        self.assertEqual([s["target"] for s in signals], ["fire"])
        self.assertEqual(signals[0]["clue"], "____ is hot; fireproof stone stays hard.")
        self.assertEqual(signals[0]["tier"], 2)
        self.assertEqual(signals[0]["seed"], 31)

    def test_concept_training_batch_is_padded_and_does_not_mutate_model(self):
        model = eng_mod.English.from_text(eng_mod.tokenize(SAMPLE_PROSE * 10))
        before_E, before_W2 = model.E.copy(), model.W2.copy()
        signals = [{"clue": "____ releases heat", "target": "fire"}]
        ctx, tgt = crossword.concept_training_batch(model, signals)
        self.assertEqual(ctx.shape, (1, eng_mod.CONTEXT))
        self.assertEqual(tgt.shape, (1,))
        self.assertTrue((ctx[0, :4] == model.index[eng_mod.BOS]).all())
        self.assertEqual(int(tgt[0]), model.index["fire"])
        self.assertTrue((model.E == before_E).all())
        self.assertTrue((model.W2 == before_W2).all())

    def test_meaning_profile_separates_story_neighbors_from_definition(self):
        w = engine.new_world(5, size=24, brain="neural")
        adam = next(b for b in w.bots if b.is_main)
        adam.brain = make_brain(adam)
        w.english = eng_mod.English.from_text(eng_mod.tokenize(SAMPLE_PROSE * 10))
        prof = dialogue.meaning_profile(w, "fire", corpus_text=SAMPLE_PROSE)
        self.assertIn("hot", (prof["definition"] or "").lower())
        self.assertIn("co-occurring topics, not definitions", prof["story_note"])


if __name__ == "__main__":
    unittest.main()
