"""Tests for sim.crossword and vocabulary meaning depth separation."""
import tempfile
import unittest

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
        self.assertEqual(signals[0]["clue"], "____ is hot; ____proof stone stays hard.")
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
