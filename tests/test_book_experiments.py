"""Tests for Level 4 book-to-experiment bridge (sim.books, sim.dialogue, sim.learning)."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sim import books, dialogue, engine, items as it, language, worldmodel as wm
from sim.bots import Bot
from sim.learning import LearningBrain
from sim.world import LAKE, OCEAN, World


def _teach(w, adam, *words):
    rec = w.teacher.setdefault(str(adam.id), {})
    for word in words:
        rec[word] = {"learned": True, "right": 3, "tries": 3}


def _seed_world():
    w = World(11, 7, 7)
    adam = Bot(w.new_id(), "Adam", 3, 3, is_main=True, brain_kind="learning")
    adam.brain = LearningBrain()
    w.bots.append(adam)
    w.ground[w.idx(4, 3)] = LAKE
    w.ground[w.idx(2, 3)] = OCEAN
    return w, adam


def _english_for(*extra):
    vocab_words = (
        set(language.vocab()["things"].values())
        | set(language.vocab()["actions"].values())
        | set(language.vocab().get("properties", {}).values())
        | set(extra)
    )
    words = ["<unk>", "<s>"] + sorted(vocab_words)
    return SimpleNamespace(
        index={w: i for i, w in enumerate(words)},
        E=np.random.default_rng(3).normal(size=(len(words), 64)),
        knows=lambda w: w in words[2:],
    )


class BookExperimentBridgeTests(unittest.TestCase):
    def test_flag_off_preserves_exact_baseline(self):
        w1 = engine.new_world(19, size=24, brain="learning")
        w2 = engine.new_world(19, size=24, brain="learning")
        for _ in range(40):
            engine.step(w1)
            engine.step(w2)
        self.assertEqual(json.dumps(w1.to_dict(), sort_keys=True), json.dumps(w2.to_dict(), sort_keys=True))
        self.assertEqual(w1.bots[0].brain.hypotheses, [])

    def test_requires_level4_and_known_words(self):
        w, adam = _seed_world()
        _teach(w, adam, "water", "sea")
        adam.brain.reading["level"] = 3
        with patch.object(books, "BOOK_EXPERIMENTS", True):
            self.assertEqual(
                books.ingest_source(w, "Eating water quenches thirst.", source="candle"),
                [],
            )
            adam.brain.reading["level"] = 4
            # Unknown world noun "mithril" still rejected
            self.assertEqual(
                books.ingest_source(w, "Eating mithril quenches thirst.", source="candle"),
                [],
            )
            # Known world claim with missing dictionary trials becomes pending hypothesis
            added = books.ingest_source(w, "Eating water quenches thirst.", source="candle")
            self.assertEqual(len(added), 1)
            self.assertEqual(added[0]["target"], "water")
            self.assertEqual(added[0]["action"], "eat")
            self.assertEqual(added[0]["status"], "pending")

    def test_english_filler_allows_readable_prose_without_admitting_unseen_nouns(self):
        w, adam = _seed_world()
        _teach(w, adam, "water")
        adam.brain.reading["level"] = 4
        w.english = _english_for("pouring", "crystal", "glass")
        with patch.object(books, "BOOK_EXPERIMENTS", True):
            # Literary filler ('crystal', 'glass') known via English does not block 'water',
            # while unknown 'mithril' is still blocked!
            ok = books.ingest_source(w, "Drinking water from a crystal glass quenches thirst.", source="prose")
            bad = books.ingest_source(w, "Eating mithril from a crystal glass quenches thirst.", source="prose")
            self.assertEqual(len(ok), 1)
            self.assertEqual(len(bad), 0)

    def test_curiosity_drives_own_hands_verification_including_false_claim(self):
        w, adam = _seed_world()
        _teach(w, adam, "water", "sea")
        adam.brain.reading["level"] = 4
        # Teach WordMemory prototypes so Adam recognizes LAKE ("water") and SEA ("sea") himself
        from sim.bots import _thing_features
        from sim.learning import _thing_desc
        adam.brain.words.hear("water", "water", _thing_desc("water", _thing_features(w, "water", w.idx(4, 3), LAKE)), 0)
        adam.brain.words.hear("sea", "water", _thing_desc("water", _thing_features(w, "water", w.idx(2, 3), OCEAN)), 0)
        # Keep survival needs high so curiosity pulls clearly toward testing
        adam.hunger = 0.8
        adam.thirst = 0.8
        adam.warmth = 0.8

        # Feed a FALSE claim from an untrusted text: "Eating sea quenches thirst."
        with patch.object(books, "BOOK_EXPERIMENTS", True):
            added = books.ingest_source(w, "Eating sea quenches thirst.", source="MythBook")
            self.assertEqual(len(added), 1)
            for _ in range(35):
                engine.step(w)
                if adam.brain.hypotheses[0]["status"] != "pending":
                    break

        hyp = adam.brain.hypotheses[0]
        # Adam tested sea with his own mouth/hands and proved the false book claim CONTRADICTED!
        self.assertGreaterEqual(hyp["tried"], 3)
        self.assertEqual(hyp["status"], "contradicted")
        self.assertEqual(
            dialogue.verify_claim(w, "Eating sea quenches thirst")["verdict"],
            "contradicted",
        )

    def test_hypotheses_roundtrip_and_legacy_save_compat(self):
        b = LearningBrain()
        b.add_hypothesis({"target": "grass", "tool": "stone", "action": "hit", "claim": "stone hit grass fire", "outcomes": [["fire", True]], "tried": 1, "status": "pending"})
        saved = b.to_dict()
        restored = LearningBrain.from_dict(json.loads(json.dumps(saved)))
        self.assertEqual(len(restored.hypotheses), 1)
        self.assertEqual(restored.hypotheses[0]["target"], "grass")

        # Legacy dict without hypotheses key loads cleanly
        legacy = dict(saved)
        legacy.pop("hypotheses")
        old = LearningBrain.from_dict(legacy)
        self.assertEqual(old.hypotheses, [])

    def test_books_read_extracts_level4_page_hypotheses(self):
        w, adam = _seed_world()
        _teach(w, adam, "stone", "grass", "stick", "fire")
        adam.brain.reading["level"] = 4
        w.books["candle"] = {"found": True, "spots": [], "lost": False, "placed_tick": 0, "pages_seen": 0}
        adam.hands[0] = books._make(w, "candle")
        w.tick = books.TICKS_PER_PAGE  # trigger books.read on this tick
        with patch.object(books, "BOOK_EXPERIMENTS", True):
            books.read(w, adam)
        # First page of candle is 'spark_on_dry_grass' -> stone hit grass fire
        self.assertTrue(len(adam.brain.hypotheses) >= 1)
        self.assertEqual(adam.brain.hypotheses[0]["source"], "candle")
        self.assertEqual(adam.brain.hypotheses[0]["status"], "pending")

    def test_legacy_unsplit_hit_history_still_queues_tool_specific_hypothesis(self):
        w, adam = _seed_world()
        _teach(w, adam, "stone", "grass")
        adam.brain.reading["level"] = 4
        zero_y = [0.0] * len(wm.OUTCOMES)
        for step in range(50):
            adam.brain.dictionary.note("stone", "hit", zero_y, step)  # legacy unsplit hit (tool_word=None)
        with patch.object(books, "BOOK_EXPERIMENTS", True):
            added = books.ingest_source(w, "Hitting stone with stone makes spark.", source="LegacyCheck")
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0]["tool"], "stone")

    def test_ingest_source_hydrates_lazy_loaded_save_brain_and_english(self):
        w, adam = _seed_world()
        _teach(w, adam, "water")
        adam.brain.reading["level"] = 4
        w.english = _english_for("water")
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p = f"{tmp}/lazy.json.gz"
            engine.save(w, p)
            loaded = engine.load(p)
            loaded.english = w.english
            self.assertIsNone(loaded.bots[0].brain)
            with patch.object(books, "BOOK_EXPERIMENTS", True):
                added = books.ingest_source(loaded, "Eating water quenches thirst.", source="LazyBook")
            self.assertEqual(len(added), 1)
            self.assertIs(loaded.bots[0].brain.english, loaded.english)

    def test_conditioned_claims_not_queued_or_resolved_by_unconditioned_records(self):
        w, adam = _seed_world()
        _teach(w, adam, "grass", "stone", "wet", "dry")
        adam.brain.reading["level"] = 4
        with patch.object(books, "BOOK_EXPERIMENTS", True):
            self.assertEqual(
                books.ingest_source(w, "Hitting dry grass with stone makes fire. Hitting wet grass with stone makes fire.", source="CondBook"),
                [],
            )
            self.assertFalse(adam.brain.add_hypothesis({
                "target": "grass", "tool": "stone", "action": "hit",
                "condition": "wet", "outcomes": [["fire", True]], "status": "pending",
            }))
        self.assertEqual(dialogue.dictionary_verdict(adam.brain, "grass", "hit", "stone", [("fire", True)], condition="wet"), (None, 0))

    def test_separate_claims_same_setup_different_outcomes_retained_and_resolved(self):
        w, adam = _seed_world()
        _teach(w, adam, "water")
        adam.brain.reading["level"] = 4
        from sim.bots import _thing_features
        from sim.learning import _thing_desc
        adam.brain.words.hear("water", "water", _thing_desc("water", _thing_features(w, "water", w.idx(4, 3), LAKE)), 0)
        adam.hunger = 0.8
        adam.thirst = 0.35
        adam.warmth = 0.8

        with patch.object(books, "BOOK_EXPERIMENTS", True):
            added = books.ingest_source(w, "Eating water quenches thirst. Eating water makes sick.", source="DualClaims")
            self.assertEqual(len(added), 2)
            for _ in range(90):
                engine.step(w)
                if all(h["status"] != "pending" for h in adam.brain.hypotheses):
                    break

        statuses = {h["outcomes"][0][0]: h["status"] for h in adam.brain.hypotheses}
        self.assertEqual(statuses["thirst"], "supported")
        self.assertEqual(statuses["sick"], "contradicted")

    def test_stochastic_binary_claim_waits_past_3_misses_before_contradicted(self):
        w, adam = _seed_world()
        _teach(w, adam, "stone")
        adam.brain.reading["level"] = 4
        with patch.object(books, "BOOK_EXPERIMENTS", True):
            books.ingest_source(w, "Hitting stone with stone makes spark.", source="Candle")
        zero_y = [0.0] * len(wm.OUTCOMES)
        for step in range(3):
            adam.brain.dictionary.note("stone", "hit", zero_y, step, tool_word="stone")
        # 3 misses is NOT enough to write off sparks prematurely
        self.assertEqual(
            dialogue.dictionary_verdict(adam.brain, "stone", "hit", "stone", [("flash", True)], require_tool_record=True)[0],
            None,
        )
        for step in range(3, 8):
            adam.brain.dictionary.note("stone", "hit", zero_y, step, tool_word="stone")
        self.assertEqual(
            dialogue.dictionary_verdict(adam.brain, "stone", "hit", "stone", [("flash", True)], require_tool_record=True)[0],
            "contradicted",
        )

    def test_winter_safety_guard_suppresses_curiosity_when_unwell_or_afraid(self):
        w, adam = _seed_world()
        _teach(w, adam, "sea")
        adam.brain.reading["level"] = 4
        from sim.bots import _thing_features, observe
        from sim.learning import _thing_desc
        adam.brain.words.hear("sea", "water", _thing_desc("water", _thing_features(w, "water", w.idx(2, 3), OCEAN)), 0)
        with patch.object(books, "BOOK_EXPERIMENTS", True):
            books.ingest_source(w, "Eating sea quenches thirst.", source="WinterTest")
            cases = [
                {"hunger": 0.54, "thirst": 0.80, "warmth": 0.80, "energy": 0.80, "health": 0.80, "fear": 0.0},
                {"hunger": 0.80, "thirst": 0.54, "warmth": 0.80, "energy": 0.80, "health": 0.80, "fear": 0.0},
                {"hunger": 0.80, "thirst": 0.80, "warmth": 0.30, "energy": 0.80, "health": 0.80, "fear": 0.0},
                {"hunger": 0.80, "thirst": 0.80, "warmth": 0.80, "energy": 0.54, "health": 0.80, "fear": 0.0},
                {"hunger": 0.80, "thirst": 0.80, "warmth": 0.80, "energy": 0.80, "health": 0.30, "fear": 0.0},
                {"hunger": 0.80, "thirst": 0.80, "warmth": 0.80, "energy": 0.80, "health": 0.80, "fear": 0.30},
            ]
            for state in cases:
                adam.hunger = state["hunger"]
                adam.thirst = state["thirst"]
                adam.warmth = state["warmth"]
                adam.energy = state["energy"]
                adam.health = state["health"]
                adam.fear = state["fear"]
                obs = observe(w, adam)
                cands = adam.brain._candidates(obs, w.rng)
                base_totals = [0.0] * len(cands)
                adam.brain._hypothesis_pull(obs, cands, base_totals)
                self.assertEqual(base_totals, [0.0] * len(cands), state)

            # When well, warm, and calm, curiosity pull activates on the in-reach sea claim.
            adam.hunger = 0.8
            adam.thirst = 0.8
            adam.warmth = 0.8
            adam.energy = 0.8
            adam.health = 0.8
            adam.fear = 0.0
            obs = observe(w, adam)
            cands = adam.brain._candidates(obs, w.rng)
            active_totals = [0.0] * len(cands)
            adam.brain._hypothesis_pull(obs, cands, active_totals)
            self.assertTrue(any(v > 0.0 for v in active_totals))
            # Multiple matching pending claims cap pull at 0.40 * INSTINCT instead of stacking.
            adam.brain.add_hypothesis({"target": "sea", "action": "eat", "claim": "eat sea hunger", "outcomes": [["hunger", True]], "status": "pending"})
            adam.brain.add_hypothesis({"target": "sea", "action": "eat", "claim": "eat sea energy", "outcomes": [["energy", True]], "status": "pending"})
            stacked_totals = [0.0] * len(cands)
            adam.brain._hypothesis_pull(obs, cands, stacked_totals)
            self.assertAlmostEqual(max(stacked_totals), max(active_totals), places=6)

            # Decayed word strength (< 0.25) still resolves visually matched targets.
            adam.brain.steps = 500000
            self.assertLess(adam.brain.words.strength("sea", adam.brain.steps), 0.1)
            decayed_totals = [0.0] * len(cands)
            adam.brain._hypothesis_pull(obs, cands, decayed_totals)
            self.assertAlmostEqual(max(decayed_totals), max(active_totals), places=6)

            # Decayed word strength (< 0.2) still writes tool-split dictionary entries alongside hyp['tried'].
            stone_i = w.idx(adam.x, adam.y)
            st_item = it.stone(w, flint=False)
            adam.brain.words.hear("stone", "item", _thing_desc("item", _thing_features(w, "item", stone_i, st_item)), 0)
            self.assertLess(adam.brain.words.strength("stone", adam.brain.steps), 0.1)
            _teach(w, adam, "stone")
            with patch.object(books, "BOOK_EXPERIMENTS", True):
                books.ingest_source(w, "Hitting stone with stone makes spark.", source="DecayedDict")
            adam.brain.last_y = [0.0] * len(wm.OUTCOMES)
            st_feat = _thing_features(w, "item", stone_i, st_item)
            adam.brain._write_dictionary("hit", ("item", st_feat), st_feat)
            adam.brain._update_hypotheses("hit", ("item", st_feat), st_feat)
            st_entry = adam.brain.dictionary.entries.get("stone", {}).get("with", {}).get("hit with stone", {})
            self.assertEqual(st_entry.get("times"), 1)
            stone_hyp = next(h for h in adam.brain.hypotheses if h.get("target") == "stone")
            self.assertEqual(stone_hyp.get("tried"), 1)

    def test_bundled_book_is_readable_in_hand(self):
        w, adam = _seed_world()
        adam.brain.reading["level"] = 4
        book = books._make(w, "candle")
        w.books["candle"] = {
            "found": True, "spots": [], "lost": False,
            "placed_tick": 0, "pages_seen": 0,
        }
        bundle = {"was": "bundle", "parts": [it.grass_bundle(w, 1.0), book]}
        adam.hands = [bundle, None]
        w.tick = books.TICKS_PER_PAGE
        books.read(w, adam)
        self.assertGreater(w.books["candle"]["pages_seen"], 0)
        self.assertGreater(adam.brain.reading["text_words"], 0)


if __name__ == "__main__":
    unittest.main()
