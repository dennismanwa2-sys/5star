"""Tests for sim.dialogue: local read-only Q&A and claim verification."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sim import dialogue, engine, language, worldmodel as wm
from sim.bots import Bot
from sim.learning import LearningBrain
from sim.world import LAKE, World


def _english_stub():
    words = ["<unk>", "<s>"] + sorted(
        set(language.vocab()["things"].values())
        | set(language.vocab()["actions"].values())
        | set(language.vocab().get("properties", {}).values())
    )
    return SimpleNamespace(
        index={w: i for i, w in enumerate(words)},
        E=np.random.default_rng(7).normal(size=(len(words), 64)),
        knows=lambda w: w in words[2:],
    )


def _world_with_brain():
    w = World(3, 5, 5)
    adam = Bot(w.new_id(), "Adam", 2, 2, is_main=True, brain_kind="learning")
    adam.brain = LearningBrain()
    w.bots.append(adam)
    w.ground[w.idx(3, 2)] = LAKE
    return w, adam


def _teach_word(w, adam, word):
    rec = w.teacher.setdefault(str(adam.id), {})
    rec[word] = {"learned": True, "right": 3, "tries": 3}


class ParseUtteranceTests(unittest.TestCase):
    def test_parses_telegraphic_and_natural_claims(self):
        p1 = dialogue.parse_utterance("stone hit grass flash")
        self.assertEqual(p1["intent"], "claim")
        self.assertEqual(p1["tool"], "stone")
        self.assertEqual(p1["action"], "hit")
        self.assertEqual(p1["target"], "grass")
        self.assertEqual(p1["outcomes"], [("flash", True)])
        self.assertFalse(p1["negated"])

        p2 = dialogue.parse_utterance("Hitting dry grass with stone starts fire")
        self.assertEqual(p2["intent"], "claim")
        self.assertEqual(p2["tool"], "stone")
        self.assertEqual(p2["action"], "hit")
        self.assertEqual(p2["target"], "grass")
        self.assertEqual(p2["condition"], "dry")
        self.assertEqual(p2["outcomes"], [("fire", True)])

        p3 = dialogue.parse_utterance("put stick into fire")
        self.assertEqual(p3["intent"], "action_query")
        self.assertEqual(p3["action"], "put")
        self.assertEqual(p3["tool"], "stick")
        self.assertEqual(p3["target"], "fire")

        p4 = dialogue.parse_utterance("eating sea does not quench thirst")
        self.assertEqual(p4["intent"], "claim")
        self.assertEqual(p4["action"], "eat")
        self.assertEqual(p4["target"], "sea")
        self.assertEqual(p4["outcomes"], [("thirst", True)])
        self.assertTrue(p4["negated"])

        p5 = dialogue.parse_utterance("eating sea doesn't quench thirst")
        self.assertEqual(p5["outcome_specs"], [("thirst", False)])
        self.assertTrue(p5["negated"])
        self.assertEqual(p5["unrecognized"], [])

        p6 = dialogue.parse_utterance("hitting grass with stone makes fire, not sparks")
        self.assertEqual(p6["outcome_specs"], [("fire", True), ("flash", False)])
        self.assertFalse(p6["negated"])

        p7 = dialogue.parse_utterance("not wet grass with stone makes fire")
        self.assertIsNone(p7["condition"])
        self.assertEqual(p7["outcome_specs"], [("fire", True)])

        p8 = dialogue.parse_utterance("hitting grass with stone makes fire, not fire")
        self.assertEqual(p8["outcome_specs"], [("fire", True), ("fire", False)])
        self.assertFalse(p8["negated"])

        for punct in (".", "!", "?"):
            p9 = dialogue.parse_utterance(f"won't make fire{punct} hitting stone makes sparks")
            self.assertEqual(p9["outcome_specs"], [("fire", False), ("flash", True)])
            self.assertFalse(p9["negated"])

    def test_parses_same_thing_as_tool_and_target(self):
        p = dialogue.parse_utterance("hitting stone with stone makes sparks")
        self.assertEqual(p["intent"], "claim")
        self.assertEqual(p["target"], "stone")
        self.assertEqual(p["tool"], "stone")
        self.assertEqual(p["action"], "hit")
        self.assertEqual(p["outcomes"], [("flash", True)])

    def test_parses_questions_and_custom_vocab(self):
        self.assertEqual(dialogue.parse_utterance("where is water")["intent"], "where")
        self.assertEqual(dialogue.parse_utterance("what do you know about stone")["intent"], "about")
        self.assertEqual(dialogue.parse_utterance("how are you feeling")["intent"], "status")
        self.assertEqual(dialogue.parse_utterance("exam score")["intent"], "status")

        custom = dict(language.vocab())
        custom_things = dict(custom["things"], pebble="pebble")
        with patch.object(language, "vocab", return_value={**custom, "things": custom_things}):
            p = dialogue.parse_utterance("where is pebble")
            self.assertEqual(p["intent"], "where")
            self.assertEqual(p["target"], "pebble")


class VerifyClaimTests(unittest.TestCase):
    def test_supported_contradicted_mixed_and_untested_from_dictionary(self):
        w, adam = _world_with_brain()
        d = adam.brain.dictionary

        # Before enough trials -> untested
        u = dialogue.verify_claim(w, "hitting grass with stone makes fire")
        self.assertEqual(u["verdict"], "untested")

        fire_y = [0.0] * len(wm.OUTCOMES)
        fire_y[wm.OUTCOMES.index("fire")] = 1.0
        for step in range(4):
            d.looked_up("grass", step, pos=(3, 3))
            d.note("grass", "hit", fire_y, step)

        sup = dialogue.verify_claim(w, "hitting grass with stone makes fire", source="manual")
        self.assertEqual(sup["verdict"], "supported")
        self.assertIn("[Source: manual]", sup["reply"])
        self.assertGreater(sup["confidence"], 0.2)

        con = dialogue.verify_claim(w, "hitting grass with stone does not make fire")
        self.assertEqual(con["verdict"], "contradicted")

        # Sea hurts thirst and makes sick -> negative thirst claim is supported
        sea_y = [0.0] * len(wm.OUTCOMES)
        sea_y[wm.OUTCOMES.index("sick")] = 1.0
        sea_y[wm.OUTCOMES.index("thirst")] = -0.6
        for step in range(4):
            d.note("sea", "eat", sea_y, 10 + step)

        self.assertEqual(dialogue.verify_claim(w, "eating sea quenches thirst")["verdict"], "contradicted")
        self.assertEqual(dialogue.verify_claim(w, "eating sea does not quench thirst")["verdict"], "supported")

        # Balanced positive/negative need trials yield mixed
        for i in range(4):
            y = [0.0] * len(wm.OUTCOMES)
            y[wm.OUTCOMES.index("hunger")] = 0.5 if i % 2 == 0 else -0.5
            d.note("fruit", "eat", y, 20 + i)
        self.assertEqual(dialogue.verify_claim(w, "eating fruit helps hunger")["verdict"], "mixed")

        # Repeated rare binary event (2 of 6 hits -> ~33% sparks) is supported
        for i in range(6):
            y = [0.0] * len(wm.OUTCOMES)
            if i < 2:
                y[wm.OUTCOMES.index("flash")] = 1.0
            d.note("stone", "hit", y, 30 + i)
        self.assertEqual(dialogue.verify_claim(w, "hitting stone with stone makes sparks")["verdict"], "supported")

    def test_strict_unknown_words_abstain(self):
        w, adam = _world_with_brain()
        fire_y = [0.0] * len(wm.OUTCOMES)
        fire_y[wm.OUTCOMES.index("fire")] = 1.0
        for step in range(4):
            adam.brain.dictionary.note("grass", "hit", fire_y, step)

        # Require known words: seen-only / dictionary-only without learned vocabulary must still abstain
        adam.brain.dictionary.looked_up("clay", 0, pos=(1, 1))
        res_clay = dialogue.verify_claim(w, "eating clay quenches thirst", require_known_words=True)
        self.assertEqual(res_clay["verdict"], "untested")
        self.assertEqual(res_clay["unknown_words"], ["clay"])

        res = dialogue.verify_claim(w, "hitting grass with stone makes fire", require_known_words=True)
        self.assertEqual(res["verdict"], "untested")
        self.assertEqual(res["unknown_words"], ["grass", "stone"])

        _teach_word(w, adam, "grass")
        _teach_word(w, adam, "stone")
        res2 = dialogue.verify_claim(w, "hitting grass with stone makes fire", require_known_words=True)
        self.assertEqual(res2["verdict"], "supported")

        # Known natural verb forms ("quenches") should not trigger false unknown-word abstention
        _teach_word(w, adam, "water")
        for step in range(3):
            y_w = [0.0] * len(wm.OUTCOMES)
            y_w[wm.OUTCOMES.index("thirst")] = 0.8
            adam.brain.dictionary.note("water", "eat", y_w, step)
        self.assertEqual(
            dialogue.verify_claim(w, "eating water quenches thirst", require_known_words=True)["verdict"],
            "supported",
        )

        # Unrecognized noun paired with a known noun must still abstain in strict mode
        res3 = dialogue.verify_claim(w, "hitting mithril with stone makes fire", require_known_words=True)
        self.assertEqual(res3["verdict"], "untested")
        self.assertEqual(res3["unknown_words"], ["mithril"])

    def test_worldmodel_prototype_and_grounding_conditions(self):
        w, adam = _world_with_brain()
        stone_look = [0.2, 0.2, 0.2, 0.9, 0.0, 0.8, 0.0, 0.0]
        grass_look = [0.1, 0.8, 0.1, 0.2, 0.1, 0.0, 0.0, 0.0]
        stone_desc = ([1.0 if t == "item" else 0.0 for t in wm.TYPES] + stone_look + [0.0] * wm.DESC)[:wm.DESC]
        grass_desc = ([1.0 if t == "ground" else 0.0 for t in wm.TYPES] + grass_look + [0.0] * wm.DESC)[:wm.DESC]
        adam.brain.words.hear("stone", "item", stone_desc, 0)
        adam.brain.words.hear("grass", "ground", grass_desc, 0)
        x = wm.inputs(grass_desc, stone_look)
        y_fire = [0.0] * len(wm.OUTCOMES)
        y_fire[wm.OUTCOMES.index("fire")] = 1.0
        for _ in range(30):
            adam.brain.model.learn("hit", x, y_fire)

        wm_only = dialogue.verify_claim(w, "hitting grass with stone makes fire")
        self.assertEqual(wm_only["verdict"], "supported")
        self.assertIsNotNone(wm_only["evidence"]["worldmodel"])

        # Grounding distinguishes wet vs dry condition
        eng = _english_stub()
        w.english = eng
        y_dry = [0.0] * len(wm.OUTCOMES)
        y_dry[wm.OUTCOMES.index("fire")] = 1.0
        y_wet = [0.0] * len(wm.OUTCOMES)
        for _ in range(150):
            adam.brain.grounding.learn(["stone", "hit", "grass"], y_dry, eng, condition="dry")
            adam.brain.grounding.learn(["stone", "hit", "grass"], y_wet, eng, condition="wet")

        self.assertEqual(dialogue.verify_claim(w, "hitting dry grass with stone makes fire")["verdict"], "supported")
        self.assertEqual(dialogue.verify_claim(w, "hitting wet grass with stone makes fire")["verdict"], "contradicted")

        # Unconditioned dictionary observations must NOT bleed into wet/dry conditioned claims
        for step in range(5):
            adam.brain.dictionary.note("grass", "hit", y_dry, 50 + step, tool_word="stone")
        wet_res = dialogue.verify_claim(w, "hitting wet grass with stone makes fire")
        self.assertIsNone(wet_res["evidence"]["dictionary"])
        self.assertEqual(wet_res["verdict"], "contradicted")

        # Contraction & clause-scoped negation test
        y_no_spark_only_fire = list(y_dry)
        for step in range(4):
            adam.brain.dictionary.note("grass", "hit", y_no_spark_only_fire, 60 + step, tool_word="stone")
        scoped = dialogue.verify_claim(w, "hitting grass with stone makes fire, not sparks")
        self.assertEqual(scoped["verdict"], "supported")
        contr = dialogue.verify_claim(w, "hitting grass with stone doesn't make fire")
        self.assertEqual(contr["verdict"], "contradicted")
        self.assertEqual(dialogue.verify_claim(w, "hitting grass with stone makes fire, not fire")["verdict"], "mixed")
        self.assertEqual(dialogue.verify_claim(w, "won't make sparks. hitting grass with stone makes fire")["verdict"], "supported")

    def test_reply_where_about_and_read_only_invariant(self):
        w, adam = _world_with_brain()
        _teach_word(w, adam, "water")
        y_w = [0.0] * len(wm.OUTCOMES)
        y_w[wm.OUTCOMES.index("thirst")] = 0.8
        for step in range(3):
            adam.brain.dictionary.looked_up("water", step, pos=(3, 2))
            adam.brain.dictionary.note("water", "eat", y_w, step)

        before_json = json.dumps(w.to_dict(), sort_keys=True)
        before_rng = w.rng.getstate()

        where_res = dialogue.reply(w, "where is water")
        self.assertEqual(where_res["intent"], "where")
        self.assertIn("(3,2)", where_res["reply"])

        about_res = dialogue.reply(w, "what do you know about water")
        self.assertEqual(about_res["intent"], "about")
        self.assertIn("seen 3x", about_res["reply"])

        status_res = dialogue.reply(w, "how are you feeling")
        self.assertEqual(status_res["intent"], "status")
        self.assertIn("Day 0", status_res["reply"])

        self.assertEqual(before_json, json.dumps(w.to_dict(), sort_keys=True))
        self.assertEqual(before_rng, w.rng.getstate())

    def test_cli_ask_and_verify_claim_do_not_modify_save(self):
        w, adam = _world_with_brain()
        _teach_word(w, adam, "grass")
        _teach_word(w, adam, "stone")
        fire_y = [0.0] * len(wm.OUTCOMES)
        fire_y[wm.OUTCOMES.index("fire")] = 1.0
        for step in range(4):
            adam.brain.dictionary.looked_up("grass", step, pos=(4, 4))
            adam.brain.dictionary.note("grass", "hit", fire_y, step)

        repo_root = str(Path(__file__).resolve().parents[1])
        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "world.json.gz"
            engine.save(w, str(save_path))
            before_sha = hashlib.sha256(save_path.read_bytes()).hexdigest()

            ask_proc = subprocess.run(
                [sys.executable, "-m", "sim", "--save", str(save_path), "ask", "where is grass"],
                capture_output=True, text=True, check=True, cwd=repo_root,
            )
            self.assertIn("(4,4)", ask_proc.stdout)

            chk_proc = subprocess.run(
                [sys.executable, "-m", "sim", "--save", str(save_path),
                 "verify-claim", "--source", "Faraday", "--strict",
                 "hitting grass with stone makes fire"],
                capture_output=True, text=True, check=True, cwd=repo_root,
            )
            self.assertIn("[Source: Faraday]", chk_proc.stdout)
            self.assertIn("Supported", chk_proc.stdout)

            src_file = Path(tmp) / "article.txt"
            src_file.write_text(
                "Hitting grass with stone makes fire. Grass is green. Hitting mithril with stone makes fire.",
                encoding="utf-8",
            )
            src_proc = subprocess.run(
                [sys.executable, "-m", "sim", "--save", str(save_path),
                 "check-source", "--source", "OfflineBook", "--strict", "--file", str(src_file)],
                capture_output=True, text=True, check=True, cwd=repo_root,
            )
            self.assertIn("Checked 2 claim(s) from 3 sentence(s): 1 supported, 0 contradicted, 0 mixed, 1 untested", src_proc.stdout)
            self.assertEqual(before_sha, hashlib.sha256(save_path.read_bytes()).hexdigest())

    def test_tool_specific_dictionary_not_diluted_by_bare_hand(self):
        w, adam = _world_with_brain()
        d = adam.brain.dictionary
        zero_y = [0.0] * len(wm.OUTCOMES)
        spark_y = [0.0] * len(wm.OUTCOMES)
        spark_y[wm.OUTCOMES.index("flash")] = 1.0

        # 20 bare-handed hits without sparks + 4 stone hits with 2 sparks -> stone+stone must stay supported!
        for step in range(20):
            d.note("stone", "hit", zero_y, step, tool_word="bare hand")
        for step in range(4):
            d.note("stone", "hit", spark_y if step < 2 else zero_y, 30 + step, tool_word="stone")

        self.assertEqual(d.entries["stone"]["did"]["hit"]["times"], 24)
        self.assertEqual(d.entries["stone"]["did"]["hit"]["flash"], 2)  # zero double counting
        res = dialogue.verify_claim(w, "hitting stone with stone makes spark")
        self.assertEqual(res["verdict"], "supported")
        self.assertEqual(res["evidence"]["dictionary"]["action"], "hit with stone")
        # Another unused tool should abstain rather than reusing bare-handed counts
        self.assertEqual(dialogue.verify_claim(w, "hitting stone with stick makes spark")["verdict"], "untested")

    def test_sparse_grounding_does_not_override_strong_worldmodel(self):
        w, adam = _world_with_brain()
        sea_look = [0.0, 0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0]
        sea_desc = ([1.0 if t == "ground" else 0.0 for t in wm.TYPES] + sea_look + [0.0] * wm.DESC)[:wm.DESC]
        adam.brain.words.hear("sea", "ground", sea_desc, 0)
        x = wm.inputs(sea_desc, [0.0] * wm.ITEM)
        y_sick = [0.0] * len(wm.OUTCOMES)
        y_sick[wm.OUTCOMES.index("sick")] = 1.0
        for _ in range(40):
            adam.brain.model.learn("eat", x, y_sick)

        eng = _english_stub()
        w.english = eng
        y_zero = [0.0] * len(wm.OUTCOMES)
        for _ in range(50):
            adam.brain.grounding.learn([None, "eat", "sea"], y_zero, eng)

        # Direct worldmodel sick alarm must not be overturned into "contradicted" by a low grounding prior
        res = dialogue.verify_claim(w, "eating sea makes sick")
        self.assertNotEqual(res["verdict"], "contradicted")

    def test_check_source_text_separates_supported_contradicted_and_untested(self):
        w, adam = _world_with_brain()
        _teach_word(w, adam, "water")
        _teach_word(w, adam, "sea")
        y_w = [0.0] * len(wm.OUTCOMES)
        y_w[wm.OUTCOMES.index("thirst")] = 0.8
        y_s = [0.0] * len(wm.OUTCOMES)
        y_s[wm.OUTCOMES.index("sick")] = 1.0
        y_s[wm.OUTCOMES.index("thirst")] = -0.6
        for step in range(4):
            adam.brain.dictionary.note("water", "eat", y_w, step)
            adam.brain.dictionary.note("sea", "eat", y_s, 10 + step)

        passage = (
            "Eating water quenches thirst. "
            "Water sits on the island. "
            "Eating sea quenches thirst! "
            "Eating mithril quenches thirst."
        )
        rep = dialogue.check_source_text(w, passage, source="FieldNotes", require_known_words=True)
        self.assertEqual(rep["total_sentences"], 4)
        self.assertEqual(rep["checked_count"], 3)
        self.assertEqual(rep["counts"], {"supported": 1, "contradicted": 1, "mixed": 0, "untested": 1})

    def test_faraday_prose_bridge_plurals_and_guards(self):
        w, adam = _world_with_brain()
        for tok in ("stone", "stick", "fire", "ice", "water"):
            _teach_word(w, adam, tok)

        # Adjective 'cold water' does not trigger makes cold; plurals ('stones') resolve cleanly.
        adj = dialogue.parse_utterance("cold water in the vessel")
        self.assertEqual(adj["outcomes"], [])
        plur = dialogue.parse_utterance("Hitting stones with stones makes sparks")
        self.assertEqual((plur["action"], plur["target"], plur["tool"]), ("hit", "stone", "stone"))
        self.assertEqual(plur["outcome_specs"], [("flash", True)])

        passage = (
            "[The Lecturer poured cold water on the stone.] "
            "What happens when you burn wood in fire? "
            "You can melt ice by the fire! "
            "Burn a piece of wood in the flame to glow."
        )
        hyps = dialogue.extract_experiment_claims(
            w, passage, source="candle", require_known_words=True, allow_english_filler=False
        )
        extracted = {(h["action"], h["target"], h["tool"]) for h in hyps}
        self.assertEqual(extracted, {("hit", "fire", "ice"), ("hit", "fire", "stick")})

    def test_greeting_invite_stop_and_brain_hear_hook(self):
        from tools import forza_sandbox
        w, adam = _world_with_brain()
        for tok in ("stone", "fire", "water", "dirt"):
            _teach_word(w, adam, tok)
        adam.brain.reading["level"] = 4

        g = dialogue.reply(w, forza_sandbox.FORZA_INTRO, require_known_words=False)
        self.assertEqual(g["intent"], "greeting")
        self.assertIn("Hello Forza", g["reply"])
        self.assertNotIn("mixed", g["reply"].lower())

        inv = dialogue.reply(w, "Tell me what you want to try next.")
        self.assertEqual(inv["intent"], "invite")

        stp = dialogue.reply(w, "Let's stop for now, bye.")
        self.assertEqual(stp["intent"], "stop_chat")
        self.assertIn("pausing", stp["reply"].lower())

        for phrase in ("rest or stop", "take a rest or stop", "drop the stick and rest or stop", "let's rest for now"):
            comp = dialogue.reply(w, phrase)
            self.assertEqual(comp["intent"], "stop_chat", phrase)

        self.assertEqual(dialogue.parse_utterance("eating fruit gives rest")["intent"], "claim")
        self.assertEqual(dialogue.parse_utterance("stone rest energy")["intent"], "claim")

        # Causal claim starting with 'hi' still parses as a claim, not greeting.
        causal = dialogue.parse_utterance("Hi, hitting grass with stone makes fire")
        self.assertEqual(causal["intent"], "claim")

        # LearningBrain.hear() logs received utterances and roundtrips cleanly.
        adam.brain.hear("Forza", forza_sandbox.FORZA_INTRO)
        self.assertEqual(adam.brain.heard_chat[-1]["speaker"], "Forza")
        restored = LearningBrain.from_dict(adam.brain.to_dict())
        self.assertEqual(restored.heard_chat[-1]["text"], forza_sandbox.FORZA_INTRO)


    def test_zero_gain_need_claim_contradicted_and_latched_sick_supported(self):
        w, adam = _world_with_brain()
        d = adam.brain.dictionary
        # 1. Eating stone 20 times with zero thirst gain contradicts positive and supports negated claim.
        y_none = [0.0] * len(wm.OUTCOMES)
        for step in range(20):
            d.note("stone", "eat", y_none, step)
        self.assertEqual(dialogue.verify_claim(w, "eating stone quenches thirst")["verdict"], "contradicted")
        self.assertEqual(dialogue.verify_claim(w, "eating stone does not quench thirst")["verdict"], "supported")
        # False sick claim with 0 hits remains contradicted.
        self.assertEqual(dialogue.verify_claim(w, "eating stone makes sick")["verdict"], "contradicted")

        # 2. Drinking sea water 30 times across 2 bouts (2 sick onsets, no thirst/hunger gain)
        # supports "eating sea makes sick" because sickness is a latched multi-tick state.
        y_sick = [0.0] * len(wm.OUTCOMES)
        y_sick[wm.OUTCOMES.index("sick")] = 1.0
        for step in range(30):
            d.note("sea", "eat", y_sick if step in (0, 15) else y_none, 100 + step)
        self.assertEqual(dialogue.verify_claim(w, "eating sea makes sick")["verdict"], "supported")

        # 3. Mostly healthy fruit (33/35 hunger better, 2/35 rotten sick) must NOT mark
        # "eating fruit makes sick" as supported.
        y_food = [0.0] * len(wm.OUTCOMES)
        y_food[wm.OUTCOMES.index("hunger")] = 0.8
        for step in range(35):
            d.note("fruit", "eat", y_sick if step in (5, 25) else y_food, 200 + step)
        self.assertEqual(dialogue.verify_claim(w, "eating fruit makes sick")["verdict"], "contradicted")


if __name__ == "__main__":
    unittest.main()
