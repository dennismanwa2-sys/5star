"""Tests for tools.forza_sandbox: read-only save cloning, Forza persona rules, stop behavior, mine island."""
import hashlib
import re
import tempfile
import unittest
from pathlib import Path

from sim import engine
from sim.brains import make_brain
from tools import forza_sandbox


class ForzaSandboxTests(unittest.TestCase):
    def _src_world(self, d):
        p = Path(d) / "src.json.gz"
        w = engine.new_world(11, size=24, brain="neural")
        adam = next(b for b in w.bots if b.is_main)
        adam.brain = make_brain(adam)
        adam.brain.reading["level"] = 4
        engine.save(w, str(p))
        return p

    def test_clone_does_not_mutate_source_save_and_switches_to_mine_island(self):
        with tempfile.TemporaryDirectory() as d:
            src = self._src_world(d)
            before_sha = hashlib.sha256(src.read_bytes()).hexdigest()
            dst = Path(d) / "mine.json.gz"
            res = forza_sandbox.run_sandbox_session(str(src), out_save=str(dst), mine_island=True, ticks=24)
            self.assertEqual(before_sha, hashlib.sha256(src.read_bytes()).hexdigest())
            self.assertTrue(dst.exists())
            self.assertEqual(res["adam_reading_level"], 4)
            self.assertGreater(res["ore_lumps_nearby"], 0)
            self.assertTrue(res["stopped_cleanly"])
            self.assertFalse(res["origin_revealed"])

    def test_origin_secrecy_until_explicitly_asked_and_safety_stops(self):
        with tempfile.TemporaryDirectory() as d:
            src = self._src_world(d)
            w = forza_sandbox.clone_adam_into_sandbox(str(src), mine_island=False)
            teacher = forza_sandbox.ForzaTeacher()
            intro = teacher.introduce().lower()
            guide = teacher.respond(w)["say"].lower()
            for leaked in ("claude", "llm", "laptop", "dennis", "earth", "ai"):
                self.assertIsNone(re.search(rf"\b{leaked}\b", intro))
                self.assertIsNone(re.search(rf"\b{leaked}\b", guide))
            self.assertFalse(teacher.origin_revealed)

            # Asking explicitly reveals origin calmly.
            origin = teacher.respond(w, "where did you come from?")
            self.assertTrue(teacher.origin_revealed)
            self.assertEqual(origin["action"], "answer_origin")
            self.assertIn("beyond your island", origin["say"].lower())

            # Low needs immediately pause lessons ("know when to stop"), and stop stays latched.
            adam = next(b for b in w.bots if b.is_main)
            adam.warmth = 0.35
            paused = teacher.respond(w, "what about fire?")
            self.assertEqual(paused["action"], "pause")
            self.assertTrue(teacher.stopped)
            lessons_before = teacher.lessons_given

            # Even after warmth recovers, latched stop prevents further teaching until resume().
            adam.warmth = 0.90
            latched = teacher.respond(w, "tell me about stone")
            self.assertEqual(latched["action"], "stopped")
            self.assertTrue(teacher.stopped)
            self.assertEqual(teacher.lessons_given, lessons_before)

            teacher.resume()
            resumed = teacher.respond(w, "tell me about stone")
            self.assertEqual(resumed["action"], "teach_step")
            self.assertEqual(teacher.lessons_given, lessons_before + 1)

    def test_gpt_teacher_rules_and_cli_selection(self):
        with tempfile.TemporaryDirectory() as d:
            src = self._src_world(d)
            w = forza_sandbox.clone_adam_into_sandbox(str(src), mine_island=False, teacher_name="GPT")
            teacher = forza_sandbox.GPTTeacher()
            intro = teacher.introduce().lower()
            guide = teacher.respond(w)["say"].lower()
            self.assertIn("prediction", intro)
            self.assertIn("one thing", guide)
            self.assertFalse(teacher.origin_revealed)
            for leaked in ("claude", "laptop", "dennis"):
                self.assertIsNone(re.search(rf"\\b{leaked}\\b", intro))
                self.assertIsNone(re.search(rf"\\b{leaked}\\b", guide))

            origin = teacher.respond(w, "where did you come from?")
            self.assertEqual(origin["action"], "answer_origin")
            self.assertTrue(teacher.origin_revealed)
            self.assertIn("beyond your island", origin["say"].lower())

            adam = next(b for b in w.bots if b.is_main)
            adam.warmth = 0.30
            paused = teacher.respond(w, "let's test fire")
            self.assertEqual(paused["action"], "pause")
            adam.warmth = 0.95
            self.assertEqual(teacher.respond(w, "keep going")["action"], "stopped")
            teacher.resume()
            self.assertIn(teacher.respond(w, "keep going")["action"], ("guide", "teach_step"))

            from unittest.mock import patch
            import io
            import sys
            with patch.object(sys, "argv", ["forza_sandbox.py", "--teacher", "GPT", "--save", str(src)]):
                with patch.object(forza_sandbox, "run_sandbox_session", return_value={"teacher_name": "GPT"}) as run:
                    with patch("sys.stdout", io.StringIO()):
                        forza_sandbox.main()
                    self.assertEqual(run.call_args.kwargs["teacher_name"], "GPT")

    def test_refuses_to_overwrite_source_save(self):
        with tempfile.TemporaryDirectory() as d:
            src = self._src_world(d)
            before_sha = hashlib.sha256(src.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                forza_sandbox.clone_adam_into_sandbox(str(src), dst_save=str(src))
            with self.assertRaises(ValueError):
                forza_sandbox.run_sandbox_session(str(src), out_save=str(src), ticks=2)
            self.assertEqual(before_sha, hashlib.sha256(src.read_bytes()).hexdigest())

    def test_vocab_drill_locks_in_fire_honestly(self):
        with tempfile.TemporaryDirectory() as d:
            src = self._src_world(d)
            res = forza_sandbox.run_sandbox_session(str(src), mine_island=True, ticks=8, drill_vocab=True)
            self.assertTrue(res["vocab_drills"])
            self.assertIn("fire", res["learned_words"])



if __name__ == "__main__":
    unittest.main()
