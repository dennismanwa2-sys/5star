import os
import unittest
from unittest import mock

from sim import aibot, engine


class AIBotTests(unittest.TestCase):
    def test_plan_steps_are_checked(self):
        self.assertEqual(aibot.parse_step("move NE", 5), ("move", 1))
        self.assertEqual(aibot.parse_step("hit 0 3", 5), ("hit", 0, 3))
        self.assertIsNone(aibot.parse_step("hit 0 9", 5))        # no such target
        self.assertIsNone(aibot.parse_step("teleport home", 5))
        self.assertEqual(aibot.parse_step("rest", 5), ("rest",))

    def test_without_a_key_it_lives_on_habits(self):
        aibot.set_budget(5)
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}, clear=False):
            w = engine.new_world(11)
            nova = engine.add_ai_bot(w, "Nova")
            for _ in range(200):
                engine.step(w)
        self.assertEqual(nova.brain.calls, 0)
        self.assertTrue(nova.age > 0)

    def test_description_is_plain_words(self):
        w = engine.new_world(12)
        nova = engine.add_ai_bot(w, "Nova")
        from sim.bots import observe
        text = aibot.describe_situation(observe(w, nova), "", ["Adam: ..."])
        self.assertIn("Your needs", text)
        self.assertIn("0: your hand 0", text)


if __name__ == "__main__":
    unittest.main()
