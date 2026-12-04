"""Backup-path and failure cleanup protections for the offline training driver."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import roadmap_english
from tools.roadmap_crossword_validation import make_banks


class RoadmapCheckpointSafetyTests(unittest.TestCase):
    def test_mine_milestone_fire_record_does_not_drift_with_later_training(self):
        from sim import engine
        from sim.brains import make_brain
        from tools.roadmap_mine import snapshot
        world = engine.new_world(11, size=16, brain='neural')
        adam = next(b for b in world.bots if b.is_main)
        adam.brain = make_brain(adam)
        record = {'correct': 3, 'learned': True}
        world.teacher[str(adam.id)] = {'fire': record}
        row = snapshot(world, 11, 'combined', 120, 0)
        record['correct'] = 99
        self.assertEqual(row['fire_record']['correct'], 3)

    def test_curriculum_word_banks_honor_native_frequency_boundaries(self):
        words = ['aaa' + chr(97 + i) for i in range(15)] + ['xy', 'longestplanet']
        seen = [500] * 12 + [499, 199, 79, 1000, 1000]
        model = SimpleNamespace(index={w: i for i, w in enumerate(words)}, seen=seen)
        test = {w: 'a masked ____ clue' for w in words}
        banks = make_banks(model, test)
        self.assertEqual([len(banks[str(t)]) for t in (1, 2, 3)], [12, 13, 14])
        self.assertNotIn(words[12], banks['1'])
        self.assertIn(words[12], banks['2'])
        self.assertNotIn(words[13], banks['2'])
        self.assertIn(words[13], banks['3'])
        self.assertNotIn(words[14], banks['3'])
        self.assertEqual(len(test), 17)

    def test_refuses_live_or_baseline_output_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            saves = root / 'saves'; saves.mkdir()
            live = saves / 'world.english.npz'; live.write_bytes(b'protected checkpoint')
            baseline = saves / 'baseline.npz'; baseline.write_bytes(b'backup')
            with patch.object(roadmap_english, 'ROOT', root):
                for output in (live, baseline):
                    with self.assertRaises(ValueError):
                        roadmap_english.run(SimpleNamespace(output=str(output), baseline=str(baseline)))
            self.assertEqual(live.read_bytes(), b'protected checkpoint')
            self.assertEqual(baseline.read_bytes(), b'backup')
            self.assertFalse((saves / 'english-training.lock').exists())

    def test_existing_candidate_lock_prevents_second_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / 'candidate.npz'; candidate.write_bytes(b'candidate')
            baseline = root / 'baseline.npz'; baseline.write_bytes(b'baseline')
            lock = root / 'english-training.lock'; lock.write_text('existing writer')
            with self.assertRaises(FileExistsError):
                roadmap_english.run(SimpleNamespace(output=str(candidate), baseline=str(baseline)))
            self.assertEqual(candidate.read_bytes(), b'candidate')
            self.assertEqual(lock.read_text(), 'existing writer')

    def test_corrupt_candidate_failure_keeps_inputs_and_removes_own_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            saves = root / 'saves'; saves.mkdir()
            live = saves / 'world.english.npz'; live.write_bytes(b'live')
            world = saves / 'world.json.gz'; world.write_bytes(b'world')
            baseline = root / 'baseline.npz'; baseline.write_bytes(b'baseline')
            candidate = root / 'candidate.npz'; candidate.write_bytes(b'corrupt candidate')
            with patch.object(roadmap_english, 'ROOT', root):
                with self.assertRaises(ValueError):
                    roadmap_english.run(SimpleNamespace(output=str(candidate), baseline=str(baseline)))
            self.assertFalse((root / 'english-training.lock').exists())
            self.assertEqual(live.read_bytes(), b'live')
            self.assertEqual(world.read_bytes(), b'world')
            self.assertEqual(baseline.read_bytes(), b'baseline')

    def test_missing_input_cleans_up_own_candidate_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / 'candidate.npz'; candidate.write_bytes(b'candidate')
            with patch.object(roadmap_english, 'ROOT', root):
                with self.assertRaises(FileNotFoundError):
                    roadmap_english.run(SimpleNamespace(output=str(candidate), baseline=str(root / 'missing.npz')))
            self.assertFalse((root / 'english-training.lock').exists())
            self.assertEqual(candidate.read_bytes(), b'candidate')
