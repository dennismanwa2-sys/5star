import unittest

from tools.biology_trace import run


class BiologyTraceTests(unittest.TestCase):
    def test_observer_preserves_world_and_learning_with_either_lesson_switch(self):
        for arm in ('baseline', 'plants'):
            with self.subTest(arm=arm):
                traced = run(11, arm, days=1, size=16)
                control = run(11, arm, days=1, size=16, instrument=False)
                self.assertEqual(traced['world_sha256_before_final_exams'],
                                 control['world_sha256_before_final_exams'])
                self.assertEqual(traced['fixed_final'], control['fixed_final'])
                self.assertEqual(traced['standard_biology'], control['standard_biology'])
                self.assertEqual(traced['standard_physics'], control['standard_physics'])
                sources = {r['source'] for r in traced['daily_updates']}
                self.assertIn('general_lesson', sources)
                self.assertEqual('plant_lesson' in sources, arm == 'plants')


if __name__ == '__main__':
    unittest.main()
