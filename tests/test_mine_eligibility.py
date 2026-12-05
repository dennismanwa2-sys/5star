import copy
import unittest
from sim import ready
from tools.roadmap_mine import eligible_vision_row, flags_off


class MineEligibilityTests(unittest.TestCase):
    def test_requires_real_control_coverage_and_all_readiness_gates(self):
        checks = dict.fromkeys(('fire_learned_3_correct', 'fire_on_purpose_ge_10', 'reactions_ge_3',
                                'physics_ge_75', 'longest_life_ge_120d', 'dreams_lt_3_last_year'), True)
        row = {'mode': 'combined', 'elapsed_days': 240, 'fire_record': {'learned': True, 'correct': 3},
               'fire_on_purpose': 10, 'reactions': ['ash', 'charcoal', 'clay'], 'physics': 75,
               'longest_life_days': 120, 'bad_dreams_last_two_years': [0, 1], 'goal2_checks': checks,
               'goal2_pass': True, 'claim_accuracy': .875, 'ready': {k: [True, 'fixture'] for k, _, _ in ready.CHECKS},
               'source_hashes_unchanged': True, 'origin_revealed': False, 'flags': flags_off(),
               'controlled_trials_enabled': True,
               'controlled_trial_stats': {'pairs': 1, 'input_alias_pairs': 0}}
        self.assertTrue(eligible_vision_row(row))
        for key, value in [('physics', 74), ('claim_accuracy', .874), ('longest_life_days', 119),
                           ('source_hashes_unchanged', False), ('origin_revealed', True),
                           ('elapsed_days', 120), ('reactions', ['ash', 'ash', 'clay'])]:
            bad = copy.deepcopy(row); bad[key] = value
            self.assertFalse(eligible_vision_row(bad), key)
        for trials in ({'pairs': 0, 'input_alias_pairs': 0}, {'pairs': 1, 'input_alias_pairs': 1}, {}):
            bad = copy.deepcopy(row); bad['controlled_trial_stats'] = trials
            self.assertFalse(eligible_vision_row(bad))
        for key in row['ready']:
            bad = copy.deepcopy(row); bad['ready'][key][0] = False
            self.assertFalse(eligible_vision_row(bad), key)
