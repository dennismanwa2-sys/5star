"""Experience-only Solitaire planner feature, cycle-avoidance, and promotion tests (T3)."""
import json
import unittest

from sim.game_learning import (
    GameCurriculum,
    LearnedGameModel,
    action_features,
    canonical_state_key,
)
from sim.solitaire import SolitaireGame


class ExperienceOnlyPlannerTests(unittest.TestCase):
    def test_unseen_model_has_zero_hardcoded_action_bias(self):
        model = LearnedGameModel(seed=1, depth=4, epsilon=0.0)
        obs = {
            'tableau': [[12], [6, 18], []],
            'face_down_counts': [0, 2, 0],
            'stock_count': 10,
            'waste_top': 5,
            'waste_count': 1,
            'foundation': [0, 0, 0, 0],
        }
        actions = [
            ['foundation', 'waste', 0],
            ['move', 'tableau', 1, 2, 2],
            ['move', 'tableau', 0, 1, 2],
            ['draw'],
            ['withdraw', 0, 2],
        ]
        for act in actions:
            self.assertEqual(model._prior(obs, act), 0.0)

    def test_canonical_state_key_detects_pile_permutation_symmetry(self):
        obs_a = {
            'tableau': [[12], [], [5, 17]],
            'face_down_counts': [0, 0, 2],
            'stock_count': 3,
        }
        obs_b = {
            'tableau': [[], [12], [5, 17]],
            'face_down_counts': [0, 0, 2],
            'stock_count': 3,
        }
        obs_c = {
            'tableau': [[], [12], [5, 17]],
            'face_down_counts': [2, 0, 0],
            'stock_count': 3,
        }
        self.assertEqual(canonical_state_key(obs_a), canonical_state_key(obs_b))
        self.assertNotEqual(canonical_state_key(obs_a), canonical_state_key(obs_c))

    def test_structural_features_distinguish_reveal_split_and_noop_moves(self):
        obs = {
            'tableau': [[12], [6, 18], [19], []],
            'face_down_counts': [0, 3, 0, 0],
        }
        reveal = action_features(obs, ['move', 'tableau', 1, 2, 2])
        partial = action_features(obs, ['move', 'tableau', 1, 1, 2])
        noop = action_features(obs, ['move', 'tableau', 0, 1, 3])
        self.assertEqual(len({reveal[-1], partial[-1], noop[-1]}), 3)
        # Spider 4-element move format is also supported cleanly.
        spider_move = action_features(obs, ['move', 1, 2, 3])
        self.assertEqual(spider_move[-1], 'sig:move:f1:b1:e1')
        # Chess string format stays compact and safe.
        self.assertEqual(action_features({'fen': 'start'}, 'e2e4'), ('str:e2',))

    def test_episode_cycle_avoidance_prefers_unvisited_transition(self):
        model = LearnedGameModel(seed=5, depth=4, epsilon=0.0)
        s0, s1, s2 = {'state': 0}, {'state': 1}, {'state': 2}
        # Observe s0 -> s1 (cycle back to s0) and start an episode that has visited s0 and s1.
        model.learn(s0, ['loop'], 0.0, s1, False)
        model.learn(s1, ['back'], 0.0, s0, False)
        # Now at s0, 'loop' is a known cycle into already-visited s1, whereas 'escape' is untried.
        chosen = model.choose(s0, [['loop'], ['escape']])
        self.assertEqual(chosen, ['escape'])

    def test_legacy_saved_dict_without_feature_returns_loads_cleanly(self):
        model = LearnedGameModel(seed=7, depth=4, epsilon=0.1)
        a, b = {'state': 'a'}, {'state': 'b'}
        model.learn(a, ['step'], 0.5, b, True)
        payload = json.loads(json.dumps(model.to_dict()))
        payload.pop('feature_returns', None)
        payload.pop('total_steps', None)
        restored = LearnedGameModel.from_dict(payload)
        self.assertEqual(restored.feature_returns, {})
        self.assertEqual(restored.total_steps, 0)
        self.assertEqual(restored.choose(a, [['step'], ['other']]), ['step'])

    def test_experience_only_learner_promotes_on_draw1_hard_certified(self):
        model = LearnedGameModel(seed=100, depth=4, epsilon=0.2)
        curriculum = GameCurriculum(['draw1_hard_certified', 'draw1_random'], window=20, threshold=0.75)
        for idx in range(40):
            if curriculum.tier != 'draw1_hard_certified':
                break
            game = SolitaireGame(seed=2000 + idx, tier='draw1_hard_certified')
            for _ in range(500):
                obs = game.observe()
                legal = game.legal_actions()
                if not legal:
                    break
                action = model.choose(obs, legal)
                reward, done = game.step(action)
                model.learn(obs, action, reward, game.observe(), done)
                if done:
                    break
            curriculum.record(game.won)
        self.assertEqual(curriculum.tier, 'draw1_random')
        self.assertEqual(len(curriculum.findings), 1)
        self.assertGreaterEqual(curriculum.findings[0]['win_rate'], 0.75)


if __name__ == '__main__':
    unittest.main()
