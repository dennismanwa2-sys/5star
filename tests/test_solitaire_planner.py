"""Experience-only Solitaire planner feature, cycle-avoidance, and curriculum-transfer tests (T3)."""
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

    def test_canonical_state_key_detects_pile_permutation_and_recycle_loops(self):
        obs_a = {
            'tableau': [[12], [], [5, 17]],
            'face_down_counts': [0, 0, 2],
            'stock_count': 3,
            'recycles': 0,
        }
        obs_b = {
            'tableau': [[], [12], [5, 17]],
            'face_down_counts': [0, 0, 2],
            'stock_count': 3,
            'recycles': 4,
        }
        obs_c = {
            'tableau': [[], [12], [5, 17]],
            'face_down_counts': [2, 0, 0],
            'stock_count': 3,
            'recycles': 0,
        }
        self.assertEqual(canonical_state_key(obs_a), canonical_state_key(obs_b))
        self.assertNotEqual(canonical_state_key(obs_a), canonical_state_key(obs_c))

    def test_structural_features_distinguish_moves_and_reject_bool_indices(self):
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
        # Booleans must not be treated as integer pile indices.
        bool_act = action_features(obs, ['move', 'tableau', True, True, False])
        self.assertEqual(bool_act, ('op:move', 'op_src:move:tableau'))
        bool_spider = action_features(obs, ['move', True, True, False])
        self.assertEqual(bool_spider, ('op:move',))

    def test_feature_returns_ema_deduplicates_single_token_ops_and_updates_mid_level(self):
        model = LearnedGameModel(seed=2, depth=4, epsilon=0.0)
        s0 = {'tableau': [[12], []], 'face_down_counts': [0, 0], 'stock_count': 2, 'waste_top': 5, 'recycles': 0}
        s1 = {'tableau': [[12], []], 'face_down_counts': [0, 0], 'stock_count': 1, 'waste_top': 6, 'recycles': 0}
        s2 = {'tableau': [[12], [6]], 'face_down_counts': [0, 0], 'stock_count': 1, 'waste_top': 5, 'recycles': 0}
        model.learn(s0, ['draw'], -0.001, s1, False)
        model.learn(s1, ['move', 'waste', 0, 1, 1], 0.5, s2, True)
        # Single-token op:draw must be counted once (not double-counted).
        self.assertEqual(model.feature_returns['op:draw'][0], 1)
        # Mid-level op_src:move:waste must be populated alongside op:move and specific sig.
        self.assertEqual(model.feature_returns['op_src:move:waste'][0], 1)
        self.assertAlmostEqual(model.feature_returns['op_src:move:waste'][1], 0.5, places=9)
        self.assertAlmostEqual(model.feature_returns['op:draw'][1], -0.001 + 0.90 * 0.5, places=9)

    def test_episode_cycle_avoidance_prefers_unvisited_transition(self):
        model = LearnedGameModel(seed=5, depth=4, epsilon=0.0)
        s0, s1 = {'state': 0}, {'state': 1}
        model.learn(s0, ['loop'], 0.0, s1, False)
        model.learn(s1, ['back'], 0.0, s0, False)
        chosen = model.choose(s0, [['loop'], ['escape']])
        self.assertEqual(chosen, ['escape'])

    def test_legacy_saved_dict_without_feature_returns_or_ema_flag_loads_cleanly(self):
        model = LearnedGameModel(seed=7, depth=4, epsilon=0.1)
        a, b = {'state': 'a'}, {'state': 'b'}
        model.learn(a, ['step'], 0.5, b, True)
        payload = json.loads(json.dumps(model.to_dict()))
        # Legacy sum-based format (no feature_returns_ema) converts cleanly to mean.
        payload['feature_returns'] = {'op:step': [4, 2.0]}
        payload.pop('feature_returns_ema', None)
        restored = LearnedGameModel.from_dict(payload)
        self.assertEqual(restored.feature_returns['op:step'], (4, 0.5))
        # Older format with no feature_returns or total_steps also loads cleanly.
        payload.pop('feature_returns', None)
        payload.pop('total_steps', None)
        restored2 = LearnedGameModel.from_dict(payload)
        self.assertEqual(restored2.feature_returns, {})
        self.assertEqual(restored2.total_steps, 0)
        self.assertEqual(restored2.choose(a, [['step'], ['other']]), ['step'])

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

    def test_real_curriculum_transfer_promotes_without_collapse(self):
        for mseed, base_seed in ((100, 70000), (13, 90000)):
            model = LearnedGameModel(seed=mseed, depth=4, epsilon=0.2)
            curriculum = GameCurriculum(
                ['draw1_certified', 'draw1_hard_certified', 'draw1_random'],
                window=20,
                threshold=0.75,
            )
            for idx in range(65):
                if curriculum.tier == 'draw1_random':
                    break
                game = SolitaireGame(seed=base_seed + idx, tier=curriculum.tier)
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
            self.assertEqual(
                curriculum.tier,
                'draw1_random',
                f'Failed transfer for mseed={mseed}, base_seed={base_seed}: {curriculum.findings}',
            )
            self.assertEqual(len(curriculum.findings), 2)
            self.assertEqual(curriculum.findings[0]['from'], 'draw1_certified')
            self.assertEqual(curriculum.findings[1]['from'], 'draw1_hard_certified')
            self.assertGreaterEqual(curriculum.findings[1]['win_rate'], 0.75)


if __name__ == '__main__':
    unittest.main()
