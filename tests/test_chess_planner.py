"""T4 Chess experience-only planner features, promotion, and no-engine-leakage tests."""
import ast
import importlib.util
from pathlib import Path
import unittest

from sim.game_learning import (
    GameCurriculum,
    LearnedGameModel,
    action_features,
    canonical_state_key,
)


@unittest.skipUnless(importlib.util.find_spec('chess'), 'optional chess dependency unavailable')
class ChessPlannerTests(unittest.TestCase):
    def test_game_learning_never_imports_chess_engine(self):
        src = Path(__file__).resolve().parents[1] / 'sim' / 'game_learning.py'
        tree = ast.parse(src.read_text(encoding='utf-8'))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split('.')[0])
        self.assertNotIn('chess', imported)
        self.assertNotIn('solitaire', imported)
        self.assertNotIn('spider', imported)

    def test_unseen_model_has_zero_hardcoded_chess_action_bias(self):
        from sim.chess_game import ChessGame
        model = LearnedGameModel(seed=1, depth=4, epsilon=0.0)
        game = ChessGame(seed=3000, tier='puzzles')
        obs = game.observe()
        for act in game.legal_actions():
            self.assertEqual(model._prior(obs, act), 0.0)

    def test_canonical_state_key_detects_chess_position_repetition_across_history(self):
        obs_a = {
            'fen': 'k7/8/K5Q1/8/8/8/8/8 w - - 0 1',
            'history': [],
            'check': False,
            'turn': 'white',
            'result': '*',
        }
        obs_b = {
            'fen': 'k7/8/K5Q1/8/8/8/8/8 w - - 4 3',
            'history': ['g6f6', 'a8b8', 'f6g6', 'b8a8'],
            'check': False,
            'turn': 'white',
            'result': '*',
        }
        obs_c = {
            'fen': '1k6/8/K5Q1/8/8/8/8/8 w - - 4 3',
            'history': ['g6f6', 'a8b8'],
            'check': False,
            'turn': 'white',
            'result': '*',
        }
        self.assertEqual(canonical_state_key(obs_a), canonical_state_key(obs_b))
        self.assertNotEqual(canonical_state_key(obs_a), canonical_state_key(obs_c))

    def test_grid_features_distinguish_chess_moves_purely_from_public_fen(self):
        obs = {'fen': 'k7/8/K5Q1/8/8/8/8/8 w - - 0 1'}
        f_queen_near = action_features(obs, 'g6b7')
        f_queen_far = action_features(obs, 'g6h1')
        f_king = action_features(obs, 'a6b6')
        f_draw = action_features(obs, 'claim_draw')
        self.assertEqual(len({f_queen_near[-1], f_queen_far[-1], f_king[-1], f_draw[-1]}), 4)
        self.assertEqual(f_draw, ('str:claim_draw',))

    def test_experience_only_learner_promotes_on_chess_puzzles(self):
        from sim.chess_game import ChessGame, TIERS
        model = LearnedGameModel(seed=100, depth=4, epsilon=0.2)
        curriculum = GameCurriculum(TIERS, window=20, threshold=0.75)
        for idx in range(50):
            if curriculum.tier != 'puzzles':
                break
            game = ChessGame(seed=3000 + idx, tier='puzzles')
            for _ in range(80):
                obs = game.observe()
                legal = game.legal_actions()
                if not legal:
                    break
                action = model.choose(obs, legal)
                reward, done = game.step(action)
                if not done:
                    opp = game.opponent_action()
                    if opp:
                        r2, done = game.step(opp)
                        reward += r2
                model.learn(obs, action, reward, game.observe(), done)
                if done:
                    break
            curriculum.record(game.won())
        self.assertEqual(curriculum.tier, 'greedy')
        self.assertEqual(len(curriculum.findings), 1)
        self.assertGreaterEqual(curriculum.findings[0]['win_rate'], 0.75)


    def test_experience_only_learner_promotes_reliably_across_chess_seeds(self):
        from sim.chess_game import ChessGame, TIERS
        for mseed in (100, 101, 102):
            model = LearnedGameModel(seed=mseed, depth=4, epsilon=0.2)
            curriculum = GameCurriculum(TIERS, window=20, threshold=0.75)
            for idx in range(45):
                if curriculum.tier != 'puzzles':
                    break
                game = ChessGame(seed=10000 + mseed * 100 + idx, tier='puzzles')
                for _ in range(80):
                    obs = game.observe()
                    legal = game.legal_actions()
                    if not legal:
                        break
                    action = model.choose(obs, legal)
                    reward, done = game.step(action)
                    if not done:
                        opp = game.opponent_action()
                        if opp:
                            r2, done = game.step(opp)
                            reward += r2
                    model.learn(obs, action, reward, game.observe(), done)
                    if done:
                        break
                curriculum.record(game.won())
            self.assertEqual(curriculum.tier, 'greedy', f'Chess promotion failed for mseed={mseed}')
            self.assertGreaterEqual(model.ep_wins, 15)


if __name__ == '__main__':
    unittest.main()
