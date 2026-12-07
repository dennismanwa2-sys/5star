"""Rules, hidden-state noninterference, delayed-reward planning, and isolation."""
import copy
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import tempfile
import unittest

from sim.solitaire import SolitaireGame, build_deal, build_hard_certified_deal, validate_certificate
from sim.game_learning import GameCurriculum, LearnedGameModel


class SolitaireTests(unittest.TestCase):
    def test_all_constructive_certificates_are_legal_full_decks(self):
        for seed in range(50):
            self.assertTrue(validate_certificate(build_deal(seed, True)))
        bad = build_deal(2, True)
        bad['certificate'][0] = ['foundation', 'tableau', 6]
        self.assertFalse(validate_certificate(bad))

    def test_hidden_permutation_cannot_change_public_view_or_legal_actions(self):
        a = SolitaireGame(19, 'draw1_random')
        b = copy.deepcopy(a)
        hidden = [c for col in b._hidden for c in col] + b._stock
        hidden.reverse()
        for i, col in enumerate(b._hidden):
            b._hidden[i] = hidden[:len(col)]; del hidden[:len(col)]
        b._stock = hidden
        self.assertEqual(a.observe(), b.observe())
        self.assertEqual(a.legal_actions(), b.legal_actions())
        public = a.observe()
        self.assertTrue(all(not k.startswith('_') for k in public))
        self.assertNotIn('seed', public)
        self.assertNotIn('certificate', public)
        public['tableau'][0].clear()
        self.assertTrue(a.observe()['tableau'][0])

    def test_illegal_move_does_not_change_state(self):
        g = SolitaireGame(7)
        before = copy.deepcopy(g.__dict__)
        for action in (['peek', 0], ['foundation', 'stock', 0], ['move', 'tableau', -1, 999, 8]):
            with self.assertRaises(ValueError):
                g.step(action)
            self.assertEqual(before, g.__dict__)

    def test_draw3_and_recycle_cap_preserve_cards(self):
        g = SolitaireGame(7, 'draw3_cap2')
        start = list(g._stock)
        g.step(['draw'])
        self.assertEqual(g._waste, start[-3:][::-1])
        while g._stock:
            g.step(['draw'])
        order = list(g._waste)
        g.step(['recycle'])
        self.assertEqual(g._stock, order[::-1])
        while g._stock:
            g.step(['draw'])
        g.step(['recycle'])
        while g._stock:
            g.step(['draw'])
        self.assertNotIn(['recycle'], g.legal_actions())

    def test_tableau_runs_and_foundation_withdrawals_remain_legal(self):
        g = SolitaireGame(0)
        # Focused referee fixture: red queen on black king, with a black jack below.
        g._hidden = [[] for _ in range(7)]
        g._tableau = [[24, 10], [12], [], [], [], [], []]
        self.assertIn(['move', 'tableau', 0, 2, 1], g.legal_actions())
        g.step(['move', 'tableau', 0, 2, 1])
        self.assertEqual(g._tableau[1], [12, 24, 10])
        g._foundation = [13, 0, 0, 0]
        self.assertIn(['withdraw', 0, 0], g.legal_actions())
        g.step(['withdraw', 0, 0])
        self.assertEqual(g._foundation[0], 12)

    def test_winning_trace_reaches_all_52_and_ends_game(self):
        deal = build_deal(11, True)
        game = SolitaireGame(deal=deal)
        for action in deal['certificate']:
            reward, done = game.step(action)
        self.assertTrue(done)
        self.assertGreater(reward, 9)
        self.assertEqual(sum(game.observe()['foundation']), 52)
        self.assertEqual(game.legal_actions(), [])

    def test_hard_certified_deals_are_diverse_nontrivial_and_opaque(self):
        easy_tops = set()
        hard_signatures = set()
        for seed in range(6):
            hard = build_hard_certified_deal(seed)
            self.assertTrue(validate_certificate(hard))
            self.assertGreater(len(hard['certificate']), 55)
            self.assertGreaterEqual(sum(1 for a in hard['certificate'] if a[0] == 'move'), 4)
            hard_signatures.add((tuple(tuple(c) for c in hard['columns']), tuple(hard['stock'])))
            g = SolitaireGame(seed, 'draw1_hard_certified', deal=hard)
            pub = g.observe()
            self.assertNotIn('certificate', pub)
            self.assertEqual(pub['draw_count'], 1)
            easy_tops.add(tuple(c[-1] for c in build_deal(seed, True)['columns']))
        self.assertEqual(len(hard_signatures), 6)
        self.assertEqual(len(easy_tops) > 0, True)


class LearnedPlanningTests(unittest.TestCase):
    def test_plans_delayed_reward_only_from_observed_transitions(self):
        model = LearnedGameModel(seed=1, depth=4, epsilon=0)
        a, b, c, d = ({'state': s} for s in 'abcd')
        model.learn(a, ['short'], .4, d, True)
        model.learn(a, ['long'], 0., b, False)
        model.learn(b, ['continue'], 1., c, True)
        self.assertEqual(model.choose(a, [['short'], ['long']]), ['long'])
        self.assertEqual(len(model.transitions), 2)

    def test_curriculum_requires_full_window_and_counts_only_wins(self):
        curr = GameCurriculum(['easy', 'medium', 'hard'], window=4)
        for won in (True, True, False):
            curr.record(won)
        self.assertEqual(curr.tier, 'easy')
        curr.record(True)
        self.assertEqual(curr.tier, 'medium')
        for _ in range(4):
            curr.record(False)
        self.assertEqual(curr.tier, 'medium')

    def test_model_json_roundtrip_preserves_planning_and_exploration(self):
        model = LearnedGameModel(seed=17, depth=4, epsilon=.2)
        a, b = {'state': 1}, {'state': 2}
        model.learn(a, ['forward'], 1., b, True)
        restored = LearnedGameModel.from_dict(json.loads(json.dumps(model.to_dict())))
        for _ in range(20):
            self.assertEqual(model.choose(a, [['forward'], ['other']]),
                             restored.choose(a, [['forward'], ['other']]))
        self.assertEqual(model.to_dict(), restored.to_dict())

    def test_reset_episode_clears_last_after_and_avoids_double_reset(self):
        model = LearnedGameModel(seed=23, depth=4, epsilon=0.2)
        ep1_a = {'tableau': [[12], [11]], 'face_down_counts': [0, 1], 'stock_count': 10}
        ep1_b = {'tableau': [[12, 11], []], 'face_down_counts': [0, 1], 'stock_count': 10}
        ep2_a = {'tableau': [[10], [9]], 'face_down_counts': [0, 1], 'stock_count': 10}
        ep2_b = {'tableau': [[10, 9], []], 'face_down_counts': [0, 1], 'stock_count': 10}
        # End episode 1 via truncation (terminal=False) so _last_after is non-None.
        model.learn(ep1_a, ['move', 1, 1, 0], 0.1, ep1_b, False)
        self.assertIsNotNone(model._last_after)

        reset_calls = 0
        orig_reset = model._reset_episode
        def counting_reset():
            nonlocal reset_calls
            reset_calls += 1
            orig_reset()
        model._reset_episode = counting_reset

        # Starting episode 2 with choose() + learn() must reset only once and preserve episode state.
        model.choose(ep2_a, [['move', 1, 1, 0], ['deal']])
        self.assertEqual(reset_calls, 1)
        self.assertIsNone(model._last_after)
        self.assertTrue(model._ep_has_sp)
        noise_after_choose = dict(model._ep_op_noise)

        model.learn(ep2_a, ['move', 1, 1, 0], 0.1, ep2_b, False)
        self.assertEqual(reset_calls, 1)
        self.assertTrue(model._ep_has_sp)
        self.assertEqual(model._ep_op_noise, noise_after_choose)

    def test_terminal_win_uses_explicit_won_and_obs_flag_with_reward_fallback(self):
        model = LearnedGameModel(seed=31, depth=4, epsilon=0.0)
        s0 = {'state': 'start'}
        # 1. Observation 'won': True counts as a win even when reward < 1.0.
        model.learn(s0, ['a'], 0.2, {'state': 'end1', 'won': True}, True)
        self.assertEqual(model.episodes_done, 1)
        self.assertEqual(model.ep_wins, 1)
        # 2. Observation 'won': False counts as a loss even when reward >= 1.0.
        model.learn(s0, ['b'], 2.5, {'state': 'end2', 'won': False}, True)
        self.assertEqual(model.episodes_done, 2)
        self.assertEqual(model.ep_wins, 1)
        # 3. Explicit won parameter takes precedence over both obs['won'] and reward.
        model.learn(s0, ['c'], 0.0, {'state': 'end3', 'won': False}, True, won=True)
        self.assertEqual(model.episodes_done, 3)
        self.assertEqual(model.ep_wins, 2)
        model.learn(s0, ['d'], 5.0, {'state': 'end4', 'won': True}, True, won=False)
        self.assertEqual(model.episodes_done, 4)
        self.assertEqual(model.ep_wins, 2)
        # 4. Fallback to float(reward) >= 1.0 when both won and obs['won'] are absent.
        model.learn(s0, ['e'], 1.0, {'state': 'end5'}, True)
        self.assertEqual(model.episodes_done, 5)
        self.assertEqual(model.ep_wins, 3)
        model.learn(s0, ['f'], 0.5, {'state': 'end6'}, True)
        self.assertEqual(model.episodes_done, 6)
        self.assertEqual(model.ep_wins, 3)

    def test_referee_and_player_process_json_only_smoke(self):
        from tools.game_baseline import referee_worker, player_worker, rpc
        ctx = mp.get_context('spawn')
        player_conn, pchild = ctx.Pipe()
        referee_conn, rchild = ctx.Pipe()
        player = ctx.Process(target=player_worker, args=(pchild,))
        referee = ctx.Process(target=referee_worker, args=(rchild, 'solitaire', 9, 'draw1_random'))
        player.start(); referee.start(); pchild.close(); rchild.close()
        try:
            state = rpc(referee_conn, 'view')
            self.assertEqual(set(state), {'view', 'legal'})
            for private in ('_hidden', '_stock', '_certificate', 'seed'):
                self.assertNotIn(private, state['view'])
            action = rpc(player_conn, 'choose', game='solitaire', **state)
            self.assertIn(action, state['legal'])
            after = rpc(referee_conn, 'step', action=action)
            rpc(player_conn, 'learn', game='solitaire', before=state['view'], action=action,
                reward=after['reward'], after=after['view'], done=after['done'])
        finally:
            for conn, process in ((player_conn, player), (referee_conn, referee)):
                if process.is_alive():
                    rpc(conn, 'stop')
                process.join(10)
                if process.is_alive():
                    process.terminate(); process.join()
                conn.close()
        self.assertEqual(player.exitcode, 0)
        self.assertEqual(referee.exitcode, 0)

    def test_private_deal_seed_never_enters_public_trace(self):
        from tools.game_baseline import player_worker, rpc, run_game
        ctx = mp.get_context('spawn')
        conn, child = ctx.Pipe()
        player = ctx.Process(target=player_worker, args=(child,))
        player.start(); child.close()
        private_seed = 9841023964851730926418723041
        try:
            with tempfile.TemporaryDirectory() as directory:
                run_game(conn, 'solitaire', private_seed, 'draw1_random', Path(directory),
                         max_moves=2, deal_id='public-test-id')
                trace = (Path(directory) / 'solitaire-traces.jsonl').read_text()
                self.assertNotIn(str(private_seed), trace)
                self.assertIn('public-test-id', trace)
                self.assertFalse((Path(directory) / 'private-replay-keys.json').exists())
        finally:
            if player.is_alive():
                rpc(conn, 'stop')
            player.join(10)
            if player.is_alive():
                player.terminate(); player.join()
            conn.close()


@unittest.skipUnless(importlib.util.find_spec('chess'), 'optional chess dependency unavailable')
class ChessRulesTests(unittest.TestCase):
    def test_start_position_perft_three(self):
        import chess
        def perft(board, depth):
            if depth == 0:
                return 1
            total = 0
            for move in list(board.legal_moves):
                board.push(move); total += perft(board, depth - 1); board.pop()
            return total
        self.assertEqual(perft(chess.Board(), 3), 8902)

    def test_castle_en_passant_and_underpromotion(self):
        from sim.chess_game import ChessGame
        g = ChessGame(tier='greedy', fen='r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        self.assertIn('e1g1', g.legal_actions())
        self.assertIn('e1c1', g.legal_actions())
        g = ChessGame(tier='greedy')
        for move in ('e2e4', 'a7a6', 'e4e5', 'd7d5'):
            g.step(move)
        self.assertIn('e5d6', g.legal_actions())
        g = ChessGame(tier='greedy', fen='7k/P7/8/8/8/8/8/K7 w - - 0 1')
        for suffix in 'qrbn':
            self.assertIn('a7a8' + suffix, g.legal_actions())

    def test_illegal_null_move_and_stalemate(self):
        from sim.chess_game import ChessGame
        game = ChessGame(tier='greedy')
        before = game.observe()
        with self.assertRaises(ValueError):
            game.step('0000')
        self.assertEqual(before, game.observe())
        stalemate = ChessGame(tier='greedy', fen='7k/5Q2/6K1/8/8/8/8/8 b - - 0 1')
        self.assertEqual(stalemate.legal_actions(), [])
        self.assertFalse(stalemate.won())

    def test_claimable_draw_is_optional_and_does_not_nerf_legal_play(self):
        from sim.chess_game import ChessGame
        game = ChessGame(tier='greedy', fen='7k/8/8/8/8/8/6Q1/K7 w - - 100 70')
        self.assertEqual(game.observe()['result'], '*')
        self.assertIn('claim_draw', game.legal_actions())
        self.assertIn('a1b1', game.legal_actions())
        _, done = game.step('a1b1')
        self.assertFalse(done)
        _, done = game.step('claim_draw')
        self.assertTrue(done)
        self.assertEqual(game.observe()['result'], '1/2-1/2')
        self.assertEqual(game.legal_actions(), [])

    def test_generated_puzzles_certify_without_publishing_answer(self):
        from sim.chess_game import ChessGame
        fens = set()
        for seed in range(20):
            game = ChessGame(seed)
            view = game.observe()
            fens.add(view['fen'])
            self.assertNotIn('solution', view)
            game._solution = ('tampered-private-answer',)
            self.assertEqual(view, game.observe())
            self.assertTrue(game.legal_actions())
        self.assertGreaterEqual(len(fens), 15)
