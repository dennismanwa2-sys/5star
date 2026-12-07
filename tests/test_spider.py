"""Fair-play Spider Solitaire (1, 2, 4 suits), opacity, rules, and integrity audit tests."""
import copy
import json
import multiprocessing as mp
from pathlib import Path
import tempfile
import unittest

from sim.spider import (
    COLUMN_SIZES,
    STOCK_SIZE,
    SUITS_FOR_TIER,
    TIERS,
    TOTAL_CARDS,
    SpiderGame,
    build_deal,
    expected_deck,
    rank,
    suit,
    validate_certificate,
)


def _assert_card_conservation(testcase, game):
    remaining = (
        [c for col in game._tableau for c in col]
        + [c for col in game._hidden for c in col]
        + list(game._stock)
    )
    completed = [
        s * 13 + r
        for s in game._completed_suits
        for r in range(13)
    ]
    all_cards = remaining + completed
    testcase.assertEqual(len(all_cards), TOTAL_CARDS)
    testcase.assertEqual(sorted(all_cards), sorted(expected_deck(game.suit_count)))


class SpiderRulesAndOpacityTests(unittest.TestCase):
    def test_all_tiers_have_valid_104_card_layout_for_1_2_and_4_suits(self):
        for tier in TIERS:
            g = SpiderGame(seed=17, tier=tier)
            obs = g.observe()
            self.assertEqual(obs['suit_count'], SUITS_FOR_TIER[tier])
            self.assertEqual(len(obs['tableau']), 10)
            self.assertEqual([len(c) for c in obs['tableau']], [1] * 10)
            self.assertEqual(obs['face_down_counts'], [n - 1 for n in COLUMN_SIZES])
            self.assertEqual(obs['stock_count'], STOCK_SIZE)
            self.assertEqual(obs['stock_deals_left'], 5)
            self.assertEqual(obs['completed_runs'], 0)
            self.assertEqual(obs['completed_suits'], [])
            self.assertFalse(obs['won'])
            _assert_card_conservation(self, g)

    def test_malformed_deals_and_tiers_are_rejected(self):
        with self.assertRaises(ValueError):
            SpiderGame(0, tier='suit3_random')
        with self.assertRaises(ValueError):
            build_deal(0, suit_count=3)
        with self.assertRaises(ValueError):
            build_deal(0, suit_count=2, certified=True)
        bad_suit = build_deal(0, suit_count=2, certified=False)
        with self.assertRaises(ValueError):
            SpiderGame(0, tier='suit4_random', deal=bad_suit)
        bad_len = build_deal(0, suit_count=1, certified=False)
        bad_len['stock'].pop()
        with self.assertRaises(ValueError):
            SpiderGame(0, tier='suit1_random', deal=bad_len)

    def test_all_constructive_1suit_certificates_are_legal_diverse_and_win(self):
        signatures = set()
        for seed in range(50):
            deal = build_deal(seed, suit_count=1, certified=True)
            self.assertTrue(validate_certificate(deal))
            sig = (tuple(tuple(c) for c in deal['columns']), tuple(deal['stock']))
            signatures.add(sig)
        self.assertEqual(len(signatures), 50)

        # Replay one certified deal step-by-step verifying card conservation and win reward.
        deal = build_deal(11, suit_count=1, certified=True)
        game = SpiderGame(tier='suit1_certified', deal=deal)
        for action in deal['certificate']:
            reward, done = game.step(action)
            _assert_card_conservation(self, game)
        self.assertTrue(done)
        self.assertTrue(game.won)
        self.assertGreater(reward, 9.0)
        self.assertEqual(game.observe()['completed_runs'], 8)
        self.assertEqual(game.observe()['completed_suits'], [0] * 8)
        self.assertEqual(game.legal_actions(), [])

        # Tampered certificate must fail validation.
        bad = build_deal(5, suit_count=1, certified=True)
        bad['certificate'][0] = ['move', 0, 1, 9]
        self.assertFalse(validate_certificate(bad))

    def test_hidden_permutation_cannot_change_public_view_or_legal_actions(self):
        for tier in ('suit1_random', 'suit2_random', 'suit4_random'):
            a = SpiderGame(seed=23, tier=tier)
            b = copy.deepcopy(a)
            hidden = [c for col in b._hidden for c in col] + list(b._stock)
            hidden.reverse()
            for i, col in enumerate(b._hidden):
                b._hidden[i] = hidden[:len(col)]
                del hidden[:len(col)]
            b._stock = hidden
            self.assertEqual(a.observe(), b.observe())
            self.assertEqual(a.legal_actions(), b.legal_actions())

            public = a.observe()
            self.assertTrue(all(not k.startswith('_') for k in public))
            for forbidden in ('seed', 'private_seed', 'certificate', '_hidden', '_stock', 'solution', 'answer_key'):
                self.assertNotIn(forbidden, public)
            # Mutating returned observation must not mutate referee state.
            public['tableau'][0].clear()
            public['face_down_counts'][0] = 999
            public['completed_suits'].append(3)
            fresh = a.observe()
            self.assertEqual(len(fresh['tableau'][0]), 1)
            self.assertEqual(fresh['face_down_counts'][0], 5)
            self.assertEqual(fresh['completed_suits'], [])

    def test_multistep_learner_choose_is_invariant_to_hidden_permutation(self):
        from sim.game_learning import LearnedGameModel
        a = SpiderGame(seed=31, tier='suit2_random')
        # Set up a multi-card face-up tableau over non-empty hidden stacks so 4+ moves stay hidden-safe.
        a._tableau = [[7, 6, 5], [7, 6], [8], [5], [4], [3], [2], [1], [0], []]
        b = copy.deepcopy(a)
        hidden = [c for col in b._hidden for c in col] + list(b._stock)
        hidden.reverse()
        for i, col in enumerate(b._hidden):
            b._hidden[i] = hidden[:len(col)]
            del hidden[:len(col)]
        b._stock = hidden

        ma = LearnedGameModel(seed=42, depth=4, epsilon=0.1)
        mb = LearnedGameModel(seed=42, depth=4, epsilon=0.1)
        steps_checked = 0
        for _ in range(4):
            oa, ob = a.observe(), b.observe()
            la, lb = a.legal_actions(), b.legal_actions()
            self.assertEqual(oa, ob)
            self.assertEqual(la, lb)
            safe_moves = [
                act for act in la
                if act[0] == 'move' and (act[2] < len(oa['tableau'][act[1]]) or oa['face_down_counts'][act[1]] == 0)
            ]
            self.assertTrue(safe_moves)
            ca = ma.choose(oa, safe_moves)
            cb = mb.choose(ob, safe_moves)
            self.assertEqual(ca, cb)
            ra, da = a.step(ca)
            rb, db = b.step(cb)
            self.assertEqual((ra, da), (rb, db))
            ma.learn(oa, ca, ra, a.observe(), da)
            mb.learn(ob, cb, rb, b.observe(), db)
            steps_checked += 1
        self.assertEqual(steps_checked, 4)
        self.assertEqual(ma.choose(a.observe(), a.legal_actions()), mb.choose(b.observe(), b.legal_actions()))

    def test_same_suit_runs_move_together_while_mixed_suit_stacks_cannot(self):
        g = SpiderGame(seed=0, tier='suit2_random')
        g._hidden = [[] for _ in range(10)]
        g._stock = []
        # Col 0: Spade-7 (6), Heart-6 (18), Heart-5 (17)
        # Col 1: Spade-8 (7)
        # Col 2: Spade-7 (6)
        # Col 3: empty
        g._tableau = [[6, 18, 17], [7], [6], [], [], [], [], [], [], []]
        legal = g.legal_actions()
        # 2-card same-suit run [Heart-6, Heart-5] can move onto Spade-7 (col 2) or empty (col 3).
        self.assertIn(['move', 0, 2, 2], legal)
        self.assertIn(['move', 0, 2, 3], legal)
        # 1-card [Heart-5] can move onto empty (col 3) but NOT onto Spade-7 (col 2).
        self.assertIn(['move', 0, 1, 3], legal)
        self.assertNotIn(['move', 0, 1, 2], legal)
        # 3-card mixed-suit stack [Spade-7, Heart-6, Heart-5] CANNOT move onto Spade-8 or empty!
        self.assertNotIn(['move', 0, 3, 1], legal)
        self.assertNotIn(['move', 0, 3, 3], legal)
        before = copy.deepcopy(g.__dict__)
        with self.assertRaises(ValueError):
            g.step(['move', 0, 3, 1])
        self.assertEqual(before, g.__dict__)

        # Moving the 2-card same-suit run onto Spade-7 succeeds cleanly.
        g.step(['move', 0, 2, 2])
        self.assertEqual(g._tableau[0], [6])
        self.assertEqual(g._tableau[2], [6, 18, 17])

    def test_complete_same_suit_run_clears_and_reveals_while_mixed_suit_does_not(self):
        g = SpiderGame(seed=0, tier='suit2_random')
        g._hidden = [[13], [], [], [], [], [], [], [], [], []]
        g._stock = []
        # Col 0 has Spade K..2 (cards 12..1); Col 1 has Heart A (13); Col 2 has Spade A (0).
        g._tableau = [list(range(12, 0, -1)), [13], [0], [], [], [], [], [], [], []]
        # Moving Heart A onto Spade 2 creates a 13-card mixed-suit K..A: must NOT clear.
        g.step(['move', 1, 1, 0])
        self.assertEqual(g.observe()['completed_runs'], 0)
        self.assertEqual(len(g._tableau[0]), 13)
        # Move Heart A out of the way to empty col 3, then move Spade A onto Spade 2: MUST clear & reveal!
        g.step(['move', 0, 1, 3])
        reward, done = g.step(['move', 2, 1, 0])
        self.assertFalse(done)
        self.assertEqual(g.observe()['completed_runs'], 1)
        self.assertEqual(g.observe()['completed_suits'], [0])
        # Hidden card [13] in col 0 was revealed after the run cleared.
        self.assertEqual(g._tableau[0], [13])
        self.assertEqual(g._hidden[0], [])
        self.assertAlmostEqual(reward, 1.0 + 0.1 - 0.001, places=9)

    def test_stock_deal_requires_all_columns_nonempty_unless_fewer_than_10_cards_on_board(self):
        g = SpiderGame(seed=3, tier='suit4_random')
        # Initially all 10 columns are non-empty, so dealing is legal.
        self.assertIn(['deal'], g.legal_actions())
        g.step(['deal'])
        self.assertEqual(g.observe()['stock_count'], 40)
        self.assertEqual(g.observe()['stock_deals_left'], 4)
        self.assertEqual([len(c) for c in g.observe()['tableau']], [2] * 10)
        _assert_card_conservation(self, g)

        # Empty column 9 while >= 10 cards remain on board -> deal must be illegal.
        g._tableau[0].extend(g._tableau[9])
        g._tableau[9] = []
        g._hidden[0].extend(g._hidden[9])
        g._hidden[9] = []
        self.assertNotIn(['deal'], g.legal_actions())
        before = copy.deepcopy(g.__dict__)
        with self.assertRaises(ValueError):
            g.step(['deal'])
        self.assertEqual(before, g.__dict__)

        # Rare endgame: fewer than 10 total cards on board with stock >= 10 -> deal is legal.
        g._hidden = [[] for _ in range(10)]
        g._tableau = [[0], [1], [2], [], [], [], [], [], [], []]
        g._stock = list(range(10))
        self.assertIn(['deal'], g.legal_actions())
        g.step(['deal'])
        self.assertEqual(g.observe()['stock_count'], 0)
        self.assertNotIn(['deal'], g.legal_actions())

    def test_deal_can_trigger_completed_run(self):
        g = SpiderGame(seed=0, tier='suit1_random')
        g._hidden = [[] for _ in range(10)]
        g._tableau = [list(range(12, 0, -1))] + [[5] for _ in range(9)]
        # Stock pops from the end in column order 0..9, so stock[-1] goes to col 0.
        g._stock = [5] * 9 + [0]
        reward, done = g.step(['deal'])
        self.assertFalse(done)
        self.assertEqual(g.observe()['completed_runs'], 1)
        self.assertEqual(g._tableau[0], [])
        self.assertAlmostEqual(reward, 1.0 - 0.001, places=9)

    def test_illegal_moves_do_not_change_state(self):
        g = SpiderGame(seed=7, tier='suit4_random')
        before = copy.deepcopy(g.__dict__)
        for action in (
            ['peek', 0],
            ['move', -1, 1, 0],
            ['move', 0, 99, 1],
            ['move', 0, 1, 0],
            ['move', 0, 1, 10],
            ['foundation', 'tableau', 0],
        ):
            with self.assertRaises(ValueError):
                g.step(action)
            self.assertEqual(before, g.__dict__)


class SpiderProcessIsolationAndAuditTests(unittest.TestCase):
    def test_referee_and_player_process_json_only_smoke(self):
        from tools.game_baseline import player_worker, referee_worker, rpc
        ctx = mp.get_context('spawn')
        player_conn, pchild = ctx.Pipe()
        referee_conn, rchild = ctx.Pipe()
        player = ctx.Process(target=player_worker, args=(pchild,))
        referee = ctx.Process(target=referee_worker, args=(rchild, 'spider', 9, 'suit2_random'))
        player.start()
        referee.start()
        pchild.close()
        rchild.close()
        try:
            state = rpc(referee_conn, 'view')
            self.assertEqual(set(state), {'view', 'legal'})
            for private in ('_hidden', '_stock', '_certificate', 'certificate', 'seed', 'private_seed'):
                self.assertNotIn(private, state['view'])
            action = rpc(player_conn, 'choose', game='spider', **state)
            self.assertIn(action, state['legal'])
            after = rpc(referee_conn, 'step', action=action)
            rpc(
                player_conn,
                'learn',
                game='spider',
                before=state['view'],
                action=action,
                reward=after['reward'],
                after=after['view'],
                done=after['done'],
            )
        finally:
            for conn, process in ((player_conn, player), (referee_conn, referee)):
                if process.is_alive():
                    rpc(conn, 'stop')
                process.join(10)
                if process.is_alive():
                    process.terminate()
                    process.join()
                conn.close()
        self.assertEqual(player.exitcode, 0)
        self.assertEqual(referee.exitcode, 0)

    def test_spider_trace_replay_and_tamper_detection_integrity_audit(self):
        from tools.game_baseline import player_worker, rpc, run_game
        from tools.roadmap_audit import replay_games

        ctx = mp.get_context('spawn')
        conn, child = ctx.Pipe()
        player = ctx.Process(target=player_worker, args=(child,))
        player.start()
        child.close()
        private_seeds = [
            (9841023964851730926418723041, 'suit1_random', 'spider-pub-1'),
            (7712345678901234567890123456, 'suit2_random', 'spider-pub-2'),
            (5519283746501928374650192837, 'suit4_random', 'spider-pub-4'),
        ]
        try:
            with tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                deals = []
                for seed, tier, pub_id in private_seeds:
                    deals.append({'game': 'spider', 'deal_id': pub_id, 'tier': tier, 'private_seed': seed})
                    run_game(conn, 'spider', seed, tier, out, max_moves=6, deal_id=pub_id)
                trace_text = (out / 'spider-traces.jsonl').read_text(encoding='utf-8')
                for seed, _, pub_id in private_seeds:
                    self.assertNotIn(str(seed), trace_text)
                    self.assertIn(pub_id, trace_text)
                self.assertFalse((out / 'private-replay-keys.json').exists())

                # Stop player before writing private replay keys (matching harness invariant).
                rpc(conn, 'stop')
                player.join(10)
                self.assertEqual(player.exitcode, 0)
                (out / 'private-replay-keys.json').write_text(
                    json.dumps({
                        'saved_after_player_exit': True,
                        'player_exit_code': player.exitcode,
                        'deals': deals,
                    }),
                    encoding='utf-8',
                )

                # Clean audit must replay all 3 games cleanly.
                audited = replay_games(out, names=['spider'])
                self.assertEqual(audited['spider']['games'], 3)
                self.assertGreater(audited['spider']['moves_replayed'], 0)

                # Tamper test 1: injecting a forbidden key must fail audit.
                lines = trace_text.splitlines()
                tampered = json.loads(lines[0])
                tampered['view']['_hidden'] = []
                (out / 'spider-traces.jsonl').write_text(
                    '\n'.join([json.dumps(tampered)] + lines[1:]) + '\n',
                    encoding='utf-8',
                )
                with self.assertRaises(ValueError):
                    replay_games(out, names=['spider'])

                # Tamper test 2: falsifying a win claim must fail audit.
                lines = trace_text.splitlines()
                for idx, line in enumerate(lines):
                    obj = json.loads(line)
                    if obj['event'] == 'end':
                        obj['won'] = not obj['won']
                        lines[idx] = json.dumps(obj)
                        break
                (out / 'spider-traces.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
                with self.assertRaises(AssertionError):
                    replay_games(out, names=['spider'])
        finally:
            if player.is_alive():
                rpc(conn, 'stop')
            player.join(10)
            if player.is_alive():
                player.terminate()
                player.join()
            conn.close()

    def test_all_six_experimental_flags_remain_false(self):
        from tools.roadmap_mine import flags_off
        flags = flags_off()
        expected_keys = {
            'BOOK_EXPERIMENTS',
            'CONDITIONAL_CONTEXT',
            'MATCHED_TIMELAPSE',
            'PLANT_TIMELAPSE',
            'WATER_CUES',
            'WINTER_PHYSICS',
        }
        self.assertEqual(set(flags.keys()), expected_keys)
        self.assertTrue(all(v is False for v in flags.values()))


class SpiderExperienceOnlyMasteryTests(unittest.TestCase):
    def test_unseen_model_has_zero_hardcoded_spider_action_bias(self):
        from sim.game_learning import LearnedGameModel
        model = LearnedGameModel(seed=0, depth=4, epsilon=0.0)
        game = SpiderGame(seed=10, tier='suit1_certified')
        obs = game.observe()
        legal = game.legal_actions()
        self.assertGreaterEqual(len(legal), 2)
        priors = [model._prior(obs, act) for act in legal]
        self.assertTrue(all(p == 0.0 for p in priors), f'Expected zero priors on unseen model, got {priors}')

    def test_sp_model_json_roundtrip_preserves_state(self):
        from sim.game_learning import LearnedGameModel
        model = LearnedGameModel(seed=100, depth=4, epsilon=0.2)
        game = SpiderGame(seed=501, tier='suit1_certified')
        for _ in range(15):
            legal = game.legal_actions()
            if not legal:
                break
            before = game.observe()
            act = model.choose(before, legal)
            r, d = game.step(act)
            model.learn(before, act, r, game.observe(), d)
            if d:
                break
        model._flush_episode(won=True)
        payload = json.loads(json.dumps(model.to_dict()))
        self.assertNotIn('has_sp', payload)
        restored = LearnedGameModel.from_dict(payload)
        self.assertEqual(restored.episodes_done, model.episodes_done)
        self.assertEqual(restored.ep_wins, model.ep_wins)
        self.assertFalse(restored._ep_has_sp)
        self.assertEqual(restored._consec_losses, model._consec_losses)
        self.assertEqual(restored.feature_returns, model.feature_returns)
        # Legacy checkpoints containing ephemeral 'has_sp' are tolerated cleanly.
        legacy_payload = dict(payload, has_sp=True)
        legacy_restored = LearnedGameModel.from_dict(legacy_payload)
        self.assertFalse(legacy_restored._ep_has_sp)
        self.assertEqual(legacy_restored.ep_wins, model.ep_wins)

    def test_experience_only_learner_promotes_on_suit1_certified(self):
        from sim.game_learning import GameCurriculum, LearnedGameModel
        for mseed in (100, 101, 102):
            model = LearnedGameModel(seed=mseed, depth=4, epsilon=0.2)
            curriculum = GameCurriculum(['suit1_certified', 'suit1_random'], window=20, threshold=0.75)
            for ep in range(40):
                game = SpiderGame(seed=6000 + mseed * 100 + ep, tier=curriculum.tier)
                for _ in range(500):
                    legal = game.legal_actions()
                    if not legal:
                        break
                    before = game.observe()
                    action = model.choose(before, legal)
                    reward, done = game.step(action)
                    model.learn(before, action, reward, game.observe(), done)
                    if done:
                        break
                curriculum.record(game.won)
                if curriculum.tier == 'suit1_random':
                    break
            self.assertEqual(
                curriculum.tier,
                'suit1_random',
                f'Failed Spider suit1_certified promotion for mseed={mseed}: {curriculum.findings}',
            )
            self.assertTrue(curriculum.findings)
            self.assertGreaterEqual(curriculum.findings[0]['win_rate'], 0.75)


if __name__ == '__main__':
    unittest.main()
