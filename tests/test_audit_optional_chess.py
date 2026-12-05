"""Spider replay must work without the optional Chess dependency."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from sim.spider import SpiderGame
from tools.roadmap_audit import replay_games


class OptionalChessAuditTest(unittest.TestCase):
    def test_spider_only_replay_without_chess(self):
        game = SpiderGame(51, 'suit1_certified')
        view = game.observe()
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out/'private-replay-keys.json').write_text(json.dumps({
                'saved_after_player_exit': True, 'player_exit_code': 0,
                'deals': [{'game':'spider','deal_id':'opaque','private_seed':51}]}))
            rows = [{'event':'start','deal_id':'opaque','tier':'suit1_certified','view':view},
                    {'event':'end','won':game.won,'final_view':view}]
            (out/'spider-traces.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            with patch.dict('sys.modules', {'chess':None, 'sim.chess_game':None}):
                result = replay_games(out, names=['spider'])
            self.assertEqual(result['spider'], {'games':1,'moves_replayed':0,'wins_verified':0})
