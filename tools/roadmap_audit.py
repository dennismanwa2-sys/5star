"""Final roadmap evidence audit. Reports gate failures; never promotes a model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    'world.json.gz': '6b2429dd3b39f2fcdd0dcbca385896ac17310c70c7342fe46c2b949e73cf4a29',
    'world.english.npz': '63bce9f34810c1b80716cb73b2abe0efaf8d73e8cc78a3307858f7c6672bd923',
}


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def replay_games(directory, names=None):
    from sim.solitaire import SolitaireGame
    from sim.spider import SpiderGame
    from sim.chess_game import ChessGame
    result = {}
    private = load(directory / 'private-replay-keys.json')
    assert private['saved_after_player_exit'] and private['player_exit_code'] == 0
    keys = {(r['game'], r['deal_id']): r['private_seed'] for r in private['deals']}
    forbidden = {'_hidden', '_stock', '_solution', '_certificate', 'certificate', 'solution', 'answer_key',
                 'seed', 'private_seed'}

    def public(value):
        if isinstance(value, dict):
            if forbidden & value.keys():
                raise ValueError('Private state in public game trace')
            for item in value.values():
                public(item)
        elif isinstance(value, list):
            for item in value:
                public(item)

    if names is None:
        names = ['solitaire', 'chess']
        if (directory / 'spider-traces.jsonl').exists():
            names.append('spider')
    for name in names:
        game, games, moves, wins = None, 0, 0, 0
        for line in (directory / (name + '-traces.jsonl')).read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            public(row)
            if row['event'] == 'start':
                if game is not None:
                    raise ValueError('Missing game end trace')
                private_seed = keys[(name, row['deal_id'])]
                game_classes = {'solitaire': SolitaireGame, 'spider': SpiderGame, 'chess': ChessGame}
                if name not in game_classes:
                    raise ValueError(f'Unknown game: {name}')
                game = game_classes[name](private_seed, row['tier'])
                assert game.observe() == row['view'], 'Start-view mismatch'
            elif row['event'] == 'move':
                assert game.observe() == row['before'], 'Pre-move view mismatch'
                assert row['action'] in game.legal_actions(), 'Illegal recorded move'
                reward, done = game.step(row['action'])
                assert abs(reward - row['reward']) < 1e-12, 'Reward mismatch'
                assert game.observe() == row['after'], 'Post-move view mismatch'
                moves += 1
            elif row['event'] == 'end':
                won = game.won if name in ('solitaire', 'spider') else game.won()
                assert won == row['won'], 'Win claim mismatch'
                assert game.observe() == row['final_view'], 'Final-view mismatch'
                games += 1; wins += won; game = None
            else:
                raise ValueError('Unknown game trace event')
        assert game is None, 'Incomplete game trace'
        result[name] = {'games': games, 'moves_replayed': moves, 'wins_verified': wins}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', default='saves/roadmap-20261204')
    ap.add_argument('--run-tests', action='store_true')
    ap.add_argument('--mine-dir', default='mine-controlled')
    args = ap.parse_args()
    run = Path(args.run).resolve()
    from tools.roadmap_mine import flags_off
    flags = flags_off()
    hashes = {name: sha(ROOT / 'saves' / name) for name in EXPECTED}
    assert hashes == EXPECTED, 'Protected input hash changed'
    assert sha(run / 'english-baseline.npz') == EXPECTED['world.english.npz']
    assert not (run / 'english-training.lock').exists(), 'Trainer still owns candidate'
    english = load(run / 'english-final-tier-aware.json')
    assert english['training_seconds'] >= 7200, 'Two-hour pass incomplete'
    assert english['protected_hashes_unchanged']
    assert sha(run / 'english-candidate.npz') == english['candidate_sha256']
    guard = load(run / 'goal1-guard.json')
    expected_guard = {(s, m) for s in (11, 13, 29, 37) for m in ('baseline', 'book_experiments', 'random_curiosity')}
    assert {(r['seed'], r['mode']) for r in guard['rows']} == expected_guard and len(guard['rows']) == 12
    assert guard['days'] == 120
    mine_dir = (run / args.mine_dir).resolve()
    assert mine_dir.is_relative_to(run), 'Mine audit must stay within run directory'
    mine = load(mine_dir / 'mine-final.json')
    expected_mine = {(s, m, d) for s in (11, 13, 29, 37) for m in ('baseline', 'combined') for d in (120, 240)}
    assert {(r['seed'], r['mode'], r['elapsed_days']) for r in mine['rows']} == expected_mine
    assert len(mine['rows']) == 16 and mine['source_hashes_unchanged']
    assert all(Path(p).resolve().is_relative_to(ROOT) and sha(p) == h
               for p, h in mine['source_hashes'].items()), 'Frozen mine source changed after running'
    for row in mine['rows']:
        log = mine_dir / f"mine-{row['mode']}-{row['seed']}-metrics.jsonl"
        immediate = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
        captured = next(r for r in immediate if r['elapsed_days'] == row['elapsed_days'])
        assert captured == row, 'Milestone metadata drifted after capture'
    assert all(r['source_hashes_unchanged'] and not r['origin_revealed'] for r in mine['rows'])
    assert all(r['flags'] == flags for r in mine['rows'])
    assert all(r['controlled_trials_enabled'] for r in mine['rows'])
    assert all(r['controlled_trial_stats']['pairs'] > 0 for r in mine['rows'] if r['mode'] == 'combined')
    selected = load(mine_dir / 'selection.json')
    from sim.english import path_for
    selected_hash = sha(run / selected['english_selected'])
    for row in mine['rows']:
        save = Path(row['save']).resolve()
        assert save.is_relative_to(mine_dir)
        assert sha(path_for(str(save))) == selected_hash
    game_replays = replay_games(run / 'games')
    assert game_replays['solitaire']['games'] == 50 and game_replays['chess']['games'] == 20
    game_summary = load(run / 'games/game-baseline.json')['games']
    for name, replay in game_replays.items():
        assert game_summary[name]['count'] == replay['games']
        assert game_summary[name]['wins'] == replay['wins_verified']
    tests = None
    if args.run_tests:
        started = time.monotonic()
        with open(run / 'final-tests.log', 'w', encoding='utf-8') as f:
            p = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests'], cwd=ROOT,
                               stdout=f, stderr=subprocess.STDOUT)
        tests = {'exit_code': p.returncode, 'seconds': time.monotonic() - started}
        assert p.returncode == 0, 'Final unit suite failed'
    assert {name: sha(ROOT / 'saves' / name) for name in EXPECTED} == EXPECTED
    goal1_pass = guard['summary']['book_experiments']['mean_claim_accuracy'] >= .875
    allowed = bool(english['promotion_allowed'] and goal1_pass and mine['eligible_vision_clones'])
    result = {'audit_integrity_pass': True, 'protected_sha256': hashes, 'flags': flags,
              'english_gates': english['gates'], 'english_gate_pass': english['promotion_allowed'],
              'goal1_guard_pass': goal1_pass, 'goal1_guard_summary': guard['summary'],
              'mine_goal2_pass_count': sum(r['mode'] == 'combined' and r['goal2_pass'] for r in mine['rows']),
              'eligible_vision_clones': mine['eligible_vision_clones'],
              'vision_fork_allowed': allowed, 'model_promoted': False,
              'game_trace_replay': game_replays, 'tests': tests,
              'thread_environment': {k: os.environ[k] for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}}
    (run / 'final-audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
