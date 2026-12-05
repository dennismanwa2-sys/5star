"""Final roadmap evidence audit. Reports gate failures; never promotes a model."""
import argparse
import hashlib
import io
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


def audit_english(run):
    from tools.roadmap_english import verify_report_binding, verify_original_baseline, evaluate, input_snapshot
    from tools.roadmap_crossword_validation import read_bound_json, load_bound_candidate, evaluate as tier_evaluate
    from sim import english as english_mod
    assert not (run / 'english-training.lock').exists(), 'Trainer still owns candidate'
    report = load(run / 'english-final-tier-aware.json')
    verify_report_binding(report, run / 'english-candidate.npz', run / 'definition-banks.json')
    verify_original_baseline(run, report)
    if report.get('validation_protocol') != 'tier-aware eligibility fixed from baseline; same seeds before/after':
        raise RuntimeError('Missing tier-aware validation evidence')
    inputs = report['provenance']['inputs']
    roles = report['provenance']['roles']
    before = read_bound_json(run / 'crossword-tier-aware-before.json', inputs)
    banks = read_bound_json(run / 'tier-eligible-evaluation-banks.json', inputs)
    if (report.get('tier_aware_baseline') != before
            or before.get('bank_sha256') != inputs[str((run / 'tier-eligible-evaluation-banks.json').resolve())]
            or before.get('baseline_sha256') != inputs[roles['baseline']]
            or before.get('definitions_sha256') != inputs[roles['definitions']]
            or before.get('source') != report['provenance']['source']):
        raise RuntimeError('Tier-aware baseline or bank identity mismatch')
    expected = {(tier, seed) for tier in (1, 2, 3) for seed in range(901, 913)}
    for scores in (before, report.get('crossword', {})):
        rows = scores.get('rows', [])
        if len(rows) != 36 or {(r['tier'], r['seed']) for r in rows} != expected:
            raise RuntimeError('Incomplete tier/seed evaluation rows')
        rates = {str(t): sum(bool(r['solved']) for r in rows if r['tier'] == t) / 12 for t in (1, 2, 3)}
        if scores.get('solve_rates') != rates:
            raise RuntimeError('Solve rates disagree with recorded rows')
    model, _ = load_bound_candidate(report, run / 'english-candidate.npz', run / 'definition-banks.json')
    valid_bytes, valid_digest = input_snapshot(roles['validation'])
    if valid_digest != inputs[roles['validation']]:
        raise RuntimeError('Validation text snapshot changed')
    valid = english_mod.tokenize(valid_bytes.decode('utf-8')[:200_000])
    books = {}
    for name in ('candle', 'forces'):
        raw, digest = input_snapshot(roles[name])
        if digest != inputs[roles[name]]:
            raise RuntimeError('Faraday snapshot changed')
        books[name] = english_mod.tokenize(raw.decode('utf-8'))
    language = evaluate(model, valid, {}, book_tokens=books)
    if any(report.get(k) != v for k, v in language.items()):
        raise RuntimeError('Language evidence does not reproduce')
    if report['crossword'] != tier_evaluate(model, banks):
        raise RuntimeError('Tier-aware crossword evidence does not reproduce')
    baseline_bytes, baseline_digest = input_snapshot(roles['baseline'])
    if baseline_digest != inputs[roles['baseline']]:
        raise RuntimeError('Baseline snapshot changed')
    baseline_model = english_mod.English.load(io.BytesIO(baseline_bytes))
    if {k: before[k] for k in ('rows', 'solve_rates')} != tier_evaluate(baseline_model, banks):
        raise RuntimeError('Baseline crossword evidence does not reproduce')
    gates = {'valid_surprise_le_3_15': language['valid_surprise'] <= 3.15,
             'zero_unk_top_guesses': language['unk_top_guesses'] == 0,
             'both_faraday_ge_94pct': min(language['faraday_known_fraction'].values()) >= .94,
             'tier1_solve_rate_ge_75pct': report['crossword']['solve_rates']['1'] >= .75,
             'two_hour_training_complete': report.get('training_seconds', 0) >= 7200}
    if report.get('gates') != gates or report.get('promotion_allowed') != (all(gates.values()) and report['protected_hashes_unchanged']):
        raise RuntimeError('Gate decisions disagree with measured results')
    verify_report_binding(report, run / 'english-candidate.npz', run / 'definition-banks.json')
    assert report['training_seconds'] >= 7200, 'Two-hour pass incomplete'
    assert report['protected_hashes_unchanged']
    return report


def replay_games(directory, names=None):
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
        if name == 'solitaire':
            from sim.solitaire import SolitaireGame as Game
        elif name == 'spider':
            from sim.spider import SpiderGame as Game
        elif name == 'chess':
            from sim.chess_game import ChessGame as Game
        else:
            raise ValueError(f'Unknown game: {name}')
        game, games, moves, wins = None, 0, 0, 0
        for line in (directory / (name + '-traces.jsonl')).read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            public(row)
            if row['event'] == 'start':
                if game is not None:
                    raise ValueError('Missing game end trace')
                private_seed = keys[(name, row['deal_id'])]
                game = Game(private_seed, row['tier'])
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
    auditor_hash = sha(Path(__file__))
    from tools.roadmap_mine import flags_off
    flags = flags_off()
    hashes = {name: sha(ROOT / 'saves' / name) for name in EXPECTED}
    assert hashes == EXPECTED, 'Protected input hash changed'
    assert sha(run / 'english-baseline.npz') == EXPECTED['world.english.npz']
    assert not (run / 'english-training.lock').exists(), 'Trainer still owns candidate'
    english = audit_english(run)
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
    from tools.roadmap_mine import eligible_vision_row
    expected_eligible = [r['save'] for r in mine['rows'] if eligible_vision_row(r)]
    assert mine['eligible_vision_clones'] == expected_eligible, 'Vision eligibility gates do not reproduce'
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
    assert sha(Path(__file__)) == auditor_hash, 'Auditor changed while running'
    result = {'audit_integrity_pass': True, 'auditor_sha256': auditor_hash, 'protected_sha256': hashes, 'flags': flags,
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
