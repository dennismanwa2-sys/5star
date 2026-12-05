"""Isolated referee/player game baselines. Never creates or promotes Vision.

The player process receives only JSON public views, legal moves and observed
rewards. It never receives referee instances, seed/certificates, or hidden cards.
This is an API/process barrier, not an OS sandbox for adversarial Python code.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import secrets
import sys

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def send(conn, value):
    conn.send_bytes(json.dumps(value).encode())


def recv(conn):
    if not conn.poll(120):
        raise TimeoutError('Game process failed to respond within 120 seconds')
    return json.loads(conn.recv_bytes())


def player_worker(conn):
    from sim.game_learning import LearnedGameModel
    learners = {}
    try:
        while True:
            request = recv(conn)
            command = request['command']
            game = request.get('game', '')
            learner = learners.setdefault(game, LearnedGameModel(seed=100, depth=4))
            if command == 'choose':
                send(conn, learner.choose(request['view'], request['legal']))
            elif command == 'learn':
                learner.learn(request['before'], request['action'], request['reward'], request['after'], request['done'])
                send(conn, {'findings': learner.discoveries[-1:] if request['reward'] > 0 else []})
            elif command == 'dump':
                send(conn, {game: model.to_dict() for game, model in learners.items()})
            elif command == 'stop':
                send(conn, {'stopped': True}); return
            else:
                raise ValueError('Unrecognized player request')
    finally:
        conn.close()


def referee_worker(conn, game_name, seed, tier):
    # Only this process owns private game state and seeds.
    def _make_game(name):
        if name == 'solitaire':
            from sim.solitaire import SolitaireGame
            return SolitaireGame(seed, tier)
        if name == 'spider':
            from sim.spider import SpiderGame
            return SpiderGame(seed, tier)
        if name == 'chess':
            from sim.chess_game import ChessGame
            return ChessGame(seed, tier)
        raise ValueError(f'Unknown game: {name}')

    builders = {'solitaire': _make_game, 'spider': _make_game, 'chess': _make_game}
    if game_name not in builders:
        raise ValueError(f'Unknown game: {game_name}')
    game = builders[game_name](game_name)
    try:
        while True:
            req = recv(conn)
            cmd = req['command']
            if cmd == 'view':
                send(conn, {'view': game.observe(), 'legal': game.legal_actions()})
            elif cmd == 'step':
                reward, done = game.step(req['action'])
                send(conn, {'view': game.observe(), 'legal': game.legal_actions(), 'reward': reward, 'done': done})
            elif cmd == 'opponent' and game_name == 'chess':
                action = game.opponent_action()
                reward, done = game.step(action) if action else (0., True)
                send(conn, {'view': game.observe(), 'legal': game.legal_actions(), 'reward': reward,
                            'done': done, 'opponent_action': action})
            elif cmd == 'result':
                send(conn, {'won': game.won if game_name in ('solitaire', 'spider') else game.won()})
            elif cmd == 'stop':
                send(conn, {'stopped': True}); return
            else:
                raise ValueError('Unrecognized referee request')
    finally:
        conn.close()


def rpc(conn, command, **kwargs):
    send(conn, {'command': command, **kwargs})
    return recv(conn)


def log(path, entry):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')


def run_game(player, game_name, seed, tier, out, max_moves=500, deal_id=None):
    ctx = mp.get_context('spawn')
    parent, child = ctx.Pipe()
    referee = ctx.Process(target=referee_worker, args=(child, game_name, seed, tier))
    referee.start(); child.close()
    trace = out / (game_name + '-traces.jsonl')
    # The public ID is independent of the private deal key. Never log the seed.
    identity = {'game': game_name, 'deal_id': deal_id or secrets.token_hex(12), 'tier': tier}
    state = rpc(parent, 'view')
    log(trace, {'event': 'start', **identity, 'view': state['view']})
    try:
        moves, terminated = 0, False
        for move_index in range(max_moves):
            if not state['legal']:
                break
            before = state['view']
            action = rpc(player, 'choose', game=game_name, view=before, legal=state['legal'])
            if action not in state['legal']:
                raise AssertionError('Player attempted illegal action')
            state = rpc(parent, 'step', action=action)
            moves += 1
            log(trace, {'event': 'move', **identity, 'ply': moves, 'actor': 'learner',
                        'before': before, 'action': action, 'reward': state['reward'], 'after': state['view']})
            reward, terminated = state['reward'], state['done']
            if game_name == 'chess' and not terminated:
                opponent_before = state['view']
                state = rpc(parent, 'opponent')
                moves += 1
                log(trace, {'event': 'move', **identity, 'ply': moves, 'actor': 'opponent',
                            'before': opponent_before, 'action': state['opponent_action'],
                            'reward': state['reward'], 'after': state['view']})
                reward += state['reward']; terminated = state['done']
            discoveries = rpc(player, 'learn', game=game_name, before=before, action=action,
                              reward=reward, after=state['view'], done=terminated)
            for finding in discoveries['findings']:
                log(out / 'game-findings.jsonl', {**identity, **finding})
            if terminated:
                break
        won = rpc(parent, 'result')['won']
        row = {**identity, 'won': won, 'moves': moves, 'terminated': terminated,
               'truncated': not terminated and bool(state['legal']), 'final_view': state['view']}
        log(trace, {'event': 'end', **row})
        return row
    finally:
        if referee.is_alive():
            rpc(parent, 'stop')
        referee.join(10)
        if referee.is_alive():
            referee.terminate(); referee.join()
        parent.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('--solitaire', type=int, default=50)
    ap.add_argument('--chess', type=int, default=20)
    ap.add_argument('--spider', type=int, default=0)
    ap.add_argument('--max-moves', type=int, default=500)
    args = ap.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    games = []
    if args.solitaire > 0:
        from sim import solitaire
        games.append(('solitaire', args.solitaire, solitaire.TIERS))
    if args.chess > 0:
        from sim import chess_game
        games.append(('chess', args.chess, chess_game.TIERS))
    if args.spider > 0:
        from sim import spider
        games.append(('spider', args.spider, spider.TIERS))
    from sim.game_learning import GameCurriculum
    ctx = mp.get_context('spawn')
    parent, child = ctx.Pipe()
    player = ctx.Process(target=player_worker, args=(child,))
    player.start(); child.close()
    private_deals = []
    summary = {'status': 'scratch infrastructure baseline; Vision not forked', 'games': {}}
    try:
        for name, count, tiers in games:
            ladder = GameCurriculum(tiers)
            rows = []
            for _ in range(count):
                seed = secrets.randbits(128)
                deal_id = secrets.token_hex(12)
                private_deals.append({'game': name, 'deal_id': deal_id, 'tier': ladder.tier, 'private_seed': seed})
                row = run_game(parent, name, seed, ladder.tier, out, args.max_moves, deal_id=deal_id)
                ladder.record(row['won']); rows.append(row)
                print(json.dumps({k: v for k, v in row.items() if k != 'final_view'}), flush=True)
            summary['games'][name] = {'rows': rows, 'wins': sum(r['won'] for r in rows), 'count': count,
                                     'win_rate': sum(r['won'] for r in rows) / max(1, count),
                                     'current_tier': ladder.tier, 'promotions': ladder.findings}
        models = rpc(parent, 'dump')
        (out / 'scratch-learned-game-models.json').write_text(json.dumps(models), encoding='utf-8')
        (out / 'game-baseline.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    finally:
        if player.is_alive():
            rpc(parent, 'stop')
        player.join(10)
        if player.is_alive():
            player.terminate(); player.join()
        parent.close()
        # No replay key file exists while the player process is running.
        (out / 'private-replay-keys.json').write_text(json.dumps({
            'saved_after_player_exit': True, 'player_exit_code': player.exitcode, 'deals': private_deals
        }), encoding='utf-8')


if __name__ == '__main__':
    main()
