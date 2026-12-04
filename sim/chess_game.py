"""Full legal chess referee. python-chess supplies rules, never the learner.

Public FEN, public move history and legal moves are ordinary chess information.
Puzzle answer certificates stay in the referee. Opponent search is intentionally
rule-based; Vision's player uses only its own learned transition model.
"""
import random

try:
    import chess
except ImportError as exc:
    raise ImportError('Chess requires the optional dependency: pip install chess==1.11.2') from exc

TIERS = ('puzzles', 'greedy', 'depth1', 'depth2', 'depth3', 'depth4', 'depth5')
PUZZLES = (
    ('7k/5Q2/6K1/8/8/8/8/8 w - - 0 1', 'f7g7'),
    ('k7/2Q5/1K6/8/8/8/8/8 w - - 0 1', 'c7b7'),
)


def make_puzzle(seed):
    """Dealer-only generation and mate-in-one certification; no answer in the view."""
    rng = random.Random(seed)
    for _ in range(10000):
        squares = rng.sample(range(64), 3)
        board = chess.Board(None)
        for square, piece in zip(squares, (chess.Piece(chess.KING, True),
                                          chess.Piece(chess.QUEEN, True), chess.Piece(chess.KING, False))):
            board.set_piece_at(square, piece)
        board.turn = True
        if not board.is_valid() or board.is_game_over():
            continue
        mates = []
        for move in list(board.legal_moves):
            board.push(move)
            if board.is_checkmate():
                mates.append(move.uci())
            board.pop()
        if mates:
            return board.fen(), tuple(mates)
    raise RuntimeError('Unable to generate certified mate-in-one puzzle')


class ChessGame:
    def __init__(self, seed=0, tier='puzzles', fen=None):
        if tier not in TIERS:
            raise ValueError('Unknown chess tier')
        self.tier = tier
        self.rng = random.Random(seed)
        self._solution = None
        if fen is None and tier == 'puzzles':
            fen, self._solution = make_puzzle(seed)
        self._board = chess.Board(fen) if fen else chess.Board()
        if not self._board.is_valid():
            raise ValueError('Invalid chess position')
        self.player = self._board.turn
        self._history = []
        self._claimed_draw = False

    def observe(self):
        return {'fen': self._board.fen(), 'history': list(self._history),
                'check': self._board.is_check(), 'turn': 'white' if self._board.turn else 'black',
                'result': '1/2-1/2' if self._claimed_draw else self._board.result(claim_draw=False)}

    def legal_actions(self):
        if self._claimed_draw or self._board.is_game_over(claim_draw=False):
            return []
        moves = [m.uci() for m in self._board.legal_moves]
        if self._board.can_claim_draw():
            moves.append('claim_draw')
        return moves

    def step(self, action):
        if action not in self.legal_actions():
            raise ValueError('Illegal chess move')
        if action == 'claim_draw':
            self._claimed_draw = True
            self._history.append(action)
            return 0., True
        self._board.push_uci(action); self._history.append(action)
        done = self._board.is_game_over(claim_draw=False)
        outcome = self._board.outcome(claim_draw=False)
        reward = (1 if outcome.winner == self.player else -1) if outcome and outcome.winner is not None else 0
        return float(reward), done

    def won(self):
        if self._claimed_draw:
            return False
        out = self._board.outcome(claim_draw=False)
        return bool(out and out.winner == self.player)

    @staticmethod
    def _material(board, color):
        values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
        return sum(v * (len(board.pieces(p, color)) - len(board.pieces(p, not color))) for p, v in values.items())

    def opponent_action(self):
        legal = list(self._board.legal_moves)
        if not legal or self._claimed_draw or self._board.is_game_over(claim_draw=False):
            return None
        depth = int(self.tier[5:]) if self.tier.startswith('depth') else 1
        color = self._board.turn
        if self._board.can_claim_draw() and self._material(self._board, color) <= 0:
            return 'claim_draw'
        nodes = [0]

        def search(board, remaining, alpha, beta):
            nodes[0] += 1
            outcome = board.outcome(claim_draw=False)
            if outcome:
                return (10000 if outcome.winner == color else -10000) if outcome.winner is not None else 0
            if remaining == 0 or nodes[0] >= 20000:
                return self._material(board, color)
            maximize = board.turn == color
            value = float('-inf') if maximize else float('inf')
            for move in board.legal_moves:
                board.push(move)
                score = search(board, remaining - 1, alpha, beta)
                board.pop()
                value = max(value, score) if maximize else min(value, score)
                if maximize:
                    alpha = max(alpha, value)
                else:
                    beta = min(beta, value)
                if beta <= alpha:
                    break
            return value

        scores = []
        for move in legal:
            self._board.push(move)
            score = search(self._board, depth - 1, float('-inf'), float('inf'))
            self._board.pop()
            scores.append((score, self.rng.random(), move.uci()))
        return max(scores)[2]
