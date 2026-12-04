"""Klondike rules and JSON-only public observations, never a player-side solver.

Cards are integers 0..51 (suit //13, rank %13+1). The private engine belongs in
the isolated referee process. All action indices refer only to public positions.
Constructive deals have a private legal winning certificate, but are an EASY
baseline family, not evidence of mastery of hard known-solvable deals.
"""
import random

TIERS = ('draw1_certified', 'draw1_random', 'draw3_random', 'draw3_cap2', 'draw3_cap0')


def rank(card):
    return card % 13 + 1


def suit(card):
    return card // 13


def color(card):
    return suit(card) % 2


def build_deal(seed, certified=False):
    rng = random.Random(seed)
    if not certified:
        deck = list(range(52)); rng.shuffle(deck)
        columns = []
        for n in range(1, 8):
            columns.append([deck.pop() for _ in range(n)])
        return {'columns': columns, 'stock': deck, 'certificate': None}
    suits = list(range(4)); rng.shuffle(suits)
    ordered = [s * 13 + r for r in range(13) for s in suits]
    columns, witness, pos = [], [], 0
    # Each column can be uncovered in legal ascending foundation order.
    for c in range(7):
        cards = ordered[pos:pos + c + 1]; pos += c + 1
        columns.append(cards[::-1])
        witness.extend([['foundation', 'tableau', c]] * len(cards))
    stock = ordered[pos:][::-1]
    for _ in stock:
        witness.extend([['draw'], ['foundation', 'waste', 0]])
    return {'columns': columns, 'stock': stock, 'certificate': witness}


class SolitaireGame:
    """Referee-only state. Never pass this object or a bound method to the learner."""
    def __init__(self, seed=0, tier=TIERS[0], deal=None):
        if tier not in TIERS:
            raise ValueError('Unknown solitaire tier')
        self.tier = tier
        raw = deal or build_deal(seed, tier == TIERS[0])
        columns = raw['columns']
        cards = [c for col in columns for c in col] + list(raw['stock'])
        if len(columns) != 7 or sorted(cards) != list(range(52)) or any(not c for c in columns):
            raise ValueError('Deal must contain each card exactly once in seven nonempty columns and stock')
        self._hidden = [list(c[:-1]) for c in columns]
        self._tableau = [[c[-1]] for c in columns]
        self._stock = list(raw['stock'])
        self._waste = []
        self._foundation = [0] * 4
        self.recycles = 0
        self._certificate = raw.get('certificate')
        self.draw_count = 1 if tier.startswith('draw1') else 3
        self.recycle_limit = 2 if tier == 'draw3_cap2' else (0 if tier == 'draw3_cap0' else None)

    def observe(self):
        return {'tableau': [list(c) for c in self._tableau],
                'face_down_counts': [len(c) for c in self._hidden],
                'stock_count': len(self._stock),
                'waste_top': self._waste[-1] if self._waste else None,
                'waste_count': len(self._waste), 'foundation': list(self._foundation),
                'draw_count': self.draw_count, 'recycles': self.recycles,
                'recycle_limit': self.recycle_limit, 'won': self.won}

    @property
    def won(self):
        return sum(self._foundation) == 52

    def _accept(self, card, destination):
        col = self._tableau[destination]
        return (rank(card) == 13) if not col else (rank(col[-1]) == rank(card) + 1 and color(col[-1]) != color(card))

    def legal_actions(self):
        actions = []
        if self.won:
            return actions
        if self._stock:
            actions.append(['draw'])
        elif self._waste and (self.recycle_limit is None or self.recycles < self.recycle_limit):
            actions.append(['recycle'])
        sources = [('tableau', i, col[-1]) for i, col in enumerate(self._tableau) if col]
        if self._waste:
            sources.append(('waste', 0, self._waste[-1]))
        for src, i, card in sources:
            if self._foundation[suit(card)] + 1 == rank(card):
                actions.append(['foundation', src, i])
            if src == 'waste':
                for j in range(7):
                    if self._accept(card, j):
                        actions.append(['move', src, i, 1, j])
        for i, col in enumerate(self._tableau):
            for n in range(1, len(col) + 1):
                run = col[-n:]
                if any(rank(a) != rank(b) + 1 or color(a) == color(b) for a, b in zip(run, run[1:])):
                    continue
                for j in range(7):
                    if i != j and self._accept(run[0], j):
                        actions.append(['move', 'tableau', i, n, j])
        # Foundation withdrawals are legal; never forbid clever reversals.
        for s, top in enumerate(self._foundation):
            if top:
                card = s * 13 + top - 1
                for j in range(7):
                    if self._accept(card, j):
                        actions.append(['withdraw', s, j])
        return actions

    def _reveal(self, i):
        if not self._tableau[i] and self._hidden[i]:
            self._tableau[i].append(self._hidden[i].pop())
            return 1
        return 0

    def step(self, action):
        if action not in self.legal_actions():
            raise ValueError('Illegal move')
        before = sum(self._foundation)
        reveals = 0
        if action[0] == 'draw':
            for _ in range(min(self.draw_count, len(self._stock))):
                self._waste.append(self._stock.pop())
        elif action[0] == 'recycle':
            self._stock = self._waste[::-1]; self._waste = []; self.recycles += 1
        elif action[0] == 'foundation':
            _, src, i = action
            card = self._waste.pop() if src == 'waste' else self._tableau[i].pop()
            self._foundation[suit(card)] += 1
            if src == 'tableau':
                reveals = self._reveal(i)
        elif action[0] == 'withdraw':
            _, s, j = action
            self._tableau[j].append(s * 13 + self._foundation[s] - 1)
            self._foundation[s] -= 1
        else:
            _, src, i, n, j = action
            if src == 'waste':
                self._tableau[j].append(self._waste.pop())
            else:
                self._tableau[j].extend(self._tableau[i][-n:]); del self._tableau[i][-n:]
                reveals = self._reveal(i)
        reward = .1 * (sum(self._foundation) - before) + .1 * reveals - .001 + (10 if self.won else 0)
        return float(reward), self.won


def validate_certificate(deal):
    game = SolitaireGame(deal=deal)
    witness = deal.get('certificate')
    if not witness:
        return False
    try:
        for action in witness:
            game.step(action)
    except ValueError:
        return False
    return game.won
