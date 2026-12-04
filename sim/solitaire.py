"""Klondike rules and JSON-only public observations, never a player-side solver.

Cards are integers 0..51 (suit //13, rank %13+1). The private engine belongs in
the isolated referee process. All action indices refer only to public positions.
Constructive deals have a private legal winning certificate, but are an EASY
baseline family, not evidence of mastery of hard known-solvable deals.
"""
import random

TIERS = ('draw1_certified', 'draw1_hard_certified', 'draw1_random', 'draw3_random', 'draw3_cap2', 'draw3_cap0')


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
        raw = deal
        if raw is None:
            if tier == 'draw1_certified':
                raw = build_deal(seed, True)
            elif tier == 'draw1_hard_certified':
                raw = build_hard_certified_deal(seed)
            else:
                raw = build_deal(seed, False)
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


def _score_solver_action(game, action):
    """Heuristic priority ONLY for offline dealer certification (never given to learner)."""
    op = action[0]
    if op == 'foundation':
        return (5, 0)
    if op == 'move':
        _, src, i, n, j = action
        reveals = 1 if (src == 'tableau' and n == len(game._tableau[i]) and game._hidden[i]) else 0
        # Prefer moves that reveal hidden cards or empty a column for a King over shuffling splits.
        return (4 if reveals else (3 if src == 'waste' else 1), n)
    if op == 'draw':
        return (2, 0)
    if op == 'recycle':
        return (0, 0)
    return (-1, 0)  # foundation withdrawal last resort


def _find_winning_certificate(deal, max_nodes=600, min_tableau_moves=4):
    """Dealer-only bounded DFS finding a verified winning action trace for a random deal."""
    g0 = SolitaireGame(deal=deal, tier='draw1_random')
    seen = set()
    nodes = [0]

    def dfs(game, path, tab_moves):
        if game.won:
            return list(path) if tab_moves >= min_tableau_moves else None
        if nodes[0] >= max_nodes or len(path) >= 220:
            return None
        state_fp = (
            tuple(tuple(c) for c in game._hidden),
            tuple(tuple(c) for c in game._tableau),
            tuple(game._stock),
            tuple(game._waste),
            tuple(game._foundation),
        )
        if state_fp in seen:
            return None
        seen.add(state_fp)
        nodes[0] += 1
        legal = [a for a in game.legal_actions() if a[0] != 'withdraw']
        # Always promote Aces/2s to foundation deterministically without branching.
        for a in legal:
            if a[0] == 'foundation':
                _, src, i = a
                card = game._waste[-1] if src == 'waste' else game._tableau[i][-1]
                if rank(card) <= 2:
                    legal = [a]
                    break
        if len(legal) > 1:
            # Prune non-revealing partial tableau splits that just ping-pong sequences.
            pruned = []
            for a in legal:
                if a[0] == 'move' and a[1] == 'tableau':
                    _, _, i, n, j = a
                    if n < len(game._tableau[i]):
                        continue
                    if not game._hidden[i] and not game._tableau[j]:
                        continue  # don't shuttle a lone King between empty columns
                pruned.append(a)
            legal = pruned or legal
            legal.sort(key=lambda a: _score_solver_action(game, a), reverse=True)
        for act in legal[:5]:
            nxt = SolitaireGame.__new__(SolitaireGame)
            nxt.tier = game.tier
            nxt._hidden = [list(c) for c in game._hidden]
            nxt._tableau = [list(c) for c in game._tableau]
            nxt._stock = list(game._stock)
            nxt._waste = list(game._waste)
            nxt._foundation = list(game._foundation)
            nxt.recycles = game.recycles
            nxt._certificate = None
            nxt.draw_count = game.draw_count
            nxt.recycle_limit = game.recycle_limit
            nxt.step(act)
            res = dfs(nxt, path + [act], tab_moves + int(act[0] == 'move'))
            if res is not None:
                return res
        return None

    return dfs(g0, [], 0)


def build_hard_certified_deal(seed, max_attempts=64, max_nodes=600, min_tableau_moves=4):
    """Build a diverse shuffled Klondike deal paired with a private dealer winning certificate."""
    for offset in range(max_attempts):
        candidate = build_deal(int(seed) * 131 + offset, certified=False)
        witness = _find_winning_certificate(
            candidate, max_nodes=max_nodes, min_tableau_moves=min_tableau_moves
        )
        if witness is not None:
            candidate['certificate'] = witness
            if validate_certificate(candidate):
                return candidate
    raise RuntimeError(f'Unable to certify hard deal near seed {seed}')
