"""Spider Solitaire rules (1, 2, and 4 suits) and JSON-only public observations.

Cards are integers 0..51 (suit = card // 13, rank = card % 13 + 1), matching
sim/solitaire.py. Spider uses 104 cards (two decks):
  - 1 suit: 8 copies of Spades (0..12)
  - 2 suits: 4 copies of Spades and Hearts (0..25)
  - 4 suits: 2 copies of all four suits (0..51)

The private engine belongs in the isolated referee process. All action indices
refer only to public column positions and visible run lengths. Never pass a
SpiderGame instance, private seed, hidden cards, or dealer certificate to a
learner.
"""
import random

TIERS = ('suit1_certified', 'suit1_random', 'suit2_random', 'suit4_random')
SUITS_FOR_TIER = {
    'suit1_certified': 1,
    'suit1_random': 1,
    'suit2_random': 2,
    'suit4_random': 4,
}
COLUMN_SIZES = (6, 6, 6, 6, 5, 5, 5, 5, 5, 5)
STOCK_SIZE = 50
TOTAL_CARDS = 104
TARGET_RUNS = 8


def rank(card):
    return card % 13 + 1


def suit(card):
    return card // 13


def expected_deck(suit_count):
    if suit_count == 1:
        return [r for r in range(13) for _ in range(8)]
    if suit_count == 2:
        return [s * 13 + r for s in range(2) for r in range(13) for _ in range(4)]
    if suit_count == 4:
        return [s * 13 + r for s in range(4) for r in range(13) for _ in range(2)]
    raise ValueError('Spider suit_count must be 1, 2, or 4')


def is_same_suit_run(cards):
    if not cards:
        return False
    return all(
        rank(a) == rank(b) + 1 and suit(a) == suit(b)
        for a, b in zip(cards, cards[1:])
    )


def _is_complete_run(cards):
    return (
        len(cards) == 13
        and rank(cards[0]) == 13
        and rank(cards[-1]) == 1
        and is_same_suit_run(cards)
    )


def build_deal(seed, suit_count=1, certified=False):
    rng = random.Random(seed)
    if not certified:
        deck = expected_deck(suit_count)
        rng.shuffle(deck)
        columns = [[deck.pop() for _ in range(n)] for n in COLUMN_SIZES]
        return {'columns': columns, 'stock': deck, 'suit_count': suit_count, 'certificate': None}
    if suit_count != 1:
        raise ValueError('Constructive certified Spider deals are defined only for 1-suit mode')

    # Choose 2 helper columns from the six 5-card columns and shuffle the 8 main columns.
    five_cols = [4, 5, 6, 7, 8, 9]
    rng.shuffle(five_cols)
    h1, h2 = five_cols[0], five_cols[1]
    mains = [c for c in range(10) if c not in (h1, h2)]
    rng.shuffle(mains)

    # 36 hidden cards across the 8 main columns: 6 copies each of ranks 6..1 (values 5..0),
    # interleaved layer-by-layer across mains so every column's hidden stack descends cleanly
    # and blind-order non-peeking play does not hinge on guessing one of 8 identical columns.
    hidden_pool = [v for v in (5, 4, 3, 2, 1, 0) for _ in range(6)]
    hidden_top_down = {c: [] for c in mains}
    pos = 0
    for layer in range(5):
        for c in mains:
            if layer < COLUMN_SIZES[c] - 1:
                hidden_top_down[c].append(hidden_pool[pos])
                pos += 1
    columns = [None] * 10
    for c in mains:
        # Bottom-to-top in column: hidden_top_down[c][::-1] hidden, then King (12) face-up.
        columns[c] = hidden_top_down[c][::-1] + [12]
    # Helper columns: 4 hidden + 1 face-up each.
    columns[h1] = [6, 6, 6, 6, 6]
    columns[h2] = [6, 6, 6, 0, 5]

    # 5 stock deal rounds of 10 cards (deal pops from end of stock in column order 0..9).
    deal_seq = []
    main_stock_vals = (11, 10, 9, 8, 7)
    h1_stock_vals = (5, 4, 3, 2, 1)
    h2_stock_vals = (4, 3, 2, 1, 0)
    for r in range(5):
        for c in range(10):
            if c == h1:
                deal_seq.append(h1_stock_vals[r])
            elif c == h2:
                deal_seq.append(h2_stock_vals[r])
            else:
                deal_seq.append(main_stock_vals[r])
    stock = deal_seq[::-1]

    # Build the exact private winning certificate by tracing the constructive plan.
    witness = [['deal']] * 5
    witness.append(['move', h1, 6, mains[0]])
    for k in range(1, 5):
        witness.append(['move', h1, 1, mains[k]])
    witness.append(['move', h2, 6, mains[1]])
    witness.append(['move', h2, 1, mains[0]])
    for k in range(5, 8):
        witness.append(['move', h2, 1, mains[k]])

    # Track where runs 2..7 live and which rank value (5..0) each needs next.
    run_col = {k: mains[k] for k in range(2, 8)}
    need = {k: 5 for k in range(2, 8)}
    empty_cols = [h1, h2]
    run_len = {k: 7 for k in range(2, 8)}  # K..6 (7 cards) on each of mains[2..7]
    stacks = {c: list(hidden_top_down[c]) for c in mains}
    exposed = {mains[0], mains[1]}
    while any(stacks[c] for c in mains):
        moved = False
        for c in sorted(exposed, key=lambda col: (stacks[col][0] if stacks[col] else -1, -len(stacks[col])), reverse=True):
            if not stacks[c]:
                continue
            card_val = stacks[c][0]
            target_k = next((k for k in range(2, 8) if need[k] == card_val), None)
            if target_k is not None:
                witness.append(['move', c, 1, run_col[target_k]])
                stacks[c].pop(0)
                if not stacks[c]:
                    exposed.remove(c)
                    empty_cols.append(c)
                need[target_k] -= 1
                run_len[target_k] += 1
                if need[target_k] < 0:
                    empty_cols.append(run_col[target_k])
                    run_col[target_k] = None
                moved = True
                break
        if moved:
            continue
        next_k = next(k for k in range(2, 8) if mains[k] not in exposed and stacks[mains[k]])
        src = mains[next_k]
        dst = empty_cols.pop(0)
        witness.append(['move', src, run_len[next_k], dst])
        run_col[next_k] = dst
        exposed.add(src)

    return {'columns': columns, 'stock': stock, 'suit_count': 1, 'certificate': witness}


class SpiderGame:
    """Referee-only Spider Solitaire state. Never pass this object to a learner."""

    def __init__(self, seed=0, tier=TIERS[0], deal=None):
        if tier not in TIERS:
            raise ValueError('Unknown spider tier')
        self.tier = tier
        self.suit_count = SUITS_FOR_TIER[tier]
        raw = deal
        if raw is None:
            raw = build_deal(seed, suit_count=self.suit_count, certified=(tier == 'suit1_certified'))
        if raw.get('suit_count', self.suit_count) != self.suit_count:
            raise ValueError('Deal suit_count does not match tier')
        columns = raw['columns']
        stock = list(raw['stock'])
        cards = [c for col in columns for c in col] + stock
        if (
            len(columns) != 10
            or tuple(len(c) for c in columns) != COLUMN_SIZES
            or len(stock) != STOCK_SIZE
            or sorted(cards) != sorted(expected_deck(self.suit_count))
        ):
            raise ValueError('Deal must match standard 104-card Spider layout for suit_count')
        self._hidden = [list(c[:-1]) for c in columns]
        self._tableau = [[c[-1]] for c in columns]
        self._stock = stock
        self._completed_runs = 0
        self._completed_suits = []
        self._certificate = raw.get('certificate')

    def observe(self):
        return {
            'tableau': [list(c) for c in self._tableau],
            'face_down_counts': [len(c) for c in self._hidden],
            'stock_deals_left': len(self._stock) // 10,
            'stock_count': len(self._stock),
            'completed_runs': self._completed_runs,
            'completed_suits': list(self._completed_suits),
            'suit_count': self.suit_count,
            'won': self.won,
        }

    @property
    def won(self):
        return self._completed_runs == TARGET_RUNS

    def _can_deal(self):
        if len(self._stock) < 10:
            return False
        if all(self._tableau):
            return True
        # Standard rule requires all 10 columns non-empty, except when fewer than
        # 10 cards remain on the tableau in total (making 10 non-empty columns impossible).
        total_on_board = sum(len(c) for c in self._tableau) + sum(len(h) for h in self._hidden)
        return total_on_board < 10

    def _accept(self, card, destination):
        col = self._tableau[destination]
        return (not col) or (rank(col[-1]) == rank(card) + 1)

    def legal_actions(self):
        actions = []
        if self.won:
            return actions
        if self._can_deal():
            actions.append(['deal'])
        for i, col in enumerate(self._tableau):
            if not col:
                continue
            # Only a same-suit descending suffix can move as a unit.
            max_run = 1
            while (
                max_run < len(col)
                and rank(col[-max_run - 1]) == rank(col[-max_run]) + 1
                and suit(col[-max_run - 1]) == suit(col[-max_run])
            ):
                max_run += 1
            for n in range(1, max_run + 1):
                lead = col[-n]
                for j in range(10):
                    if i != j and self._accept(lead, j):
                        actions.append(['move', i, n, j])
        return actions

    def _reveal(self, i):
        if not self._tableau[i] and self._hidden[i]:
            self._tableau[i].append(self._hidden[i].pop())
            return 1
        return 0

    def _collect_completed(self, i):
        completed = 0
        reveals = 0
        while len(self._tableau[i]) >= 13 and _is_complete_run(self._tableau[i][-13:]):
            s = suit(self._tableau[i][-1])
            del self._tableau[i][-13:]
            self._completed_runs += 1
            self._completed_suits.append(s)
            completed += 1
            reveals += self._reveal(i)
        return completed, reveals

    def step(self, action):
        if action not in self.legal_actions():
            raise ValueError('Illegal move')
        completed = 0
        reveals = 0
        if action[0] == 'deal':
            for i in range(10):
                self._tableau[i].append(self._stock.pop())
                c, r = self._collect_completed(i)
                completed += c
                reveals += r
        else:
            _, i, n, j = action
            self._tableau[j].extend(self._tableau[i][-n:])
            del self._tableau[i][-n:]
            reveals += self._reveal(i)
            c, r = self._collect_completed(j)
            completed += c
            reveals += r
        reward = 1.0 * completed + 0.1 * reveals - 0.001 + (10.0 if self.won else 0.0)
        return float(reward), self.won


def validate_certificate(deal):
    suit_count = deal.get('suit_count', 1)
    tier = 'suit1_certified' if suit_count == 1 else f'suit{suit_count}_random'
    witness = deal.get('certificate')
    if not witness:
        return False
    try:
        game = SpiderGame(tier=tier, deal=deal)
        for action in witness:
            game.step(action)
    except ValueError:
        return False
    return game.won
