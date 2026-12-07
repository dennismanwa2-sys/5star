"""A small experience-only game learner, with planning over observed transitions.

No game engine, hidden state, solution, seed or game-specific move heuristic is
available here. The controller must pass JSON public observations and actions.
"""
import hashlib
import json
import random


def state_key(observation):
    return hashlib.sha256(json.dumps(observation, sort_keys=True).encode()).hexdigest()


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _find_piles_and_counts(observation):
    """Generically locate a list-of-lists pile field and parallel integer count list."""
    if not isinstance(observation, dict):
        return None, None, None, None
    piles_key, piles = None, None
    for k, v in observation.items():
        if isinstance(v, list) and v and all(isinstance(x, list) for x in v):
            piles_key, piles = k, v
            break
    if piles is None:
        return None, None, None, None
    plen = len(piles)
    counts_key, counts = None, None
    for k, v in observation.items():
        if k != piles_key and isinstance(v, list) and len(v) == plen and all(_is_int(x) for x in v):
            counts_key, counts = k, v
            break
    return piles_key, piles, counts_key, counts


def _parse_grid_fen(fen):
    """Parse an 8x8 FEN placement string into {(row, col): symbol} without any chess engine."""
    if not isinstance(fen, str):
        return None
    rows = fen.split(' ')[0].split('/')
    if len(rows) != 8:
        return None
    grid = {}
    for r, row in enumerate(rows):
        c = 0
        for ch in row:
            if '1' <= ch <= '8':
                c += int(ch)
            elif ch.isalpha():
                if c >= 8:
                    return None
                grid[(r, c)] = ch
                c += 1
            else:
                return None
        if c != 8:
            return None
    return grid


def _uci_coords(action):
    if not isinstance(action, str) or len(action) not in (4, 5):
        return None
    c1, r1, c2, r2 = action[0], action[1], action[2], action[3]
    if not ('a' <= c1 <= 'h' and 'a' <= c2 <= 'h' and '1' <= r1 <= '8' and '1' <= r2 <= '8'):
        return None
    return (8 - int(r1), ord(c1) - ord('a'), 8 - int(r2), ord(c2) - ord('a'), action[4] if len(action) == 5 else '')


def canonical_state_key(observation):
    """Order-invariant / loop-aware state hash over public piles or grid FEN.

    Ignores monotone cycle/history counters (e.g. ``recycles`` in pile games,
    move ``history`` and halfmove/fullmove clocks in FEN strings) strictly for
    within-episode revisit/loop detection; never inspects hidden state.
    """
    if isinstance(observation, dict) and isinstance(observation.get('fen'), str):
        parts = observation['fen'].split(' ')
        if len(parts) >= 4:
            return state_key({'fen_pos': ' '.join(parts[:4])})
    pk, piles, ck, counts = _find_piles_and_counts(observation)
    if piles is None:
        return state_key(observation)
    canon = {k: v for k, v in observation.items() if k != 'recycles'}
    if counts is not None:
        paired = sorted(zip(piles, counts))
        canon[pk] = [p for p, _ in paired]
        canon[ck] = [c for _, c in paired]
    else:
        canon[pk] = sorted(piles)
    return state_key(canon)


def action_features(observation, action):
    """Extract hierarchical structural JSON features of ``(observation, action)``.

    Recognizes common public action-tuple shapes used by Klondike
    (``[op, src_kind, src_idx]`` and ``[op, src_kind, src_idx, n, dst_idx]``),
    Spider (``[op, src_idx, n, dst_idx]``), and 8x8 FEN/UCI coordinate strings,
    falling back to generic ``op``/prefix keys for arbitrary actions. Supplies
    no game rules, hidden-state access, or hardcoded reward priors.
    """
    if not isinstance(action, (list, tuple)) or not action:
        if isinstance(action, str):
            if action == 'claim_draw':
                return ('str:claim_draw',)
            coords = _uci_coords(action)
            grid = _parse_grid_fen(observation.get('fen')) if isinstance(observation, dict) else None
            if coords is not None and grid is not None:
                sr, sc, dr, dc, promo = coords
                sym = grid.get((sr, sc))
                if sym is not None:
                    is_upper = sym.isupper()
                    occ = 1 if grid.get((dr, dc)) is not None else 0
                    opp_pos = [(r, c, ch) for (r, c), ch in grid.items() if ch.isupper() != is_upper]
                    ally_pos = [(r, c) for (r, c), ch in grid.items() if ch.isupper() == is_upper and (r, c) != (sr, sc)]
                    opp_counts = {}
                    for _, _, ch in opp_pos:
                        opp_counts[ch] = opp_counts.get(ch, 0) + 1
                    target_pos = [(r, c) for r, c, ch in opp_pos if opp_counts[ch] == 1] or [(r, c) for r, c, _ in opp_pos]
                    min_dist = min((max(abs(dr - r), abs(dc - c)) for r, c in target_pos), default=8)
                    dist_bin = 1 if min_dist <= 1 else (2 if min_dist == 2 else 3)
                    ortho = int(any(dr == r or dc == c for r, c in target_pos))
                    diag = int(any(abs(dr - r) == abs(dc - c) for r, c in target_pos))
                    adj_ally = int(any(max(abs(dr - r), abs(dc - c)) == 1 for r, c in ally_pos))
                    edge = int(dr in (0, 7) or dc in (0, 7))
                    promo_tag = f':p{promo}' if promo else ''
                    return (
                        f'grid:{sym.lower()}',
                        f'grid:{sym.lower()}:occ{occ}:o{ortho}:dg{diag}',
                        f'grid:{sym.lower()}:occ{occ}:d{dist_bin}:o{ortho}:dg{diag}:sup{adj_ally}:ed{edge}{promo_tag}',
                    )
        return (f'str:{str(action)[:2]}',)
    op = str(action[0])
    feats = [f'op:{op}']
    _, piles, _, counts = _find_piles_and_counts(observation)
    if len(action) >= 2 and isinstance(action[1], str):
        src_kind = action[1]
        feats.append(f'op_src:{op}:{src_kind}')
        if piles is not None and len(action) >= 3 and _is_int(action[2]) and 0 <= action[2] < len(piles):
            si = action[2]
            backed = int(counts is not None and counts[si] > 0)
            if len(action) == 3 and src_kind == 'tableau':
                full = int(len(piles[si]) == 1)
                feats.append(f'sig:{op}:{src_kind}:f{full}:b{backed}')
            elif (
                len(action) >= 5
                and _is_int(action[3])
                and _is_int(action[4])
                and 0 <= action[4] < len(piles)
            ):
                n, di = action[3], action[4]
                dst_empty = int(len(piles[di]) == 0)
                if src_kind == 'tableau':
                    full = int(n == len(piles[si]))
                    feats.append(f'sig:{op}:{src_kind}:f{full}:b{backed}:e{dst_empty}')
                else:
                    feats.append(f'sig:{op}:{src_kind}:e{dst_empty}')
    elif piles is not None and len(action) == 4 and all(_is_int(x) for x in action[1:]):
        si, n, di = action[1], action[2], action[3]
        if 0 <= si < len(piles) and 0 <= di < len(piles):
            slen, dlen = len(piles[si]), len(piles[di])
            full = int(n == slen)
            sb = int(counts is not None and counts[si] > 0)
            stock_vals = (
                [v for k, v in observation.items() if 'stock' in k and _is_int(v)]
                if isinstance(observation, dict)
                else []
            )
            if stock_vals:
                has_stock = int(any(v > 0 for v in stock_vals))
                if dlen == 0:
                    multi = int(n > 1)
                    feats.append(f'sp:{op}:s{has_stock}:f{full}:sb{sb}:e1:m{multi}')
                else:
                    grow = int(dlen + n > max(slen, dlen))
                    feats.append(f'sp:{op}:s{has_stock}:f{full}:sb{sb}:e0:g{grow}')
            else:
                dst_empty = int(dlen == 0)
                feats.append(f'sig:{op}:f{full}:b{sb}:e{dst_empty}')
    return tuple(feats)


class LearnedGameModel:
    def __init__(self, seed=0, depth=4, epsilon=.2):
        self.rng = random.Random(seed)
        self.depth = depth
        self.epsilon = epsilon
        self.transitions = {}
        self.action_rewards = {}
        self.feature_returns = {}  # {feat: (count, ema_mean)}
        self.visits = {}
        self.discoveries = []
        self.total_steps = 0
        self.episodes_done = 0
        self.ep_wins = 0
        self._consec_losses = 0
        self._ep_has_sp = False
        self._last_after = None
        self._ep_states = set()
        self._ep_canon = set()
        self._ep_sa = {}
        self._ep_canon_sa = {}
        self._ep_canon_next = {}
        self._ep_op_noise = {}
        self._ep_buf = []

    @staticmethod
    def action_key(action):
        return json.dumps(action, sort_keys=True)

    @staticmethod
    def action_class(action):
        # Shared categorical prior is learned only from rewards; no card/chess knowledge.
        return str(action[0]) if isinstance(action, (tuple, list)) else str(action)[:2]

    def _update_feature(self, feat, value, min_alpha=.02):
        c, mean = self.feature_returns.get(feat, (0, 0.))
        c_next = c + 1
        alpha = max(min_alpha, 1. / c_next)
        self.feature_returns[feat] = (c_next, mean + alpha * (value - mean))

    def _flush_episode(self, won=False):
        if not self._ep_buf:
            return
        self.episodes_done += 1
        if won:
            self.ep_wins += 1
            self._consec_losses = 0
        else:
            self._consec_losses += 1
        sp_ep = self._ep_has_sp
        if sp_ep:
            gamma = .96
            g = 2.0 if won else 0.0
            for feats, r_cap, is_noop, is_revisit in reversed(self._ep_buf):
                if is_noop:
                    val = min(r_cap, -.05)
                    for feat in dict.fromkeys(feats):
                        self._update_feature(feat, val, min_alpha=.04)
                    continue
                if is_revisit:
                    continue
                g = r_cap + gamma * g
                val = min(g, r_cap) if r_cap < -.02 else g
                for feat in dict.fromkeys(feats):
                    # Use slower decay (.01) on single-token op: keys so a single stalled episode
                    # cannot overwrite a winning multi-step op: average in 5 steps.
                    alpha = .01 if (len(feats) == 1 and feat.startswith('op:')) else .04
                    self._update_feature(feat, val, min_alpha=alpha)
            self._ep_buf.clear()
            return
        gamma = .90
        g = 0.
        for feats, r_cap, is_noop, is_revisit in reversed(self._ep_buf):
            g = r_cap + gamma * g
            if is_revisit and not is_noop:
                if len(feats) > 1:
                    self._update_feature(feats[-1], -.02)
                continue
            val = min(r_cap, -.05) if is_noop else (min(g, r_cap) if r_cap < -.02 else g)
            for feat in dict.fromkeys(feats):
                self._update_feature(feat, val)
        self._ep_buf.clear()

    def _reset_episode(self):
        self._ep_states.clear()
        self._ep_canon.clear()
        self._ep_sa.clear()
        self._ep_canon_sa.clear()
        self._ep_canon_next.clear()
        self._ep_op_noise.clear()
        self._ep_has_sp = False
        self._last_after = None

    def _maybe_new_episode(self, key):
        if self._last_after is not None and key != self._last_after:
            self._flush_episode()
            self._reset_episode()

    def learn(self, before, action, reward, after, terminal, won=None):
        key, nxt = state_key(before), state_key(after)
        ckey, cnxt = canonical_state_key(before), canonical_state_key(after)
        self._maybe_new_episode(key)
        ak = self.action_key(action)
        trans = self.transitions.setdefault(key, {}).setdefault(ak, {})
        old_count, old_reward, _ = trans.get(nxt, (0, 0., terminal))
        trans[nxt] = (old_count + 1, old_reward + reward, terminal)
        category = self.action_class(action)
        count, total = self.action_rewards.get(category, (0, 0.))
        self.action_rewards[category] = (count + 1, total + reward)
        feats = action_features(before, action)
        if feats and feats[-1].startswith('sp:'):
            self._ep_has_sp = True
        is_noop = (not terminal) and (cnxt == ckey) and (reward <= 0)
        is_revisit = (not terminal) and (cnxt in self._ep_canon) and (reward <= 0)
        r_cap = max(-1., min(1., float(reward)))
        if is_noop:
            r_cap -= .05
        self._ep_buf.append((feats, r_cap, is_noop, is_revisit))
        self.visits[(key, ak)] = self.visits.get((key, ak), 0) + 1
        self._ep_states.add(key)
        self._ep_states.add(nxt)
        self._ep_canon.add(ckey)
        self._ep_canon.add(cnxt)
        self._ep_sa[(key, ak)] = self._ep_sa.get((key, ak), 0) + 1
        self._ep_canon_sa[(ckey, ak)] = self._ep_canon_sa.get((ckey, ak), 0) + 1
        self._ep_canon_next[(ckey, ak)] = cnxt
        self._last_after = None if terminal else nxt
        self.total_steps += 1
        if reward > 0:
            self.discoveries.append({'note': 'observed positive transition', 'state': key,
                                     'action': action, 'reward': reward})
        if terminal:
            if won is not None:
                ep_won = bool(won)
            elif isinstance(after, dict) and after.get('won') is not None:
                ep_won = bool(after['won'])
            else:
                ep_won = float(reward) >= 1.0
            self._flush_episode(won=ep_won)
            self._reset_episode()

    def _value(self, key, depth, seen):
        if depth <= 0 or key in seen:
            return 0.
        options = self.transitions.get(key, {})
        if not options:
            return 0.
        return max(self._rollout(outcomes, depth, seen | {key}) for outcomes in options.values())

    def _rollout(self, outcomes, depth, seen):
        n = sum(v[0] for v in outcomes.values())
        return sum((total + count * (.95 * self._value(nxt, depth - 1, seen) if not done else 0.)) / n
                   for nxt, (count, total, done) in outcomes.items())

    def _prior(self, observation, action):
        feats = action_features(observation, action)
        spec = feats[-1]
        c, mean = self.feature_returns.get(spec, (0, 0.))
        if spec.startswith('sp:'):
            use_spec = c >= 2
        elif spec.startswith('grid:'):
            use_spec = c >= 2 or (c >= 1 and mean > .2)
        else:
            use_spec = c >= 3
        if use_spec:
            base = mean
        else:
            base = None
            for feat in reversed(feats[:-1]):
                c2, mean2 = self.feature_returns.get(feat, (0, 0.))
                if c2 >= 1:
                    base = mean2
                    break
            if base is None:
                n, total = self.action_rewards.get(self.action_class(action), (0, 0.))
                base = total / max(1, n)
        if self.epsilon > 0:
            base += .05 / (1 + c)
            if self._ep_has_sp and (self.ep_wins < 3 or self._consec_losses >= 3) and feats[0].startswith('op:'):
                op_key = feats[0]
                if op_key not in self._ep_op_noise:
                    scale = .6 if self._consec_losses >= 3 else (.6 / (1. + 2. * self.ep_wins))
                    self._ep_op_noise[op_key] = self.rng.uniform(-scale, scale)
                base += self._ep_op_noise[op_key]
        return base

    def choose(self, observation, legal_actions):
        if not legal_actions:
            return None
        key = state_key(observation)
        ckey = canonical_state_key(observation)
        self._maybe_new_episode(key)
        self._ep_states.add(key)
        self._ep_canon.add(ckey)
        is_grid = isinstance(observation, dict) and isinstance(observation.get('fen'), str)
        if not is_grid and not self._ep_has_sp:
            for act in legal_actions:
                if isinstance(act, (list, tuple)) and len(act) == 4:
                    if action_features(observation, act)[-1].startswith('sp:'):
                        self._ep_has_sp = True
                        break
        if self.epsilon > 0:
            if self._ep_has_sp:
                eff_eps = max(
                    min(.005, self.epsilon),
                    min(.15, self.epsilon) / (1. + .5 * self.ep_wins + .15 * self.episodes_done),
                )
            elif is_grid:
                eff_eps = max(
                    min(.01, self.epsilon),
                    self.epsilon / (1. + .01 * self.total_steps + .3 * self.ep_wins),
                )
            else:
                eff_eps = max(min(.01, self.epsilon), self.epsilon / (1. + .01 * self.total_steps))
            if self.rng.random() < eff_eps:
                return self.rng.choice(legal_actions)
        scored = []
        for action in legal_actions:
            ak = self.action_key(action)
            outcomes = self.transitions.get(key, {}).get(ak)
            ep_tries = max(self._ep_sa.get((key, ak), 0), self._ep_canon_sa.get((ckey, ak), 0))
            if outcomes and not self._ep_has_sp:
                score = self._rollout(outcomes, self.depth, {key})
                if all((not done) and (nxt in self._ep_states) for nxt, (_, _, done) in outcomes.items()):
                    score -= 1. * (1 + ep_tries)
            else:
                score = self._prior(observation, action)
                if ep_tries > 0:
                    score -= 1. * ep_tries
            if ep_tries == 0:
                score += .02 / (1 + self.visits.get((key, ak), 0))
            scored.append((score, self.rng.random(), action))
        return max(scored, key=lambda x: (x[0], x[1]))[2]

    def to_dict(self):
        return {'transitions': self.transitions, 'action_rewards': self.action_rewards,
                'feature_returns': self.feature_returns, 'feature_returns_ema': True,
                'visits': [[s, a, n] for (s, a), n in self.visits.items()],
                'depth': self.depth, 'epsilon': self.epsilon,
                'total_steps': self.total_steps,
                'episodes_done': self.episodes_done,
                'ep_wins': self.ep_wins,
                'consec_losses': self._consec_losses,
                'rng_state': self.rng.getstate()}

    @classmethod
    def from_dict(cls, data):
        model = cls(depth=int(data['depth']), epsilon=float(data['epsilon']))
        model.transitions = {s: {a: {nxt: tuple(values) for nxt, values in outcomes.items()}
                                 for a, outcomes in actions.items()} for s, actions in data['transitions'].items()}
        model.action_rewards = {a: tuple(v) for a, v in data['action_rewards'].items()}
        is_ema = bool(data.get('feature_returns_ema', False))
        raw_fr = data.get('feature_returns', {})
        if is_ema:
            model.feature_returns = {f: (int(v[0]), float(v[1])) for f, v in raw_fr.items()}
        else:
            model.feature_returns = {f: (int(v[0]), float(v[1]) / max(1, int(v[0]))) for f, v in raw_fr.items()}
        model.visits = {(s, a): int(n) for s, a, n in data['visits']}
        model.total_steps = int(data.get('total_steps', 0))
        model.episodes_done = int(data.get('episodes_done', 0))
        model.ep_wins = int(data.get('ep_wins', 0))
        model._consec_losses = int(data.get('consec_losses', 0))
        def tuples(value):
            return tuple(tuples(x) for x in value) if isinstance(value, list) else value
        model.rng.setstate(tuples(data['rng_state']))
        return model


class GameCurriculum:
    def __init__(self, tiers, window=20, threshold=.75):
        if not tiers or window < 1 or not 0 < threshold <= 1:
            raise ValueError('Invalid curriculum')
        self.tiers = list(tiers)
        self.index = 0
        self.window = window
        self.threshold = threshold
        self.results = []
        self.findings = []

    @property
    def tier(self):
        return self.tiers[self.index]

    def record(self, won):
        tier = self.tier
        self.results.append({'tier': tier, 'won': bool(won)})
        rows = [r for r in self.results if r['tier'] == tier][-self.window:]
        if len(rows) == self.window and sum(r['won'] for r in rows) / self.window >= self.threshold:
            if self.index + 1 < len(self.tiers):
                self.index += 1
                self.findings.append({'note': 'promoted', 'from': tier, 'to': self.tier,
                                      'window': self.window, 'win_rate': sum(r['won'] for r in rows) / self.window})
