"""A small experience-only game learner, with planning over observed transitions.

No game engine, hidden state, solution, seed or game-specific move heuristic is
available here. The controller must pass JSON public observations and actions.
"""
import hashlib
import json
import random


def state_key(observation):
    return hashlib.sha256(json.dumps(observation, sort_keys=True).encode()).hexdigest()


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
        if (
            k != piles_key
            and isinstance(v, list)
            and len(v) == plen
            and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
        ):
            counts_key, counts = k, v
            break
    return piles_key, piles, counts_key, counts


def canonical_state_key(observation):
    """Order-invariant state hash over pile lists and parallel counts for symmetry detection."""
    pk, piles, ck, counts = _find_piles_and_counts(observation)
    if piles is None:
        return state_key(observation)
    canon = dict(observation)
    if counts is not None:
        paired = sorted(zip(piles, counts))
        canon[pk] = [p for p, _ in paired]
        canon[ck] = [c for _, c in paired]
    else:
        canon[pk] = sorted(piles)
    return state_key(canon)


def action_features(observation, action):
    """Purely structural JSON features of (observation, action) with zero game rules."""
    if not isinstance(action, (list, tuple)) or not action:
        return (f'str:{str(action)[:2]}',)
    op = str(action[0])
    feats = [f'op:{op}']
    _, piles, _, counts = _find_piles_and_counts(observation)
    if len(action) >= 2 and isinstance(action[1], str):
        src_kind = action[1]
        feats.append(f'op_src:{op}:{src_kind}')
        if piles is not None and len(action) >= 3 and isinstance(action[2], int) and 0 <= action[2] < len(piles):
            si = action[2]
            backed = int(counts is not None and counts[si] > 0)
            if len(action) == 3 and src_kind == 'tableau':
                full = int(len(piles[si]) == 1)
                feats.append(f'sig:{op}:{src_kind}:f{full}:b{backed}')
            elif (
                len(action) >= 5
                and isinstance(action[3], int)
                and isinstance(action[4], int)
                and 0 <= action[4] < len(piles)
            ):
                n, di = action[3], action[4]
                dst_empty = int(len(piles[di]) == 0)
                if src_kind == 'tableau':
                    full = int(n == len(piles[si]))
                    feats.append(f'sig:{op}:{src_kind}:f{full}:b{backed}:e{dst_empty}')
                else:
                    feats.append(f'sig:{op}:{src_kind}:e{dst_empty}')
    elif piles is not None and len(action) == 4 and all(isinstance(x, int) for x in action[1:]):
        si, n, di = action[1], action[2], action[3]
        if 0 <= si < len(piles) and 0 <= di < len(piles):
            full = int(n == len(piles[si]))
            backed = int(counts is not None and counts[si] > 0)
            dst_empty = int(len(piles[di]) == 0)
            feats.append(f'sig:{op}:f{full}:b{backed}:e{dst_empty}')
    return tuple(feats)


class LearnedGameModel:
    def __init__(self, seed=0, depth=4, epsilon=.2):
        self.rng = random.Random(seed)
        self.depth = depth
        self.epsilon = epsilon
        self.transitions = {}
        self.action_rewards = {}
        self.feature_returns = {}
        self.visits = {}
        self.discoveries = []
        self.total_steps = 0
        self._last_after = None
        self._ep_states = set()
        self._ep_canon = set()
        self._ep_sa = {}
        self._ep_buf = []

    @staticmethod
    def action_key(action):
        return json.dumps(action, sort_keys=True)

    @staticmethod
    def action_class(action):
        # Shared categorical prior is learned only from rewards; no card/chess knowledge.
        return str(action[0]) if isinstance(action, (tuple, list)) else str(action)[:2]

    def _flush_episode(self):
        if not self._ep_buf:
            return
        gamma = .90
        g = 0.
        for feats, r_cap, is_noop, is_revisit in reversed(self._ep_buf):
            g = r_cap + gamma * g
            if is_revisit and not is_noop:
                continue
            val = min(r_cap, -.05) if is_noop else g
            for feat in (feats[-1], feats[0]):
                c, tot = self.feature_returns.get(feat, (0, 0.))
                self.feature_returns[feat] = (c + 1, tot + val)
        self._ep_buf.clear()

    def _maybe_new_episode(self, key):
        if self._last_after is not None and key != self._last_after:
            self._flush_episode()
            self._ep_states.clear()
            self._ep_canon.clear()
            self._ep_sa.clear()

    def learn(self, before, action, reward, after, terminal):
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
        spec = feats[-1]
        is_noop = (not terminal) and (cnxt == ckey) and (reward <= 0)
        is_revisit = (not terminal) and (cnxt in self._ep_canon) and (reward <= 0)
        r_cap = max(-1., min(1., float(reward)))
        if is_noop:
            r_cap -= .05
        if is_noop or not is_revisit:
            fc, ft = self.feature_returns.get(spec, (0, 0.))
            self.feature_returns[spec] = (fc + 1, ft + r_cap)
        self._ep_buf.append((feats, r_cap, is_noop, is_revisit))
        self.visits[(key, ak)] = self.visits.get((key, ak), 0) + 1
        self._ep_states.add(key)
        self._ep_states.add(nxt)
        self._ep_canon.add(ckey)
        self._ep_canon.add(cnxt)
        self._ep_sa[(key, ak)] = self._ep_sa.get((key, ak), 0) + 1
        self._last_after = None if terminal else nxt
        self.total_steps += 1
        if reward > 0:
            self.discoveries.append({'note': 'observed positive transition', 'state': key,
                                     'action': action, 'reward': reward})
        if terminal:
            self._flush_episode()
            self._ep_states.clear()
            self._ep_canon.clear()
            self._ep_sa.clear()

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
        c, tot = self.feature_returns.get(spec, (0, 0.))
        if c >= 3:
            return tot / c
        for feat in reversed(feats[:-1]):
            c2, tot2 = self.feature_returns.get(feat, (0, 0.))
            if c2 >= 1:
                return tot2 / c2
        n, total = self.action_rewards.get(self.action_class(action), (0, 0.))
        return total / max(1, n)

    def choose(self, observation, legal_actions):
        if not legal_actions:
            return None
        key = state_key(observation)
        self._maybe_new_episode(key)
        self._ep_states.add(key)
        eff_eps = self.epsilon / (1. + .01 * self.total_steps) if self.epsilon > 0 else 0.
        if eff_eps > 0 and self.rng.random() < eff_eps:
            return self.rng.choice(legal_actions)
        scored = []
        for action in legal_actions:
            ak = self.action_key(action)
            outcomes = self.transitions.get(key, {}).get(ak)
            ep_tries = self._ep_sa.get((key, ak), 0)
            if outcomes:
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
                'feature_returns': self.feature_returns,
                'visits': [[s, a, n] for (s, a), n in self.visits.items()],
                'depth': self.depth, 'epsilon': self.epsilon,
                'total_steps': self.total_steps,
                'rng_state': self.rng.getstate()}

    @classmethod
    def from_dict(cls, data):
        model = cls(depth=int(data['depth']), epsilon=float(data['epsilon']))
        model.transitions = {s: {a: {nxt: tuple(values) for nxt, values in outcomes.items()}
                                 for a, outcomes in actions.items()} for s, actions in data['transitions'].items()}
        model.action_rewards = {a: tuple(v) for a, v in data['action_rewards'].items()}
        model.feature_returns = {f: tuple(v) for f, v in data.get('feature_returns', {}).items()}
        model.visits = {(s, a): int(n) for s, a, n in data['visits']}
        model.total_steps = int(data.get('total_steps', 0))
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
