"""A small experience-only game learner, with planning over observed transitions.

No game engine, hidden state, solution, seed or game-specific move heuristic is
available here. The controller must pass JSON public observations and actions.
"""
import hashlib
import json
import random


def state_key(observation):
    return hashlib.sha256(json.dumps(observation, sort_keys=True).encode()).hexdigest()


class LearnedGameModel:
    def __init__(self, seed=0, depth=4, epsilon=.2):
        self.rng = random.Random(seed)
        self.depth = depth
        self.epsilon = epsilon
        self.transitions = {}
        self.action_rewards = {}
        self.visits = {}
        self.discoveries = []

    @staticmethod
    def action_key(action):
        return json.dumps(action, sort_keys=True)

    @staticmethod
    def action_class(action):
        # Shared categorical prior is learned only from rewards; no card/chess knowledge.
        return str(action[0]) if isinstance(action, (tuple, list)) else str(action)[:2]

    def learn(self, before, action, reward, after, terminal):
        key, nxt = state_key(before), state_key(after)
        ak = self.action_key(action)
        trans = self.transitions.setdefault(key, {}).setdefault(ak, {})
        old_count, old_reward, _ = trans.get(nxt, (0, 0., terminal))
        trans[nxt] = (old_count + 1, old_reward + reward, terminal)
        category = self.action_class(action)
        count, total = self.action_rewards.get(category, (0, 0.))
        self.action_rewards[category] = (count + 1, total + reward)
        self.visits[(key, ak)] = self.visits.get((key, ak), 0) + 1
        if reward > 0:
            self.discoveries.append({'note': 'observed positive transition', 'state': key,
                                     'action': action, 'reward': reward})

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

    def choose(self, observation, legal_actions):
        if not legal_actions:
            return None
        if self.rng.random() < self.epsilon:
            return self.rng.choice(legal_actions)
        key = state_key(observation)
        scored = []
        for action in legal_actions:
            ak = self.action_key(action)
            outcomes = self.transitions.get(key, {}).get(ak)
            if outcomes:
                score = self._rollout(outcomes, self.depth, {key})
            else:
                n, total = self.action_rewards.get(self.action_class(action), (0, 0.))
                score = total / max(1, n)
            score += .02 / (1 + self.visits.get((key, ak), 0))
            scored.append((score, self.rng.random(), action))
        return max(scored, key=lambda x: (x[0], x[1]))[2]

    def to_dict(self):
        return {'transitions': self.transitions, 'action_rewards': self.action_rewards,
                'visits': [[s, a, n] for (s, a), n in self.visits.items()],
                'depth': self.depth, 'epsilon': self.epsilon,
                'rng_state': self.rng.getstate()}

    @classmethod
    def from_dict(cls, data):
        model = cls(depth=int(data['depth']), epsilon=float(data['epsilon']))
        model.transitions = {s: {a: {nxt: tuple(values) for nxt, values in outcomes.items()}
                                 for a, outcomes in actions.items()} for s, actions in data['transitions'].items()}
        model.action_rewards = {a: tuple(v) for a, v in data['action_rewards'].items()}
        model.visits = {(s, a): int(n) for s, a, n in data['visits']}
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
