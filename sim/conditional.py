"""Isolated deterministic nonlinear RLS residual specialist for lab programs.

Save compatibility policy:
  - Normal legacy saves without a 'conditional' key remain fully supported.
  - Superseded C2-C7 experimental specialist schemas (v1/v2) are intentionally
    rejected even when CONDITIONAL_CONTEXT is False; do not migrate or promote them.
"""
import copy

import numpy as np

from . import slowmodel as sm

FORGET = 0.990
REG = 6.0
MAX_COV_RATIO = 10.0
COV_SYM_TOL = 1e-9
COV_EIG_TOL = 1e-12
QUAD_FLOOR = -1e-12
UNCTRL_DECAY = 1.0 - (1.0 - FORGET) * 0.25

IDX = {name: i for i, name in enumerate(sm.CONTEXT_INPUT_LAYOUT)}
CTX_KNOWN_IDX = IDX["condition_known"]
CTX_CODE_IDX = IDX["moisture_program"]
WATER_SLICE = slice(1 + len(sm.OLD_LOOK), 1 + len(sm.OLD_LOOK) + len(sm.WATER_LOOK))
CTX_SLICE = slice(CTX_KNOWN_IDX, CTX_CODE_IDX + 1)

CENTER_SPECS = tuple(
    (IDX[name], mid, scale)
    for name, mid, scale in (
        ("size", 0.5, 1.0),
        ("growth", 0.5, 2.0),
        ("wet", 0.5, 1.0),
        ("wait", 0.65, 3.0),
        ("warm_then", 0.5, 1.0),
        ("warm_now", 0.5, 1.0),
    )
)
QUAD_LEFT = tuple(IDX[name] for name in ("plant", "size", "growth", "green", "fruit"))
QUAD_RIGHT = tuple(IDX[name] for name in ("growth", "fruit", "wet", "wait"))
QUAD_PAIRS = tuple((a, b) for a in QUAD_LEFT for b in QUAD_RIGHT if a <= b)

N_CTX = sm.N_IN + 2
N_OUT = len(sm.CHANGES)
N_BENDS = 12
N_BASE_INTERACT = 3
PHI_DIM = N_CTX + len(QUAD_PAIRS) + N_BENDS + N_OUT + N_BASE_INTERACT


def _validate_covariance(matrix):
    """Validate square shape, finiteness, symmetry, and strict positive definiteness."""
    if not np.isfinite(matrix).all():
        raise ValueError("Malformed conditional specialist covariance values")
    if not np.allclose(matrix, matrix.T, rtol=COV_SYM_TOL, atol=COV_SYM_TOL):
        raise ValueError("Malformed conditional specialist covariance symmetry")
    min_eig = float(np.linalg.eigvalsh(0.5 * (matrix + matrix.T))[0])
    if not np.isfinite(min_eig) or min_eig <= COV_EIG_TOL:
        raise ValueError("Malformed conditional specialist covariance positive-definiteness")


class ResidualSpecialist:
    """Dual-head deterministic nonlinear RLS residual over read-only base predictions."""

    def __init__(self, seed=0):
        if type(seed) is not int or seed < 0:
            raise ValueError("ResidualSpecialist seed must be a nonnegative int")
        self.W_dry = np.zeros((PHI_DIM, N_OUT))
        self.W_wet = np.zeros((PHI_DIM, N_OUT))
        self.P_dry = np.eye(PHI_DIM) / REG
        self.P_wet = np.eye(PHI_DIM) / REG
        self.memory = []
        self.learned = 0

    def _head_for(self, code):
        if code < 0:
            return self.W_dry, self.P_dry
        if code > 0:
            return self.W_wet, self.P_wet
        return None

    def _features(self, x, base_prediction):
        """Build masked, centered deterministic nonlinear features; uncontrolled returns None."""
        code = float(x[CTX_CODE_IDX])
        if code == 0.0:
            return None, 0.0
        xa = np.asarray(x, dtype=float).copy()
        xa[WATER_SLICE] = 0.0
        xa[CTX_SLICE] = 0.0
        for idx, mid, scale in CENTER_SPECS:
            xa[idx] = (xa[idx] - mid) * scale

        quad = np.asarray([xa[a] * xa[b] for a, b in QUAD_PAIRS], dtype=float)
        gr_s = xa[IDX["growth"]]
        wet_s = xa[IDX["wet"]]
        wait_s = xa[IDX["wait"]]
        fruit_s = xa[IDX["fruit"]]
        bends = np.asarray([
            np.tanh(gr_s - 0.5),
            np.tanh(gr_s + 0.3),
            np.tanh(gr_s - 0.8),
            np.tanh(wait_s + 0.5),
            np.tanh(wait_s - 0.2),
            np.tanh(wait_s - 0.5),
            np.tanh(wet_s * 3.0),
            np.tanh((wet_s + 0.2) * 3.0),
            np.tanh(gr_s - 0.5) * wait_s,
            np.tanh(wait_s) * fruit_s,
            np.tanh(wait_s) * gr_s,
            np.tanh(wet_s * 3.0) * fruit_s,
        ], dtype=float)
        bp_c = (np.asarray(base_prediction, dtype=float) - 0.5) * 2.0
        bp_int = np.asarray([bp_c[0] * fruit_s, bp_c[0] * wet_s, bp_c[0] * wait_s], dtype=float)
        phi = np.concatenate([xa, quad, bends, bp_c, bp_int]) * abs(code)
        return phi, code

    def predict(self, x, base_prediction):
        phi, code = self._features(x, base_prediction)
        if phi is None:
            return [max(0.0, min(1.0, float(v))) for v in base_prediction]
        W, _ = self._head_for(code)
        return np.clip(np.asarray(base_prediction, dtype=float) + phi @ W, 0.0, 1.0).tolist()

    def _learn_one(self, x, real, base_predict):
        base_x = x[:sm.N_IN - 3] + x[-3:]
        bp = np.asarray(base_predict(base_x), dtype=float)
        phi, code = self._features(x, bp)
        if phi is None:
            self.W_dry *= UNCTRL_DECAY
            self.W_wet *= UNCTRL_DECAY
            return
        W, P = self._head_for(code)
        k_len = len(real)
        pred = np.clip(bp + phi @ W, 0.0, 1.0)
        err = np.asarray(real, dtype=float) - pred[:k_len]

        Pphi = P @ phi
        quad = float(phi @ Pphi)
        denom = FORGET + quad
        if not (np.isfinite(quad) and quad >= QUAD_FLOOR and np.isfinite(denom) and denom > 0.0):
            raise ValueError("Invalid conditional specialist RLS denominator")
        gain = Pphi / denom
        W_next = W.copy()
        W_next[:, :k_len] += np.outer(gain, err)
        P_next = (P - np.outer(gain, Pphi)) / FORGET
        P_next[:] = 0.5 * (P_next + P_next.T)
        diag_max = float(np.max(np.diag(P_next)))
        max_cov = MAX_COV_RATIO / REG
        if not (np.isfinite(diag_max) and np.isfinite(W_next).all() and np.isfinite(P_next).all()):
            raise ValueError("Nonfinite conditional specialist RLS state")
        if diag_max > max_cov:
            P_next *= max_cov / diag_max
        W[:] = W_next
        P[:] = P_next

    def learn(self, x, real, base_predict):
        self._learn_one(x, real, base_predict)
        self.learned += 1

    def to_dict(self):
        return {
            "version": 3,
            "input_layout": list(sm.CONTEXT_INPUT_LAYOUT),
            "W_dry": self.W_dry.tolist(),
            "W_wet": self.W_wet.tolist(),
            "P_dry": self.P_dry.tolist(),
            "P_wet": self.P_wet.tolist(),
            "memory": copy.deepcopy(self.memory),
            "learned": self.learned,
        }

    @classmethod
    def from_dict(cls, data):
        try:
            version = data["version"]
            if type(version) is not int or version != 3 or tuple(data["input_layout"]) != sm.CONTEXT_INPUT_LAYOUT:
                raise ValueError(
                    "Unsupported conditional specialist version/layout; "
                    "v1/v2 experimental saves are intentionally rejected"
                )
            model = cls()
            shapes = {
                "W_dry": (PHI_DIM, N_OUT),
                "W_wet": (PHI_DIM, N_OUT),
                "P_dry": (PHI_DIM, PHI_DIM),
                "P_wet": (PHI_DIM, PHI_DIM),
            }
            for key, shape in shapes.items():
                value = np.asarray(data[key], dtype=float)
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError("Malformed conditional specialist weights")
                if key in ("P_dry", "P_wet"):
                    _validate_covariance(value)
                setattr(model, key, value.copy())
            model.learned = data["learned"]
            if type(model.learned) is not int or model.learned < 0:
                raise ValueError("Malformed conditional specialist counter")
            model.memory = copy.deepcopy(data["memory"])
            if len(model.memory) > sm.REPLAY_KEEP:
                raise ValueError("Malformed conditional specialist replay size")
            for x, y in model.memory:
                if (len(x) != N_CTX or x[CTX_KNOWN_IDX] != 1.0
                        or x[CTX_CODE_IDX] not in sm.PROGRAMS.values()
                        or not 0 < len(y) <= N_OUT
                        or not np.isfinite(np.asarray(x + y, dtype=float)).all()):
                    raise ValueError("Malformed conditional specialist replay")
            return model
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("Malformed conditional specialist save") from exc
