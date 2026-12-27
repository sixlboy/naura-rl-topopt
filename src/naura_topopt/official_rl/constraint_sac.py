"""Mathematically-correct constrained SAC pieces (task book §6).

Two corrections, both testable WITHOUT torch so the mathematics can be
verified in unit tests on any machine:

1. Lagrange multipliers must be able to GROW AND SHRINK:

       lambda_i <- [ lambda_i + eta_lambda * (J_C_i_hat - d_i) ]_+

   The old ``reward.ConstrainedReward.update_lambda`` only ever grew (it
   added ``eta * violation`` and never decreased), so a once-violating
   policy kept a punitive multiplier forever even after it stopped
   violating.  :class:`Lagrangian` implements the two-sided update with an
   on-policy cost estimate ``J_C_i_hat`` (NOT the non-stationary replay mean),
   keeps lambda >= 0 and rejects NaN/Inf.

2. Constraint cost labels.  A credible CONTINUOUS 100 V temperature label
   does not exist (no steady state), so per the task we use an explicit
   CONSERVATIVE state cost with a declared fidelity, never a fabricated
   temperature:

       C_hard   = count of real hard-constraint VIOLATED flags (geometry)
       C_thermal= 1.0 for CONFIRMED_OVER_TEMPERATURE / SOLVE_FAILED,
                  bounded risk proxy for RIGHT_CENSORED,
                  0.0 only for a real STEADY_FEASIBLE solve.

   Each component carries a validity mask; unmeasured components never
   become a real 0.

The constraint critic Bellman target and the actor loss are implemented in
:mod:`sac_core` using :class:`networks.ConstraintCritic`:

       y_C = C + (1 - done) * gamma_C * Q_C_target(s', a')
       L_pi = E[ alpha log pi(a|s) - min(Q_R1,Q_R2) + sum_i lambda_i Q_C_i ]

with NO entropy/reward term inside y_C.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .transient_risk import (
    CONFIRMED_OVER_TEMPERATURE, RIGHT_CENSORED, SOLVE_FAILED, STADY_FEASIBLE,
)

CONSTRAINT_NAMES = (
    "hard",              # hard geometry constraint violation count
    "thermal",           # transient over-temperature risk
    "min_cross_section", # engineering: min section < required
    "min_gap",           # engineering: min gap < required
    "curvature",         # engineering: path turn accumulation
    "temperature_uniformity",  # engineering: CV_T above cap (thermal tier)
    "evaporation",       # engineering: relative evaporation risk
    "creep",             # engineering: relative creep risk
)


@dataclass
class ConstraintConfig:
    """Frozen hyperparameters for the constrained SAC correction."""

    eta_lambda: float = 0.02          # dual learning rate
    lambda_init: float = 0.1
    lambda_max: float = 50.0
    d_hard: float = 0.0               # allow zero hard-constraint violations
    d_thermal: float = 0.0            # allow zero over-temperature risk
    # engineering constraint limits (J_C_hat <= d); 0 = zero tolerance
    d_min_cross_section: float = 0.0
    d_min_gap: float = 0.0
    d_curvature: float = 0.2          # tolerate some turn accumulation
    d_temperature_uniformity: float = 0.3
    d_evaporation: float = 0.3
    d_creep: float = 0.3
    gamma_C: float = 0.99             # constraint discount (task §6)
    tau_C: float = 0.005              # constraint target polyak
    censor_risk: float = 0.5          # conservative bound for RIGHT_CENSORED
    solve_fail_cost: float = 1.0      # fail-safe: a failed solve is not safe
    c_clip: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


def constraint_costs(hard_constraints: dict[str, str] | None,
                     transient: dict[str, Any] | None,
                     cfg: ConstraintConfig | None = None,
                     engineering: dict[str, float] | None = None,
                     engineering_valid: dict[str, bool] | None = None
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Build the (K,) cost vector and its (K,) validity mask.

    Returns
    -------
    costs : np.ndarray  (K,) float32 in [0, c_clip]
    valid : np.ndarray  (K,) bool; True only where a real cost label exists
    """
    c = cfg or ConstraintConfig()
    hard = dict(hard_constraints or {})
    costs = np.zeros(len(CONSTRAINT_NAMES), np.float32)
    valid = np.zeros(len(CONSTRAINT_NAMES), np.float32)

    # --- hard geometry constraints: always measurable from L0 real gates ---
    n_viol = sum(1 for v in hard.values() if str(v) == "VIOLATED")
    costs[0] = float(np.clip(n_viol, 0.0, c.c_clip))
    valid[0] = 1.0

    # --- thermal risk: conservative state cost, NEVER a fabricated T ---
    tr = dict(transient or {})
    state = str(tr.get("state", ""))
    if state == CONFIRMED_OVER_TEMPERATURE:
        costs[1] = 1.0
        valid[1] = 1.0
    elif state == SOLVE_FAILED:
        costs[1] = float(c.solve_fail_cost)
        valid[1] = 1.0
    elif state == RIGHT_CENSORED:
        # bounded risk from the real transient classifier; a later hit or a
        # longer censored horizon is mildly better but NEVER a pass
        lvl = tr.get("risk_level")
        costs[1] = float(np.clip(float(lvl) if lvl is not None else c.censor_risk,
                                 0.0, c.c_clip))
        valid[1] = 1.0
    elif state == STADY_FEASIBLE:
        costs[1] = 0.0
        valid[1] = 1.0
    # else: no transient was run this step -> masked, contributes no gradient

    # --- engineering constraints (indices 2..K-1) ---
    if engineering is not None:
        eng = dict(engineering)
        ev = dict(engineering_valid or {})
        # map engineering names to their slot indices
        name_to_idx = {name: i for i, name in enumerate(CONSTRAINT_NAMES)}
        for name in ("min_cross_section", "min_gap", "curvature",
                     "temperature_uniformity", "evaporation", "creep"):
            idx = name_to_idx[name]
            if ev.get(name, False) and name in eng:
                costs[idx] = float(np.clip(eng[name], 0.0, c.c_clip))
                valid[idx] = 1.0
            # else masked -> contributes no gradient
    return costs, valid


class Lagrangian:
    """Two-sided dual update with projection onto lambda >= 0."""

    def __init__(self, cfg: ConstraintConfig | None = None):
        self.cfg = cfg or ConstraintConfig()
        self.lam = np.zeros(len(CONSTRAINT_NAMES), np.float64)
        self.lam[:] = float(self.cfg.lambda_init)
        self.update_count = 0

    @property
    def limits(self) -> np.ndarray:
        return np.array([
            self.cfg.d_hard, self.cfg.d_thermal,
            self.cfg.d_min_cross_section, self.cfg.d_min_gap,
            self.cfg.d_curvature, self.cfg.d_temperature_uniformity,
            self.cfg.d_evaporation, self.cfg.d_creep,
        ], np.float64)

    def update(self, j_cost_hat: np.ndarray, *, valid: np.ndarray | None = None
               ) -> np.ndarray:
        """lambda <- [lambda + eta (J_C_hat - d)]_+, with NaN/Inf guards.

        ``j_cost_hat`` MUST be an estimate of the CURRENT policy's constraint
        return (e.g. Q_C(s, a~pi) averaged over a batch), not a stale replay
        sample mean (task book §6).
        """
        j = np.asarray(j_cost_hat, np.float64).ravel()
        if j.size != self.lam.size:
            raise ValueError(f"j_cost_hat size {j.size} != {self.lam.size}")
        if not np.all(np.isfinite(j)):
            raise ValueError("non-finite policy cost estimate J_C_hat")
        mask = np.ones(self.lam.size, np.float64) if valid is None else np.asarray(
            valid, np.float64).ravel()
        step = self.cfg.eta_lambda * (j - self.limits) * mask
        new = self.lam + step
        new = np.nan_to_num(new, nan=float(self.cfg.lambda_init),
                            posinf=self.cfg.lambda_max, neginf=0.0)
        self.lam = np.clip(new, 0.0, self.cfg.lambda_max)
        self.update_count += 1
        return self.lam.copy()

    def state_dict(self) -> dict[str, Any]:
        return {"lam": self.lam.tolist(), "update_count": self.update_count,
                "config": self.cfg.to_dict()}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.lam = np.asarray(d.get("lam", self.lam.tolist()), np.float64)
        self.update_count = int(d.get("update_count", 0))


def policy_cost_bellman_target(costs: np.ndarray, dones: np.ndarray,
                               next_q_c: np.ndarray, gamma_c: float) -> np.ndarray:
    """y_C = C + (1-done) gamma_C Q_C_target(s', a'), NO entropy/reward.

    Provided as a pure function so the unit test can prove that the target
    contains no alpha*log-pi or reward term.
    """
    c = np.asarray(costs, np.float64)
    d = np.asarray(dones, np.float64).reshape(-1, 1)
    q = np.asarray(next_q_c, np.float64)
    return c + (1.0 - d) * float(gamma_c) * q


def actor_cost_penalty(q_c_s_a: np.ndarray, lam: np.ndarray) -> float:
    """sum_i lambda_i Q_C_i(s,a) added to the actor loss."""
    q = np.asarray(q_c_s_a, np.float64)
    l = np.asarray(lam, np.float64).ravel()
    return float(np.sum(l[None, :] * q.reshape(-1, l.size)))
