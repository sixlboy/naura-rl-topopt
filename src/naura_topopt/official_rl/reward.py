"""Constraint-aware reward (tasks 5 / 6.3 of the brief).

Three separated reward notions, never conflated:

1. ``formal_reward`` -- the OFFICIAL reward.  It stays ``None`` while
   radiation or lifetime is UNVERIFIED (same semantics as
   ``official3d.design_eval.reward``).  It is not used for training.
2. ``engineering_objective`` -- a continuous target, may use SCREEN_ONLY
   physics, explicitly labelled.
3. ``training_reward`` -- the RL learning signal.  Feasibility-first:
   while any physical constraint is violated the reward contains ONLY the
   constraint cost (scaled by a Lagrange multiplier that can only grow);
   a performance bonus is gated to strictly feasible steps.  A high
   performance score can therefore never compensate a temperature
   violation, which is exactly the brief's requirement.

Geometry hard constraints are supposed to be *guaranteed* by the action
projection (actions.py); if one is still violated the step is terminally
infeasible and only the constraint cost is returned.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .contracts import (
    Signal, SOURCE_RL, SOURCE_SCREEN, SOURCE_PDE, L0, L2, L3, L4,
    BLOCKED, MASKED_UNVERIFIED, PASS, VIOLATED, FEASIBLE, INFEASIBLE,
    UNDETERMINED,
)
from .problem_spec import OfficialProblemSpec, official_problem_spec
from .evaluation import OfficialEvaluation


@dataclass
class RewardConfig:
    # constraint cost (dominant, feasibility-first)
    lambda_temperature_init: float = 10.0
    lambda_growth: float = 0.05        # multiplier growth rate per violation
    temperature_violation_scale_K: float = 1000.0
    constraint_weights: dict[str, float] = field(default_factory=lambda: {
        "steady_temperature": 1.0, "transient_temperature": 1.0,
        "discrete_equal_volume": 2.0, "connectivity": 2.0,
        "electrode": 3.0, "geometry_valid": 3.0,
        "minimum_manufacturing_scale": 1.0,
    })
    # performance bonus, ONLY inside the feasible region
    w_resistance_screen: float = 0.05    # small: resistance is a MEANS
    w_novelty: float = 0.01
    w_constraint_reduction: float = 0.5
    invalid_action_penalty: float = -0.1
    pde_cost_penalty: float = 0.0        # per PDE call (default off)
    # surrogate-prediction damping: predictions are discounted, never equal
    surrogate_trust: float = 0.25
    # engineering-constraint cost weights (feasibility-tier, smaller than the
    # hard geometric / thermal gates but still penalising)
    w_engineering: dict[str, float] = field(default_factory=lambda: {
        "min_cross_section": 0.5,
        "min_gap": 0.5,
        "curvature": 0.2,
        "temperature_uniformity": 0.3,
        "evaporation": 0.2,
        "creep": 0.2,
    })


@dataclass
class RewardPacket:
    step: int
    training_reward: float
    formal_reward: float | None = None          # None while UNVERIFIED
    engineering_objective: Signal | None = None
    constraint_costs: dict[str, float] = field(default_factory=dict)
    feasibility: str = UNDETERMINED
    temperature_violation_K: float = 0.0
    lambda_temperature: float = 0.0
    components: dict[str, float] = field(default_factory=dict)
    basis: str = ("feasibility-first: constraint cost only while violated; "
                  "performance bonus gated to feasible steps; SCREEN_ONLY "
                  "physics underneath, surrogate predictions discounted")
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "training_reward": round(self.training_reward, 6),
            "formal_reward": self.formal_reward,
            "constraint_costs": {k: round(v, 6) for k, v in
                                 self.constraint_costs.items()},
            "feasibility": self.feasibility,
            "temperature_violation_K": round(self.temperature_violation_K, 3),
            "lambda_temperature": round(self.lambda_temperature, 4),
            "components": {k: round(v, 6) for k, v in self.components.items()},
            "basis": self.basis,
            "notes": list(self.notes),
        }


class ConstrainedReward:
    """Feasibility-first reward with a monotonically-growing temperature
    Lagrange multiplier."""

    def __init__(self, cfg: OfficialProblemSpec | None = None,
                 config: RewardConfig | None = None):
        self.cfg = cfg or official_problem_spec()
        self.config = config or RewardConfig()
        self.lambda_T = self.config.lambda_temperature_init
        self._prev_violation: float | None = None

    # -- Lagrange multiplier ------------------------------------------------
    def update_lambda(self, violation: float) -> float:
        """The multiplier only GROWS while the constraint is violated -- a
        reward bonus can never out-run a temperature violation."""
        if violation > 0.0:
            self.lambda_T += self.config.lambda_growth * violation
        return self.lambda_T

    def reset(self) -> None:
        self.lambda_T = self.config.lambda_temperature_init
        self._prev_violation = None

    # -- main ---------------------------------------------------------------
    def compute(self, evaluation: OfficialEvaluation, *, step: int = 0,
                action_record=None, n_pde: int = 0,
                is_new_structure: bool = True,
                use_surrogate_temperature: bool = False,
                engineering_costs: dict[str, float] | None = None,
                engineering_valid: dict[str, bool] | None = None
                ) -> RewardPacket:
        c = self.config
        hc = evaluation.hard_constraints
        costs: dict[str, float] = {}

        # 1. hard-constraint costs (projections should make these 0)
        for key, w in c.constraint_weights.items():
            st = hc.get(key, "UNVERIFIED")
            if st == VIOLATED:
                costs[key] = w * 1.0
            elif st == PASS:
                costs[key] = 0.0
        # 2. temperature violation (L3, only from a REAL converged solve)
        t_sig = evaluation.signals.get("T_steady_max_K")
        T = None
        if t_sig is not None and t_sig.usable:
            T = float(t_sig.value)
        elif use_surrogate_temperature:
            # surrogate prediction: allowed as guidance only, heavily
            # discounted and NEVER recorded as the physical temperature
            T = None
            # (the surrogate path is intentionally empty here: without
            #  verified labels the over-temperature head stays masked)
        violation_K = 0.0
        if T is not None:
            T_lim = self.cfg.spec.T_limit_K
            violation_K = max(0.0, T - T_lim)
            if violation_K > 0.0:
                costs["steady_temperature"] = violation_K / \
                    c.temperature_violation_scale_K
        # 2b. engineering-constraint costs (geometry always, thermal tier when
        #     a real temperature field was available).  These are feasibility-tier
        #     penalties so they INFLUENCE action selection, not just report.
        if engineering_costs is not None:
            eng = dict(engineering_costs)
            ev = dict(engineering_valid or {})
            for key, w in c.w_engineering.items():
                if ev.get(key, False) and key in eng:
                    costs[f"eng_{key}"] = w * float(eng[key])
        # 3. penalty for invalid actions (rejected / no-op / repeats)
        if action_record is not None and getattr(action_record, "status",
                                                  "OK") in (
                "REJECTED", "NO_OP", "REPEAT"):
            costs["invalid_action"] = -c.invalid_action_penalty
        # 4. PDE cost accounting (transparent, default weight 0)
        if n_pde and c.pde_cost_penalty:
            costs["pde_cost"] = c.pde_cost_penalty * n_pde

        total_cost = sum(costs.values())
        feas = (INFEASIBLE if evaluation.overall_feasibility == INFEASIBLE
                else evaluation.overall_feasibility)

        # Lagrange update
        lam = self.update_lambda(total_cost)

        components: dict[str, float] = {}
        if total_cost > 0.0 or feas != FEASIBLE:
            # infeasible region: ONLY the (scaled) constraint cost
            reward = -lam * total_cost
            components["constraint_cost"] = -lam * total_cost
            # reward constraint REDUCTION (still a constraint term, not a
            # performance bonus)
            if self._prev_violation is not None and total_cost < \
                    self._prev_violation and total_cost > 0:
                red = c.w_constraint_reduction * (
                    self._prev_violation - total_cost)
                reward += red
                components["constraint_reduction"] = red
        else:
            # strictly feasible: performance bonus, all small weights
            bonus = 0.0
            r = evaluation.signals.get("R_cold_screen_Ohm")
            if r is not None and r.usable:
                # log-scaled: resistance is a means (AGENTS #70), not the goal
                bonus += c.w_resistance_screen * float(np.log10(
                    max(r.value, 1e-9)) + 5.0)
                components["resistance_screen"] = c.w_resistance_screen * (
                    float(np.log10(max(r.value, 1e-9)) + 5.0))
            if is_new_structure:
                bonus += c.w_novelty
                components["novelty"] = c.w_novelty
            reward = bonus
        self._prev_violation = total_cost

        # formal reward: None while radiation / lifetime UNVERIFIED
        from ..official3d import design_eval as DE
        formal = None
        if (evaluation.radiation_improvement is not None
                and evaluation.radiation_improvement.usable
                and evaluation.signals.usable("lifetime_h")):
            formal = float(evaluation.radiation_improvement.value)

        pkt = RewardPacket(
            step=step, training_reward=float(reward), formal_reward=formal,
            engineering_objective=evaluation.engineering_objective,
            constraint_costs=costs, feasibility=feas,
            temperature_violation_K=violation_K, lambda_temperature=lam,
            components=components,
            notes=[])
        if T is None:
            pkt.notes.append("no verified 100 V temperature: constraint cost "
                             "uses only verified hard constraints")
        if formal is None:
            pkt.notes.append("formal_reward=None: radiation/lifetime UNVERIFIED")
        return pkt


import numpy as np  # noqa: E402  (kept at bottom to keep the header readable)
