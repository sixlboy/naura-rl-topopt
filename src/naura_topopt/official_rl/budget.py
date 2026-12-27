"""Fair-experiment budget accounting (task 10 of the brief).

The official "iteration <= 500" wording has NO confirmed definition of
"one iteration" (open question ITERATION_DEF).  This ledger therefore
counts EVERYTHING separately and never equates a gradient update or a PDE
call with an official iteration:

* RL gradient updates
* environment interaction steps
* distinct geometry candidates
* outer-loop optimisation iterations
* PDE calls per fidelity level (L1/L2/L3/L4)
* high-fidelity evaluations
* total wall-clock seconds

All comparisons (RL vs classical, ablations) report from the SAME ledger
instance so the comparison is budget-fair by construction.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .contracts import L0, L1, L2, L3, L4


@dataclass
class BudgetLedger:
    """One shared accounting object per experiment."""

    label: str = "experiment"
    n_gradient_updates: int = 0
    n_env_steps: int = 0
    n_geometry_candidates: int = 0          # distinct geometry hashes
    n_outer_iterations: int = 0
    n_pde: dict[str, int] = field(default_factory=lambda: {
        L0: 0, L1: 0, L2: 0, L3: 0, L4: 0})
    n_high_fidelity: int = 0
    wall_seconds: float = 0.0
    _t0: float = field(default_factory=time.perf_counter, repr=False)
    _hashes: set[str] = field(default_factory=set, repr=False)

    # -- counters ----------------------------------------------------------
    def count_gradient_update(self, n: int = 1) -> None:
        self.n_gradient_updates += n

    def count_env_step(self, n: int = 1) -> None:
        self.n_env_steps += n

    def count_candidate(self, geometry_hash: str) -> bool:
        """Returns True if the geometry is NEW (not seen before)."""
        if geometry_hash and geometry_hash in self._hashes:
            return False
        if geometry_hash:
            self._hashes.add(geometry_hash)
        self.n_geometry_candidates += 1
        return True

    def count_outer_iteration(self, n: int = 1) -> None:
        self.n_outer_iterations += n

    def count_pde(self, level: str, n: int = 1) -> None:
        self.n_pde[level] = self.n_pde.get(level, 0) + n
        if level in (L3, L4):
            self.n_high_fidelity += n

    # -- reporting ---------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        self.wall_seconds = time.perf_counter() - self._t0
        return {
            "label": self.label,
            "n_gradient_updates": self.n_gradient_updates,
            "n_env_steps": self.n_env_steps,
            "n_geometry_candidates": self.n_geometry_candidates,
            "n_outer_iterations": self.n_outer_iterations,
            "n_pde_by_level": dict(self.n_pde),
            "n_pde_total": int(sum(self.n_pde.values())),
            "n_high_fidelity": self.n_high_fidelity,
            "wall_seconds": round(self.wall_seconds, 3),
            "iteration_definition_status": "ITERATION_DEF unresolved: "
                                           "none of these counts may be "
                                           "equated with the official <=500 "
                                           "iteration budget",
        }

    def fairness_delta(self, other: "BudgetLedger") -> dict[str, Any]:
        """Budget difference between two experiments (for fair reporting)."""
        a, b = self.snapshot(), other.snapshot()
        keys = ("n_gradient_updates", "n_env_steps", "n_geometry_candidates",
                "n_pde_total", "n_high_fidelity", "wall_seconds")
        return {k: (a[k], b[k]) for k in keys}


def comparison_metric_row(name: str, ledger: BudgetLedger,
                          best_screen_R_Ohm: float | None,
                          best_official_feasible: None | str,
                          n_temperature_pass: int,
                          first_feasible_cost: dict[str, Any] | None
                          ) -> dict[str, Any]:
    """The evaluation vector the brief demands for EVERY method -- never a
    reward curve, never a screen resistance alone."""
    return {
        "method": name,
        **ledger.snapshot(),
        "best_screen_R_Ohm": best_screen_R_Ohm,
        "best_official_feasible": best_official_feasible,
        "n_temperature_pass": n_temperature_pass,
        "first_feasible_cost": first_feasible_cost,
        "radiation_0_3um": None,       # L4 unverified for all methods today
        "lifetime_h": None,
        "geometric_manufacturability": "report-only (min width/gap recorded "
                                       "in evaluations)",
        "note": "identical ledger semantics for every method",
    }
