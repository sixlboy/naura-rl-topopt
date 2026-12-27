"""Multi-fidelity physics feedback scheduler (task 8 of the brief).

L0  geometry & topology checks                (seconds)
L1  low-cost real electric solve              (0.5 mm isothermal, ~0.01 s)
L2  medium-grid electric + diagnostic thermal (0.2 mm, ~2 s)
L3  official 100 V electro-thermal coupling   (real solve, ~3-30 s)
L4  high-precision spectral radiation + lifetime

The scheduler decides which candidate deserves an expensive level, based
on: predicted performance, proximity to the feasibility boundary,
prediction uncertainty, structural novelty, and the chance to refresh the
best verified design.  HIGH-FIDELITY LABELS ALWAYS WIN: a real solve
failure is recorded as a failure and can never be overwritten by a
surrogate prediction that happens to look good.  Surrogate bias and
cross-grid ranking consistency are recorded continuously.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .contracts import (
    Signal, L0, L1, L2, L3, L4, SOURCE_PDE, SOURCE_SURROGATE,
    BLOCKED, MASKED_UNVERIFIED, FEASIBLE, INFEASIBLE, UNDETERMINED,
)
from .problem_spec import OfficialProblemSpec, official_problem_spec


@dataclass
class FidelityBudget:
    max_l1_per_step: int = 8
    max_l2_per_step: int = 3
    max_l3_per_step: int = 1
    max_l4_total: int = 40            # L4 is precious: bounded overall


@dataclass
class SurrogateRecord:
    """One surrogate prediction kept for bias bookkeeping."""

    geometry_hash: str
    task: str
    predicted: float | None
    label: float | None                # filled only by a REAL solve
    fidelity_of_label: str | None = None
    status: str = "UNLABELLED"

    @property
    def bias(self) -> float | None:
        if self.predicted is None or self.label is None:
            return None
        return self.predicted - self.label

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


class FidelityScheduler:
    """Which candidate gets the expensive physics, and who wins."""

    def __init__(self, cfg: OfficialProblemSpec | None = None,
                 budget: FidelityBudget | None = None):
        self.cfg = cfg or official_problem_spec()
        self.budget = budget or FidelityBudget()
        self.records: list[SurrogateRecord] = []
        self.l4_used = 0
        self.n_calls = {L0: 0, L1: 0, L2: 0, L3: 0, L4: 0}
        self.ranking_pairs: list[dict[str, Any]] = []

    # -- upgrade priority (task 8) ----------------------------------------
    @staticmethod
    def upgrade_score(*, predicted_objective: float | None,
                      predicted_uncertainty: float | None,
                      constraint_violation_estimate: float | None,
                      is_novel_structure: bool,
                      may_refresh_best: bool,
                      seen_hashes: set[str] | None = None,
                      geometry_hash: str = "") -> float:
        """Composite priority for the expensive level.

        Promotes: predicted-good candidates, near-boundary candidates,
        high-uncertainty candidates, structurally NEW candidates and
        potential best-refreshers.  Demotes repeated geometry (hash seen).
        """
        s = 0.0
        if predicted_objective is not None:
            s += 0.4 * float(np.clip(predicted_objective, 0.0, 1.0))
        if predicted_uncertainty is not None:
            s += 0.3 * float(np.clip(predicted_uncertainty, 0.0, 1.0))
        if constraint_violation_estimate is not None:
            # near the feasibility boundary (small violation) is the most
            # informative region for a constraint-aware agent
            s += 0.2 * float(np.exp(-abs(constraint_violation_estimate)))
        if is_novel_structure:
            s += 0.2
        if may_refresh_best:
            s += 0.3
        if seen_hashes and geometry_hash in seen_hashes:
            s -= 0.5
        return float(np.clip(s, -0.5, 2.0))

    def decide(self, candidates: list[dict[str, Any]], level: str,
               seen_hashes: set[str] | None = None) -> list[dict[str, Any]]:
        """Rank candidates for an upgrade to ``level``; returns the chosen
        subset within the per-step budget."""
        caps = {L1: self.budget.max_l1_per_step, L2: self.budget.max_l2_per_step,
                L3: self.budget.max_l3_per_step, L4: None}
        if level == L4:
            if self.l4_used >= self.budget.max_l4_total:
                return []
        for c in candidates:
            c["upgrade_score"] = self.upgrade_score(
                predicted_objective=c.get("predicted_objective"),
                predicted_uncertainty=c.get("predicted_uncertainty"),
                constraint_violation_estimate=c.get(
                    "constraint_violation_estimate"),
                is_novel_structure=bool(c.get("is_novel", False)),
                may_refresh_best=bool(c.get("may_refresh_best", False)),
                seen_hashes=seen_hashes,
                geometry_hash=c.get("geometry_hash", ""))
        ranked = sorted(candidates, key=lambda c: -c["upgrade_score"])
        cap = caps.get(level, 1)
        chosen = ranked[:cap] if cap is not None else ranked
        if level == L4:
            self.l4_used += len(chosen)
        self.n_calls[level] = self.n_calls.get(level, 0) + len(chosen)
        return chosen

    # -- label bookkeeping (high fidelity always wins) --------------------
    def record_prediction(self, geometry_hash: str, task: str,
                          predicted: float | None) -> SurrogateRecord:
        rec = SurrogateRecord(geometry_hash, task, predicted, None)
        self.records.append(rec)
        return rec

    def record_label(self, geometry_hash: str, task: str, label: float | None,
                     fidelity: str, *, solve_status: str = "OK") -> None:
        """Attach a REAL label.  A failed solve stores status=FAILED with
        label=None: a surrogate prediction can NEVER overwrite it."""
        for rec in self.records:
            if rec.geometry_hash == geometry_hash and rec.task == task:
                if rec.status in ("FAILED", "LABELLED"):
                    return               # first real verdict is final
                if solve_status != "OK":
                    rec.status = "FAILED"
                    rec.label = None
                    rec.fidelity_of_label = fidelity
                else:
                    rec.label = float(label)
                    rec.fidelity_of_label = fidelity
                    rec.status = "LABELLED"
                return
        self.records.append(SurrogateRecord(
            geometry_hash, task, None, label, fidelity,
            "LABELLED" if solve_status == "OK" else "FAILED"))

    # -- diagnostics -------------------------------------------------------
    def surrogate_bias_report(self) -> dict[str, Any]:
        by_task: dict[str, dict[str, Any]] = {}
        for r in self.records:
            if r.status != "LABELLED" or r.bias is None:
                continue
            row = by_task.setdefault(r.task, {"n": 0, "bias": []})
            row["n"] += 1
            row["bias"].append(r.bias)
        for task, row in by_task.items():
            b = np.asarray(row["bias"], float)
            row["mean_bias"] = float(b.mean())
            row["mae"] = float(np.abs(b).mean())
            del row["bias"]
        return {"tasks": by_task,
                "n_labelled": sum(1 for r in self.records
                                  if r.status == "LABELLED"),
                "n_failed": sum(1 for r in self.records
                                if r.status == "FAILED"),
                "note": "failed real solves keep status FAILED; surrogate "
                        "predictions never overwrite a failure"}

    def record_ranking_consistency(self, ranking_coarse: list[str],
                                   ranking_fine: list[str]) -> dict[str, Any]:
        """Spearman footrule between coarse-grid and fine-grid rankings of
        the same structures (leak-free comparison of ORDER, not values)."""
        pos = {h: i for i, h in enumerate(ranking_fine)}
        common = [h for h in ranking_coarse if h in pos]
        if len(common) < 2:
            return {"n": len(common), "footrule": None}
        foot = sum(abs(i - pos[h]) for i, h in enumerate(common))
        norm = foot / (len(common) ** 2 / 2.0)
        row = {"n": len(common), "footrule": foot,
               "normalised_footrule": round(norm, 4),
               "consistent": bool(norm < 0.3)}
        self.ranking_pairs.append(row)
        return row

    def to_dict(self) -> dict[str, Any]:
        return {"budget": {"max_l4_total": self.budget.max_l4_total},
                "n_calls": dict(self.n_calls), "l4_used": self.l4_used,
                "bias": self.surrogate_bias_report(),
                "ranking_pairs": self.ranking_pairs,
                "records": [r.to_dict() for r in self.records[-50:]]}
