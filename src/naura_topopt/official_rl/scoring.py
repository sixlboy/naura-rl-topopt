"""``OfficialScoreEvaluator`` -- versioned, strictly gated scoring (task 2.3).

Three DIFFERENT things are computed and never confused:

1. **official score** -- the transcribed 45/20/15/10/5/5 public table.
   Returned only when every required input is a *verified* signal.  With the
   2026-07-02 revision NOT OBTAINED and the initial 100 V baseline
   UNDEFINED_BASELINE, the score is emitted with status
   ``SCORING_VERSION_UNVERIFIED`` and typically ``BLOCKED`` for the
   performance sub-scores.  It can never be "the final official version".
2. **engineering objective** -- a continuous optimisation target (may use
   SCREEN_ONLY quantities, explicitly labelled).
3. **RL learning signal** -- reward shaping (may use surrogate predictions,
   masked when untrusted).

A reward score can never compensate a hard-constraint violation, and an
unverified candidate can never receive a full official score.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .contracts import (
    Signal, SOURCE_OFFICIAL, SOURCE_PDE, SOURCE_RL, SOURCE_SCREEN,
    SOURCE_SURROGATE, L0, L2, L3, L4, BLOCKED, MASKED_UNVERIFIED,
    FEASIBLE, INFEASIBLE, UNDETERMINED,
)
from .problem_spec import (
    OfficialProblemSpec, official_problem_spec, UNVERIFIED, NOT_OBTAINED,
)
from .evaluation import OfficialEvaluation, UNDEFINED_BASELINE

# ---------------------------------------------------------------------------
SCORING_BLOCKED = "BLOCKED_UNVERIFIED_INPUTS"


@dataclass
class ScoreRow:
    item: str
    max_points: float
    points: float | None
    status: str        # SCORED / BLOCKED_UNVERIFIED_INPUTS / MASKED / N/A
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


@dataclass
class OfficialScore:
    evaluator_version: str
    scoring_status: str           # always SCORING_VERSION_UNVERIFIED
    total_points: float | None
    rows: list[ScoreRow] = field(default_factory=list)
    summary: str = ""
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"evaluator_version": self.evaluator_version,
                "scoring_status": self.scoring_status,
                "total_points": self.total_points,
                "rows": [r.to_dict() for r in self.rows],
                "summary": self.summary,
                "seconds": self.seconds}


class OfficialScoreEvaluator:
    """Versioned scorer over the transcribed public table.

    ``evaluate_official_score(ev)`` reads ONLY verified PDE signals from an
    :class:`OfficialEvaluation`.  Anything unverified blocks that sub-score
    -- a 300 W diagnostic, a SCREEN_ONLY resistance or a surrogate
    prediction is never accepted as scoring input.
    """

    version = "official_score_evaluator/1"
    required_unresolved = ("V100_CIRCUIT", "SCORING_2026_07_02",
                           "LIFETIME_DEFINITION", "ITERATION_DEF",
                           "RADIATION_BASELINE", "UNIFORMITY_DEF")

    def __init__(self, cfg: OfficialProblemSpec | None = None):
        self.cfg = cfg or official_problem_spec()

    # -- helpers -----------------------------------------------------------
    def _unresolved(self) -> list[str]:
        return [k for k in self.required_unresolved
                if k in self.cfg.unverified_keys()]

    def _lifetime_points(self, ev: OfficialEvaluation) -> ScoreRow:
        # lifetime ratio vs initial lifetime -- needs both lifetimes verified
        lifetime = ev.signals.get("lifetime_h")
        if lifetime is None or not lifetime.usable:
            return ScoreRow("lifetime_vs_initial", 15, None,
                            SCORING_BLOCKED,
                            "lifetime UNVERIFIED (sign conflict + definition "
                            "ambiguous); no 300 W or surrogate substitute")
        return ScoreRow("lifetime_vs_initial", 15, None, SCORING_BLOCKED,
                        "initial lifetime also UNVERIFIED -> ratio undefined")

    def _radiation_points(self, ev: OfficialEvaluation) -> ScoreRow:
        imp = ev.radiation_improvement
        if imp is None or not imp.usable:
            return ScoreRow("radiation_gain", 15, None, SCORING_BLOCKED,
                            "improvement baseline UNDEFINED_BASELINE or "
                            "candidate band-1 output unverified")
        g = float(imp.value)
        if g >= 0.30:
            pts, tier = 15, "ge_30pct"
        elif g >= 0.15:
            pts, tier = 10, "15_30pct"
        else:
            pts, tier = 8, "lt_15pct"
        return ScoreRow("radiation_gain", 15, pts, "SCORED", tier)

    def _iteration_points(self, ev: OfficialEvaluation, n_iterations: int | None
                          ) -> ScoreRow:
        if n_iterations is None:
            return ScoreRow("iterations", 10, None, SCORING_BLOCKED,
                            "ITERATION_DEF unresolved: gradient updates and "
                            "PDE calls are NOT official iterations")
        if n_iterations <= 500:
            pts, tier = 10, "le_500"
        elif n_iterations <= 1000:
            pts, tier = 8, "500_1000"
        else:
            pts, tier = 5, "ge_1000"
        return ScoreRow("iterations", 10, pts, "SCORED", tier)

    def _uniformity_points(self, ev: OfficialEvaluation) -> ScoreRow:
        u = ev.signals.get("uniformity_std_over_mean")
        if u is None or not u.usable:
            return ScoreRow("uniformity", 5, None, SCORING_BLOCKED,
                            "UNIFORMITY_DEF unresolved; multiple definitions "
                            "kept side by side, none frozen")
        v = float(u.value)
        if v < 0.05:
            pts, tier = 5, "lt_5pct"
        elif v <= 0.10:
            pts, tier = 3, "5_10pct"
        else:
            pts, tier = 0, "gt_10pct"
        return ScoreRow("uniformity", 5, pts, "SCORED", tier)

    # -- main --------------------------------------------------------------
    def evaluate_official_score(self, ev: OfficialEvaluation,
                                n_iterations: int | None = None
                                ) -> OfficialScore:
        """The official-score column.  Hard-gated on verified physics."""
        t0 = time.perf_counter()
        rows: list[ScoreRow] = []
        sv = self.cfg.scoring

        # performance 45 = 15+15+10+5
        rows.append(self._lifetime_points(ev))
        rows.append(self._radiation_points(ev))
        rows.append(self._iteration_points(ev, n_iterations))
        rows.append(self._uniformity_points(ev))

        # engineering completeness 20 / physics insight 15 / innovation 10 /
        # presentation 5 / teamwork 5 are judged by humans; the evaluator
        # only registers the rubric, never self-assigns points.
        for key, pts, what in (("engineering_completeness", 20,
                                "code quality, modularisation, model accuracy, "
                                "stability & automation"),
                               ("physics_insight", 15,
                                "thermodynamic / evaporation mechanism insight"),
                               ("innovation", 10,
                                "RL framework originality"),
                               ("presentation", 5,
                                "report / video clarity"),
                               ("teamwork", 5, "team contribution")):
            rows.append(ScoreRow(key, pts, None, "N/A",
                                 f"human-judged rubric ({what}); evaluator "
                                 "never self-scores"))

        unresolved = self._unresolved()
        scored = [r for r in rows if r.status == "SCORED"]
        total = (sum(r.points for r in scored) if scored else None)
        summary = (f"performance sub-scores scored: {len(scored)}/4; "
                   f"unresolved official questions: {len(unresolved)} "
                   f"({', '.join(unresolved[:4])}...); total={total}")
        return OfficialScore(
            evaluator_version=self.version,
            scoring_status=sv.status,     # SCORING_VERSION_UNVERIFIED always
            total_points=total, rows=rows, summary=summary,
            seconds=time.perf_counter() - t0)

    # -- the two other, clearly separated quantities -----------------------
    def evaluate_engineering_objective(self, ev: OfficialEvaluation) -> Signal:
        """Continuous engineering target.  SCREEN_ONLY inputs allowed, but
        the signal itself is labelled and never feeds the official score."""
        return ev.engineering_objective or Signal.masked(
            "engineering_objective_R", "Ohm", source=SOURCE_SCREEN,
            fidelity=L2, status=BLOCKED, reason="no objective available")

    def evaluate_rl_signal(self, ev: OfficialEvaluation) -> Signal:
        """Reward-shaping signal.  Surrogate predictions allowed but masked;
        hard-constraint violations cannot be compensated by a high score."""
        if ev.overall_feasibility == INFEASIBLE:
            return Signal.masked(
                "rl_reward_basis", "-", source=SOURCE_RL, fidelity=L0,
                status=BLOCKED,
                reason="INFEASIBLE: no reward can compensate hard violations")
        r = ev.signals.get("R_cold_screen_Ohm")
        if r is not None and r.usable:
            return Signal.real("rl_reward_basis", float(r.value), "Ohm",
                               source=SOURCE_RL, fidelity=L2,
                               note="feasibility-first auxiliary reward basis "
                                    "(SCREEN_ONLY physics underneath)",
                               mesh_hash=r.mesh_hash,
                               physics_hash=r.physics_hash)
        return Signal.masked("rl_reward_basis", "-", source=SOURCE_RL,
                             fidelity=L0, status=BLOCKED,
                             reason="no usable cheap signal")

    # -- self audit --------------------------------------------------------
    def audit(self) -> dict[str, Any]:
        return {
            "evaluator_version": self.version,
            "scoring_table": {
                "name": self.cfg.scoring.name,
                "status": self.cfg.scoring.status,
                "weights": self.cfg.scoring.weights,
                "performance_breakdown": self.cfg.scoring.performance_breakdown,
            },
            "unresolved_questions_gating_score": self._unresolved(),
            "hard_gates": [
                "lifetime: requires verified lifetimes (never 300 W)",
                "radiation: requires verified 0-3 um net outputs (never total "
                "radiation, never UNDEFINED_BASELINE substitute)",
                "iterations: requires the official iteration definition",
                "uniformity: requires the official uniformity definition",
                "human rubric rows are never self-scored",
            ],
        }
