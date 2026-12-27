"""Unit tests: engineering constraints influence reward + constraint critic.

Task v11 item 3 requires PROOF that the engineering indicators (min section,
min gap, curvature, CV_T, evaporation, creep) actually change the reward and
the constraint-critic cost vector -- i.e. they influence the actor's action
selection, not merely report after the fact.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official_rl import constraint_sac as CS          # noqa: E402
from naura_topopt.official_rl.reward import ConstrainedReward, RewardConfig  # noqa: E402
from naura_topopt.official_rl.engineering_constraints import (      # noqa: E402
    ENGINEERING_CONSTRAINT_NAMES, engineering_costs,
)
from naura_topopt.official_rl.training_signal import TrainingSignal  # noqa: E402


def _dummy_evaluation():
    """Minimal OfficialEvaluation-like object for reward.compute."""
    class _Sig:
        usable = False
        value = None

    class _Ev:
        hard_constraints = {"connectivity": "PASS", "electrode": "PASS",
                            "discrete_equal_volume": "PASS"}
        overall_feasibility = "FEASIBLE"
        radiation_improvement = None
        engineering_objective = None
        signals = _Sig()
        def __init__(self):
            self.signals = type("S", (), {"get": lambda self, k: _Sig()})()
    return _Ev()


def test_constraint_names_extended():
    assert len(CS.CONSTRAINT_NAMES) == 8
    assert "temperature_uniformity" in CS.CONSTRAINT_NAMES
    assert "evaporation" in CS.CONSTRAINT_NAMES
    assert "creep" in CS.CONSTRAINT_NAMES
    assert "min_cross_section" in CS.CONSTRAINT_NAMES


def test_lagrangian_limits_extended():
    lag = CS.Lagrangian()
    assert lag.limits.shape == (8,)


def test_engineering_cost_changes_constraint_vector():
    hard = {"connectivity": "PASS", "electrode": "PASS"}
    transient = {"state": CS.STADY_FEASIBLE}
    # baseline: no engineering violations
    eng0 = {k: 0.0 for k in ENGINEERING_CONSTRAINT_NAMES}
    ev0 = {k: True for k in ENGINEERING_CONSTRAINT_NAMES}
    c0, _ = CS.constraint_costs(hard, transient, engineering=eng0,
                                engineering_valid=ev0)
    # violate min_gap and curvature
    eng1 = dict(eng0); eng1["min_gap"] = 1.0; eng1["curvature"] = 0.8
    c1, _ = CS.constraint_costs(hard, transient, engineering=eng1,
                                engineering_valid=ev0)
    assert c1[CS.CONSTRAINT_NAMES.index("min_gap")] > c0[
        CS.CONSTRAINT_NAMES.index("min_gap")]
    assert c1[CS.CONSTRAINT_NAMES.index("curvature")] > c0[
        CS.CONSTRAINT_NAMES.index("curvature")]


def test_engineering_cost_changes_reward():
    rw = ConstrainedReward(config=RewardConfig())
    ev = _dummy_evaluation()
    # no engineering violations -> no eng cost
    eng0 = {k: 0.0 for k in ENGINEERING_CONSTRAINT_NAMES}
    ev0 = {k: True for k in ENGINEERING_CONSTRAINT_NAMES}
    p0 = rw.compute(ev, engineering_costs=eng0, engineering_valid=ev0)
    # violate min_cross_section -> reward should decrease (more negative)
    eng1 = dict(eng0); eng1["min_cross_section"] = 1.0
    p1 = rw.compute(ev, engineering_costs=eng1, engineering_valid=ev0)
    # with a violation present, total_cost > 0 -> reward = -lambda * cost, so
    # the violated case is MORE negative than the clean case
    assert p1.training_reward < p0.training_reward


def test_training_signal_includes_engineering_penalty():
    """The dense RL reward (not only the formal packet) must feel violations."""
    sig = TrainingSignal("A_geometry_capability", internal_shaping=True)
    common = dict(step=0,
                  info={"action_status": "OK", "cells_moved": 0},
                  hard_constraints={"connectivity": "PASS"},
                  geometry_signals={},
                  screen_meta={"rankable": False, "R_Ohm": None,
                               "status": "OK_SCREEN_ONLY"})
    zero = {k: 0.0 for k in ENGINEERING_CONSTRAINT_NAMES}
    valid = {k: True for k in ENGINEERING_CONSTRAINT_NAMES}
    p0 = sig.compute(**common, engineering_costs=zero,
                     engineering_valid=valid)
    bad = dict(zero)
    bad["min_gap"] = 1.0
    p1 = sig.compute(**common, engineering_costs=bad,
                     engineering_valid=valid)
    assert p1.reward < p0.reward
    assert p1.components["engineering"] < 0.0


def test_masked_thermal_tier_contributes_zero():
    # when the thermal tier is masked (no temperature field), its costs are 0
    # and valid=False, so it must not change the constraint vector
    hard = {"connectivity": "PASS"}
    transient = {"state": CS.STADY_FEASIBLE}
    eng = {"min_cross_section": 0.0, "min_gap": 0.0, "curvature": 0.0,
           "temperature_uniformity": 0.0, "evaporation": 0.0, "creep": 0.0}
    ev = {"min_cross_section": True, "min_gap": True, "curvature": True,
          "temperature_uniformity": False, "evaporation": False, "creep": False}
    costs, valid = CS.constraint_costs(hard, transient, engineering=eng,
                                       engineering_valid=ev)
    assert valid[CS.CONSTRAINT_NAMES.index("temperature_uniformity")] == 0.0
    assert valid[CS.CONSTRAINT_NAMES.index("evaporation")] == 0.0
    assert costs[CS.CONSTRAINT_NAMES.index("temperature_uniformity")] == 0.0


if __name__ == "__main__":
    test_constraint_names_extended()
    test_lagrangian_limits_extended()
    test_engineering_cost_changes_constraint_vector()
    test_engineering_cost_changes_reward()
    test_training_signal_includes_engineering_penalty()
    test_masked_thermal_tier_contributes_zero()
    print("all engineering-constraint tests PASS")
