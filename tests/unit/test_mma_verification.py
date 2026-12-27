"""Independent MMA verification tests (existing regression tests stay intact)."""
import numpy as np

from naura_topopt.topology.mma import MMA
from naura_topopt.topology.mma_verification import (
    ReferenceMMA, audit_mma, subproblem_gradient_check,
)


def test_current_mma_is_labelled_as_a_variant():
    assert hasattr(MMA, "variant")
    assert "NOT standard" in MMA.variant
    assert "one-sided" in MMA.variant


def test_current_subproblem_gradient_matches_analytic():
    r = subproblem_gradient_check("current", n=6, seed=1)
    assert r["passed"], r
    assert r["max_gradient_error_relative"] < 1e-4
    assert r["value_match_error"] < 1e-8


def test_reference_subproblem_gradient_matches_analytic():
    r = subproblem_gradient_check("reference", n=6, seed=1)
    assert r["passed"], r
    assert r["max_gradient_error_relative"] < 1e-4
    assert r["value_match_error"] < 1e-8


def test_reference_mma_1d_active_constraint():
    m = ReferenceMMA(np.zeros(1), np.ones(1), move=0.5)
    x = np.array([0.2])
    for _ in range(30):
        xn = m.step(x, 0.5 * (x[0] - 0.7) ** 2, np.array([x[0] - 0.7]),
                    x[0] - 0.6, np.array([1.0]))
        if np.max(np.abs(xn - x)) < 1e-9:
            break
        x = xn
    assert abs(x[0] - 0.6) < 1e-3


def test_independent_benchmarks_are_bounded_and_feasible():
    rep = audit_mma(iters=25, seed=2)
    assert rep["all_gradient_checks_passed"]
    assert rep["all_solutions_in_box"]
    assert rep["all_final_constraints_satisfied"]
    assert not rep["is_standard_mma"]
    assert len(rep["benchmarks"]) == 3


def test_current_mma_original_regressions_still_hold():
    # keep the two historical tests' assertions as a regression guard
    m = MMA(np.zeros(1), np.ones(1), move=0.5)
    x = np.array([0.2])
    for _ in range(20):
        f0 = 0.5 * (x[0] - 0.7) ** 2
        xn = m.step(x, f0, np.array([x[0] - 0.7]), x[0] - 0.6, np.array([1.0]))
        if np.max(np.abs(xn - x)) < 1e-8:
            break
        x = xn
    assert abs(x[0] - 0.6) < 1e-3
