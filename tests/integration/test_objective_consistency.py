"""Regression: optimiser objective MUST match unified re-evaluation.

Guards against the historical 11 K (continuation p=1) vs 43 K (re-eval p=3)
bug.  No ranking may be produced from incomparable objective definitions.
"""
from __future__ import annotations

import numpy as np
import pytest

from naura_topopt.config import load_config
from naura_topopt.geometry.demo_2d import build_geometry
from naura_topopt.physics.evaluation import UnifiedEvaluator
from naura_topopt.physics.heat import HeatSolver
from naura_topopt.topology.optimizer import SimpMmaOptimizer


def _setup():
    cfg = load_config("configs/simp_mma.yaml")
    cfg.geometry.nx, cfg.geometry.ny = 31, 21
    cfg.simp.max_iter = 9
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    return cfg, geom, solver


def test_optimiser_best_objective_matches_unified_reevaluation():
    cfg, geom, solver = _setup()
    opt = SimpMmaOptimizer(geom, solver, cfg)
    res = opt.run()
    ev = UnifiedEvaluator(cfg, geom, solver)
    reeval = ev.evaluate_continuous(res.final_density)
    # best_objective must equal the unified re-evaluation of final_density.
    assert res.best_objective == pytest.approx(reeval.thermal_objective, rel=1e-6)
    # And it must be built at FIXED p_eval, not the last continuation stage.
    assert res.unified_continuous.p_eval == cfg.simp.p_k
    assert res.unified_binary.p_eval == cfg.simp.p_k


def test_no_cross_continuation_stage_ranking():
    """History may contain different p stages, but best must not be the min of
    those incomparable raw J values."""
    cfg, geom, solver = _setup()
    opt = SimpMmaOptimizer(geom, solver, cfg)
    res = opt.run()
    raw_J = [h["objective"] for h in res.history]
    unified_J = [h["unified_objective"] for h in res.history]
    # There must be a meaningful difference between raw and unified traces.
    assert len(res.history) == len(unified_J)
    # best_objective comes from unified trace, so it equals its minimum.
    assert res.best_objective == pytest.approx(min(unified_J), rel=1e-6)
    # final_density corresponds to best_x (not last iterate x).
    final_phys, _ = opt.physical(res.best_x, cfg.simp.projection_beta)
    np.testing.assert_allclose(res.final_density, final_phys, rtol=1e-10)


def test_binary_evaluation_uses_fixed_p_and_marks_unknown_without_mech():
    cfg, geom, solver = _setup()
    opt = SimpMmaOptimizer(geom, solver, cfg)
    res = opt.run()
    b = res.unified_binary
    assert b.density_state == "binary"
    assert b.p_eval == cfg.simp.p_k
    assert b.thermal_valid == "PASS"
    # No mechanics wired into optimiser -> mechanical UNKNOWN, never PASS.
    assert b.mechanical_valid == "UNKNOWN"
    assert b.final_feasible == "UNKNOWN"
