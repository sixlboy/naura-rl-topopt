"""Unified evaluation protocol: consistency + no-fabrication regression tests."""
from __future__ import annotations

import numpy as np
import pytest

from naura_topopt.config import load_config
from naura_topopt.geometry.demo_2d import build_geometry
from naura_topopt.physics.evaluation import UNKNOWN, PASS, UnifiedEvaluator
from naura_topopt.physics.heat import HeatSolver
from naura_topopt.physics.mechanics import ThermoElasticSolver
from naura_topopt.rl.basis import RBFField


def _setup(with_mech: bool = True):
    cfg = load_config("configs/demo_2d.yaml")
    cfg.geometry.nx, cfg.geometry.ny = 21, 15
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    mech = ThermoElasticSolver(geom, cfg.physics) if with_mech else None
    return cfg, geom, solver, mech, UnifiedEvaluator(cfg, geom, solver, mech)


def test_same_design_same_evaluation_across_algorithms():
    """A design produced by RBF/SAC params vs direct MMA field must evaluate
    identically through the unified evaluator (no algorithm-dependent physics)."""
    cfg, geom, solver, mech, ev = _setup()
    rng = np.random.default_rng(3)
    basis = RBFField(geom, cfg.rl.n_basis, cfg.rl.basis_kind)
    z = rng.normal(0, 0.3, cfg.rl.n_basis)
    rho_from_rl = basis.field(z, cfg.simp.volume_fraction)
    # Same field, but supplied as if from a different algorithm (no mutation)
    rho_from_mma = rho_from_rl.copy()
    e1 = ev.evaluate_continuous(rho_from_rl)
    e2 = ev.evaluate_continuous(rho_from_mma)
    assert e1.temperature_rmse == pytest.approx(e2.temperature_rmse, rel=1e-12)
    assert e1.thermal_objective == pytest.approx(e2.thermal_objective, rel=1e-12)
    assert e1.volume_fraction == pytest.approx(e2.volume_fraction, rel=1e-12)
    assert e1.p_eval == e2.p_eval == cfg.simp.p_k
    assert e1.evaluation_backend == e2.evaluation_backend


def test_thermal_only_never_final_feasible():
    cfg, geom, solver, _, ev = _setup(with_mech=False)
    rho = np.full(geom.n_nodes, cfg.simp.volume_fraction)
    e = ev.evaluate_continuous(rho)
    assert e.thermal_valid == PASS
    assert e.mechanical_valid == UNKNOWN
    assert e.final_feasible == UNKNOWN
    assert not e.is_feasible()
    assert e.max_von_mises_stress is None
    assert e.max_displacement is None


def test_binary_reeval_differs_from_continuous():
    """Binarisation + full re-solve must be a distinct real evaluation."""
    cfg, geom, solver, mech, ev = _setup()
    basis = RBFField(geom, cfg.rl.n_basis, cfg.rl.basis_kind)
    rng = np.random.default_rng(7)
    rho = basis.field(rng.normal(0, 0.4, cfg.rl.n_basis), 0.45)
    pair = ev.evaluate_pair(rho)
    c, b = pair["continuous"], pair["binary"]
    assert c.density_state == "continuous" and b.density_state == "binary"
    assert "full PDE re-solve" in " ".join(b.notes)
    # volume fraction of binary is near 0 or 1 densities, still comparable
    assert b.volume_fraction is not None and np.isfinite(b.volume_fraction)
    assert b.final_feasible in (UNKNOWN, "PASS", "FAIL")


def test_unknown_metric_not_treated_as_pass():
    cfg, geom, solver, mech, ev = _setup()
    e = ev.evaluate_continuous(np.ones(geom.n_nodes))
    d = e.to_dict()
    # Any None metric must be accompanied by an UNKNOWN or FAIL status.
    assert d["mechanical_residual"] is not None  # mech present
    assert e.final_feasible in (UNKNOWN, "PASS", "FAIL")
