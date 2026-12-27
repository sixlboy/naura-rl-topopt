"""Physics validation of the 2D thermo-elastic FEM module (no fabricated data)."""
from __future__ import annotations

import numpy as np
import pytest

from naura_topopt.config import PhysicsConfig, SimpConfig
from naura_topopt.geometry.demo_2d import DemoGeometry, build_geometry
from naura_topopt.physics.mechanics import ThermoElasticSolver


def _geo(nx=11, ny=11) -> DemoGeometry:
    from naura_topopt.config import GeometryConfig
    return build_geometry(GeometryConfig(nx=nx, ny=ny))


def test_mechanics_uniform_no_expansion_is_zero_stress():
    """Zero thermal load -> zero stress & displacement (trivially exact)."""
    geom = _geo()
    solver = ThermoElasticSolver(geom, PhysicsConfig())
    rho = np.ones(geom.n_nodes)
    T = np.full(geom.n_nodes, solver.cfg.T_ref)
    sol = solver.solve(rho, T, p_e=1.0)
    assert sol.converged
    assert sol.max_stress < 1e-6
    assert sol.max_displacement < 1e-9
    assert sol.equilibrium_residual < 1e-8


def test_mechanics_uniform_expansion_free_bar_analytic():
    """Analytic benchmark: 1D-like bar, left edge clamped, uniform dT.

    Plane-stress, free right end: sigma_xx ~ 0, ux(L) ~ alpha*dT*L.
    Use full-density (rho=1), p_e=1 so E=E_solid everywhere.
    """
    geom = _geo(nx=21, ny=9)
    cfg = PhysicsConfig(E_solid=200e9, alpha=1e-5, poisson=0.3, T_ref=300.0)
    X, Y = geom.meshgrid()
    # Minimal rigid-mode restraint: pin ONE corner in x&y, and bottom edge in y.
    # This permits free in-plane expansion (no artificial stress concentration).
    ux_mask = ((X <= geom.xs[0] + 1e-12) & (Y <= geom.ys[0] + 1e-12)).ravel()
    uy_mask = (Y <= geom.ys[0] + 1e-12).ravel()
    solver = ThermoElasticSolver(geom, cfg, plane="stress",
                                 ux_mask=ux_mask, uy_mask=uy_mask)
    dT = 50.0
    T = np.full(geom.n_nodes, cfg.T_ref + dT)
    sol = solver.solve(np.ones(geom.n_nodes), T, p_e=1.0)
    assert sol.converged, sol.equilibrium_residual
    L = geom.xs[-1] - geom.xs[0]
    expected_ux = cfg.alpha * dT * L
    # max horizontal displacement at right edge
    u = sol.u.reshape(geom.n_nodes, 2)
    X, Y = geom.meshgrid()
    right = (X >= geom.xs[-1] - 1e-12).ravel()
    ux_right = u[right, 0].mean()
    rel = abs(ux_right - expected_ux) / expected_ux
    assert rel < 0.15, f"free-expansion ux={ux_right:.6e} expected={expected_ux:.6e}"
    # stress should be near zero (free expansion), relative to E*alpha*dT
    scale = cfg.E_solid * cfg.alpha * dT
    assert sol.max_stress / scale < 0.15


def test_mechanics_clamped_boundary_thermal_stress_scale():
    """All-boundary-clamped uniform dT -> nonzero thermal stress O(E alpha dT).

    We assert the physically expected order of magnitude only; exact magnitude
    depends on corner constraints and free interior.
    """
    geom = _geo(nx=15, ny=15)
    cfg = PhysicsConfig(E_solid=200e9, alpha=1e-5, poisson=0.3, T_ref=300.0)
    X, Y = geom.meshgrid()
    boundary = ((X <= geom.xs[0] + 1e-12) | (X >= geom.xs[-1] - 1e-12)
                | (Y <= geom.ys[0] + 1e-12) | (Y >= geom.ys[-1] - 1e-12)).ravel()
    solver = ThermoElasticSolver(geom, cfg, plane="stress",
                                 clamp_mask=boundary)
    dT = 30.0
    T = np.full(geom.n_nodes, cfg.T_ref + dT)
    rho = np.ones(geom.n_nodes)
    sol = solver.solve(rho, T, p_e=1.0)
    assert sol.converged
    scale = cfg.E_solid * cfg.alpha * dT
    assert 0.3 * scale < sol.max_stress < 5.0 * scale


def test_mechanics_equilibrium_residual_reported():
    geom = _geo()
    solver = ThermoElasticSolver(geom, PhysicsConfig())
    rng = np.random.default_rng(0)
    rho = 0.3 + 0.7 * rng.random(geom.n_nodes)
    T = 320.0 + 20.0 * rng.random(geom.n_nodes)
    sol = solver.solve(rho, T, p_e=3.0)
    assert np.isfinite(sol.equilibrium_residual)
    assert sol.equilibrium_residual < 1e-6
    assert sol.max_stress >= 0.0
    assert sol.max_displacement >= 0.0


def test_mechanics_plane_strain_runs():
    geom = _geo(nx=13, ny=13)
    solver = ThermoElasticSolver(geom, PhysicsConfig(), plane="strain")
    sol = solver.solve(np.ones(geom.n_nodes),
                       np.full(geom.n_nodes, 320.0), p_e=1.0)
    assert sol.converged and sol.plane == "strain"
