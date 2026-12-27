import numpy as np
import pytest
from naura_topopt.geometry.demo_2d import build_geometry
from naura_topopt.physics.heat import HeatSolver


def test_heat_solve(small_cfg):
    g = build_geometry(small_cfg.geometry)
    s = HeatSolver(g, small_cfg.physics)
    sol = s.solve(np.ones(g.n_nodes), 1.0)
    assert sol.converged
    assert np.all(np.isfinite(sol.T))
    assert sol.T.min() >= small_cfg.physics.dirichlet_T - 1e-6


def test_heat_balance(small_cfg):
    g = build_geometry(small_cfg.geometry)
    s = HeatSolver(g, small_cfg.physics)
    sol = s.solve(np.ones(g.n_nodes), 1.0)
    net = np.sum(sol.A @ sol.T - sol.b)
    assert abs(net) < 1e-4 * max(1, np.abs(sol.b).max())


def test_low_k_raises(small_cfg):
    g = build_geometry(small_cfg.geometry)
    s = HeatSolver(g, small_cfg.physics)
    # pure void with huge penalty can be ill-conditioned -> should not NaN silently
    rho = np.zeros(g.n_nodes)
    rho[g.fixed_solid] = 1.0
    sol = s.solve(rho, 1.0)
    assert np.all(np.isfinite(sol.T))


def test_metrics(small_cfg):
    g = build_geometry(small_cfg.geometry)
    s = HeatSolver(g, small_cfg.physics)
    sol = s.solve(np.ones(g.n_nodes), 1.0)
    m = s.metrics(sol)
    for k in ("temperature_mean_K", "temperature_std_K",
              "temperature_rmse_K", "temperature_range_K"):
        assert np.isfinite(m[k])
    assert m["temperature_std_K"] >= 0
