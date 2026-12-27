import numpy as np
from naura_topopt.geometry.demo_2d import build_geometry
from naura_topopt.physics.heat import HeatSolver
from naura_topopt.topology.simp import DensityFilter, heaviside, heaviside_grad


def test_projection_grad():
    x = np.linspace(0, 1, 21)
    num = (heaviside(x+1e-6, 6, 0.5) - heaviside(x-1e-6, 6, 0.5))/2e-6
    assert np.allclose(num, heaviside_grad(x, 6, 0.5), atol=1e-4)


def test_filter_chain(small_cfg):
    g = build_geometry(small_cfg.geometry)
    F = DensityFilter(g, 2.0)
    rng = np.random.default_rng(0)
    x = rng.random(g.n_nodes); v = rng.random(g.n_nodes)
    eps = 1e-6
    lhs = np.dot(v, (F.apply(x+eps*x)-F.apply(x-eps*x))/(2*eps))
    rhs = np.dot(F.chain(v), x)
    assert abs(lhs-rhs)/abs(lhs) < 1e-6


def test_adjoint_gradient(small_cfg):
    g = build_geometry(small_cfg.geometry)
    s = HeatSolver(g, small_cfg.physics)
    rng = np.random.default_rng(2)
    rho = 0.3 + 0.4*rng.random(g.n_nodes)
    rho[g.fixed_solid] = 1.0; rho[g.fixed_void] = 0.0
    J, grad = s.objective(rho, 2.0, "rmse")
    idx = rng.choice(g.free_design_idx, 4, replace=False)
    for i in idx:
        eps = 1e-5
        rp = rho.copy(); rp[i] += eps
        rm = rho.copy(); rm[i] -= eps
        fd = (s.objective(rp, 2.0, "rmse")[0]-s.objective(rm, 2.0, "rmse")[0])/(2*eps)
        assert abs(fd-grad[i])/max(abs(fd),1e-8) < 0.1
