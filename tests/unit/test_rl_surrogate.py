import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from naura_topopt.geometry.demo_2d import build_geometry
from naura_topopt.physics.heat import HeatSolver
from naura_topopt.rl.env import TopOptEnv
from naura_topopt.rl.basis import RBFField
from naura_topopt.rl.rewards import RewardConfig, compute_reward
from naura_topopt.comsol.backend import SimulationResult, NullBackend


def test_rbf_field(small_cfg):
    g = build_geometry(small_cfg.geometry)
    b = RBFField(g, small_cfg.rl.n_basis)
    rho = b.field(np.zeros(small_cfg.rl.n_basis), 0.4)
    assert rho.shape == (g.n_nodes,)
    assert 0 <= rho.min() <= rho.max() <= 1
    assert np.all(rho[g.fixed_solid] == 1.0)


def test_env_reset_step(small_cfg):
    g = build_geometry(small_cfg.geometry)
    s = HeatSolver(g, small_cfg.physics)
    env = TopOptEnv(g, s, small_cfg)
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape
    assert env.observation_space.contains(obs.astype(np.float32))
    a = np.zeros(env.action_space.shape, dtype=np.float32)
    obs2, r, term, trunc, info = env.step(a)
    assert np.isfinite(r)
    assert "objective" in info


def test_reward_anti_gaming():
    c = RewardConfig()
    r_repeat = compute_reward(10, 11, 0.5, 0.5, None, c, True, False, True)
    r_improve = compute_reward(10, 5, 0.4, 0.5, None, c, True, False, False)
    assert r_improve > r_repeat


def test_null_backend_no_fabrication():
    b = NullBackend("test")
    res = b.evaluate(np.zeros(3), {})
    assert res.solver_status == "failed"
    assert res.temperature_rmse is None
    assert not res.feasible(volume_max=1.0)
