"""Low-cost RL interface readiness tests (NOT formal training)."""
from __future__ import annotations

import numpy as np
import pytest

from naura_topopt.config import load_config
from naura_topopt.geometry.demo_2d import build_geometry
from naura_topopt.physics.heat import HeatSolver
from naura_topopt.physics.mechanics import ThermoElasticSolver
from naura_topopt.rl.env import TopOptEnv

gym = pytest.importorskip("gymnasium")


def _env(mech=None, uncertainty=False):
    cfg = load_config("configs/sac.yaml")
    cfg.geometry.nx, cfg.geometry.ny = 21, 15
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    return TopOptEnv(geom, solver, cfg, mech=mech,
                     uncertainty_enabled=uncertainty), cfg


def test_env_obs_shape_matches_space():
    env, cfg = _env()
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert env.observation_space.contains(obs)
    action = np.zeros(env.action_space.shape[0], dtype=np.float32)
    obs2, r, term, trunc, info = env.step(action)
    assert env.observation_space.contains(obs2)
    assert np.isfinite(r)


def test_env_uncertainty_obs_dim():
    env, _ = _env(uncertainty=True)
    obs, _ = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape
    assert env.observation_space.contains(obs)


def test_env_with_mechanics_reports_stress():
    cfg = load_config("configs/sac.yaml")
    cfg.geometry.nx, cfg.geometry.ny = 21, 15
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    mech = ThermoElasticSolver(geom, cfg.physics)
    env = TopOptEnv(geom, solver, cfg, mech=mech)
    env.reset(seed=0)
    action = np.zeros(env.action_space.shape[0], dtype=np.float32)
    _, _, _, _, info = env.step(action)
    assert info["max_stress_Pa"] is not None
    assert info["max_stress_Pa"] >= 0.0


def test_env_checker():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.env_checker import check_env
    env, _ = _env()
    check_env(env, warn=True)


def test_mechanics_within_env_reasonable_time():
    """One step with FEM must stay cheap (<5 s) on this small grid."""
    import time
    cfg = load_config("configs/sac.yaml")
    cfg.geometry.nx, cfg.geometry.ny = 21, 15
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    mech = ThermoElasticSolver(geom, cfg.physics)
    env = TopOptEnv(geom, solver, cfg, mech=mech)
    env.reset(seed=0)
    t0 = time.perf_counter()
    env.step(np.zeros(env.action_space.shape[0], dtype=np.float32))
    assert time.perf_counter() - t0 < 5.0


def test_readiness_report_schema_includes_gpu_and_loss_fields(tmp_path):
    """The manual readiness report must expose CUDA/loss evidence fields."""
    import importlib.util
    import json
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "scripts" / "verify_rl_readiness.py"
    spec = importlib.util.spec_from_file_location("verify_rl_readiness", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._write(tmp_path, [{"check": "dummy", "status": "PASS",
                           "detail": "ok"}], False, device="cpu")
    d = json.loads((tmp_path / "rl_readiness_report.json").read_text(encoding="utf-8"))
    assert d["torch_ok"] is False
    for key in ("compute_capability", "loss_log_rows", "n_partial", "gpu"):
        assert key in d
    assert "No download" in d["note"]
