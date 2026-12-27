"""Benchmark integrity: SAC must never be a random search in disguise.

These tests use only the fast Python solver and require NO torch / checkpoint.
"""
from __future__ import annotations

import numpy as np

from naura_topopt.benchmark.runner import (
    _Counter, _checkpoint_training_timesteps, _random_search,
    _trained_policy_rollout,
)
from naura_topopt.config import load_config
from naura_topopt.geometry.demo_2d import build_geometry
from naura_topopt.physics.heat import HeatSolver
from naura_topopt.rl.basis import RBFField


def _ctx():
    cfg = load_config("configs/benchmark_quick.yaml")
    cfg.geometry.nx, cfg.geometry.ny = 21, 15
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    basis = RBFField(geom, cfg.rl.n_basis, cfg.rl.basis_kind)
    return cfg, solver, basis


def test_no_checkpoint_is_untrained_and_returns_no_design():
    cfg, solver, basis = _ctx()
    z, label, status = _trained_policy_rollout(
        basis, solver, cfg, _Counter(), 4, 0, 1.0, "")
    assert status == "UNTRAINED"
    assert z is None
    assert "UNTRAINED" in label


def test_missing_checkpoint_file_is_untrained(tmp_path):
    cfg, solver, basis = _ctx()
    missing = str(tmp_path / "does_not_exist.zip")
    z, label, status = _trained_policy_rollout(
        basis, solver, cfg, _Counter(), 4, 0, 1.0, missing)
    assert status == "UNTRAINED" and z is None
    assert "UNTRAINED" in label


def test_random_search_is_independent_and_spends_its_own_budget():
    cfg, solver, basis = _ctx()
    counter = _Counter()
    z = _random_search(basis, solver, cfg, counter, 5, 0, 1.0)
    assert z.shape == (cfg.rl.n_basis,)
    assert np.all(np.isfinite(z))
    assert counter.n == 5          # exactly the declared search evaluations


def test_training_cost_is_unknown_when_absent(tmp_path):
    assert _checkpoint_training_timesteps("") is None
    assert _checkpoint_training_timesteps(str(tmp_path / "no_model.zip")) is None
    # a checkpoint WITH a truthful summary reports the real count
    ck = tmp_path / "model_123.zip"
    ck.write_bytes(b"stub")
    (tmp_path / "train_summary.json").write_text(
        '{"status": "completed", "total_timesteps": 123}', encoding="utf-8")
    assert _checkpoint_training_timesteps(str(ck)) == 123
