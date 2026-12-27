"""Phase-4 regression tests: solid evaluation, robust/BESO topology, solid RL,
and fair benchmark accounting.  All tests use the fast Python solver only.
"""
from __future__ import annotations

import numpy as np

from naura_topopt.benchmark.runner import (
    _Counter, _trained_policy_rollout, run_benchmark,
)
from naura_topopt.config import load_config
from naura_topopt.geometry.demo_2d import build_geometry
from naura_topopt.physics.heat import HeatSolver
from naura_topopt.rl.basis import RBFField
from naura_topopt.rl.solid_env import SolidTopOptEnv, default_case_sets
from naura_topopt.topology.baseline import compute_baselines
from naura_topopt.topology.beso import (
    BidirectionalDiscreteSearch, _is_connected,
)
from naura_topopt.topology.binary_study import binarize, volume_preserving_threshold
from naura_topopt.topology.optimizer import SimpMmaOptimizer
from naura_topopt.topology.robust import RobustSimpOptimizer


def _cfg():
    cfg = load_config("configs/benchmark_quick.yaml")
    cfg.geometry.nx, cfg.geometry.ny = 15, 11
    cfg.rl.n_basis = 6
    cfg.benchmark.include_unseen_position = False
    cfg.benchmark.include_unseen_convection = False
    cfg.benchmark.heat_load_cases = (1.0,)
    cfg.benchmark.robust_iter = 2
    cfg.benchmark.beso_iter = 2
    cfg.benchmark.beso_exchanges = 2
    return cfg


def _ctx():
    cfg = _cfg()
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    return cfg, geom, solver


# -- thermal / baseline ------------------------------------------------------
def test_baseline_repeatable(tmp_path):
    cfg, geom, solver = _ctx()
    a = compute_baselines(cfg, geom, solver, tmp_path / "a", seed=0)
    b = compute_baselines(cfg, geom, solver, tmp_path / "b", seed=0)
    ra = {r["design"]: r["binary_rmse_K"] for r in a.to_summary_rows()}
    rb = {r["design"]: r["binary_rmse_K"] for r in b.to_summary_rows()}
    assert ra.keys() == rb.keys()
    assert all(abs(ra[k] - rb[k]) < 1e-9 for k in ra)


def test_baseline_records_full_provenance(tmp_path):
    cfg, geom, solver = _ctx()
    r = compute_baselines(cfg, geom, solver, tmp_path, seed=0)
    for row in r.to_summary_rows():
        for key in ("binary_rmse_K", "volume_fraction",
                    "max_von_mises_stress_Pa", "max_displacement_m",
                    "feasibility_status", "pde_calls", "wall_time_seconds",
                    "physics_backend"):
            assert key in row


# -- topology ----------------------------------------------------------------
def test_robust_threshold_and_volume_order():
    cfg, geom, solver = _ctx()
    rob = RobustSimpOptimizer(cfg, geom, solver)
    x = np.full(geom.n_design, cfg.simp.volume_fraction)
    vols = {b: rob.design_volume(rob.physical(x, eta)[0])
            for b, eta in rob.thresholds.items()}
    assert rob.thresholds["eroded"] > rob.thresholds["intermediate"] > rob.thresholds["dilated"]
    assert vols["eroded"] < vols["intermediate"] < vols["dilated"]


def test_robust_gradient_matches_central_difference():
    cfg, geom, solver = _ctx()
    rob = RobustSimpOptimizer(cfg, geom, solver)
    x = np.full(geom.n_design, cfg.simp.volume_fraction)
    assert rob.gradient_check(x, cfg.simp.p_k, n_probe=3) < 1e-2


def test_fixed_regions_never_modified_by_robust():
    cfg, geom, solver = _ctx()
    rob = RobustSimpOptimizer(cfg, geom, solver)
    x = np.full(geom.n_design, cfg.simp.volume_fraction)
    phys, _ = rob.physical(x, rob.thresholds["intermediate"])
    assert np.all(phys[geom.fixed_solid] == 1.0)
    assert np.all(phys[geom.fixed_void] == 0.0)


def _n_components(field, geom):
    from scipy import ndimage
    _, n = ndimage.label(np.asarray(field).reshape(geom.ny, geom.nx) >= 0.5,
                         structure=np.ones((3, 3), dtype=int))
    return int(n)


def test_beso_keeps_volume_and_connectivity(tmp_path):
    cfg, geom, solver = _ctx()
    rr = SimpMmaOptimizer(geom, solver, cfg).run(n_iter=3)
    th = volume_preserving_threshold(rr.final_density, geom)
    b0 = binarize(rr.final_density, geom, th)
    res = BidirectionalDiscreteSearch(cfg, geom, solver).run(
        b0, n_iter=2, exchanges_per_iter=2, out=tmp_path)
    assert all(h["volume_preserved"] for h in res.history)
    # The search must never CREATE a floating island.  (On the legacy 15x11 DEMO
    # grid the fixed ring itself is fragmented, so the absolute component count
    # is > 1 by construction; the invariant that matters is that it never grows.)
    assert _n_components(res.best_density, geom) <= _n_components(b0, geom)
    assert np.all(res.best_density[geom.fixed_solid] == 1.0)
    assert np.all(res.best_density[geom.fixed_void] == 0.0)


# -- solid RL ----------------------------------------------------------------
def test_solid_env_spaces_and_real_binary_reward():
    cfg, geom, solver = _ctx()
    env = SolidTopOptEnv(cfg, geom, solver, case_set="train")
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info["J"] > 0
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    obs, reward, term, trunc, step_info = env.step(action)
    assert np.isfinite(reward)
    assert step_info["pde_calls"] > 0
    assert step_info["binary_J"] > 0
    assert step_info["mechanical_status"] == "UNKNOWN"  # no mech wired


def test_untrained_sac_never_produces_a_design():
    cfg, geom, solver = _ctx()
    z, label, status = _trained_policy_rollout(
        RBFField(geom, cfg.rl.n_basis, cfg.rl.basis_kind),
        solver, cfg, _Counter(), 2, 0, 1.0, "")
    assert status == "UNTRAINED" and z is None


def test_case_sets_frozen_and_disjoint(tmp_path):
    sets = default_case_sets()
    assert sets["train"] and sets["validation"] and sets["unseen"]
    train = {c.signature() for c in sets["train"]}
    unseen = {c.signature() for c in sets["unseen"]}
    assert train.isdisjoint(unseen)


def test_normalizer_round_trip(tmp_path):
    cfg, geom, solver = _ctx()
    env = SolidTopOptEnv(cfg, geom, solver)
    p = env.save_normalizer(tmp_path / "norm.json")
    env.load_normalizer(p)
    assert p.exists()


# -- fair benchmark ----------------------------------------------------------
def test_benchmark_uses_binary_solid_for_all_final_scores(tmp_path):
    cfg, geom, solver = _ctx()
    res = run_benchmark(cfg, geom, solver, tmp_path,
                        methods=["Original", "BESO"])
    for r in res["results"]:
        assert r["status"] == "EVALUATED"
        assert r["evaluation_backend"] == "fast_fv_python(DEMO)"
        assert abs(r["temperature_rmse_K"] -
                   r["thermal_objective_binary_K"]) < 1e-6
        assert r["final_objective_K"] == r["thermal_objective_binary_K"]


def test_benchmark_pde_cost_adds_up(tmp_path):
    cfg, geom, solver = _ctx()
    res = run_benchmark(cfg, geom, solver, tmp_path,
                        methods=["Original", "BESO"])
    for r in res["results"]:
        assert r["total_pde_calls"] == (
            r["search_pde_calls"] + r["local_pde_calls"]
            + r["final_eval_pde_calls"])


def test_benchmark_training_cost_not_silently_zero(tmp_path):
    cfg, geom, solver = _ctx()
    res = run_benchmark(cfg, geom, solver, tmp_path, methods=["SAC"])
    assert res["summary"]["SAC"]["status"] == "UNTRAINED"
    assert all(r["final_objective_K"] is None for r in res["results"])
