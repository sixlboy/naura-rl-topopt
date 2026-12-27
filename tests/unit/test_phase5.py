"""Phase-5 regression tests: dominance audit, volume rules, multi-start,
best-feasible retention, objective decomposition, fair ranking.

All tests run on a small 21x15 grid and are cheap (< a few seconds each).
"""
from __future__ import annotations

import numpy as np
import pytest

from naura_topopt.config import RunConfig, load_config
from naura_topopt.geometry.demo_2d import build_geometry
from naura_topopt.physics.heat import HeatSolver


@pytest.fixture(scope="module")
def setup():
    cfg = RunConfig(**{**load_config("configs/demo_2d.yaml").model_dump(),
                       "geometry": {"nx": 21, "ny": 15}})
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    return cfg, geom, solver


def _original(cfg, geom):
    f = np.zeros(geom.n_nodes, dtype=float)
    f[geom.fixed_solid] = 1.0
    f[geom.fixed_void] = 0.0
    return f


def test_original_feasible_baseline(setup):
    """Original is a real feasible binary solid with nonzero volume."""
    cfg, geom, solver = setup
    from naura_topopt.physics.evaluation import UnifiedEvaluator
    from naura_topopt.physics.mechanics import ThermoElasticSolver
    orig = _original(cfg, geom)
    mech = ThermoElasticSolver(geom, cfg.physics)
    ev = UnifiedEvaluator(cfg, geom, solver, mech=mech)
    de = ev.evaluate_design(orig, design_id="orig")
    assert de.binary.final_feasible == "PASS"
    assert 0.09 < de.binary.volume_fraction < 0.13
    assert np.isfinite(de.binary.temperature_rmse)


def test_volume_upper_bound_rule(setup):
    """Volume constraint is an UPPER bound, not an equality."""
    cfg, geom, solver = setup
    from naura_topopt.topology.solid_search import SolidSearch
    s = SolidSearch(cfg, geom, solver)
    assert s.cap == pytest.approx(cfg.simp.volume_fraction)
    orig = _original(cfg, geom)
    r = s.run_from("orig", orig, n_iter=2, per_iter=2, volume_mode="cap")
    assert r.best_volume <= cfg.simp.volume_fraction + 1e-6


def test_unified_evaluation_repeatable(setup):
    """Same binary design evaluated twice gives identical metrics."""
    cfg, geom, solver = setup
    from naura_topopt.physics.evaluation import UnifiedEvaluator
    orig = _original(cfg, geom)
    ev = UnifiedEvaluator(cfg, geom, solver)
    a = ev.evaluate_binary(orig, design_id="a")
    b = ev.evaluate_binary(orig, design_id="b")
    assert a.temperature_rmse == pytest.approx(b.temperature_rmse, rel=1e-9)
    assert a.volume_fraction == pytest.approx(b.volume_fraction, rel=1e-9)


def test_multistart_runs_and_best_retention(setup):
    """Multi-start runs all starts and keeps the best feasible design."""
    cfg, geom, solver = setup
    from naura_topopt.topology.solid_search import multistart
    rep = multistart(cfg, geom, solver, n_iter=3, per_iter=2, volume_mode="cap")
    assert rep["n_starts"] >= 3
    assert rep["n_feasible"] >= 1
    assert rep["best_feasible_start"] is not None
    assert all(v["pde_calls"] > 0 for v in rep["starts"].values())


def test_fixed_volume_exchange_conserves(setup):
    """Class-A fixed-volume mode conserves material volume exactly."""
    cfg, geom, solver = setup
    from naura_topopt.topology.solid_search import SolidSearch, random_feasible_candidate
    s = SolidSearch(cfg, geom, solver)
    start = random_feasible_candidate(cfg, geom, seed=3, fill_fraction=0.4)
    r = s.run_from("rand", start, n_iter=3, per_iter=2, volume_mode="fixed")
    assert r.initial_volume == pytest.approx(r.best_volume, abs=1e-6)


def test_objective_decomposition(setup):
    """RMSE is dominated by mean bias; std is negligible (audit finding)."""
    cfg, geom, solver = setup
    from naura_topopt.physics.diagnostics import eval_surface_audit, _metrics
    orig = _original(cfg, geom)
    m = _metrics(solver, orig)
    assert abs(m["bias_K"]) > 10 * m["std_K"]
    ea = eval_surface_audit(geom, orig)
    assert ea["n_in_free_design"] == 0
    assert ea["optimiser_can_modify_eval_surface"] is False


def test_fair_ranking_all_binary(setup):
    """Across methods, ranking uses the unified binary objective only."""
    cfg, geom, solver = setup
    from naura_topopt.physics.evaluation import UnifiedEvaluator
    from naura_topopt.topology.solid_search import (original_candidate,
                                                     random_feasible_candidate)
    ev = UnifiedEvaluator(cfg, geom, solver)
    designs = {
        "Original": original_candidate(cfg, geom),
        "Random": random_feasible_candidate(cfg, geom, seed=0, fill_fraction=0.3),
    }
    scores = {k: ev.evaluate_binary(v, design_id=k).temperature_rmse
              for k, v in designs.items()}
    assert all(np.isfinite(v) for v in scores.values())
    # the evaluator is deterministic: the same field twice gives the same number
    again = {k: ev.evaluate_binary(v, design_id=k).temperature_rmse
             for k, v in designs.items()}
    assert again == scores


def test_phase6_convection_bug_explains_original_dominance(setup):
    """Phase-6 finding, pinned as a regression test.

    Until phase 6 the top-edge convection was applied to the Dirichlet row
    (slice-index bug), so the BC was silently inactive.  With that legacy
    behaviour Original dominated every random layout; with the corrected
    boundary condition it does not.  Both directions are asserted so that
    neither the bug nor the fix can silently come back.
    """
    cfg, geom, solver = setup
    from naura_topopt.physics.evaluation import UnifiedEvaluator
    from naura_topopt.topology.solid_search import (original_candidate,
                                                     random_feasible_candidate)

    def scores(c):
        g = build_geometry(c.geometry)
        s = HeatSolver(g, c.physics)
        ev = UnifiedEvaluator(c, g, s)
        d = {"Original": original_candidate(c, g),
             "Random": random_feasible_candidate(c, g, seed=0, fill_fraction=0.3)}
        return {k: ev.evaluate_binary(v, design_id=k).temperature_rmse
                for k, v in d.items()}, s

    fixed, solver_fixed = scores(cfg)
    assert solver_fixed.conv_idx.size and solver_fixed.conv_idx.min() >= (
        geom.nx * (geom.ny - 1))          # convection sits on the TOP row
    legacy_cfg = RunConfig(**{**cfg.model_dump(),
                              "physics": {**cfg.physics.model_dump(),
                                          "legacy_convection_row0": True}})
    legacy, solver_legacy = scores(legacy_cfg)
    assert solver_legacy.conv_idx.max() < geom.nx     # historical: bottom row
    assert legacy["Original"] < legacy["Random"]
    assert fixed["Original"] > fixed["Random"]


def test_solid_env_best_feasible(setup):
    """SolidEnv retains the best feasible design and starts from Original."""
    cfg, geom, solver = setup
    from naura_topopt.rl.solid_env import SolidTopOptEnv
    env = SolidTopOptEnv(cfg, geom, solver, case_set="train")
    obs, info = env.reset(seed=0, options={"start": "original"})
    assert env.observation_space.contains(obs)
    z = np.zeros(env.action_space.shape, dtype=np.float32)
    _, _, _, _, inf = env.step(z)
    sol, J, case = env.get_best_feasible()
    assert sol is not None and np.isfinite(J)
    assert inf["J_reference"] > 0
