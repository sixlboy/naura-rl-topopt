"""Phase-6 regression tests: grid consistency, BC correctness, energy balance,
objective well-posedness, and the corrected model v2.

All tests are cheap (<= 61x43) and use the fast Python solver only.
"""
from __future__ import annotations

import numpy as np
import pytest

from naura_topopt.config import RunConfig, load_config
from naura_topopt.geometry.demo_2d import build_geometry
from naura_topopt.geometry.demo_2d_v2 import build_geometry_v2, describe_geometry
from naura_topopt.physics.heat import HeatSolver
from naura_topopt.physics.mesh_study import nested_grids, run_grid_case
from naura_topopt.physics.metrics import objective_from_metrics
from naura_topopt.physics.objective_study import (target_response, summarise,
                                                  uniform_fill_field,
                                                  volume_sweep)


@pytest.fixture(scope="module")
def cfg_v1():
    return load_config("configs/demo_2d.yaml")


@pytest.fixture(scope="module")
def cfg_v2():
    return load_config("configs/demo_2d_v2.yaml")


def _v2(cfg, nx=None, ny=None):
    g = cfg.geometry.model_copy(update={"nx": nx or cfg.geometry.nx,
                                        "ny": ny or cfg.geometry.ny})
    geom = build_geometry_v2(g, cfg.phase6.source_rect, cfg.phase6.design_x,
                             cfg.phase6.cold_band)
    return geom, HeatSolver(geom, cfg.physics)


# -- grid family -------------------------------------------------------------
def test_nested_grid_family_reproduces_history():
    grids = nested_grids((21, 41, 61, 81))
    assert grids == [(21, 15), (41, 29), (61, 43), (81, 57)]
    with pytest.raises(ValueError):
        nested_grids((31,))


def test_area_weighted_load_is_grid_independent(cfg_v1):
    """With the area-weighted source the injected power is the same on every grid."""
    rows = [run_grid_case(cfg_v1, n, ny, "A1") for n, ny in ((21, 15), (41, 29), (61, 43))]
    q = [r["heat_in_W"] for r in rows]
    assert max(q) - min(q) < 1e-9
    assert all(r["balance_rel_error"] < 1e-6 for r in rows)
    # without the correction the load varies by >5 %
    rows0 = [run_grid_case(cfg_v1, n, ny, "A0") for n, ny in ((21, 15), (161, 113))]
    assert abs(rows0[0]["heat_in_W"] - rows0[1]["heat_in_W"]) > 1e-3


def test_v1_is_not_a_refinement_sequence(cfg_v1):
    rows = [run_grid_case(cfg_v1, n, ny, "A0")
            for n, ny in ((21, 15), (41, 29), (61, 43), (81, 57))]
    vals = [r["legacy_mean_K"] for r in rows]
    assert vals[1] - vals[0] > 5.0          # 17 K jump between 21x15 and 41x29
    monotone = all(b >= a for a, b in zip(vals, vals[1:])) or \
        all(b <= a for a, b in zip(vals, vals[1:]))
    assert not monotone


def test_v2_converges_monotonically(cfg_v2):
    rows = [run_grid_case(cfg_v2, n, ny, "A3")
            for n, ny in ((21, 15), (41, 29), (61, 43), (81, 57))]
    vals = [r["line_mean_K"] for r in rows]
    assert all(b >= a for a, b in zip(vals, vals[1:]))   # monotone
    assert (vals[-1] - vals[0]) < 15.0                    # and bounded


# -- boundary conditions -----------------------------------------------------
def test_convection_is_on_the_top_row(cfg_v1):
    cfg = load_config("configs/demo_2d.yaml", overrides={
        "geometry": {"nx": 41, "ny": 29}})
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    assert solver.conv_idx.size == geom.nx
    assert solver.conv_idx.min() == geom.nx * (geom.ny - 1)
    rho = np.zeros(geom.n_nodes); rho[geom.fixed_solid] = 1.0
    bal = solver.energy_balance(solver.solve(rho, 3.0))
    assert bal["convection_out_W"] > 0.05 * bal["heat_in_W"]
    assert abs(bal["imbalance_W"]) / bal["heat_in_W"] < 1e-6


def test_legacy_flag_reproduces_the_inactive_convection(cfg_v1):
    cfg = load_config("configs/demo_2d.yaml", overrides={
        "geometry": {"nx": 21, "ny": 15},
        "physics": {"legacy_convection_row0": True}})
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    assert solver.conv_idx.max() < geom.nx            # row 0 == Dirichlet row
    rho = np.zeros(geom.n_nodes); rho[geom.fixed_solid] = 1.0
    bal = solver.energy_balance(solver.solve(rho, 3.0))
    assert bal["convection_out_W"] == pytest.approx(0.0, abs=1e-9)
    # and it reproduces the archived phase-5 number
    assert solver.metrics(solver.solve(rho, 3.0))["temperature_rmse_K"] == \
        pytest.approx(33.403, abs=0.01)


# -- model v2 ---------------------------------------------------------------
def test_v2_geometry_invariants(cfg_v2):
    geom, solver = _v2(cfg_v2, 61, 43)
    d = describe_geometry(geom, "v2")
    assert d["source_in_design"] == 0                 # source always solid
    assert d["source_connected_to_cold"] is True      # design domain bridges it
    assert d["min_feature_cells"] >= 2.0              # no sub-cell features
    assert d["ring_components"] == 0
    assert d["eval_rows"] == 1                        # chip top face
    assert np.all(geom.fixed_solid[geom.source])       # source is solid
    assert not np.any(geom.design & geom.eval_surface)
    # the cold plate is the top band and it is the Dirichlet set
    assert solver.dirichlet_mode == "cold_plate"
    assert solver.dirichlet_idx.min() > geom.n_nodes // 2
    # every design row is between the chip face and the cold plate
    rows = np.unique(np.flatnonzero(geom.design) // geom.nx)
    assert rows.size == d["design_rows"] and rows.max() <= geom.ny - 2


def test_v2_heat_balance_and_sink_share(cfg_v2):
    geom, solver = _v2(cfg_v2, 61, 43)
    rho = np.zeros(geom.n_nodes); rho[geom.fixed_solid] = 1.0
    bal = solver.energy_balance(solver.solve(rho, 3.0))
    assert bal["heat_in_W"] == pytest.approx(0.137142857, rel=1e-6)
    assert bal["sink_out_W"] == pytest.approx(bal["heat_in_W"], rel=1e-6)
    assert bal["convection_out_W"] == pytest.approx(0.0, abs=1e-12)
    assert bal["rel_error"] < 1e-6


# -- objective well-posedness ----------------------------------------------
def test_v1_objective_is_degenerate(cfg_v1):
    cfg = load_config("configs/demo_2d.yaml", overrides={
        "geometry": {"nx": 41, "ny": 29}})
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    rows = volume_sweep(solver, (0.0, 0.2, 0.5, 1.0))
    s = summarise(rows, (320.0,))
    # adding material HEATS the eval surface -> the empty design is "optimal"
    assert s["J_excess"]["argmin_design_fill"] == 0.0
    assert s["J_excess"]["monotone_decreasing"] is False
    assert s["J_uniformity"]["dynamic_range_K"] < 2.0


def test_v2_objective_cap_binds(cfg_v2):
    geom, solver = _v2(cfg_v2, 61, 43)
    rows = volume_sweep(solver, (0.0, 0.15, 0.5, 1.0))
    s = summarise(rows, (300.0,))
    assert s["J_excess"]["argmin_design_fill"] == 1.0
    assert s["J_excess"]["monotone_decreasing"] is True
    assert s["J_excess"]["dynamic_range_K"] > 50.0


def test_target_temperature_flips_the_optimum(cfg_v1):
    """The RMSE optimum follows target_T: that is why it is not a design objective."""
    cfg = load_config("configs/demo_2d.yaml", overrides={
        "geometry": {"nx": 41, "ny": 29}})
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    rows = volume_sweep(solver, (0.0, 0.3, 0.6, 1.0))
    tr = {r["target_K"]: r for r in target_response(rows, (315.0, 345.0))}
    assert tr[315.0]["best_design_fill"] == 0.0
    assert tr[345.0]["best_design_fill"] == 1.0


# -- v2 benchmark -----------------------------------------------------------
def test_v2_benchmark_improves_on_original(cfg_v2, tmp_path):
    from naura_topopt.topology.v2_bench import run_v2_benchmark
    cfg = load_config("configs/demo_2d_v2.yaml", overrides={
        "geometry": {"nx": 21, "ny": 15},
        "phase6": {"n_iter": 3, "per_iter": 2, "simp_iter": 4}})
    rep = run_v2_benchmark(cfg, tmp_path, grid=(21, 15), refine=True)
    rows = {r["method"]: r for r in rep["rows"]}
    assert rows["Original"]["objective_K"] > rows["Fins-4"]["objective_K"]
    assert rows["MultiStart"]["improvement_vs_original_K"] > 5.0
    # volume cap respected for every solid candidate
    cap = rep["volume_cap_full_field"]
    for r in rows.values():
        assert r["full_vf"] <= cap + 1e-3
    # the ranking is stable under 2x refinement
    assert rep["grid_refinement"]["best_by_fine_grid"] in {
        "MultiStart", "Fins-4", "BESO-from-Fins"}
    assert rows["Original"]["state"] == "binary"
    assert rows["Uniform-Grey"]["state"] == "continuous"
