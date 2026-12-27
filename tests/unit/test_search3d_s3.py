"""Phase-9s3: design lattice, short guard, layered screening, honest history."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from naura_topopt.official3d import multires3d as MR
from naura_topopt.official3d import search3d_s3 as S3
from naura_topopt.official3d.spec import default_spec
from naura_topopt.official3d.voxel import VoxelGrid


@pytest.fixture(scope="module")
def spec():
    return default_spec()


@pytest.fixture(scope="module")
def design(spec):
    return MR.design_grid(spec)


# -- 1. resolution ledger and design-grid invariants ------------------------
def test_design_resolution_and_separate_volume_accounts(design, spec):
    ld = MR.volume_ledger(design, spec)
    assert design.h == spec.design_resolution_m
    assert ld["design_raster_cells"] == ld["official_cell_count"] == 296400
    assert ld["equal_volume_design_lattice"] is True
    # analytic and raster volumes are recorded separately, never substituted
    assert ld["analytic_cylinder_mm3"] != ld["design_raster_mm3"]
    assert abs(ld["analytic_vs_design_pct"]) < 1.0
    assert ld["coarse_lattice"]["integer_representable"] is False


def test_design_metrics_fixed_pads_connectivity_and_width(design, spec):
    dm = MR.design_metrics(design, spec)
    assert dm["connectivity_ok"] and dm["electrode_ok"] and dm["fixed_preserved"]
    assert min(dm["electrode_cells_per_face"]) > 0
    assert dm["path"]["geodesic_min_cells"] == 149
    assert dm["path"]["min_conductor_width_cells"] >= 2


# -- 2. topology consistency and short detection ---------------------------
def test_initial_topology_preserved_on_both_physics_grids(design, spec):
    for k in (5, 2):
        _, guard = MR.coarsen_guard(design, k, spec=spec)
        assert guard["phantom_edges"] == 0
        assert guard["topology_preserved"] is True
        assert guard["rankable_by_coarse_resistance"] is True


def test_coarse_guard_detects_physically_joined_conductors(design, spec):
    """Two bars separated by ONE design cell must not be ranked on 0.5 mm."""
    m = np.zeros(design.shape, bool)
    m[20:30, 30:50, :] = True
    m[31:41, 30:50, :] = True
    m[20:41, 30:50, :3] = True            # joined at the bottom -> one body
    fixed = np.zeros(design.shape, bool)
    fixed[20:30, 35:45, 0] = True
    fixed[31:41, 35:45, -1] = True
    m |= fixed
    meta = dict(design.meta)
    meta["fixed"] = fixed
    meta["envelope"] = np.ones_like(m)
    g = VoxelGrid(m, design.h, design.origin, meta)
    dm = MR.design_metrics(g, spec)
    assert dm["connectivity_ok"] is True
    assert dm["path"]["min_gap_cells"] == 1
    _, guard5 = MR.coarsen_guard(g, 5, spec=spec)
    assert guard5["phantom_edges"] > 0
    assert guard5["rankable_by_coarse_resistance"] is False
    assert guard5["shortcut_flag"] == "NONPHYSICAL_CONTACT"


def test_gap_aware_repair_logs_clearance_and_never_removes_pads(design, spec):
    from naura_topopt.official3d import action_space3d as AS
    space = AS.MultiScaleRBF(design.shape, spec=spec, levels=1, coarse=2,
                             sigma_cells=10.0)
    field = space.field(space.sample(np.random.default_rng(4)))
    g, rep = MR.gap_aware_materialise(design, field, spec=spec, seed=3)
    assert g is not None and rep["status"] == "OK"
    assert rep["n_cells"] == int(design.n_cells)
    assert not np.any(np.asarray(design.meta["fixed"], bool) &
                      ~np.asarray(g.mask, bool))
    assert rep["design_metrics"]["connectivity_ok"] is True
    assert rep["repairs"][0]["op"] == "threshold"
    # every repair is recorded; a phantom contact is flagged, never hidden
    assert "coarse_guard" in rep
    assert rep["shortcut_flag"] in ("NONE", "SHORTCUT_INTRODUCED")


# -- 3. expressiveness of long thin paths (diagnostic, not RL output) ------
def test_series_diagnostic_is_a_real_series_path(spec):
    b = MR.series_path_benchmark(spec, width_cells=15, gap_cells=5, passes=3)
    assert b["label"].startswith("DIAGNOSTIC_ONLY")
    p = b["geometry"]["path"]
    assert b["geometry"]["connectivity_ok"] is True
    assert b["geometry"]["electrode_ok"] is True
    assert p["tortuosity"] > 1.5                # not a straight/bundled rod
    assert p["min_cross_section_cells"] < 1000  # thinner than the billet
    assert b["gain_vs_straight"] > 5.0
    # the guard records whether the coarse grid may rank it; the
    # medium-grid resistance is always a real PDE result
    assert b["resistance"]["resolutions"]["coarse"]["status"] in ("OK", "VETO")
    assert b["resistance"]["resolutions"]["medium"]["R_cold_Ohm"] > 0


def test_constriction_action_conserves_volume_and_raises_medium_R(design, spec):
    g, rep = MR.reservoir_constriction(
        design, np.zeros(design.shape), np.random.default_rng(12), spec=spec,
        width_cells=11)
    assert rep["status"] == "OK"
    assert int(g.n_cells) == int(design.n_cells)
    assert rep["design_metrics"]["connectivity_ok"] is True
    assert rep["design_metrics"]["electrode_ok"] is True
    assert rep["design_metrics"]["path"]["min_cross_section_cells"] < 500
    rc = MR.resistance_convergence(g, spec=spec)
    r_medium = rc["resolutions"]["medium"]["R_cold_Ohm"]
    r_base = 4.14e-5
    assert r_medium is not None and r_medium > 5.0 * r_base
    assert rc["resolutions"]["fine"]["status"] == "BLOCKED_COST"


# -- 4. three-level screening and no false feasibility ---------------------
def test_level1_and_level2_report_costs_and_pde_counts(design, spec):
    g1 = S3.level1_geometry(design, spec)
    g2 = S3.level2_electric(design, spec)
    assert g1["status"] == "PASS" and g1["n_pde"] == 0
    assert g1["seconds"] >= 0.0
    assert g2["status"] == "OK" and g2["n_pde"] == 2
    assert g2["seconds"] > 0.0
    assert g2["R_screen_Ohm"] > 0
    assert g2["rank_grid"] in ("coarse", "medium")


def test_unrankable_candidate_is_not_declared_feasible(design, spec):
    # a design whose medium AND coarse grids are both unrepresentable
    m = np.zeros(design.shape, bool)
    m[20:30, 30:50, :] = True
    m[31:41, 30:50, :] = True
    m[20:41, 30:50, :3] = True
    fixed = np.zeros(design.shape, bool)
    fixed[20:30, 35:45, 0] = True
    fixed[31:41, 35:45, -1] = True
    m |= fixed
    meta = dict(design.meta)
    meta["fixed"] = fixed
    g = VoxelGrid(m, design.h, design.origin, meta)
    g1 = S3.level1_geometry(g, spec)
    g2 = S3.level2_electric(g, spec)
    assert g1["checks"]["connectivity_status"] == "PASS"
    assert g2["status"] in ("OK", "BLOCKED_TOPOLOGY")
    assert g2["convergence"]["resolutions"]["coarse"]["R_cold_Ohm"] is None or \
        g2["convergence"]["resolutions"]["coarse"]["guard"][
            "rankable_by_coarse_resistance"] is False
    # an unavailable fine grid never produces an official verdict
    l3 = S3.level3_official(design, spec, resolution="fine")
    assert l3["status"] == "BLOCKED_COST"
    assert l3["official_status"] is None
    assert l3["overall_feasibility"] == "UNDETERMINED"


# -- 5. real history artefacts ---------------------------------------------
def test_real_history_rows_are_traceable_when_present():
    p = Path("runs/search3d_s3/history.json")
    if not p.exists():
        pytest.skip("p9s3 run artefacts not generated in this checkout")
    h = json.loads(p.read_text(encoding="utf-8"))
    rows = h.get("steps", [])
    assert rows
    for row in rows:
        assert row.get("geometry_hash")
        assert row.get("mask_npy")
        assert row.get("accepted_flag") in (True, False)
        # the recorder flattens whitelisted telemetry into the row
        for key in ("n_pde", "cumulative_cost_s", "cells_moved",
                    "design_geometry_hash", "rank_grid", "reward"):
            assert key in row
        assert row["reward"] is None
        assert row.get("feasibility") is not None
    assert h.get("summaries", {}).get("best_feasible") is None


def test_global_move_audit_measures_inherited_actions():
    p = Path("runs/search3d_s3/global_move_audit.json")
    if not p.exists():
        pytest.skip("p9s3 run artefacts not generated in this checkout")
    a = json.loads(p.read_text(encoding="utf-8"))
    assert set(a["rows"]) == {"region_redistribute", "path_extend", "curve_reroute", "cross_section_change", "multiscale_update", "implicit_field_update"}
    for row in a["rows"].values():
        if row.get("status") == "OK":
            assert row["tortuosity"] is not None
            assert row["fraction_of_billet_moved_pct"] >= 0.0
            assert "phantom_edges" in row
