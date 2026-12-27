"""Phase-9s2: global topology actions, continuous action spaces, honest audit."""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import ndimage

from naura_topopt.official3d import action_space3d as AS
from naura_topopt.official3d import design_eval as DE
from naura_topopt.official3d import global_moves3d as GM
from naura_topopt.official3d import search_space_audit as AUD
from naura_topopt.official3d.search3d_global import (feasibility_screen,
                                                     run_global_search)
from naura_topopt.official3d.spec import default_spec
from naura_topopt.official3d.voxel import solid_cylinder
from naura_topopt.visualization.constraint_status import geometry_hash


@pytest.fixture(scope="module")
def spec():
    return default_spec()


@pytest.fixture(scope="module")
def grid(spec):
    return AS.initial_grid(spec)


def _legal(g, n_before):
    m = np.asarray(g.mask, bool)
    fx = np.asarray(g.meta["fixed"], bool)
    assert int(m.sum()) == n_before
    assert not np.any(fx & ~m)
    lab, n = ndimage.label(m, structure=GM._STRUCT3)
    assert n == 1


# -- audit ------------------------------------------------------------------
def test_audit_lattice_reports_non_integer_official_volume_in_solve_cells(spec):
    d = AUD.audit_lattice(spec)
    assert d["solve_lattice"]["billet_cells"] == 2400
    assert d["official_design_lattice"]["billet_cells"] == 296400
    assert 1.0 < d["mismatch"]["solve_vs_design_volume_pct"] < 1.5
    assert not d["mismatch"]["integer_representable"]
    assert d["envelope_assumption"]["status"] == "ENVELOPE_UNVERIFIED"


def test_audit_detects_the_80_parallel_shortcut(spec):
    g = solid_cylinder(spec.solve_resolution_m, spec.diameter_m, spec.height_m,
                       spec.envelope_diameter_m, spec.electrode_radius_m)
    s = AUD.audit_shortcuts(g)
    assert s["independent_parallel_columns_at_narrowest_layer"] >= 70
    assert s["initial_is_parallel_not_series"]
    assert abs(s["R_over_1D_series_reference"] - 1.0) < 0.02


def test_audit_move_reach_is_bounded(spec):
    d = AUD.audit_move_reach(spec, trials=24)
    assert d["swap"]["cells_touched_range"] == [2, 2]
    assert d["redistribute"]["cells_touched_range"] == [4, 4]
    assert d["redistribute"]["max_fraction_of_billet_pct"] < 0.3


# -- global moves -----------------------------------------------------------
@pytest.mark.parametrize("kind", ["region_redistribute", "path_extend",
                                  "curve_reroute", "cross_section_change",
                                  "multiscale_update"])
def test_global_moves_are_atomic_and_volume_neutral(grid, kind):
    rng = np.random.default_rng(3)
    mv = GM.propose_global(grid, rng, kind=kind, voltage=100.0)
    assert mv is not None, kind
    assert mv.volume_neutral
    assert mv.n_cells_after == mv.n_cells_before == 2400
    assert mv.n_components_after == 1
    g1 = GM.apply_global(grid, mv)
    _legal(g1, grid.n_cells)
    assert geometry_hash(g1) != geometry_hash(grid)
    assert mv.shortcut_flag in ("SHORTCUT_INTRODUCED", "SHORTCUT_REDUCED",
                                "UNCHANGED")


def test_large_region_move_relocates_far_more_than_local_moves(grid):
    rng = np.random.default_rng(7)
    mv = GM.region_redistribute(grid, rng, n_cells=120, voltage=100.0)
    assert mv is not None
    assert len(mv.removed) == 120 and len(mv.added) == 120
    assert mv.action_params["centroid_shift_cells"] > 1.5
    assert mv.parallel_after < mv.parallel_before   # fewer parallel shortcuts


def test_rule_curves_are_labelled_as_representation_tests_only(grid):
    rng = np.random.default_rng(11)
    mv = GM.curve_reroute(grid, rng, curve_kind="helix_test")
    assert mv is not None
    assert mv.action_params["curve_kind"] == "helix_test"
    assert "representation tests only" in mv.action_params["note"]
    default = GM.propose_global(grid, rng, kind="curve_reroute")
    assert default is not None
    assert default.action_params["curve_kind"] == "random"


def test_implicit_field_update_thresholds_a_real_field(grid):
    X, Y, Z = np.indices(grid.shape, dtype=float)
    f = np.exp(-((X - 8) ** 2 + (Y - 8) ** 2) / (2 * 3.0 ** 2))
    mv = GM.implicit_field_update(grid, f, np.random.default_rng(3))
    assert mv is not None
    _legal(GM.apply_global(grid, mv), grid.n_cells)
    assert isinstance(mv.repair, dict) and "operations" in mv.repair


# -- continuous action spaces ----------------------------------------------
@pytest.mark.parametrize("name", ["rbf", "local", "neural"])
def test_continuous_actions_create_distinct_topologies(grid, name):
    d = AS.diversity_probe(grid, space=name, n=8, seed=3)
    assert d["action_dim"] > 0
    assert d["n_changed_topology"] >= 2
    assert d["n_unique_hashes"] >= 3
    assert d["cells_changed_min"] >= 1


def test_action_realisation_records_parameters_and_repair(grid):
    sp = AS.MultiScaleRBF(grid.shape)
    z = sp.sample(np.random.default_rng(0))
    r = AS.realise_action(grid, sp, z)
    assert r.space == "multiscale_rbf"
    assert len(r.action) == sp.dim
    assert r.hash_before == geometry_hash(grid)
    assert r.status in ("OK", "NO_LEGAL_MATERIALISATION")
    if r.status == "OK":
        assert r.move["repair"] is not None
        assert r.n_cells_after == r.n_cells_before


# -- feasibility-first evaluation ------------------------------------------
def test_screen_never_claims_official_feasibility(grid, spec):
    scr = feasibility_screen(grid, spec)
    assert scr["overall_feasibility"] == DE.UNDETERMINED
    assert scr["checks"]["solver_status"] == DE.NOT_SOLVED
    assert scr["checks"]["steady_thermal_status"] == DE.UNVERIFIED
    assert scr["thermal_proxy"]["trust"] == "SCREEN_ONLY"
    assert 2000 < scr["thermal_proxy"]["proxy_T_max_K"] < 4000  # real 300 W PDE


def test_official_volume_field_has_correct_units(spec):
    ev = DE.decide(solid_cylinder(spec.solve_resolution_m, spec.diameter_m,
                                  spec.height_m, spec.envelope_diameter_m,
                                  spec.electrode_radius_m), spec)
    assert ev.official_volume_mm3 == pytest.approx(294.524, rel=1e-3)


def test_global_search_history_has_four_bests_and_no_fake_feasible(tmp_path, spec):
    r, paths = run_global_search(spec, root=tmp_path, seed=3, n_steps=1,
                                 proposals=1, space_names=("local",),
                                 verbose=False)
    assert r.best_feasible is None
    d = json.loads((tmp_path / "search3d_global" / "history.json").read_text(
        encoding="utf-8"))
    assert set(d["summaries"]) >= {
        "current_candidate", "accepted_current",
        "best_screen_candidate", "best_feasible"}
    assert d["summaries"]["best_feasible"] is None
    assert all("SCREEN_ONLY" in st["proxy_basis"] for st in d["steps"]
               if "proxy_basis" in st)
