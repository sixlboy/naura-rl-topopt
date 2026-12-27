from __future__ import annotations

import numpy as np

from naura_topopt.official3d import geometry_domains as GD
from naura_topopt.official3d import electric as EL
from naura_topopt.official3d.feasible_library import FeasibleLibrary
from naura_topopt.official3d.voxel import VoxelGrid, solid_cylinder


def test_official_claims_use_distinct_statuses():
    claims = {c.key: c.status for c in GD.OFFICIAL_GEOMETRY_CLAIMS}
    assert claims["initial_billet"] == GD.CONFIRMED
    assert claims["grid_resolution"] == GD.CONFIRMED
    assert claims["equal_volume"] == GD.CONFIRMED
    assert claims["final_design_domain"] == GD.UNSPECIFIED
    assert claims["outer_envelope"] == GD.UNSPECIFIED
    assert claims["manufacturing_constraints"] == GD.UNSPECIFIED
    assert claims["confined_impossibility"] == GD.DERIVED


def test_domains_separate_initial_design_and_electrodes():
    d = GD.geometry_domains()
    assert d.initial_material_domain["status"] == GD.CONFIRMED
    assert d.design_space_domain["status"] == GD.PROJECT_ASSUMPTION
    assert d.electrode_fixed_region["position_status"] == GD.CONFIRMED
    assert d.electrode_fixed_region["area_status"] == GD.PROJECT_ASSUMPTION
    assert d.initial_material_domain["kind"] == "solid_cylinder"
    assert d.electrode_fixed_region["kind"] == "axis_centered_end_pads"


def test_axis_anchor_centers_electrode_without_changing_mask():
    lib = FeasibleLibrary("data/feasible_library")
    g = lib.load_grid("s1_series_box")
    ga = GD.axis_anchor_grid(g)
    assert np.array_equal(g.mask, ga.mask)
    assert ga.n_cells == g.n_cells == 296400
    fixed = np.asarray(ga.meta["fixed"], bool)
    idx = np.argwhere(fixed[:, :, 0])
    p = np.asarray(ga.origin[:2]) + (idx[:, :2] + 0.5) * ga.h
    np.testing.assert_allclose(p.mean(axis=0), 0.0, atol=1e-12)
    assert ga.is_single_component()


def test_initial_cylinder_axis_electrode_has_same_design_cells():
    h = 1.0e-4
    g = solid_cylinder(h, 5.0e-3, 15.0e-3,
                       envelope_diameter=8.0e-3, electrode_radius=1.0e-3)
    assert g.n_cells == 296400
    assert g.is_single_component()
    fixed = np.asarray(g.meta["fixed"], bool)
    assert fixed[:, :, 0].any() and fixed[:, :, -1].any()


def test_axis_anchored_v6_candidate_conducts_without_floating_cells():
    lib = FeasibleLibrary("data/feasible_library")
    s1 = lib.load_grid("s1_series_box")
    mask = np.load("runs/current/best_shape.npy")
    frozen = VoxelGrid(mask, s1.h, s1.origin, dict(s1.meta))
    anchored = GD.axis_anchor_grid(frozen)
    coarse = anchored.coarsen(2)
    es = EL.solve_electric(coarse, 100.0)
    assert es.n_floating_cells == 0
    assert 1.0 < es.resistance_Ohm < 100.0
    assert es.current_imbalance < 1e-8
