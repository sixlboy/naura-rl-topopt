"""v8 — the global electrode is ONE immutable object shared by all candidates."""
from __future__ import annotations

import numpy as np

from naura_topopt.official3d import electric as EL
from naura_topopt.official3d import fixed_electrodes as FE
from naura_topopt.official3d.feasible_library import FeasibleLibrary
from naura_topopt.official3d.voxel import VoxelGrid


def test_canonical_pad_is_single_source_and_stable():
    pad = FE.ELECTRODE_PAD_1MM
    assert pad.shape == (FE.NX, FE.NY, FE.NZ)
    again = FE.electrode_pad_1mm()
    assert np.array_equal(pad, again)
    assert FE.pad_hash() == FE.pad_hash()
    # exactly one cell thick on each end face
    assert not pad[:, :, 1:-1].any()
    assert pad[:, :, 0].sum() == pad[:, :, -1].sum() == 316


def test_global_electrode_installed_identically_on_all_candidates():
    lib = FeasibleLibrary("data/feasible_library")
    hashes = set()
    for cid in ("s1_series_box", "branch_stubs"):
        g = lib.load_grid(cid)
        inst = FE.install_fixed_electrode(g)
        au = FE.audit_electrode(inst)
        assert au.pad_hash == FE.pad_hash()
        assert au.dirichlet_cells_A == au.dirichlet_cells_B == 158
        assert au.contact_cells_A == au.contact_cells_B == 158
        assert au.fixed_preserved
        # contact centroid on the global axis, not the structure centroid
        assert abs(au.centroid_xy_A_mm[0]) < 1e-6
        assert abs(au.centroid_xy_A_mm[1]) < 0.1
        hashes.add(np.ascontiguousarray(inst.meta["fixed"]).tobytes())
    assert len(hashes) == 1  # byte-identical Dirichlet pad for both candidates


def test_fixed_electrode_is_never_recomputed_from_structure_centroid():
    """Two structures with different centroids still get the SAME pad cells."""
    lib = FeasibleLibrary("data/feasible_library")
    s1 = FE.install_fixed_electrode(lib.load_grid("s1_series_box"))
    br = FE.install_fixed_electrode(lib.load_grid("branch_stubs"))
    # masks differ as geometry, but the fixed contact region is identical
    assert not np.array_equal(s1.mask, br.mask)
    assert np.array_equal(s1.meta["fixed"], br.meta["fixed"])


def test_action_layer_preserves_fixed_and_does_not_remove_electrode_cells():
    from naura_topopt.official_rl.radiation_actions import propose_radiation_sensitive
    lib = FeasibleLibrary("data/feasible_library")
    g = FE.install_fixed_electrode(lib.load_grid("s1_series_box"))
    fixed = np.asarray(g.meta["fixed"], bool)
    rng = np.random.default_rng(7)
    for _ in range(12):
        action = rng.uniform(-1, 1, 12).astype(np.float32)
        ng, _reason, _info = propose_radiation_sensitive(g, action, rng)
        if ng is None:
            continue
        assert np.array_equal(np.asarray(ng.meta["fixed"], bool), fixed)
        m = np.asarray(ng.mask, bool)
        assert not np.any(fixed & ~m)  # electrode material never removed


def test_dirichlet_nodes_match_physical_contact():
    lib = FeasibleLibrary("data/feasible_library")
    g = FE.install_fixed_electrode(lib.load_grid("s1_series_box"))
    active, padA, padB, floating = EL._active_and_pads(g)
    au = FE.audit_electrode(g)
    assert int(padA.sum()) == au.dirichlet_cells_A
    assert int(padB.sum()) == au.dirichlet_cells_B
    assert floating == 0
