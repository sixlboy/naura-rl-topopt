"""v4 feasible-library, feasible initialization and final_shape regression."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from naura_topopt.official3d import multires3d as MR
from naura_topopt.official3d import spec as SP
from naura_topopt.official3d import voxel as VX
from naura_topopt.official3d.feasible_library import (
    FeasibleLibrary, build_s1_design_grid, geometry_hash,
)
from naura_topopt.official_rl.env import OfficialRLEnv
from naura_topopt.official_rl.problem_spec import official_problem_spec


SPEC = SP.default_spec()


def _tiny_grid(n: int = 6, h: float = 0.1e-3) -> VX.VoxelGrid:
    m = np.zeros((n, n, n), bool)
    m[1:-1, 1:-1, :] = True
    return VX.VoxelGrid(m, h, (0.0, 0.0, 0.0),
                        {"fixed": np.zeros_like(m), "designable": np.ones_like(m)})


def test_geometry_hash_is_content_addressed():
    g = _tiny_grid()
    h1 = geometry_hash(g.mask, g.h, g.origin)
    h2 = geometry_hash(g.mask.copy(), g.h, g.origin)
    assert h1 == h2
    m = g.mask.copy()
    m[0, 0, 0] = True
    assert geometry_hash(m, g.h, g.origin) != h1


def test_library_roundtrip_preserves_real_mask(tmp_path: Path):
    lib = FeasibleLibrary(tmp_path)
    g = _tiny_grid()
    rec = lib.add_grid(g, candidate_id="tiny", source="unit-test",
                       spec=SPEC, electrode_basis="TEST",
                       envelope_basis="TEST")
    assert rec.n_cells == int(g.mask.sum())
    assert rec.geometry_hash == geometry_hash(g.mask, g.h, g.origin)
    again = FeasibleLibrary(tmp_path)
    g2 = again.load_grid("tiny")
    assert np.array_equal(g2.mask, g.mask)
    assert g2.h == g.h


def test_library_update_rejects_unknown_section(tmp_path: Path):
    lib = FeasibleLibrary(tmp_path)
    lib.add_grid(_tiny_grid(), candidate_id="t", source="x", spec=SPEC)
    with pytest.raises(KeyError):
        lib.update("t", not_a_section={})


def test_s1_builder_hits_exact_official_cell_count():
    g, provenance = build_s1_design_grid(SPEC)
    target = int(MR.design_grid(SPEC).n_cells)
    assert int(g.mask.sum()) == target == 296400
    assert provenance["volume_projection"]["exact"] is True
    assert provenance["volume_projection"]["n_components"] == 1


def test_env_rejects_wrong_initial_mask_volume():
    env = OfficialRLEnv(official_problem_spec(), episode_length=2, seed=0,
                        record_history=False)
    shape = MR.design_grid(SPEC).shape
    wrong = np.zeros(shape, bool)
    with pytest.raises(ValueError, match="requires exactly"):
        env.reset(seed=0, options={"initial_mask": wrong})


def test_env_accepts_real_s1_mask_and_records_provenance():
    env = OfficialRLEnv(official_problem_spec(), episode_length=2, seed=0,
                        record_history=False)
    g, _ = build_s1_design_grid(SPEC)
    obs, info = env.reset(seed=0, options={
        "initial_mask": g.mask,
        "initial_fixed": np.asarray(g.meta["fixed"], bool),
        "initial_mask_source": "FEASIBLE_LIBRARY:s1",
        "initial_mask_hash": "abc",
    })
    assert int(env._grid.mask.sum()) == 296400
    assert env._grid.meta["init_basis"] == "FEASIBLE_LIBRARY:s1"
    assert env._grid.meta["initial_mask_hash"] == "abc"
    assert np.array_equal(np.asarray(env._grid.meta["fixed"], bool),
                          np.asarray(g.meta["fixed"], bool) & g.mask)


def test_final_shape_renders_from_real_mask(tmp_path: Path):
    pytest.importorskip("matplotlib")
    from naura_topopt.visualization.final_shape import render_final_shape
    g = _tiny_grid(8)
    mask_path = tmp_path / "mask.npy"
    np.save(mask_path, g.mask)
    out = tmp_path / "final_shape.png"
    meta = render_final_shape(mask_path, out, source="unit-test",
                              feasibility="SCREEN_ONLY", detail="test",
                              h=g.h)
    assert out.exists() and out.stat().st_size > 1000
    assert meta["cells"] == int(g.mask.sum())
    assert meta["camera"]["elev"] == pytest.approx(35.264)
