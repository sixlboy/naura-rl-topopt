"""Unit tests for the v6 radiation-sensitive actions, direction model and
output policy.  No PDE is solved here: these are invariants, not physics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from naura_topopt.official3d.voxel import VoxelGrid
from naura_topopt.official_rl import radiation_actions as RDA
from naura_topopt.official_rl import topology_actions as TS
from naura_topopt.official_rl.direction_model import DirectionModel, features
from naura_topopt.official_rl.outputs import (prune_checkpoints,
                                              strip_for_minimal,
                                              write_metrics_csv)


def _slab(nx=16, ny=4, nz=6) -> VoxelGrid:
    m = np.zeros((nx, ny, nz), bool)
    m[2:nx - 2, 1:ny - 1, :] = True
    fixed = np.zeros_like(m)
    fixed[2:nx - 2, 1:ny - 1, 0] = True
    fixed[2:nx - 2, 1:ny - 1, -1] = True
    meta = {"fixed": fixed, "designable": np.ones_like(m), "envelope": np.ones_like(m)}
    return VoxelGrid(m, 1e-4, (0.0, 0.0, 0.0), meta)


def test_exposure_counts_void_neighbours():
    g = _slab()
    e = RDA.exposure(g.mask)
    assert int(e.max()) <= 6
    # a cell fully surrounded in the slab interior has fewer exposed faces than
    # a corner cell of the slab
    interior = (8, 2, 3)
    assert e[interior] <= 2


def test_openness_separates_surface_from_buried():
    m = np.zeros((9, 9, 9), bool)
    m[2:7, 2:7, 2:7] = True
    centre = np.array([[4, 4, 4]])
    face = np.array([[4, 4, 7]])
    o_c = RDA.escape_openness(m, centre, n_steps=6)[0]
    o_f = RDA.escape_openness(m, face, n_steps=6)[0]
    assert o_c == 0.0
    assert o_f > 0.0


def test_proposal_keeps_volume_and_never_fills_gap():
    g = _slab()
    rng = np.random.default_rng(3)
    accep = 0
    for i in range(6):
        a = rng.uniform(-1, 1, 12)
        a[3] = 0.2
        # the toy slab is thinner than one 2x2x2 solver cell; block mode must
        # refuse it rather than remove a phantom cell.  Cell mode keeps the
        # original volume/gap invariant test meaningful on this toy geometry.
        ng, reason, info = RDA.propose_radiation_sensitive(g, a, rng,
                                                           solve_k=1)
        if ng is None:
            assert reason in TS.REASONS or reason == "NO_CANDIDATE"
            continue
        accep += 1
        assert int(ng.n_cells) == int(g.n_cells)
        gap = TS.gap_channel(g.mask, dmax=4)
        added = np.asarray(ng.mask, bool) & ~np.asarray(g.mask, bool)
        assert not (added & gap).any()
    assert accep >= 1


def test_block_mode_is_visible_to_the_solver_grid():
    """A whole-solver-cell move must change the coarse occupancy it is solved on."""
    m = np.zeros((24, 16, 20), bool)
    m[2:-2, 2:-2, 1:-1] = True
    fixed = np.zeros_like(m)
    fixed[:, :, 0] = m[:, :, 0]
    fixed[:, :, -1] = m[:, :, -1]
    meta = {"fixed": fixed, "designable": np.ones_like(m), "envelope": np.ones_like(m)}
    g = VoxelGrid(m, 1e-4, (0.0, 0.0, 0.0), meta)
    rng = np.random.default_rng(5)
    accepted = 0
    for i in range(12):
        a = rng.uniform(-1, 1, 12)
        a[3] = 0.2
        ng, reason, info = RDA.propose_radiation_sensitive(g, a, rng, solve_k=2)
        if ng is None:
            assert isinstance(reason, str) and reason
            continue
        accepted += 1
        assert int(ng.n_cells) == int(g.n_cells)
        assert info.get("solve_k") == 2
        assert info.get("n_blocks", 0) > 0
        before = RDA._block_solid(m, 2)
        after = RDA._block_solid(np.asarray(ng.mask, bool), 2)
        assert np.any(before ^ after)          # the PDE sees a different shape
    assert accepted >= 1


def test_rejection_reports_reason_not_repair():
    g = _slab()
    rng = np.random.default_rng(11)
    # a move of huge magnitude on a thin slab can be refused; the refusal must
    # name a reason and return no grid (never a silently repaired structure)
    for _ in range(12):
        a = rng.uniform(-1, 1, 12)
        a[3] = 1.0
        ng, reason, info = RDA.propose_radiation_sensitive(g, a, rng)
        if ng is None:
            assert isinstance(reason, str) and reason
            assert reason != "OK"
            return
    pytest.skip("no refusal produced on this geometry")


def test_direction_model_prediction_is_bounded():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 9))
    y = 0.5 * X[:, 1] - 0.2 * X[:, 0]
    mean, scale = X.mean(0), X.std(0) + 1e-9
    Z = (X - mean) / scale
    coef = np.linalg.solve(Z.T @ Z + np.eye(9), Z.T @ y)
    m = DirectionModel(np.concatenate([coef, [0.0]]), mean, scale, 0.05)
    v, state = m.predict_bounded(X[0])
    assert abs(v) <= 5.0
    assert state in ("UP", "DOWN", "NO_SIGNAL")


def test_features_are_finite_for_missing_params():
    x = features({"cells_moved": 40, "action_params": {}}, parent_R=None)
    assert x.shape == (9,)
    assert np.isfinite(x).all()


def test_metrics_csv_and_minimal_strip(tmp_path: Path):
    panel = {"step": [0, 1], "reward": [1.0, 2.0], "stage": ["A", "A"]}
    p = write_metrics_csv(tmp_path, panel)
    assert p is not None and p.exists()
    rows = p.read_text(encoding="utf-8").strip().splitlines()
    assert rows[0].split(",")[0] == "step"
    assert len(rows) == 3
    res = {"panel": panel, "events": [{"kind": "STEP"}, {"kind": "STOP"}],
           "steps_executed": 2}
    out = strip_for_minimal(res)
    assert "panel" not in out
    assert [e["kind"] for e in out["events"]] == ["STOP"]


def test_prune_checkpoints_keeps_best_and_last(tmp_path: Path):
    for i in (100, 200, 300, 400):
        (tmp_path / f"step_{i}.pt").write_bytes(b"x" * (1000 - i))
    info = prune_checkpoints(tmp_path, keep_last=1, keep_best_step=200)
    left = sorted(p.name for p in tmp_path.glob("step_*.pt"))
    assert "step_400.pt" in left          # last
    assert "step_200.pt" in left          # the one behind the best design
    assert len(left) == 2
    assert info["removed"]
