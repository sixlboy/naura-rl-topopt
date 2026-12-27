"""v5 topology-preserving action invariants (real geometry, no mocks)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official3d.feasible_library import FeasibleLibrary
from naura_topopt.official3d.voxel import VoxelGrid
from naura_topopt.official_rl.problem_spec import official_problem_spec
from naura_topopt.official_rl.actions import HierarchicalActionSpace
from naura_topopt.official_rl import topology_actions as TA

LIB = ROOT / "data" / "feasible_library"


def _s1():
    return FeasibleLibrary(LIB).load_grid("s1_series_box")


def test_gap_channel_all_axes_covers_more_than_inplane():
    g = _s1()
    m = np.asarray(g.mask, bool)
    all_axes = TA.gap_channel(m, dmax=4)
    inplane = TA.gap_channel(m, dmax=4, axes=(0, 1))
    assert int(all_axes.sum()) > int(inplane.sum())
    assert not (m & all_axes).any()


def test_outer_boundary_add_site_is_void_or_solid_mask():
    g = _s1()
    ob = TA.outer_boundary(np.asarray(g.mask, bool))
    assert ob.shape == g.shape
    assert bool(ob[0, 0, 0]) and bool(ob[-1, -1, -1])


def test_equal_volume_swap_accepted_without_gap_fill():
    g = _s1()
    fixed = np.asarray(g.meta["fixed"], bool)
    gap = TA.gap_channel(np.asarray(g.mask, bool))
    rem, add = TA._candidates(g, fixed, gap, "swap")
    assert len(rem) > 0 and len(add) > 0
    m = np.asarray(g.mask, bool).copy()
    for idx in rem[:6]:
        m[tuple(idx)] = False
    for idx in add[:6]:
        m[tuple(idx)] = True
    meta = dict(g.meta)
    meta["envelope"] = meta["designable"]  # D8 box, not official D5
    trial = VoxelGrid(m, g.h, g.origin, meta)
    ok, reason, info = TA.validate_move(g, trial)
    assert ok, f"{reason}: {info}"
    assert info["added_in_identified_gap"] == 0
    assert int(m.sum()) == int(g.mask.sum())


def test_gap_fill_is_rejected():
    """Synthetic U-shaped conductor: a cell between its arms is a gap fill."""
    m0 = np.zeros((6, 6, 3), bool)
    m0[1:5, 1, 1] = True
    m0[1:5, 3, 1] = True
    m0[1, 2, 1] = True          # the U turn keeps one connected component
    gap = TA.gap_channel(m0)
    bridge = (2, 2, 1)
    assert bool(gap[bridge]) and not bool(m0[bridge])
    fixed = np.zeros_like(m0)
    fixed[1, 1, 1] = True        # electrode pad inside the material
    meta = {"fixed": fixed, "designable": np.ones_like(m0),
            "envelope": np.ones_like(m0)}
    before = VoxelGrid(m0, 1e-4, (0, 0, 0), meta)
    m1 = m0.copy()
    m1[bridge] = True
    m1[4, 3, 1] = False         # equal volume; still connected
    after = VoxelGrid(m1, 1e-4, (0, 0, 0), meta)
    ok, reason, info = TA.validate_move(before, after)
    assert not ok and reason == "GAP_FILL", (reason, info)


def test_volume_mismatch_is_rejected_not_repaired():
    g = _s1()
    m = np.asarray(g.mask, bool).copy()
    sites = np.argwhere(~m)[:7]
    for idx in sites:
        m[tuple(idx)] = True
    meta = dict(g.meta)
    meta["envelope"] = meta["designable"]
    trial = VoxelGrid(m, g.h, g.origin, meta)
    ok, reason, _ = TA.validate_move(g, trial)
    assert not ok and reason == "VOLUME_MISMATCH"


def test_action_space_rejects_with_explicit_reason():
    g = _s1()
    space = HierarchicalActionSpace(official_problem_spec(),
                                    design_grid=g, seed=0,
                                    action_mode="topology_safe")
    seen_reasons = set()
    saw_ok = False
    for _ in range(20):
        a = space.sample()
        _, rec = space.act(g, a)
        if rec.status == "OK":
            saw_ok = True
        else:
            seen_reasons.add(rec.rejection_reason)
    assert saw_ok
    assert seen_reasons <= set(TA.REASONS)
    assert all(r for r in seen_reasons)
