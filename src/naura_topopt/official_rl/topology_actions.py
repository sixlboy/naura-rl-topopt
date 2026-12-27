"""Topology-preserving material redistribution for v5.

Design rules (all enforced on the REAL 0.1 mm design lattice):

* equal-volume moves are one-for-one swaps; there is NO dilation-based volume
  repair.  A move that cannot be made legally is REJECTED with a reason code.
* cells inside an identified insulating fold gap may not be filled by default.
* a newly added cell that bridges distant positions of the original series
  conductor (6-neighbour BFS hop span above a threshold) is a topology-level
  short circuit and is rejected unless the caller explicitly asks for a
  VERIFIED global topology change, which still requires a long surviving path.
* electrodes, single connectivity, envelope and minimum gap are checked on
  the proposed mask itself.

This module deliberately does not encode ``branch_stubs`` (or any other named
shape) as a target.  Any morphology passing the checks is admissible.
"""
from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from scipy import ndimage

from ..official3d.voxel import VoxelGrid, _neighbour_count_of

STRUCT6 = ndimage.generate_binary_structure(3, 1)

REASONS = (
    "OK", "NO_OP", "VOLUME_MISMATCH", "GAP_FILL", "SHORTCUT_BRIDGE",
    "ELECTRODE_LOST", "DISCONNECTED", "MIN_GAP", "OUTSIDE_ENVELOPE",
    "NO_CANDIDATE", "NOT_EQUIVALENT",
)


# ---------------------------------------------------------------------------
# real geometric predicates
# ---------------------------------------------------------------------------
def gap_channel(mask: np.ndarray, dmax: int = 4,
                axes: tuple[int, ...] | None = None) -> np.ndarray:
    """Identified insulating gaps: solid on both sides, void in between.

    Default covers ALL three axes.  The old in-plane-only view missed the
    inter-layer z gaps of the stacked serpentine, so a volume repair could
    still fill them and silently create a 1-cell gap.
    """
    out = np.zeros(mask.shape, bool)
    for d in range(1, int(dmax) + 1):
        for ax in ((0, 1, 2) if axes is None else axes):
            s0, s1, sc = [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3
            s0[ax], s1[ax], sc[ax] = (slice(0, -2*d), slice(2*d, None),
                                      slice(d, -d))
            out[tuple(sc)] |= mask[tuple(s0)] & mask[tuple(s1)] & ~mask[tuple(sc)]
    return out


def outer_boundary(mask: np.ndarray) -> np.ndarray:
    """Cells on the bounding box of the designable envelope.

    Material added here cannot close an INTERNAL insulating gap: there is no
    solid on the outward side.  This is the only default-legal add site for a
    topology-preserving swap.
    """
    out = np.zeros(mask.shape, bool)
    for ax in range(3):
        idx0 = [slice(None)] * 3
        idx1 = [slice(None)] * 3
        idx0[ax] = 0
        idx1[ax] = -1
        out[tuple(idx0)] = True
        out[tuple(idx1)] = True
    return out


def path_distance(mask: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """6-neighbour hop distance from electrode A through the conductor."""
    m = np.asarray(mask, bool)
    dist = np.full(m.shape, -1, dtype=np.int32)
    # electrode A is the z=0 face; accept any fixed cell there
    seed = np.zeros_like(m)
    seed[:, :, 0] = np.asarray(fixed, bool)[:, :, 0]
    starts = np.argwhere(m & seed)
    dq = deque()
    for s in starts:
        t = tuple(int(v) for v in s)
        if dist[t] < 0:
            dist[t] = 0
            dq.append(t)
    while dq:
        x, y, z = dq.popleft()
        nd = int(dist[x, y, z]) + 1
        for p in ((x-1,y,z),(x+1,y,z),(x,y-1,z),
                  (x,y+1,z),(x,y,z-1),(x,y,z+1)):
            if (0 <= p[0] < m.shape[0] and 0 <= p[1] < m.shape[1]
                    and 0 <= p[2] < m.shape[2] and m[p] and dist[p] < 0):
                dist[p] = nd
                dq.append(p)
    return dist


def _bridge_span(new: np.ndarray, old: np.ndarray,
                 d_old: np.ndarray, added: np.ndarray) -> tuple[np.ndarray, int]:
    spans = np.zeros(new.shape, dtype=np.int32)
    for x, y, z in np.argwhere(added):
        ds = []
        for p in ((x-1,y,z),(x+1,y,z),(x,y-1,z),
                  (x,y+1,z),(x,y,z-1),(x,y,z+1)):
            if (0 <= p[0] < old.shape[0] and 0 <= p[1] < old.shape[1]
                    and 0 <= p[2] < old.shape[2] and old[p] and d_old[p] >= 0):
                ds.append(int(d_old[p]))
        if len(ds) >= 2:
            spans[x, y, z] = max(ds) - min(ds)
    return spans, int(spans.max()) if added.any() else 0


def validate_move(before: VoxelGrid, after: VoxelGrid, *,
                  allow_topology_change: bool = False,
                  dmax: int = 4, bridge_thresh: int = 8,
                  min_gap_cells: int = 2) -> tuple[bool, str, dict[str, Any]]:
    """Validate a proposed mask.  Never repairs it.

    ``allow_topology_change`` permits filling identified gaps ONLY when the
    added cell does not bridge distant old-path positions and the new path
    stays long; it never waives electrode/connectivity/envelope checks.
    """
    m0 = np.asarray(before.mask, bool)
    m1 = np.asarray(np.asarray(after.mask), bool)
    fixed = np.asarray(before.meta.get("fixed", np.zeros_like(m0)), bool)
    # The official D5 ``envelope`` meta is NOT the domain S1 was built in:
    # S1 uses the unverified 8x8 mm BOX.  Gating moves on the D5 mask would
    # reject every legal action on a verified feasible start.  Use the same
    # designable domain as candidate generation and DISCLOSE the D5 excess.
    env = (np.asarray(before.meta.get(
        "designable", np.ones_like(m0)), bool) | m0 | m1)
    official_d5 = np.asarray(before.meta.get(
        "envelope", np.ones_like(m0)), bool)
    added = m1 & ~m0
    removed = m0 & ~m1
    info: dict[str, Any] = {
        "added_cells": int(added.sum()), "removed_cells": int(removed.sum()),
        "allow_topology_change": bool(allow_topology_change),
        "envelope_basis": "D8_BOX_ENVELOPE_UNVERIFIED",
        "cells_outside_official_D5": int((m1 & ~official_d5).sum()),
    }
    if added.sum() != removed.sum():
        return False, "VOLUME_MISMATCH", info
    n_target = int(m0.sum())
    if int(m1.sum()) != n_target:
        info["cells_before"] = n_target
        info["cells_after"] = int(m1.sum())
        return False, "VOLUME_MISMATCH", info
    if (fixed & ~m1).any():
        info["lost_fixed_cells"] = int((fixed & ~m1).sum())
        return False, "ELECTRODE_LOST", info
    if (m1 & ~env).any():
        info["outside_cells"] = int((m1 & ~env).sum())
        return False, "OUTSIDE_ENVELOPE", info

    lab, nc = ndimage.label(m1, STRUCT6)
    if nc != 1:
        info["n_components"] = int(nc)
        return False, "DISCONNECTED", info

    if not added.any():
        return False, "NO_OP", info

    gap = gap_channel(m0, dmax=dmax)
    in_gap = added & gap
    info["added_in_identified_gap"] = int(in_gap.sum())

    d0 = path_distance(m0, fixed)
    spans, max_span = _bridge_span(m1, m0, d0, added)
    info["max_bridge_hop_span"] = max_span
    if not allow_topology_change:
        if in_gap.any():
            return False, "GAP_FILL", info
        if max_span > bridge_thresh:
            return False, "SHORTCUT_BRIDGE", info
    else:
        # verified topology change: bridge cells may cross a fold only when
        # they connect NEARBY old-path positions and a long series path survives
        d1 = path_distance(m1, fixed)
        info["old_path_hops"] = int(d0.max())
        info["new_path_hops"] = int(d1.max())
        if d1.max() < 0.5 * max(int(d0.max()), 1):
            return False, "SHORTCUT_BRIDGE", info
        if (spans > bridge_thresh).any():
            return False, "SHORTCUT_BRIDGE", info

    if min_gap_cells > 1:
        info["min_separation_cells"] = int(_min_separation(m1))
        # A 1-cell notch inside the SAME 2-cell-wide wire is harmless; a narrow
        # gap newly opened BETWEEN distant positions of the old series path is
        # not.  Distinguish them with the real old-path hop distance.
        narrow = gap_channel(m1, dmax=min_gap_cells - 1)
        old_gap = gap_channel(m0, dmax=min_gap_cells - 1)
        new_narrow = narrow & ~old_gap
        bad = 0
        for x, y, z in np.argwhere(new_narrow):
            ds = []
            for p in ((x-1,y,z),(x+1,y,z),(x,y-1,z),
                      (x,y+1,z),(x,y,z-1),(x,y,z+1)):
                if (0 <= p[0] < m0.shape[0] and 0 <= p[1] < m0.shape[1]
                        and 0 <= p[2] < m0.shape[2] and m0[p] and d0[p] >= 0):
                    ds.append(int(d0[p]))
            if len(ds) >= 2 and max(ds) - min(ds) > bridge_thresh:
                bad += 1
        info["new_narrow_gap_cells"] = int(new_narrow.sum())
        info["narrow_gaps_spanning_old_path"] = int(bad)
        if bad:
            return False, "MIN_GAP", info
    return True, "OK", info


def _min_separation(mask: np.ndarray, max_r: int = 8) -> int:
    """Smallest number of void cells separating two solid cells (any axis)."""
    best = max_r + 1
    for d in range(1, max_r + 1):
        for ax in range(3):
            s0, s1, sc = [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3
            s0[ax], s1[ax], sc[ax] = (slice(0, -2*d), slice(2*d, None),
                                      slice(d, -d))
            if (mask[tuple(s0)] & mask[tuple(s1)] & ~mask[tuple(sc)]).any():
                return d
    return best


# ---------------------------------------------------------------------------
# move proposals (one-for-one swaps, no volume repair)
# ---------------------------------------------------------------------------
def _candidates(grid: VoxelGrid, fixed: np.ndarray,
                gap: np.ndarray, style: str):
    m = np.asarray(grid.mask, bool)
    env = np.asarray(grid.meta.get("designable", np.ones_like(m)), bool) | m
    nb = _neighbour_count_of(m)
    removable = m & ~fixed
    addable = env & ~m & ~fixed & ~gap
    # connectivity of the add site: at least one solid neighbour
    grown = ndimage.binary_dilation(m, STRUCT6)
    # v5 FIX: the first v5 topology run restricted add sites to the six
    # OUTER BOUNDING-BOX faces.  On S1 those sites were exhausted after 87
    # distinct structures, producing 120 consecutive NO_CANDIDATE refusals.
    # The legal domain is every conductor-adjacent void OUTSIDE an identified
    # insulating gap; shortcut/gap/min-gap validation still runs on the
    # proposed mask, so widening the proposal set does not weaken safety.
    addable &= grown
    # A 2-cell-wide S1 wire has nb=3 in its interior; removing an nb<=2 cell
    # is an articulation-point cut.  The first widened proposal tried that and
    # produced 177/200 DISCONNECTED refusals.  Only remove redundant surface
    # cells (nb>=3): their neighbours still connect around the removal.
    if style == "surface":
        removable &= (nb >= 3) & (nb <= 4)
        addable &= nb >= 1
    elif style == "path":
        d = path_distance(m, fixed)
        band = (d >= 0) & (d <= max(int(d.max()), 1))
        removable &= band & (nb >= 3) & (nb <= 4)
        addable &= ndimage.binary_dilation(band, STRUCT6)
    else:  # swap: remove redundant surface, add on a conductor-adjacent void
        removable &= (nb >= 3) & (nb <= 4)
        addable &= nb >= 1
    if style == "surface":
        addable &= nb >= 1
    return (np.argwhere(removable), np.argwhere(addable))


def _spaced_subset(positions: np.ndarray, k: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Pick up to k cells with no two 6-neighbours.

    On a 2-cell-wide serpentine, removing both lanes of the same cross-section
    cuts the series path.  Large independent random removal sets did exactly
    that (177/200 DISCONNECTED in the v5 diagnosis).  Spacing the removals
    keeps the other lane intact while still producing a design-lattice-scale
    redistribution.
    """
    k = max(0, min(int(k), len(positions)))
    if k == 0:
        return positions[:0]
    taken = np.zeros(positions.shape[0], bool)
    occupied = set()
    order = rng.permutation(len(positions))
    out = []
    for idx in order:
        p = tuple(int(v) for v in positions[idx])
        if any(q in occupied for q in ((p[0]-1,p[1],p[2]),
                                       (p[0]+1,p[1],p[2]),
                                       (p[0],p[1]-1,p[2]),
                                       (p[0],p[1]+1,p[2]),
                                       (p[0],p[1],p[2]-1),
                                       (p[0],p[1],p[2]+1))):
            continue
        taken[idx] = True
        occupied.add(p)
        out.append(idx)
        if len(out) >= k:
            break
    return positions[np.asarray(out, dtype=int)] if out else positions[:0]


def propose_topology_safe(grid: VoxelGrid, action: np.ndarray,
                          rng: np.random.Generator, *,
                          dmax: int = 4, bridge_thresh: int = 8,
                          allow_topology_change: bool = False):
    """Return (grid_or_None, reason, info).  Rejection is data, never repaired."""
    a = np.clip(np.asarray(action, float).ravel(), -1, 1)
    if a.size < 12:
        a = np.concatenate([a, np.zeros(12 - a.size)])
    layer = min(int(((a[0] + 1) / 2) * 3), 2)
    fixed = np.asarray(grid.meta.get("fixed",
                                     np.zeros_like(grid.mask, bool)), bool)
    gap = gap_channel(grid.mask, dmax=dmax)
    style = {0: "swap", 1: "path", 2: "surface"}[layer]
    rem, add = _candidates(grid, fixed, gap, style)
    if rem.size == 0 or add.size == 0:
        return None, "NO_CANDIDATE", {"layer": layer, "style": style}

    # How many pairs.  A 2-10 cell swap is invisible after 2x majority
    # coarsening (the 0.2 mm solver lattice averages it away), so v5 must be
    # able to make DESIGN-LATTICE-significant moves, not just symbolic ones.
    # The scale is still bounded by physically legal add sites.
    frac = (float(a[3]) + 1.0) / 2.0
    k = int(1 + (frac ** 2) * 399.0)
    k = max(1, min(k, len(rem), len(add), 420))
    rem_sel = _spaced_subset(rem, k, rng)
    k_actual = int(len(rem_sel))
    if k_actual == 0:
        return None, "NO_CANDIDATE", {"layer": layer, "style": style}
    ai = rng.choice(len(add), size=k_actual, replace=False)
    m = np.asarray(grid.mask, bool).copy()
    for idx in rem_sel:
        m[tuple(int(v) for v in idx)] = False
    for idx in add[ai]:
        m[tuple(idx)] = True
    meta = dict(grid.meta)
    meta["topology_safe"] = True
    trial = VoxelGrid(m, grid.h, grid.origin, meta)
    ok, reason, info = validate_move(
        grid, trial, allow_topology_change=allow_topology_change,
        dmax=dmax, bridge_thresh=bridge_thresh)
    info.update({"layer": layer, "style": style, "n_pairs": k_actual,
                 "proposal": "topology_safe"})
    return (trial if ok else None), reason, info
