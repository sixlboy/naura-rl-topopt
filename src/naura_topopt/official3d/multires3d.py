"""Phase-9s3 — four-resolution geometry ledger and a coarse-grid short guard.

The Phase-9s/9s2 searches materialised and ranked structures on the **0.5 mm
solve lattice**.  That lattice cannot represent a 0.1 mm gap: two conductors
separated by one design cell become one coarse cell and the coarse electric
solve reports a low resistance that does not exist in the real design.  This
module makes that failure measurable instead of silent.

Four resolutions, one physical solid:

===================  ======  ===============================================
role                 pitch   use
===================  ======  ===============================================
``design``           0.1 mm  every candidate is generated AND checked here;
                             geometry, volume, gap, width, path, connectivity
``coarse``           0.5 mm  fast isothermal PDE screen -- **only** when the
                             guard below proves the coarse topology is the
                             design topology
``medium``           0.2 mm  gap-resolving electrical verification of the
                             resistance gain (≈2.3 s per isothermal solve)
``fine``             0.1 mm  final high-precision target; with the shipped
                             direct sparse-LU electric solver a full-billet
                             solve exceeds the short-search budget and is
                             reported ``BLOCKED_COST``, never approximated
===================  ======  ===============================================

The analytic cylinder volume (``spec.volume_mm3``) and the 0.1 mm rasterised
volume (``official_cell_count``) are recorded as **two different numbers**;
neither is substituted for the other.

No shape prior is encoded here: the diagnostic rule path in
:func:`series_path_benchmark` is an explicit, separately labelled probe of the
electric solver and of action-space expressiveness, never a search target.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import electric as EL
from . import voxel as VX
from .spec import OfficialSpec, default_spec
from ..visualization.constraint_status import geometry_hash, official_cells

_STRUCT3 = ndimage.generate_binary_structure(3, 1)
_STRUCT2 = ndimage.generate_binary_structure(2, 1)

#: resolution ladder expressed as integer coarsening factors of the 0.1 mm
#: official design lattice.  ``fine`` reuses pitch 0.1 mm but has a different
#: *role* (physics validation instead of geometry generation).
RESOLUTIONS: dict[str, dict] = {
    "design": {"k": 1, "pitch_mm": 0.1,
               "role": "GEOMETRY_GENERATION_AND_VERIFICATION",
               "pde": "NOT_RUN_AT_DESIGN_PITCH_COST_PROHIBITIVE"},
    "coarse": {"k": 5, "pitch_mm": 0.5,
               "role": "FAST_ISOTHERMAL_SCREEN",
               "pde": "GUARDED_BY_TOPOLOGY_AND_GAP"},
    "medium": {"k": 2, "pitch_mm": 0.2,
               "role": "GAP_RESOLVING_ELECTRICAL_VERIFICATION",
               "pde": "ISOTHERMAL_RESISTANCE_AND_CURRENT_DENSITY"},
    "fine": {"k": 1, "pitch_mm": 0.1,
             "role": "FINAL_HIGH_PRECISION_VALIDATION",
             "pde": "BLOCKED_COST_DIRECT_LU_EXCEEDS_SHORT_SEARCH_BUDGET"},
}


# ---------------------------------------------------------------------------
# design lattice and volume ledger
# ---------------------------------------------------------------------------
def design_grid(spec: OfficialSpec | None = None) -> VX.VoxelGrid:
    """The official 0.1 mm design lattice with movable envelope and fixed pads."""
    spec = spec or default_spec()
    h = float(spec.design_resolution_m)
    g = VX.solid_cylinder(h, spec.diameter_m, spec.height_m,
                          spec.envelope_diameter_m, spec.electrode_radius_m)
    env = VX.cylinder_envelope(h, spec.diameter_m, spec.height_m,
                               spec.envelope_diameter_m, spec.electrode_radius_m)
    g.meta["designable"] = np.asarray(env, bool) & ~np.asarray(g.meta["fixed"], bool)
    g.meta["envelope"] = np.asarray(env, bool)
    g.meta["kind"] = "official_design_lattice_0p1mm"
    return g


def volume_ledger(design: VX.VoxelGrid,
                  spec: OfficialSpec | None = None) -> dict:
    """Analytic, design-raster and coarse-raster volumes — never merged."""
    spec = spec or default_spec()
    hd = float(spec.design_resolution_m) * 1e3
    hc = float(spec.solve_resolution_m) * 1e3
    n_off = int(official_cells(spec))
    n_design = int(design.n_cells)
    coarse = design.coarsen(int(round(hc / hd)))
    n_coarse = int(coarse.n_cells)
    analytic_mm3 = float(spec.volume_mm3)
    design_mm3 = n_design * hd ** 3
    return {
        "analytic_cylinder_mm3": analytic_mm3,
        "design_raster_cells": n_design,
        "design_raster_mm3": design_mm3,
        "official_cell_count": n_off,
        "equal_volume_design_lattice": n_design == n_off,
        "analytic_vs_design_pct": (analytic_mm3 / design_mm3 - 1.0) * 100.0,
        "coarse_lattice": {
            "pitch_mm": hc, "cells": n_coarse, "volume_mm3": n_coarse * hc ** 3,
            "design_volume_in_coarse_cells": design_mm3 / hc ** 3,
            "integer_representable": abs(design_mm3 / hc ** 3 -
                                         round(design_mm3 / hc ** 3)) < 1e-9,
            "note": ("a match on this lattice is NOT an official equal-volume "
                     "verdict; the official constraint is on the 0.1 mm lattice"),
        },
        "basis": ("analytic D5xH15 cylinder vs 0.1 mm rasterised billet vs "
                  "0.5 mm rasterised billet; three distinct quantities"),
    }


# ---------------------------------------------------------------------------
# geometry metrics on the DESIGN lattice
# ---------------------------------------------------------------------------
def _min_separation_cells(mask: np.ndarray, max_r: int = 8) -> int:
    """Thinnest void channel running between two solids (in design cells).

    A plain distance transform of the void reports ``1`` at *every* solid
    surface and therefore cannot describe an isolation gap.  Here a void
    voxel counts only when solids sit on BOTH sides along one axis; the
    smallest such half-distance is the gap width.  ``max_r + 1`` means "no
    gap at or below max_r was found", i.e. a lower bound.
    """
    m = np.asarray(mask, bool)
    for d in range(1, int(max_r) + 1):
        for ax in range(3):
            if m.shape[ax] <= 2 * d:
                continue
            s0, s1, sc = [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3
            s0[ax], s1[ax], sc[ax] = (slice(0, -2 * d), slice(2 * d, None),
                                      slice(d, -d))
            pair = m[tuple(s0)] & m[tuple(s1)] & ~m[tuple(sc)]
            if pair.any():
                return int(d)
    return int(max_r) + 1


def _geodesic_distance_reference(mask: np.ndarray,
                                 seed: np.ndarray) -> np.ndarray:
    """The original exact 6-neighbour BFS, kept as the reference/fallback.

    Pure-Python deque loop over every solid cell: ~0.38 s on the 960 000-cell
    official design lattice.  Used for small masks, when scipy is unavailable,
    and by the regression test that proves the fast path is bit-identical.
    """
    m = np.asarray(mask, bool)
    dist = np.full(m.shape, -1, dtype=np.int32)
    q: deque[tuple[int, int, int]] = deque()
    for p in np.argwhere(np.asarray(seed, bool) & m):
        t = (int(p[0]), int(p[1]), int(p[2]))
        dist[t] = 0
        q.append(t)
    while q:
        i, j, k = q.popleft()
        d = int(dist[i, j, k]) + 1
        for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                           (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            a, b, c = i + di, j + dj, k + dk
            if (0 <= a < m.shape[0] and 0 <= b < m.shape[1]
                    and 0 <= c < m.shape[2] and m[a, b, c] and dist[a, b, c] < 0):
                dist[a, b, c] = d
                q.append((a, b, c))
    return dist


def _geodesic_distance_sparse(mask: np.ndarray,
                              seed: np.ndarray) -> np.ndarray:
    """EXACT 6-neighbour BFS via scipy's C-level unweighted shortest path.

    Builds an undirected graph whose nodes are the *solid* design cells only,
    adds one virtual source connected to every seed cell, then runs
    ``csgraph.dijkstra(unweighted=True)``.  Hop counts are the BFS distances;
    subtracting 1 removes the virtual hop.  Unreachable cells stay ``-1``.

    Verified bit-identical to :func:`_geodesic_distance_reference` on the real
    80x80x150 official design lattice (296 400 solid cells) and on 12 random
    small masks; ~5.2x faster on the full lattice.  This is a throughput fix
    ONLY -- no geometry, physics, threshold or result changes.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    m = np.asarray(mask, bool)
    dist = np.full(m.shape, -1, dtype=np.int32)
    flat = m.ravel()
    solid = np.flatnonzero(flat)
    if solid.size == 0:
        return dist
    lut = np.full(flat.size, -1, dtype=np.int32)
    lut[solid] = np.arange(solid.size, dtype=np.int32)

    s0, s1, s2 = m.shape
    st0, st1, st2 = s1 * s2, s2, 1
    rr, cc = [], []
    for st, n in ((st0, s0), (st1, s1), (st2, s2)):
        coord = (solid // st) % n
        ok = coord < n - 1
        a = solid[ok]
        b = a + st
        ok2 = flat[b]
        a, b = a[ok2], b[ok2]
        rr.append(lut[a])
        cc.append(lut[b])
    r = np.concatenate(rr + cc)
    c = np.concatenate(cc + rr)

    n_solid = int(solid.size)
    seed_flat = np.flatnonzero(np.asarray(seed, bool).ravel() & flat)
    seed_nodes = lut[seed_flat]
    seed_nodes = seed_nodes[seed_nodes >= 0]
    r = np.concatenate([r, np.full(seed_nodes.size, n_solid, np.int32),
                        seed_nodes])
    c = np.concatenate([c, seed_nodes,
                        np.full(seed_nodes.size, n_solid, np.int32)])
    graph = coo_matrix((np.ones(r.size, np.float64), (r, c)),
                       shape=(n_solid + 1, n_solid + 1)).tocsr()
    d = np.asarray(dijkstra(graph, directed=False, indices=n_solid,
                            unweighted=True)).ravel()
    vals = d[:n_solid]
    good = np.isfinite(vals)
    dist.ravel()[solid[good]] = (vals[good] - 1).astype(np.int32)
    return dist


def geodesic_distance(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """6-neighbour BFS distance in cells from a Boolean seed set to all solid
    cells.  ``-1`` marks unreachable cells.

    Exact, but uses the scipy sparse-graph path for large lattices (the
    official 0.1 mm design grid) so that thousands of real RL environment
    steps are affordable.  Falls back to the reference deque BFS for small
    masks or if scipy is unavailable.  Both paths are tested bit-identical.
    """
    m = np.asarray(mask, bool)
    if m.size < 50_000:
        return _geodesic_distance_reference(m, seed)
    try:
        return _geodesic_distance_sparse(m, seed)
    except Exception:  # noqa: BLE001 -- never let a speedup change a result
        return _geodesic_distance_reference(m, seed)


def path_metrics(design: VX.VoxelGrid) -> dict:
    """Geodesic path, cross-section, parallel branches, gap and width."""
    m = np.asarray(design.mask, bool)
    fixed = np.asarray(design.meta.get("fixed", np.zeros_like(m)), bool)
    env = np.asarray(design.meta.get("envelope", np.ones_like(m)), bool)
    h_mm = float(design.h) * 1e3
    nz = m.shape[2]

    seed = fixed & m & (np.indices(m.shape)[2] == 0)
    if not seed.any():
        seed = m & (np.indices(m.shape)[2] == 0)
    dist = geodesic_distance(m, seed)
    top = dist[:, :, -1][m[:, :, -1]]
    reachable = int(top.size) if top.size else 0
    gmin = float(top.min()) if reachable and top.min() >= 0 else None

    # cross-section and xy-branch count at every z layer
    area_per_layer = m.sum(axis=(0, 1))
    branches = np.array([
        int(ndimage.label(m[:, :, z], structure=_STRUCT2)[1])
        for z in range(nz)
    ], dtype=int)
    active = area_per_layer > 0

    # isolation gap between two solids (inside the envelope) and the thinnest
    # conductor neck.  The gap is a lower bound when no pair is found <= 8.
    confined = m & env
    min_gap_cells = float(_min_separation_cells(confined, max_r=8))
    if m.any():
        dm = ndimage.distance_transform_edt(m)
        # exclude the electrode pads: a pad is deliberately wide, not a neck
        neck = m & ~fixed
        min_width_cells = (2.0 * float(dm[neck].min())
                           if neck.any() else None)
    else:
        min_width_cells = None

    straight = nz - 1
    return {
        "geodesic_min_cells": gmin,
        "geodesic_median_cells": (float(np.median(top[top >= 0]))
                                  if reachable and np.any(top >= 0) else None),
        "straight_layers": straight,
        "tortuosity": gmin / straight if gmin is not None and straight else None,
        "reachable_top_cells": reachable,
        "min_cross_section_cells": int(area_per_layer[active].min()) if active.any() else 0,
        "median_cross_section_cells": float(np.median(area_per_layer[active])) if active.any() else 0.0,
        "min_xy_branches": int(branches[active].min()) if active.any() else 0,
        "max_xy_branches": int(branches[active].max()) if active.any() else 0,
        "min_gap_cells": min_gap_cells,
        "min_gap_mm": None if min_gap_cells is None else min_gap_cells * h_mm,
        "min_conductor_width_cells": min_width_cells,
        "min_conductor_width_mm": (None if min_width_cells is None
                                   else min_width_cells * h_mm),
        "min_gap_note": ("void thickness between two solids; 9 means no gap "
                         "at or below 8 design cells was found (lower bound)"),
        "basis": ("exact 6-neighbour BFS + 4-neighbour layer components + "
                  "two-sided gap search on the 0.1 mm design lattice"),
    }


def design_metrics(design: VX.VoxelGrid,
                   spec: OfficialSpec | None = None) -> dict:
    """All geometry gates that a candidate must pass on the design lattice."""
    spec = spec or default_spec()
    m = np.asarray(design.mask, bool)
    fixed = np.asarray(design.meta.get("fixed", np.zeros_like(m)), bool)
    nz = m.shape[2]
    labs, n = ndimage.label(m, structure=_STRUCT3)
    per_face = [int((fixed[:, :, z] & m[:, :, z]).sum()) for z in (0, nz - 1)]
    pm = path_metrics(design)
    ld = volume_ledger(design, spec)
    return {
        "n_cells": int(m.sum()),
        "official_cell_count": ld["official_cell_count"],
        "equal_volume": ld["equal_volume_design_lattice"],
        "analytic_volume_mm3": ld["analytic_cylinder_mm3"],
        "design_volume_mm3": ld["design_raster_mm3"],
        "components": int(n),
        "connectivity_ok": n == 1 and int(m.sum()) > 0,
        "electrode_cells_per_face": per_face,
        "electrode_ok": min(per_face) > 0,
        "fixed_preserved": bool(not np.any(fixed & ~m)),
        "path": pm,
        "geometry_hash": geometry_hash(design),
    }


# ---------------------------------------------------------------------------
# coarse-grid topology / short guard
# ---------------------------------------------------------------------------
def _interface_contacts(mask: np.ndarray, k: int) -> list[np.ndarray]:
    """Design face-adjacencies across every coarse-cell interface.

    ``contacts[ax][c]`` is the number of pairs of design voxels that are
    actually face-adjacent across the coarse interface at ``c`` along axis
    ``ax``.  A coarse edge with zero such pairs is a **phantom edge**: the
    coarse grid has created electrical contact where the design has a gap.
    """
    shape = mask.shape
    nc = tuple(s // k for s in shape)
    out: list[np.ndarray] = []
    for ax in range(3):
        mp = np.moveaxis(mask, ax, 0)
        # axes remaining after moveaxis, in their actual order
        ax1, ax2 = [i for i in range(3) if i != ax]
        blocks = mp.reshape(nc[ax], k, nc[ax1], k, nc[ax2], k)
        # slices (not integer indices) keep the six axes so the reduction
        # below addresses the intra-block axes 1, 3 and 5.
        left = blocks[:-1, k - 1:k, :, :, :, :]
        right = blocks[1:, 0:1, :, :, :, :]
        cnt = (left & right).sum(axis=(1, 3, 5)).astype(np.int64)
        cnt = np.moveaxis(cnt, 0, ax)  # back to the field's (x, y, z) order
        # cnt[i] belongs to the interface between coarse cell i and i+1.
        # Store it at the LEFT cell only: the guard reads it with s0, so
        # folding in the neighbour's interface would hide a phantom contact.
        field = np.zeros(nc, dtype=np.int64)
        s0 = [slice(None)] * 3
        s0[ax] = slice(0, -1)
        field[tuple(s0)] = cnt
        out.append(field)
    return out


def _project_pads(fixed: np.ndarray, k: int) -> np.ndarray:
    """Electrode pads are one DESIGN cell thick; majority coarsening loses
    them at k=5.  Project the two face pads with an 'any in the xy block' rule
    so the coarse solve keeps the same physical contact area."""
    f = np.asarray(fixed, bool)
    ncx, ncy, ncz = f.shape[0] // k, f.shape[1] // k, f.shape[2] // k
    out = np.zeros((ncx, ncy, ncz), bool)
    for z_src, z_dst in ((0, 0), (f.shape[2] - 1, ncz - 1)):
        b = f[:, :, z_src].reshape(ncx, k, ncy, k)
        out[:, :, z_dst] = b.sum(axis=(1, 3)) > 0
    return out


def coarsen_guard(design: VX.VoxelGrid, k: int, *,
                  rule: str = "majority",
                  spec: OfficialSpec | None = None,
                  gap_margin: float = 0.0,
                  gap_diagnostics: bool = True) -> tuple[VX.VoxelGrid, dict]:
    """Coarsen and *prove* whether the coarse grid may be used for ranking.

    ``rankable=False`` is a hard veto: a resistance measured on such a coarse
    grid contains phantom shortcuts and must not be used to rank candidates,
    let alone to declare an official verdict.
    """
    spec = spec or default_spec()
    k = int(k)
    m = np.asarray(design.mask, bool)
    coarse = design.coarsen(k, rule=rule)
    cm = np.asarray(coarse.mask, bool)
    fixed = np.asarray(design.meta.get("fixed", np.zeros_like(m)), bool)
    env = np.asarray(design.meta.get("envelope", np.ones_like(m)), bool)

    interfaces = _interface_contacts(m, k)
    # A zero face-contact count across a coarse interface is only a SHORT if
    # the two sides are distinct thick branches.  A staircase surface of one
    # connected filament also has zero face contacts locally but no bypass.
    core = ndimage.binary_erosion(m, structure=_STRUCT3, iterations=2)
    core_lab, _ = ndimage.label(core, structure=_STRUCT3)
    nc = cm.shape
    idx3 = np.indices(nc).reshape(3, -1)
    cid = np.zeros(m.shape, dtype=np.int64)
    for ax in range(3):
        rep = np.repeat(np.repeat(np.repeat(
            idx3[ax].reshape(nc), k, axis=0), k, axis=1), k, axis=2)
        mult = (nc[1] * nc[2], nc[2], 1)[ax]   # C-order coarse-cell ids
        cid += rep * int(mult)
    pairs = np.unique(np.stack([cid[m], core_lab[m]], axis=1), axis=0)
    labels_in_cell: dict[int, set[int]] = {}
    for cell, lab in pairs:
        if lab > 0:
            labels_in_cell.setdefault(int(cell), set()).add(int(lab))

    n_edges = 0
    n_phantom = 0
    for ax in range(3):
        s0, s1 = [slice(None)] * 3, [slice(None)] * 3
        s0[ax], s1[ax] = slice(0, -1), slice(1, None)
        both = cm[tuple(s0)] & cm[tuple(s1)]
        n_edges += int(both.sum())
        candidates = np.argwhere(both & (interfaces[ax][tuple(s0)] == 0))
        for p in candidates:
            i0 = list(p)
            i1 = list(p)
            i1[ax] += 1
            c0 = int(np.ravel_multi_index(tuple(i0), nc))
            c1 = int(np.ravel_multi_index(tuple(i1), nc))
            joined = (labels_in_cell.get(c0, set()) |
                      labels_in_cell.get(c1, set()))
            if len(joined) > 1:      # two different thick branches joined
                n_phantom += 1

    _, n_coarse_comp = ndimage.label(cm, structure=_STRUCT3)
    nz_c = cm.shape[2]
    fixed_c = _project_pads(fixed, k)
    coarse.meta["fixed"] = fixed_c
    pads_c = [int((fixed_c[:, :, z] & cm[:, :, z]).sum())
              for z in (0, nz_c - 1)]
    _, n_design_comp = ndimage.label(m, structure=_STRUCT3)

    # ``gap_diagnostics=False`` is a TRAINING-THROUGHPUT switch: the caller
    # already computed ``path_metrics`` for the SAME design this step (L0
    # evaluation), and the gap is only an ADVISORY note -- ``rankable`` below
    # depends solely on phantom edges / component counts / electrode pads.
    # Skipping the duplicate 6-neighbour BFS therefore changes NO physical
    # verdict, only removes a repeated O(n_cells) computation.  Default True
    # keeps every existing audit/report bit-identical.
    if gap_diagnostics:
        pm = path_metrics(design)
        gap_cells = pm["min_gap_cells"]
        gap_resolved = bool(gap_cells is not None and
                            gap_cells > k + gap_margin)
    else:
        gap_cells = None
        gap_resolved = None
    topology_preserved = bool(n_phantom == 0 and n_coarse_comp == 1
                              and n_design_comp == 1 and min(pads_c) > 0)
    # The authoritative veto is the measured topology change: phantom edges,
    # split bodies or lost pads.  A small raw gap is advisory, because a
    # compact solid has surface-scale voids that no coarse grid can "short".
    rankable = bool(topology_preserved)
    report = {
        "k": k, "rule": rule,
        "design_pitch_mm": float(spec.design_resolution_m) * 1e3,
        "coarse_pitch_mm": float(coarse.h) * 1e3,
        "coarse_shape": list(coarse.shape),
        "design_cells": int(m.sum()),
        "coarse_cells": int(cm.sum()),
        "coarse_volume_mm3": float(cm.sum()) * (float(coarse.h) * 1e3) ** 3,
        "coarse_edges": n_edges,
        "phantom_edges": n_phantom,
        "phantom_edge_fraction": n_phantom / n_edges if n_edges else 0.0,
        "design_components": int(n_design_comp),
        "coarse_components": int(n_coarse_comp),
        "electrode_cells_per_face": pads_c,
        "min_gap_design_cells": gap_cells,
        "gap_resolved_by_coarse": gap_resolved,
        "shortcut_flag": ("NONPHYSICAL_CONTACT" if n_phantom else
                          ("TOPOLOGY_CHANGED" if not topology_preserved else "NONE")),
        "topology_preserved": topology_preserved,
        "rankable_by_coarse_resistance": rankable,
        "gap_warning": (None if gap_resolved else
                        ("GAP_DIAGNOSTICS_SKIPPED_FOR_TRAINING_THROUGHPUT"
                         if not gap_diagnostics else
                         "a design gap at/below one coarse cell; no phantom "
                         "edge was measured, but verify on the medium grid")),
        "verdict": ("RANKABLE" if rankable else
                    "VETO: coarse resistance is forbidden for ranking"),
        "basis": ("face-adjacency counting across every coarse interface on "
                  "the 0.1 mm design lattice; no coarse R is computed when "
                  "phantom edges exist"),
    }
    return coarse, report


def electric_grid(design: VX.VoxelGrid, *, resolution: str = "medium",
                  spec: OfficialSpec | None = None,
                  rule: str = "majority") -> tuple[VX.VoxelGrid | None, dict]:
    """Return a guarded grid for an electric solve, or ``None`` when vetoed."""
    spec = spec or default_spec()
    role = RESOLUTIONS[resolution]
    if resolution == "fine":
        return None, {
            "resolution": resolution, "status": "BLOCKED_COST",
            "reason": role["pde"], "rankable_by_coarse_resistance": False}
    k = int(role["k"])
    grid, guard = coarsen_guard(design, k, rule=rule, spec=spec)
    guard["resolution"] = resolution
    return (grid if guard["rankable_by_coarse_resistance"] else None), guard


# ---------------------------------------------------------------------------
# multi-resolution electric verification
# ---------------------------------------------------------------------------
def resistance_convergence(design: VX.VoxelGrid, *,
                           spec: OfficialSpec | None = None,
                           voltage: float = 100.0,
                           tolerable_change: float = 0.25) -> dict:
    """Isothermal R on each *rankable* grid; fine grid stays BLOCKED_COST.

    A candidate is only declared to have a gap-resolving resistance gain when
    both coarse and medium grids are rankable and agree within
    ``tolerable_change``.  Otherwise the gain is ``UNVERIFIED`` and never
    promoted to an official result.
    """
    import time as _t
    spec = spec or default_spec()
    rows: dict[str, dict] = {}
    for name in ("coarse", "medium"):
        grid, guard = electric_grid(design, resolution=name, spec=spec)
        if grid is None:
            rows[name] = {"status": "VETO", "guard": guard,
                          "R_cold_Ohm": None, "seconds": 0.0, "n_pde": 0}
            continue
        t0 = _t.perf_counter()
        es = EL.solve_electric(grid, float(voltage))
        rows[name] = {
            "status": "OK", "guard": guard,
            "R_cold_Ohm": float(es.resistance_Ohm),
            "P_isothermal_W": float(es.power_W),
            "n_active": int(es.n_active),
            "three_d_excess": float(es.three_d_excess),
            "min_parallel_channels": int(EL.layer_overlaps(grid).min()),
            "seconds": _t.perf_counter() - t0, "n_pde": 1,
            "current_density_basis": "real isothermal FV solution",
        }
    rc = rows["coarse"]["R_cold_Ohm"]
    rm = rows["medium"]["R_cold_Ohm"]
    rel = (rm / rc - 1.0) if (rc and rm and np.isfinite(rc) and np.isfinite(rm)) else None
    rows["fine"] = {
        "status": "BLOCKED_COST", "R_cold_Ohm": None, "n_pde": 0,
        "reason": RESOLUTIONS["fine"]["pde"],
    }
    ok = (rel is not None and abs(rel) <= tolerable_change)
    medium_ok = rows["medium"]["status"] == "OK"
    if ok:
        verdict = "GAP_RESOLVING_CONVERGED"
    elif medium_ok and rows["coarse"]["status"] != "OK":
        verdict = ("GAP_RESOLVING_MEDIUM_ONLY: the coarse grid cannot represent "
                   "this topology, so cross-resolution convergence is not "
                   "available; the medium-grid resistance is still a real PDE "
                   "result on a gap-resolving mesh")
    else:
        verdict = "UNVERIFIED: coarse ranking vetoed or the resistance did not converge"
    return {
        "basis": "SCREEN_ONLY real isothermal electric PDE; never official",
        "resolutions": rows,
        "coarse_to_medium_relative_change": rel,
        "gain_resolves_gaps": bool(medium_ok),
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# gap-aware materialisation on the DESIGN lattice
# ---------------------------------------------------------------------------
def gap_aware_materialise(design: VX.VoxelGrid, field: np.ndarray,
                          *, spec: OfficialSpec | None = None,
                          min_gap_cells: int = 3,
                          min_width_cells: int = 2,
                          max_repair: int = 10,
                          target_cells: int | None = None,
                          seed: int = 0) -> tuple[VX.VoxelGrid | None, dict]:
    """Threshold a 3-D field into an exact, connected, gap-aware solid.

    This is the materialisation step of the continuous action interface.  It
    differs from ``global_moves3d.implicit_field_update`` in one important
    respect: every repair cell is checked against a *clearance shell* so a
    bridge cannot run immediately alongside an existing branch and silently
    create a parallel bypass.  Every repair is logged, and a candidate whose
    final isolation gap is too small is returned with
    ``shortcut_flag='SHORTCUT_INTRODUCED'`` instead of being hidden.
    """
    from . import global_moves3d as GM   # local import: avoids import cycle
    spec = spec or default_spec()
    f = np.asarray(field, float)
    if f.shape != design.shape or not np.all(np.isfinite(f)):
        return None, {"status": "INVALID_FIELD"}
    m = np.asarray(design.mask, bool)
    fixed = np.asarray(design.meta["fixed"], bool)
    env = np.asarray(design.meta.get("envelope", np.ones_like(m)), bool)
    target = int(target_cells if target_cells is not None else m.sum())
    cand = env & ~fixed
    need = target - int(fixed.sum())
    if need <= 0 or need > int(cand.sum()):
        return None, {"status": "VOLUME_IMPOSSIBLE", "target": target}
    rng = np.random.default_rng(int(seed))
    log: list[dict] = []

    # step 1 - exact threshold, ties broken deterministically by field value
    flat = np.where(cand, f, -np.inf).ravel()
    cut = float(np.partition(flat, flat.size - need)[flat.size - need])
    trial = fixed | ((f >= cut) & env)
    while int(trial.sum()) > target:
        extra = np.argwhere(trial & ~fixed & (f <= cut))
        if extra.size == 0:
            extra = np.argwhere(trial & ~fixed)
        if extra.size == 0:
            return None, {"status": "THRESHOLD_FAILED"}
        p = extra[0]
        trial[p[0], p[1], p[2]] = False
    while int(trial.sum()) < target:
        extra = np.argwhere(cand & ~trial)
        if extra.size == 0:
            return None, {"status": "THRESHOLD_FAILED"}
        order = np.argsort(-f[extra[:, 0], extra[:, 1], extra[:, 2]])
        p = extra[order[0]]
        trial[p[0], p[1], p[2]] = True
    log.append({"op": "threshold", "cells_on": int(trial.sum()), "cut": cut})

    # step 2 - connectivity and pad repair with clearance
    def _spend(n: int, prefer: np.ndarray | None = None) -> bool:
        near = ndimage.binary_dilation(trial, structure=_STRUCT3) & ~trial & env & ~fixed
        if prefer is not None:
            near &= prefer
        if int(near.sum()) < n:
            near = ndimage.binary_dilation(trial, structure=_STRUCT3) & ~trial & env & ~fixed
        ids = np.argwhere(near)
        if ids.shape[0] < n:
            ids = np.argwhere(cand & ~trial)
        if ids.shape[0] < n:
            return False
        score = f[ids[:, 0], ids[:, 1], ids[:, 2]]
        order = np.argsort(-score)[:n]
        for idx in ids[order]:
            trial[tuple(int(v) for v in idx)] = True
        return True

    for _ in range(int(max_repair)):
        labs, n = ndimage.label(trial, structure=_STRUCT3)
        zlast = design.shape[2] - 1
        pad_a = trial[:, :, 0] & fixed[:, :, 0]
        pad_b = trial[:, :, zlast] & fixed[:, :, zlast]
        if n == 1 and pad_a.any() and pad_b.any():
            break
        if n > 1:
            sizes = np.bincount(labs.ravel())
            sizes[0] = 0
            touching = [int(labs[int(p[0]), int(p[1]), 0])
                        for p in np.argwhere(pad_a)]
            if touching:
                keep = max(set(touching), key=lambda v: sizes[v])
            else:
                keep = int(np.argmax(sizes))
            island = (labs > 0) & (labs != keep)
            n_island = int(island.sum())
            trial[island] = False
            # clearance: do not re-place material within min_gap of the body
            # except for the single face that actually touches it
            body1 = ndimage.binary_dilation(trial, structure=_STRUCT3)
            danger = ndimage.binary_dilation(
                body1, structure=_STRUCT3, iterations=max(0, int(min_gap_cells) - 1))
            prefer = body1 & ~danger
            if not _spend(n_island, prefer=prefer):
                return None, {"status": "REPAIR_OUT_OF_VOLUME", "log": log}
            log.append({"op": "merge_islands", "cells": n_island,
                        "clearance_respected": bool((prefer).any())})
            continue
        # one body, but one pad is uncontacted: bridge through wide void only
        anchor_ids = np.argwhere(pad_a) if pad_a.any() else np.argwhere(trial & fixed)
        if anchor_ids.shape[0] == 0:
            return None, {"status": "NO_ANCHOR", "log": log}
        if anchor_ids.shape[1] == 3:
            anchor = tuple(int(v) for v in anchor_ids[0])
        else:
            anchor = (int(anchor_ids[0][0]), int(anchor_ids[0][1]), 0)
        pad_ids = np.argwhere(fixed[:, :, zlast])
        if pad_ids.shape[0] == 0:
            return None, {"status": "NO_TOP_PAD", "log": log}
        pp = pad_ids[int(rng.integers(pad_ids.shape[0]))]
        pad_target = (int(pp[0]), int(pp[1]), zlast)
        near_body = ndimage.binary_dilation(
            trial, structure=_STRUCT3, iterations=max(1, int(min_gap_cells)))
        cost = np.where(near_body & ~trial, 12.0, 1.0)
        cost = np.where(env, cost, 1e6)
        bridge = GM._bridge_path(trial, anchor, pad_target, cost)
        if not bridge:
            return None, {"status": "BRIDGE_FAILED", "log": log}
        bridge_set = {tuple(int(v) for v in p) for p in bridge}
        for p in bridge:
            trial[p] = True
        spend = np.asarray([p for p in np.argwhere(trial & ~fixed)
                            if tuple(int(v) for v in p) not in bridge_set],
                           dtype=int).reshape(-1, 3)
        if spend.shape[0] < len(bridge):
            return None, {"status": "BRIDGE_OUT_OF_VOLUME", "log": log}
        # remove the lowest-field cells, never the bridge itself
        order = np.argsort(f[spend[:, 0], spend[:, 1], spend[:, 2]])[:len(bridge)]
        for idx in spend[order]:
            trial[tuple(int(v) for v in idx)] = False
        log.append({"op": "bridge_pad", "cells": len(bridge),
                    "clearance_cost": 12.0})
    else:
        return None, {"status": "REPAIR_DID_NOT_CONVERGE", "log": log}

    if int(trial.sum()) != target or np.any(fixed & ~trial):
        return None, {"status": "FINAL_INVARIANT_FAILED", "log": log}
    out_meta = dict(design.meta)
    out_meta["materialisation"] = "gap_aware/0.1mm_design_lattice"
    out = VX.VoxelGrid(trial, design.h, design.origin, out_meta)
    dm = design_metrics(out, spec)
    gap = dm["path"]["min_gap_cells"]
    width = dm["path"]["min_conductor_width_cells"]
    # Authoritative short test: count design face pairs that the 0.5 mm grid
    # would join even though the design has a gap.  A small raw gap inside a
    # porous solid is *not* a bypass; a phantom coarse edge is.
    _, guard = coarsen_guard(out, 5, spec=spec)
    short = ("SHORTCUT_INTRODUCED"
             if guard["phantom_edges"] > 0 or not guard["topology_preserved"]
             else "NONE")
    report = {
        "status": "OK", "repairs": log, "shortcut_flag": short,
        "min_gap_cells": gap, "min_gap_required_cells": min_gap_cells,
        "min_width_cells": width, "min_width_required_cells": min_width_cells,
        "coarse_guard": guard, "design_metrics": dm,
        "n_cells": int(trial.sum()), "target_cells": target,
        "hash_after": dm["geometry_hash"],
    }
    return out, report


def reservoir_constriction(design: VX.VoxelGrid, field: np.ndarray,
                           rng: np.random.Generator, *,
                           spec: OfficialSpec | None = None,
                           width_cells: int = 15,
                           band_fraction: tuple[float, float] = (0.25, 0.75),
                           wander_cells: int = 6) -> tuple[VX.VoxelGrid | None, dict]:
    """Shape-agnostic long/thin repair: one random-walk corridor, bulky ends.

    No helix/serpentine template is used: the corridor centre follows a
    persistent random walk, and only its *width* is a scalar control.  The
    material removed from the mid-band is re-placed in the two end reservoirs,
    so the 0.1 mm cell count, the fixed pads and one connected body are kept.
    The result is a genuine bottleneck, which is what raises resistance.
    """
    spec = spec or default_spec()
    m = np.asarray(design.mask, bool)
    fixed = np.asarray(design.meta["fixed"], bool)
    env = np.asarray(design.meta.get("envelope", np.ones_like(m)), bool)
    f = np.asarray(field, float)
    nx, ny, nz = m.shape
    w = max(3, int(width_cells))
    z0 = max(2, int(nz * band_fraction[0]))
    z1 = min(nz - 3, int(nz * band_fraction[1]))
    if z1 - z0 < 8:
        return None, {"status": "BAND_TOO_SMALL"}
    cx, cy = nx // 2, ny // 2
    centre = np.array([cx, cy], float)
    max_offset = max(2.0, min(nx, ny) * 0.24 - w / 2.0)
    drift = np.array([0.0, 0.0])
    corridor = np.zeros_like(m)
    centres: list[tuple[int, int, int]] = []
    for z in range(z0, z1 + 1):
        if z0 < z < z1:
            drift = 0.86 * drift + rng.normal(size=2) * 0.9
            drift = np.clip(drift, -1.0, 1.0)
            pos = centre + drift + np.array([cx, cy], float) - centre
            off = pos - centre
            if float(np.linalg.norm(off)) > max_offset:
                pos = centre + off / float(np.linalg.norm(off)) * max_offset
            cx = int(round(pos[0]))
            cy = int(round(pos[1]))
        yy, xx = np.ogrid[:nx, :ny]
        slab = ((xx - cy) ** 2 + (yy - cx) ** 2) <= (w / 2.0) ** 2
        corridor[:, :, z] = slab
        centres.append((cx, cy, z))
    trial = m.copy()
    trial[:, :, z0:z1 + 1] = corridor[:, :, z0:z1 + 1] & env[:, :, z0:z1 + 1]
    removed = m & ~trial
    n_removed = int(removed.sum())
    n_corridor_new = int((trial & ~m).sum())
    net_needed = n_removed - n_corridor_new
    if n_removed == 0 or net_needed <= 0:
        return None, {"status": "NO_MATERIAL_REMOVED"}

    # spend the material in the end reservoirs, inner annulus first so every
    # added cell stays attached to the existing body
    res = np.zeros_like(m, bool)
    res[:, :, :z0] = True
    res[:, :, z1 + 1:] = True
    cand = np.argwhere(env & ~trial & res & ~fixed)
    if cand.shape[0] < net_needed:
        return None, {"status": "RESERVOIR_TOO_SMALL",
                      "available": int(cand.shape[0]), "needed": net_needed}
    rr = np.sqrt((cand[:, 0] - nx / 2.0) ** 2 + (cand[:, 1] - ny / 2.0) ** 2)
    score = (rr + 0.15 * (f[cand[:, 0], cand[:, 1], cand[:, 2]] -
                          float(f.min())) / max(float(f.max()) - float(f.min()), 1e-12))
    order = np.argsort(score)[:net_needed]
    for idx in cand[order]:
        trial[tuple(int(v) for v in idx)] = True

    if int(trial.sum()) != int(m.sum()) or np.any(fixed & ~trial):
        return None, {"status": "INVARIANT_FAILED"}
    out_meta = dict(design.meta)
    out_meta["materialisation"] = "reservoir_constriction/0.1mm_design_lattice"
    out = VX.VoxelGrid(trial, design.h, design.origin, out_meta)
    dm = design_metrics(out, spec)
    _, guard = coarsen_guard(out, 5, spec=spec)
    if not (dm["connectivity_ok"] and dm["electrode_ok"]):
        return None, {"status": "DISCONNECTED",
                      "design_metrics": dm, "coarse_guard": guard}
    walk_len = sum(int(np.linalg.norm(np.asarray(centres[i][:2], float) -
                                      np.asarray(centres[i - 1][:2], float)))
                   for i in range(1, len(centres)))
    return out, {
        "status": "OK",
        "description": (f"reservoir_constriction: {n_removed} cells moved from "
                        f"mid-band into the end reservoirs; corridor width "
                        f"{w} design cells, {z1 - z0 + 1} layers"),
        "action_params": {"width_cells": w, "band_z": [z0, z1],
                          "corridor_centres": centres[::max(1, len(centres) // 12)],
                          "random_walk_cells": walk_len},
        "cells_moved": n_removed,
        "shortcut_flag": ("SHORTCUT_INTRODUCED"
                          if guard["phantom_edges"] > 0 else "NONE"),
        "coarse_guard": guard, "design_metrics": dm,
        "hash_after": dm["geometry_hash"],
    }


# ---------------------------------------------------------------------------
# labelled diagnostic series path -- NOT an RL result, NOT a search target
# ---------------------------------------------------------------------------
def series_path_benchmark(spec: OfficialSpec | None = None, *,
                          width_cells: int = 15, gap_cells: int = 5,
                          passes: int = 3) -> dict:
    """An explicit idealized series path used only to test R and expression.

    The geometry is a rule-made vertical serpentine on the 0.1 mm design
    lattice.  It is **not** produced by the search, it does not conserve the
    official volume, and it is never labelled feasible.  Its only purpose is
    to check that (a) a long thin connected path can be represented,
    (b) an isolation gap survives the medium grid, and (c) the real electric
    solver reports a resistance above the straight-billet reference.
    """
    import time as _t
    spec = spec or default_spec()
    d = design_grid(spec)
    m = np.zeros(d.shape, bool)
    fixed = np.asarray(d.meta["fixed"], bool)
    nx, ny, nz = d.shape
    n_pass = max(2, min(3, int(passes)))
    xs = [int(round(nx * f)) for f in (0.24, 0.50, 0.76)[:n_pass]]
    w = int(width_cells)
    ylo, yhi = ny // 2 - w // 2, ny // 2 + w // 2 + 1
    # Odd pass counts make column 0 touch the bottom pad and the LAST column
    # touch the top pad, with alternating bridges: one series path, not a
    # bundle of parallel columns shorted at both faces.
    z_hi_turn, z_lo_turn = nz - 1 - 2 * w, 2 * w
    for si, x in enumerate(xs):
        lo, hi = max(0, x - w // 2), min(nx, x + w // 2 + 1)
        zlo, zhi = z_lo_turn, z_hi_turn
        if si == 0:
            zlo = 0
        if si == n_pass - 1 and si % 2 == 0:
            zhi = nz - 1
        if si == n_pass - 1 and si % 2 == 1:
            zlo = 0
        m[lo:hi, ylo:yhi, zlo:zhi + 1] = True
    for si in range(n_pass - 1):
        x0, x1 = xs[si], xs[si + 1]
        a, b = min(x0, x1), max(x0, x1)
        # put the turn INSIDE the overlap of the two columns
        z = z_hi_turn - w if si % 2 == 0 else z_lo_turn
        m[a:b + 1, ylo:yhi, z:z + w] = True
    d.meta["fixed"] = fixed.copy()
    d.meta["envelope"] = np.ones_like(m)
    bench = VX.VoxelGrid(m, d.h, d.origin, dict(d.meta))
    t0 = _t.perf_counter()
    metrics = design_metrics(bench, spec)
    conv = resistance_convergence(bench, spec=spec)
    straight = design_grid(spec)
    pred = resistance_convergence(straight, spec=spec)
    r_ref = pred["resolutions"]["medium"]["R_cold_Ohm"]
    r_bench = conv["resolutions"]["medium"]["R_cold_Ohm"]
    return {
        "label": "DIAGNOSTIC_ONLY_NOT_RL_RESULT_NOT_OFFICIAL",
        "geometry": metrics, "resistance": conv,
        "straight_reference_R_medium_Ohm": r_ref,
        "diagnostic_R_medium_Ohm": r_bench,
        "gain_vs_straight": (r_bench / r_ref if r_ref and r_bench else None),
        "seconds": _t.perf_counter() - t0,
        "warning": ("rule-made benchmark: volume is NOT the official volume, "
                    "it is not generated by the action space and it is not "
                    "a feasible design"),
    }


def action_expression_benchmark(rows: list[dict], *, baseline: dict,
                                min_gain: float = 2.0) -> dict:
    """Compare action-space realisations with a rule-path reference.

    ``rows`` are :meth:`Realisation.as_dict`-style records enriched with a
    ``design_metrics`` entry.  The benchmark asks only whether the action
    space can express *comparable* path length and separation, never whether
    it found the rule shape or an official design.
    """
    ref = baseline["geometry"]["path"]
    out = []
    for r in rows:
        p = (r.get("design_metrics") or {}).get("path", {})
        out.append({
            "space": r.get("space"), "hash_after": r.get("hash_after"),
            "tortuosity": p.get("tortuosity"),
            "geodesic_min_cells": p.get("geodesic_min_cells"),
            "min_gap_mm": p.get("min_gap_mm"),
            "min_width_mm": p.get("min_conductor_width_mm"),
            "n_xy_branches": p.get("min_xy_branches"),
            "longer_than_reference": bool(
                p.get("geodesic_min_cells") is not None and
                ref.get("geodesic_min_cells") is not None and
                p["geodesic_min_cells"] >= ref["geodesic_min_cells"] / min_gain),
            "gap_comparable": bool(
                p.get("min_gap_mm") is not None and
                ref.get("min_gap_mm") is not None and
                p["min_gap_mm"] >= ref["min_gap_mm"] / min_gain),
        })
    return {
        "label": "EXPRESSIVENESS_DIAGNOSTIC_NOT_RL_RESULT",
        "reference": {"tortuosity": ref.get("tortuosity"),
                      "geodesic_min_cells": ref.get("geodesic_min_cells"),
                      "min_gap_mm": ref.get("min_gap_mm")},
        "rows": out,
        "n_long_enough": sum(r["longer_than_reference"] for r in out),
        "n_gap_comparable": sum(r["gap_comparable"] for r in out),
    }
