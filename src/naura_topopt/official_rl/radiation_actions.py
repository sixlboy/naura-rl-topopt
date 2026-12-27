"""v6: radiation-sensitive topology moves.

v5 proved that equal-volume swaps can keep a structure physically feasible, but
its moves only enforced *legality* -- they had no reason to prefer a surface
that can actually radiate.  v6 adds a geometric preference, not a physics
surrogate:

* **exposure** -- how many of a cell's six faces are exposed to void.  A cell
  moved from a buried position to the surface adds real facet area, which is a
  measured geometric quantity, not an estimate of emitted power.
* **openness** -- the fraction of 26 lattice directions in which a ray leaves
  the bounding box without hitting solid.  This is the same "can this facet
  see the environment" question the radiosity view factors answer, evaluated
  with a cheap deterministic ray test instead of a Monte-Carlo solve.  It is
  used ONLY to rank candidate sites.
* **heat prior** -- an optional REAL temperature field from the last 100 V
  re-check.  When present, moves prefer to relocate material into hot regions
  (where T^4 makes extra area worth more).  When absent the prior is uniform
  and the move is purely geometric.  Its staleness is recorded.

No shape template is encoded: ``branch_stubs`` is never a target, and the
score contains no positional term.  Every proposal still passes the full v5
validation (equal volume, electrodes, connectivity, identified-gap protection,
short-circuit bridge, minimum gap) and is REJECTED with a reason otherwise.

The three styles differ in what they relocate:

``fin``      buried/interior material -> 1-cell surface protrusions (max area
             per moved cell, and hot spots if a heat prior is available)
``open``     walls of an identified narrow fold channel -> open outer surface
             (reduces self-occlusion between facing walls)
``reroute``  cross-section of a shadowed pass -> a different exposed location
             along the conductor (keeps path length, so R does not collapse)
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from ..official3d.voxel import VoxelGrid, _neighbour_count_of
from . import topology_actions as TS

STRUCT6 = ndimage.generate_binary_structure(3, 1)
STRUCT26 = ndimage.generate_binary_structure(3, 3)

STYLES = ("fin", "open", "reroute")

#: 26 lattice directions used by the openness ray test
_DIRS = np.array([(i, j, k)
                  for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                  if (i, j, k) != (0, 0, 0)], dtype=np.int64)


def exposure(mask: np.ndarray) -> np.ndarray:
    """Number of void 6-neighbours per solid cell (0..6)."""
    m = np.asarray(mask, bool)
    return 6 - _neighbour_count_of(m)


def escape_openness(mask: np.ndarray, cells: np.ndarray,
                    n_steps: int = 12) -> np.ndarray:
    """Fraction of 26 directions that leave the box without hitting solid.

    Deterministic and cheap; it answers "is this site looking at the
    environment or at another wall of the part", which is what sets the view
    factor to the enclosure.
    """
    m = np.asarray(mask, bool)
    cells = np.asarray(cells, np.int64).reshape(-1, 3)
    if cells.size == 0:
        return np.zeros(0)
    blocked = np.zeros(len(cells), np.int32)
    pos = cells.copy()
    shape = np.array(m.shape)
    for d in _DIRS:
        alive = np.ones(len(cells), bool)
        p = pos.copy()
        for _ in range(n_steps):
            p = p + d
            inside = np.all((p >= 0) & (p < shape), axis=1)
            alive &= inside
            if not alive.any():
                break
            idx = np.flatnonzero(alive)
            hit = m[p[idx, 0], p[idx, 1], p[idx, 2]]
            if hit.any():
                blocked[idx[hit]] += 1
                alive[idx[hit]] = False
    return 1.0 - blocked / float(len(_DIRS))


def _heat_prior(mask: np.ndarray, T_design: np.ndarray | None) -> np.ndarray:
    """Normalised 0..1 heat weight on the design lattice (uniform if absent)."""
    m = np.asarray(mask, bool)
    if T_design is None:
        return np.ones_like(m, dtype=np.float32)
    T = np.asarray(T_design, float)
    if T.shape != m.shape:
        return np.ones_like(m, dtype=np.float32)
    hot = np.zeros_like(T)
    if m.any():
        hot[m] = T[m]
    lo = float(np.percentile(T[m], 5)) if m.any() else 0.0
    hi = float(np.percentile(T[m], 95)) if m.any() else 1.0
    w = np.clip((hot - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    w[~m] = 0.0
    return w.astype(np.float32)


def _score_sites(mask: np.ndarray, addable: np.ndarray,
                 heat: np.ndarray, *, style: str,
                 rng: np.random.Generator, noise: float = 0.25):
    """Rank candidate add sites by measured geometry (+ optional heat)."""
    m = np.asarray(mask, bool)
    nb = _neighbour_count_of(m)
    pts = np.argwhere(addable)
    if pts.size == 0:
        return pts, np.zeros(0)
    openn = escape_openness(m, pts, n_steps=10)
    # a fin needs exactly one solid neighbour: it then contributes ~5 new faces
    want_fin = (nb[pts[:, 0], pts[:, 1], pts[:, 2]] == 1).astype(float)
    if style == "fin":
        score = 1.0 * openn + 0.9 * want_fin + 0.8 * heat[pts[:, 0], pts[:, 1], pts[:, 2]]
    elif style == "open":
        # prefer sites that are far from other solid (open sky) and not in a
        # channel: openness dominates, heat is a tie-breaker
        score = 1.4 * openn + 0.4 * want_fin + 0.4 * heat[pts[:, 0], pts[:, 1], pts[:, 2]]
    else:  # reroute: keep it attached to a solid surface but spread along z
        score = 0.8 * openn + 0.5 * want_fin + 0.7 * heat[pts[:, 0], pts[:, 1], pts[:, 2]]
    score = score + noise * rng.standard_normal(len(score))
    return pts, score


def _spaced_subset_cheb(positions: np.ndarray, k: int,
                        rng: np.random.Generator, sep: int = 2):
    """Pick up to k cells whose Chebyshev distance exceeds ``sep``.

    Removals spaced only by 6-neighbour adjacency can still cut a 2-cell-wide
    wall along a staircase (the v6 probe produced 24/40 DISCONNECTED at 273
    pairs).  A Chebyshev separation of 2 makes a cut geometrically impossible:
    no two removed cells share a face, edge or corner.
    """
    k = max(0, min(int(k), len(positions)))
    if k == 0:
        return positions[:0]
    order = rng.permutation(len(positions))
    cells: set[tuple[int, int, int]] = set()
    out = []
    for idx in order:
        p = tuple(int(v) for v in positions[idx])
        clash = False
        for dx in range(-sep, sep + 1):
            for dy in range(-sep, sep + 1):
                for dz in range(-sep, sep + 1):
                    if (p[0] + dx, p[1] + dy, p[2] + dz) in cells:
                        clash = True
                        break
                if clash:
                    break
            if clash:
                break
        if clash:
            continue
        cells.add(p)
        out.append(idx)
        if len(out) >= k:
            break
    return positions[np.asarray(out, dtype=int)] if out else positions[:0]


def _topk_spread(pts: np.ndarray, score: np.ndarray, k: int,
                 rng: np.random.Generator, *, jitter: float = 0.0):
    """Top-k by score with no two picks at the same lattice site."""
    if len(pts) == 0 or k <= 0:
        return pts[:0]
    k = min(int(k), len(pts))
    order = np.argsort(score)[::-1][: max(3 * k, k)]
    picked: list[np.ndarray] = []
    seen: set[tuple[int, int, int]] = set()
    for i in order:
        p = tuple(int(v) for v in pts[i])
        if p in seen:
            continue
        seen.add(p)
        picked.append(pts[i])
        if len(picked) >= k:
            break
    return np.asarray(picked, dtype=np.int64).reshape(-1, 3)


def _block_counts(mask: np.ndarray, q: int) -> np.ndarray:
    """Number of solid DESIGN cells inside each q^3 solver cell."""
    nx, ny, nz = mask.shape
    return np.asarray(mask, np.int32).reshape(
        nx // q, q, ny // q, q, nz // q, q).sum(axis=(1, 3, 5))


def _block_solid(mask: np.ndarray, q: int) -> np.ndarray:
    """The coarse (majority) occupancy -- exactly what the solver sees."""
    if q == 1:
        return np.asarray(mask, bool)
    return _block_counts(mask, q) * 2 >= q ** 3


def _q_propose(grid: VoxelGrid, rng: np.random.Generator, *,
               heat: np.ndarray, gap: np.ndarray, env: np.ndarray,
               fixed: np.ndarray, style: str, k_max: int, q: int,
               dmax: int, bridge_thresh: int,
               allow_topology_change: bool, max_attempts: int = 12):
    """Whole-solver-cell moves: q^3 design cells in, q^3 design cells out.

    WHY THIS EXISTS (v6 audit): a 1-cell-thick fin is *invisible* to a
    ``k=2`` majority coarsening -- a block with 4 of 8 solid cells stays
    solid only at 4, and a single new cell gives 1 of 8, which is void.
    The measured R of such a "fin" was bit-identical to the parent
    (35.587 ohm), i.e. the move was physically unresolvable.  Every v6
    proposal is therefore built from complete solver cells: each removal
    drops all q^3 cells of a fully solid block and each addition fills an
    empty block completely.  Volume is conserved exactly (k blocks out, k
    blocks in) and the coarse geometry -- the thing the PDE actually
    solves -- is guaranteed to change.
    """
    m = np.asarray(grid.mask, bool)
    nx, ny, nz = m.shape
    if nx % q or ny % q or nz % q:
        return None, "GRID_NOT_DIVISIBLE", {"style": style, "layer": 0,
                                            "solve_k": q}
    shape_b = (nx // q, ny // q, nz // q)
    sh = (shape_b[0], q, shape_b[1], q, shape_b[2], q)
    cnt = _block_counts(m, q)
    solid = cnt > 0
    full_b = cnt == q ** 3
    nb_b = _neighbour_count_of(solid) if solid.any() else np.zeros(shape_b, int)
    env_b = env.reshape(sh).all(axis=(1, 3, 5))
    fix_b = fixed.reshape(sh).any(axis=(1, 3, 5))
    gap_b = gap.reshape(sh).any(axis=(1, 3, 5))
    heat_b = heat.reshape(sh).mean(axis=(1, 3, 5))
    expo = exposure(m).astype(np.float32)
    expo_b = ((expo.reshape(sh) * m.reshape(sh)).sum(axis=(1, 3, 5))
              / np.maximum(cnt, 1))

    removable = full_b & ~fix_b & ~gap_b
    # A whole solver cell is q design cells thick, so removing one from a
    # 2-cell-wide conductor lane severs it.  Only blocks that keep at least
    # four solid block-neighbours are offered: the current can go around, and
    # the move is a real surface change rather than a cut.
    removable &= nb_b >= (5 if style == "fin" else 4)
    addable = (~solid) & env_b & ~fix_b & ~gap_b & (nb_b >= 1)
    if not removable.any() or not addable.any():
        return None, "NO_CANDIDATE", {"style": style, "layer": 0, "solve_k": q,
                                      "removable": int(removable.sum()),
                                      "addable": int(addable.sum())}
    add_pts = np.argwhere(addable)
    openn = escape_openness(m, add_pts * q + (q // 2), n_steps=10)
    near_gap_b = ndimage.binary_dilation(gap_b, STRUCT6)
    tip = (nb_b[addable] == 1).astype(float)
    if style == "fin":
        score = 1.0 * openn + 0.9 * tip + 0.8 * heat_b[addable]
    elif style == "open":
        score = 1.2 * openn + 0.8 * near_gap_b[addable] + 0.4 * heat_b[addable]
    else:
        score = 0.8 * openn + 0.5 * tip + 0.7 * heat_b[addable]
    score = score + 0.25 * rng.standard_normal(len(score))

    rem_pts = np.argwhere(removable)
    rank = expo_b[removable].astype(float) + 0.3 * rng.standard_normal(len(rem_pts))
    if style == "open":
        rank = rank - 2.0 * near_gap_b[removable]      # open the shadowed wall
    if style == "fin":
        rank = rank - 1.0 * (nb_b[removable] >= 5)     # redundant, well-fed block
    rem_order = np.argsort(rank)

    ok, reason = False, "NO_CANDIDATE"
    info: dict[str, Any] = {"style": style, "layer": 0, "solve_k": q}
    rem_sel = add_sel = rem_pts[:0]
    k = max(1, int(k_max))
    n_attempts = 0
    trial = m.copy()
    while k >= 1 and n_attempts < max_attempts:
        n_attempts += 1
        rem_sel = _spaced_subset_cheb(rem_pts[rem_order], k, rng, sep=1)
        if len(rem_sel) == 0:
            break
        add_sel = _topk_spread(add_pts, score, len(rem_sel), rng)
        if len(add_sel) == 0:
            break
        kk = min(len(rem_sel), len(add_sel))
        trial = m.copy()
        for p in rem_sel[:kk]:
            b, c, d = (int(v) for v in p)
            trial[b * q:(b + 1) * q, c * q:(c + 1) * q, d * q:(d + 1) * q] = False
        for p in add_sel[:kk]:
            b, c, d = (int(v) for v in p)
            trial[b * q:(b + 1) * q, c * q:(c + 1) * q, d * q:(d + 1) * q] = True
        meta = dict(grid.meta)
        meta["topology_safe"] = True
        meta["radiation_sensitive"] = True
        trial_grid = VoxelGrid(np.ascontiguousarray(trial, bool), grid.h,
                               grid.origin, meta)
        ok, reason, info = TS.validate_move(
            grid, trial_grid, allow_topology_change=allow_topology_change,
            dmax=dmax, bridge_thresh=bridge_thresh)
        if ok:
            k = kk
            break
        if reason != "DISCONNECTED":
            break
        k = kk // 2
    if not ok:
        info.update({"style": style, "layer": 0, "solve_k": q,
                     "n_blocks": int(len(rem_sel)), "n_attempts": n_attempts,
                     "proposal": "radiation_sensitive_block"})
        return None, reason, info
    info.update({"style": style, "layer": 0, "solve_k": q,
                 "n_blocks": int(k), "n_attempts": n_attempts,
                 "n_pairs": int(k), "proposal": "radiation_sensitive_block"})
    return trial_grid, reason, info


def propose_radiation_sensitive(grid: VoxelGrid, action: np.ndarray,
                                rng: np.random.Generator, *,
                                heat_field: np.ndarray | None = None,
                                dmax: int = 4, bridge_thresh: int = 8,
                                allow_topology_change: bool = False,
                                solve_k: int = 2):
    """Return (grid_or_None, reason, info).  Rejection is data, never repaired."""
    a = np.clip(np.asarray(action, float).ravel(), -1, 1)
    if a.size < 12:
        a = np.concatenate([a, np.zeros(12 - a.size)])
    m = np.asarray(grid.mask, bool)
    fixed = np.asarray(grid.meta.get("fixed", np.zeros_like(m, bool)), bool)
    env = np.asarray(grid.meta.get("designable", np.ones_like(m)), bool) | m
    gap = TS.gap_channel(m, dmax=dmax)
    nb = _neighbour_count_of(m)
    heat = _heat_prior(m, heat_field)

    style = STYLES[min(int(np.clip(0.5 * (a[0] + 1.0), 0, 0.999) * 3), 2)]
    # number of relocated units: action slot 3 (continuous, squared so small
    # moves stay available); a unit is one q^3 solver cell in block mode
    frac = (float(a[3]) + 1.0) / 2.0
    q = max(1, int(solve_k))
    if q > 1:
        k_req = int(1 + (frac ** 2) * 60.0)
        tg, reason, info = _q_propose(
            grid, rng, heat=heat, gap=gap, env=env, fixed=fixed, style=style,
            k_max=k_req, q=q, dmax=dmax, bridge_thresh=bridge_thresh,
            allow_topology_change=allow_topology_change)
        if tg is None:
            return None, reason, info
        m2 = np.asarray(tg.mask, bool)
        added = m2 & ~m
        open_add = (escape_openness(m, np.argwhere(added), n_steps=10)
                    if added.any() else np.zeros(0))
        info.update({
            "heat_prior_used": bool(heat_field is not None),
            "d_exposed_faces": int(round(exposure(m2)[m2].sum()
                                         - exposure(m)[m].sum())),
            "d_exposed_area_mm2": float(
                (exposure(m2)[m2].sum() - exposure(m)[m].sum())
                * (grid.h ** 2) * 1e6),
            "added_sites_mean_openness": (float(open_add.mean())
                                          if len(open_add) else None),
            "added_sites_mean_heat_prior": (float(heat[added].mean())
                                            if added.any() else None),
            "removed_sites_mean_exposure": (
                float(exposure(m)[m & ~m2].mean()) if (m & ~m2).any() else None),
            "coarse_cells_before": int(_block_solid(m, q).sum()),
            "coarse_cells_after": int(_block_solid(m2, q).sum()),
        })
        return tg, reason, info
    k_req = int(1 + (frac ** 2) * 599.0)

    addable = env & ~m & ~fixed & ~gap
    addable &= ndimage.binary_dilation(m, STRUCT6)
    if style == "fin":
        # S1 is a SOLID 2-cell wall: every cell is already on the surface, so
        # "buried material" does not exist.  Take only fully redundant cells
        # (4+ solid neighbours, so the remaining three still connect) and grow
        # 1-cell protrusions -- that is the only relocation that adds area
        # WITHOUT cutting the series path.
        removable = m & ~fixed & (nb >= 4)
        addable &= nb == 1                          # 1-cell protrusion
    elif style == "open":
        # walls touching an identified narrow channel: these are exactly the
        # surfaces that shadow each other
        removable = m & ~fixed & (nb >= 3) & (nb <= 4)
        near_gap = ndimage.binary_dilation(gap, STRUCT6)
        removable &= near_gap
        addable &= nb >= 1
    else:
        removable = m & ~fixed & (nb >= 3) & (nb <= 4)
        addable &= nb >= 1
    # never cut an articulation point: keep one lane intact
    removable &= ~_is_cut_candidate(m, removable)
    if not removable.any() or not addable.any():
        return None, "NO_CANDIDATE", {"style": style, "layer": 0,
                                      "removable": int(removable.sum()),
                                      "addable": int(addable.sum())}
    rem_pts = np.argwhere(removable)
    # remove the LEAST exposed first (it contributes the least radiating area)
    expo = exposure(m)[rem_pts[:, 0], rem_pts[:, 1], rem_pts[:, 2]]
    rem_order = np.argsort(expo + 0.3 * rng.standard_normal(len(expo)))
    add_pts, add_score = _score_sites(m, addable, heat, style=style, rng=rng)
    ok = False
    reason = "NO_CANDIDATE"
    info: dict[str, Any] = {"style": style, "layer": 0}
    rem_sel = add_sel = rem_pts[:0]
    n_retries = 0
    k = int(k_req)
    while k >= 1:
        rem_sel = _spaced_subset_cheb(rem_pts[rem_order], k, rng, sep=2)
        if len(rem_sel) == 0:
            break
        add_sel = _topk_spread(add_pts, add_score, len(rem_sel), rng)
        if len(add_sel) == 0:
            break
        kk = min(len(rem_sel), len(add_sel))
        trial = m.copy()
        for p in rem_sel[:kk]:
            trial[tuple(int(v) for v in p)] = False
        for p in add_sel[:kk]:
            trial[tuple(int(v) for v in p)] = True
        meta = dict(grid.meta)
        meta["topology_safe"] = True
        meta["radiation_sensitive"] = True
        trial_grid = VoxelGrid(np.ascontiguousarray(trial, bool), grid.h,
                               grid.origin, meta)
        ok, reason, info = TS.validate_move(
            grid, trial_grid, allow_topology_change=allow_topology_change,
            dmax=dmax, bridge_thresh=bridge_thresh)
        if ok:
            k = kk
            break
        if reason != "DISCONNECTED":
            break
        # A removal set can still isolate a small island at the ends of the
        # structure; halving the move is cheaper than repairing it (and no
        # repair is ever attempted).
        n_retries += 1
        k = kk // 2
    if not ok:
        info.update({"n_pairs": int(len(rem_sel)), "style": style,
                     "layer": 0, "n_retries": n_retries,
                     "proposal": "radiation_sensitive"})
        return None, reason, info
    info["n_retries"] = n_retries

    # measured geometric effect of the accepted move (no radiation claim)
    m2 = np.asarray(trial, bool)
    expo2 = exposure(m2)
    added = m2 & ~m
    removed = m & ~m2
    faces_before = float(exposure(m)[m].sum())
    faces_after = float(expo2[m2].sum())
    open_add = escape_openness(m, np.argwhere(added), n_steps=10) if added.any() else np.zeros(0)
    info.update({
        "style": style, "layer": 0, "n_pairs": int(k),
        "proposal": "radiation_sensitive",
        "heat_prior_used": bool(heat_field is not None),
        "d_exposed_faces": int(round(faces_after - faces_before)),
        "d_exposed_area_mm2": float((faces_after - faces_before) * (grid.h ** 2) * 1e6),
        "added_sites_mean_openness": float(open_add.mean()) if len(open_add) else None,
        "added_sites_mean_heat_prior": (float(heat[added].mean())
                                        if added.any() else None),
        "removed_sites_mean_exposure": (float(exposure(m)[removed].mean())
                                        if removed.any() else None),
    })
    return (trial_grid if ok else None), reason, info


def _is_cut_candidate(mask: np.ndarray, removable: np.ndarray) -> np.ndarray:
    """Flag cells whose removal alone disconnects the conductor.

    Cheap exact test per candidate is expensive, so this only marks cells with
    fewer than three solid neighbours -- the ones that CAN be articulation
    points on a 2-cell-wide wire.  ``validate_move`` still rejects any proposal
    that actually disconnects, so this is a proposal-quality filter.
    """
    nb = _neighbour_count_of(mask)
    return removable & (nb < 3)


__all__ = ["STYLES", "exposure", "escape_openness",
           "propose_radiation_sensitive"]
