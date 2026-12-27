"""v9 multi-scale topology actions: controlled conductor CROSS-SECTION
thickening that genuinely lowers the current-path resistance.

Why v6/v8 stalled at 240.92 W: ``radiation_sensitive`` proposes equal-volume
swaps that "keep the path length so R does not collapse", and the gap-channel
guard forbids filling the folded channels.  The measured v6-best path is
~31k hops -> R=31.5 Ohm -> P_in=317 W -> T_max=1674 K.  Two real points give
T^4 ~ 6.56e10 * P_in, so T=3000 K needs P_in~1430 W -> R~7 Ohm -> band1~1090
W.  The 3273 K ceiling caps R~5 Ohm (~1480 W, ~6x).

v9 adds an action family that THICKENS the conductor by filling a controlled
fraction of the identified inner gap channels (bringing the two facing walls
of a fold into contact over a solver-cell patch) while removing the same
volume from redundant interior cells.  The move keeps electrode/connectivity/
envelope/equal-volume hard constraints and is validated by the same
``validate_move`` gate with ``allow_topology_change=True``.  Rejections stay
rejections -- never repaired.  The real 100 V solve decides the reward.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from ..official3d.voxel import VoxelGrid, _neighbour_count_of
from . import topology_actions as TS

STRUCT6 = ndimage.generate_binary_structure(3, 1)
STYLES = ("thicken", "widen", "open")


def _block_counts(mask: np.ndarray, q: int) -> np.ndarray:
    nx, ny, nz = mask.shape
    return np.asarray(mask, np.int32).reshape(
        nx // q, q, ny // q, q, nz // q, q).sum(axis=(1, 3, 5))


def _benefit_field(mask: np.ndarray, gap: np.ndarray, fixed: np.ndarray,
                   q: int, style: str) -> np.ndarray:
    """Score each solver-cell block for how much it shortens the current path
    if filled (thicken/widen) or how little it is missed if removed."""
    cnt = _block_counts(mask, q)
    nb = _neighbour_count_of(mask)
    sh = (mask.shape[0] // q, q, mask.shape[1] // q, q, mask.shape[2] // q, q)
    gap_b = gap.reshape(sh).any(axis=(1, 3, 5)) if q > 1 else gap
    solid_b = cnt > 0
    if style in ("thicken", "widen"):
        # a void block inside an identified fold gets high score when it has
        # solid on BOTH sides along one axis -- filling it welds the walls.
        score = np.zeros(solid_b.shape, float)
        for ax in range(3):
            s0, s1, sc = [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3
            s0[ax], s1[ax], sc[ax] = slice(0, -2), slice(2, None), slice(1, -1)
            both = solid_b[tuple(s0)] & solid_b[tuple(s1)] & ~solid_b[tuple(sc)]
            pad = np.zeros_like(score); pad[tuple(sc)] = both
            score += pad.astype(float)
        score = score * gap_b.astype(float) + 0.5 * gap_b
        score[solid_b] = -1.0                       # only fill void blocks
        return score
    # open: remove high-exposure redundant solid blocks
    expo = (6 - nb).astype(float)
    return expo.reshape(sh).mean(axis=(1, 3, 5)) if q > 1 else expo


def propose_v9(grid: VoxelGrid, action: np.ndarray, rng: np.random.Generator,
               *, dmax: int = 4, bridge_thresh: int = 8, solve_k: int = 2,
               allow_topology_change: bool = True,
               q_span: tuple[int, int] = (2, 4),
               edit_voxel_cells: int | None = None) -> tuple:
    """Propose a move, optionally using one fixed edit lattice for both signs."""
    a = np.clip(np.asarray(action, float).ravel(), -1, 1)
    if a.size < 12:
        a = np.concatenate([a, np.zeros(12 - a.size)])
    m = np.asarray(grid.mask, bool)
    fixed = np.asarray(grid.meta.get("fixed", np.zeros_like(m)), bool)
    env = np.asarray(grid.meta.get("designable", np.ones_like(m)), bool) | m
    gap = TS.gap_channel(m, dmax=dmax)
    nb = _neighbour_count_of(m)

    style = STYLES[min(int(np.clip(0.5 * (a[0] + 1), 0, 0.999) * 3), 2)]
    frac = (float(a[3]) + 1.0) / 2.0

    # multi-scale: q = 2..4 solver-design cells; larger q = coarser weld
    qmin, qmax = int(q_span[0]), int(q_span[1])
    q = qmin + int(frac * (qmax - qmin) + 0.5)
    if edit_voxel_cells is None:
        if any(size % q for size in m.shape):
            q = qmin
    else:
        q = edit_voxel_cells
        if q not in (1, 2) or any(size % q for size in m.shape):
            raise ValueError("edit_voxel_cells must be 1 or 2 and tile the design lattice")
    sh = (m.shape[0] // q, q, m.shape[1] // q, q, m.shape[2] // q, q)
    cnt = _block_counts(m, q)
    solid_b = cnt > 0
    full_b = cnt == q ** 3
    fix_b = fixed.reshape(sh).any(axis=(1, 3, 5))
    env_b = env.reshape(sh).all(axis=(1, 3, 5))
    score = _benefit_field(m, gap, fixed, q, style)
    score[fix_b] = -np.inf

    # Moves are deliberately incremental: the v6-best conductor is a 2-cell
    # series serpentine, so large equal-volume swaps disconnect it.  Small
    # block welds (a handful of q^3 cells) are individually legal; a long RL
    # trajectory accumulates many of them.  Cap at ~24 blocks so the gate
    # (which protects connectivity) accepts a useful fraction.
    k_max = int(1 + (frac ** 2) * 24.0)
    info: dict[str, Any] = {"style": style, "layer": 0, "solve_k": q,
                            "proposal": "v9_multiscale"}
    if edit_voxel_cells is not None:
        # Use the existing 0.2 mm block schedule as a shared material-volume
        # cap. A 0.1 mm run may spend it across eight times as many sites.
        volume_cap_cells = k_max * 2 ** 3
        k_max = volume_cap_cells // q ** 3
        info.update(edit_voxel_cells=q, edit_voxel_mm=q * grid.h * 1e3,
                    volume_cap_design_cells=volume_cap_cells)
    if style in ("thicken", "widen"):
        cand = np.argwhere(np.isfinite(score) & (score > 0) & env_b & ~solid_b)
        if not len(cand):
            return None, "NO_CANDIDATE", {**info, "reason": "no void fold block"}
        vals = score[cand[:, 0], cand[:, 1], cand[:, 2]]
        order = np.argsort(-vals + 0.2 * rng.standard_normal(len(vals)))
        k = min(k_max, len(cand))
        add_sel = cand[order[:k]]
        # remove equal volume from redundant FULL solid blocks far from pad
        rem_cand = np.argwhere(full_b & ~fix_b)
        if not len(rem_cand):
            return None, "NO_CANDIDATE", {**info, "reason": "no removable block"}
        nb_b = _neighbour_count_of(solid_b)
        rem_cand = rem_cand[nb_b[rem_cand[:, 0], rem_cand[:, 1], rem_cand[:, 2]] >= 3]
        if not len(rem_cand):
            return None, "NO_CANDIDATE", {**info, "reason": "no redundant block"}
        rvals = rng.random(len(rem_cand))
        rem_sel = rem_cand[np.argsort(-rvals)[:len(add_sel)]]
        if edit_voxel_cells is not None:
            # Reserve the same number of whole blocks for removal as for
            # addition. Prefer internal donors in both study arms.
            add_sel = add_sel[:len(rem_sel)]
            depth = ndimage.distance_transform_edt(m)
            depth_b = depth.reshape(sh).mean(axis=(1, 3, 5))
            donor_depth = depth_b[tuple(rem_cand.T)]
            rem_sel = rem_cand[np.argsort(-donor_depth + 0.3 * (rvals - 0.5))[:len(add_sel)]]
    else:  # open: remove exposed solid, add to inner gap-adjacent void
        rem_cand = np.argwhere(full_b & ~fix_b & (score > 0))
        add_cand = np.argwhere(env_b & ~solid_b & gap.reshape(sh).any(axis=(1, 3, 5)))
        if not len(rem_cand) or not len(add_cand):
            return None, "NO_CANDIDATE", info
        k = min(k_max, len(rem_cand), len(add_cand))
        rem_sel = rem_cand[rng.choice(len(rem_cand), k, replace=False)]
        add_sel = add_cand[rng.choice(len(add_cand), k, replace=False)]

    trial = m.copy()
    if style in ("thicken", "widen") and edit_voxel_cells is None:
        # Add first (weld the fold walls), THEN remove an equal number of
        # cells from the INTERIOR of the now-thicker conductor (the region
        # with the largest distance-to-void).  Removing interior cells of a
        # thick wall cannot disconnect it, unlike removing from a 2-cell
        # serpentine lane.  Order matters: add-then-remove keeps connectivity.
        n_add = 0
        for b, c, d in add_sel:
            sl = (slice(b * q, (b + 1) * q), slice(c * q, (c + 1) * q),
                  slice(d * q, (d + 1) * q))
            new = (~trial[sl]).sum()
            trial[sl] = True
            n_add += int(new)
        # distance-to-void inside current metal; remove from deepest interior
        dist = ndimage.distance_transform_edt(trial)
        dist[~trial] = -1
        dist[fixed] = -1
        cand = np.argwhere((trial & ~fixed) & (dist >= 2))
        if len(cand) < n_add:
            cand = np.argwhere(trial & ~fixed)
        if len(cand) < n_add:
            return None, "NO_CANDIDATE", {**info, "reason": "not enough removable"}
        dv = dist[cand[:, 0], cand[:, 1], cand[:, 2]]
        order = np.argsort(-dv + 0.3 * rng.standard_normal(len(dv)))
        drop = cand[order[:n_add]]
        trial[drop[:, 0], drop[:, 1], drop[:, 2]] = False
    else:
        for b, c, d in rem_sel:
            trial[b * q:(b + 1) * q, c * q:(c + 1) * q, d * q:(d + 1) * q] = False
        for b, c, d in add_sel:
            trial[b * q:(b + 1) * q, c * q:(c + 1) * q, d * q:(d + 1) * q] = True
    meta = dict(grid.meta)
    meta["topology_safe"] = True
    meta["v9_action"] = True
    tg = VoxelGrid(np.ascontiguousarray(trial, bool), grid.h, grid.origin, meta)
    ok, reason, vinfo = TS.validate_move(
        grid, tg, allow_topology_change=allow_topology_change,
        dmax=dmax, bridge_thresh=bridge_thresh)
    vinfo.update(info)
    if not ok:
        return None, reason, vinfo
    vinfo.update({"n_pairs": int(min(len(rem_sel), len(add_sel))),
                  "n_blocks_added": int(len(add_sel)),
                  "n_blocks_removed": int(len(rem_sel))})
    return tg, reason, vinfo


__all__ = ["STYLES", "propose_v9"]
