"""Generic, shape-agnostic material moves on a three-dimensional voxel solid.

A move is the only way the real search is allowed to change a design.  There is
no helix, no meander, no target shape and no morphological parameter anywhere
in this module: the only inputs are the current boolean mask, the fixed
electrode pads, the design envelope, and a random seed.  What is produced is a
*local material change* of one of four kinds:

``add``           turn void cells into material (volume grows)
``remove``        turn material into void (volume shrinks)
``swap``          one removal and one addition somewhere else (volume neutral)
``redistribute``  a small connected group moves as a whole; this is what
                  actually re-routes a current path without naming one

Every proposal is checked before it is returned: the electrode pads are
untouched, additions stay inside the design envelope, and the result is one
6-connected body.  ``swap`` and ``redistribute`` additionally preserve the
integer cell count exactly, which is what "discrete equal volume" means on a
lattice.  That count is *not* the official analytic volume: the latter lives
on the 0.1 mm design lattice and is checked by :mod:`design_eval`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
from scipy import ndimage

from .voxel import VoxelGrid

_STRUCT3 = ndimage.generate_binary_structure(3, 1)   # 6-connected


@dataclass
class Move:
    """One accepted-or-rejected proposal, described in human-readable terms."""

    kind: str
    removed: list[tuple[int, int, int]] = field(default_factory=list)
    added: list[tuple[int, int, int]] = field(default_factory=list)
    description: str = ""
    n_cells_before: int = 0
    n_cells_after: int = 0
    n_components_after: int = 0
    volume_neutral: bool = False

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "description": self.description,
            "n_removed": len(self.removed),
            "n_added": len(self.added),
            "removed": [list(v) for v in self.removed],
            "added": [list(v) for v in self.added],
            "n_cells_before": self.n_cells_before,
            "n_cells_after": self.n_cells_after,
            "n_components_after": self.n_components_after,
            "volume_neutral": self.volume_neutral,
        }


def _neighbours(shape: tuple[int, int, int], idx: tuple[int, int, int]) -> Iterator[tuple[int, int, int]]:
    i, j, k = idx
    for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        p = (i + d[0], j + d[1], k + d[2])
        if 0 <= p[0] < shape[0] and 0 <= p[1] < shape[1] and 0 <= p[2] < shape[2]:
            yield p


def _free_and_fixed(grid: VoxelGrid) -> tuple[np.ndarray, np.ndarray]:
    m = np.asarray(grid.mask, bool)
    fixed = np.asarray(grid.meta.get("fixed", np.zeros_like(m)), bool)
    designable = np.asarray(grid.meta.get("designable", np.ones_like(m)), bool)
    # The envelope is the union of the designable set and the existing solid:
    # material that is already present must remain removable even if it was
    # originally outside the nominal designable region (electrode pads).
    envelope = designable | m
    return fixed, envelope


def _connected(mask: np.ndarray) -> tuple[bool, int]:
    lab, n = ndimage.label(mask, structure=_STRUCT3)
    return (n <= 1), int(n)


def _pick(candidates: np.ndarray, rng: np.random.Generator, guidance: np.ndarray | None,
          *, prefer_high: bool) -> tuple[int, int, int]:
    idx = np.argwhere(candidates)
    if guidance is None or idx.shape[0] < 2:
        p = idx[int(rng.integers(idx.shape[0]))]
        return tuple(int(v) for v in p)
    vals = np.asarray(guidance, float)[candidates]
    if not np.all(np.isfinite(vals)):
        vals = np.where(np.isfinite(vals), vals, np.nanmedian(vals)
                        if np.isfinite(vals).any() else 0.0)
    lo, hi = float(vals.min()), float(vals.max())
    w = ((vals - lo) / (hi - lo) if hi > lo else np.ones_like(vals))
    if not prefer_high:
        w = 1.0 - w
    w = np.clip(w, 0.0, None) ** 2 + 0.05
    w = w / w.sum()
    chosen = int(rng.choice(idx.shape[0], p=w))
    return tuple(int(v) for v in idx[chosen])


def _removable(mask: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """Solid cells that may be deleted without touching an electrode pad."""
    return mask & (~fixed)


def _addable(mask: np.ndarray, fixed: np.ndarray, envelope: np.ndarray) -> np.ndarray:
    """Void cells inside the envelope that touch existing material."""
    void = (~mask) & envelope & (~fixed)
    touching = ndimage.binary_dilation(mask, structure=_STRUCT3) & void
    if touching.any():
        return touching
    return void


def _apply(mask: np.ndarray, removals: list[tuple[int, int, int]],
           additions: list[tuple[int, int, int]]) -> np.ndarray:
    out = mask.copy()
    for i, j, k in removals:
        out[i, j, k] = False
    for i, j, k in additions:
        out[i, j, k] = True
    return out


def propose_move(grid: VoxelGrid, rng: np.random.Generator, *, kind: str,
                 guidance: np.ndarray | None = None,
                 group: int = 2) -> Move | None:
    """Propose one legal move of ``kind``; return ``None`` if none was found.

    ``guidance`` is an optional per-cell real-valued field (e.g. isothermal
    Joule density).  When given, removals prefer *low* values and additions
    prefer *high* values, which steers material toward the current-carrying
    region without encoding any particular final shape.  Random ties remain,
    so the search still explores non-axisymmetric configurations.
    """
    kind = str(kind)
    if kind not in ("add", "remove", "swap", "redistribute"):
        raise ValueError(f"unknown move kind {kind!r}")
    mask = np.asarray(grid.mask, bool)
    fixed, envelope = _free_and_fixed(grid)
    n0 = int(mask.sum())
    for _ in range(40):
        if kind == "remove":
            cand = _removable(mask, fixed)
            if not cand.any():
                return None
            rem = [_pick(cand, rng, guidance, prefer_high=False)]
            add: list[tuple[int, int, int]] = []
        elif kind == "add":
            cand = _addable(mask, fixed, envelope)
            if not cand.any():
                return None
            rem = []
            add = [_pick(cand, rng, guidance, prefer_high=True)]
        elif kind == "swap":
            rc = _removable(mask, fixed)
            ac = _addable(mask, fixed, envelope)
            if not rc.any() or not ac.any():
                return None
            rem = [_pick(rc, rng, guidance, prefer_high=False)]
            add = [_pick(ac, rng, guidance, prefer_high=True)]
        else:  # redistribute: move a small connected group along a random axis
            rc = _removable(mask, fixed)
            if not rc.any():
                return None
            seed = _pick(rc, rng, guidance, prefer_high=False)
            # grow a connected group of up to ``group`` cells from the seed
            group_mask = np.zeros_like(mask)
            group_mask[seed] = True
            members = [seed]
            for _g in range(max(0, int(group) - 1)):
                front: list[tuple[int, int, int]] = []
                for p in members:
                    front += [q for q in _neighbours(mask.shape, p)
                              if rc[q] and not group_mask[q]]
                if not front:
                    break
                q = front[int(rng.integers(len(front)))]
                group_mask[q] = True
                members.append(q)
            # choose a translation direction that lands in addable void cells
            axis = int(rng.integers(3))
            sign = int(rng.integers(2)) * 2 - 1
            step = int(rng.integers(1, 3))
            delta = [0, 0, 0]
            delta[axis] = sign * step
            candidates: list[tuple[int, int, int]] = []
            ok = True
            for (i, j, k) in members:
                p = (i + delta[0], j + delta[1], k + delta[2])
                if (not (0 <= p[0] < mask.shape[0] and 0 <= p[1] < mask.shape[1]
                         and 0 <= p[2] < mask.shape[2])):
                    ok = False
                    break
                if not _addable(mask, fixed, envelope)[p]:
                    ok = False
                    break
                candidates.append(p)
            if not ok:
                continue
            rem, add = members, candidates

        if len(rem) != len(add) and kind in ("swap", "redistribute"):
            continue
        trial = _apply(mask, rem, add)
        if np.array_equal(trial, mask):
            continue
        connected, n_comp = _connected(trial)
        if not connected:
            continue
        if int(trial.sum()) == 0:
            continue
        meta = dict(grid.meta)
        meta["last_move"] = kind
        return Move(
            kind=kind, removed=rem, added=add,
            description=(f"{kind}: moved {len(rem)} cell(s) "
                         f"({'one-for-one' if len(rem) == len(add) else 'net change'})"),
            n_cells_before=n0, n_cells_after=int(trial.sum()),
            n_components_after=n_comp,
            volume_neutral=bool(int(trial.sum()) == n0))
    return None


def apply_move(grid: VoxelGrid, move: Move) -> VoxelGrid:
    """Apply a previously validated move, re-checking every invariant."""
    mask = np.asarray(grid.mask, bool)
    fixed = np.asarray(grid.meta.get("fixed", np.zeros_like(mask)), bool)
    out = _apply(mask, move.removed, move.added)
    if np.any(fixed & (~out)):
        raise ValueError("move would remove a fixed electrode cell")
    connected, n_comp = _connected(out)
    if not connected:
        raise ValueError("move would break 6-connectivity")
    if move.volume_neutral and int(out.sum()) != int(mask.sum()):
        raise ValueError("volume-neutral move changed the integer cell count")
    meta = dict(grid.meta)
    meta["last_move"] = move.as_dict()
    return VoxelGrid(out, grid.h, grid.origin, meta)


def jelly_joule_guidance(grid: VoxelGrid, voltage: float = 100.0) -> np.ndarray:
    """Isothermal per-cell Joule field, used as a *screening* guidance map.

    This is a real electric PDE solve (no thermal feedback) and is labelled
    SCREEN_ONLY; it is not an evaluation and never becomes a reward.
    """
    from .electric import solve_electric
    es = solve_electric(grid, float(voltage))
    return np.asarray(es.q_per_cell(), float)


def move_summary(move: Move | None) -> dict:
    return move.as_dict() if move is not None else {"kind": "NONE", "description": "no legal move found"}
