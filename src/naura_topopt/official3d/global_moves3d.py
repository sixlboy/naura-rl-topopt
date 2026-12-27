"""Global, shape-agnostic three-dimensional topology moves.

Phase-9s local moves touch at most four cells (0.167 % of the billet) per
accepted action, so a short search can never turn the initial 80-parallel-
column billet into a single long conducting path.  This module adds *atomic
global* moves: each proposal relocates tens-to-hundreds of cells in one legal
step, while keeping the fixed electrode pads, exact integer cell count and one
6-connected body.

There is no helix / meander / serpentine target anywhere in the default
generator.  Rule-shaped curves exist ``only`` behind the explicit
``curve_kind=..._test`` switches, used to test what the action space *can*
express; they are never a search objective and never a default.

Shortcuts are measured, not hidden: :func:`shortcut_metrics` reports the
minimum number of parallel z-layer channels before and after each move.  A
move that increases that number creates an unintended parallel bypass and is
flagged ``SHORTCUT_INTRODUCED``.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from scipy import ndimage

from . import electric as EL
from . import voxel as VX
from .spec import OfficialSpec, default_spec

_STRUCT3 = ndimage.generate_binary_structure(3, 1)


# ---------------------------------------------------------------------------
@dataclass
class GlobalMove:
    """One atomic global proposal, with every invariant recorded."""

    kind: str
    removed: list[tuple[int, int, int]] = field(default_factory=list)
    added: list[tuple[int, int, int]] = field(default_factory=list)
    description: str = ""
    action_params: dict = field(default_factory=dict)
    n_cells_before: int = 0
    n_cells_after: int = 0
    n_components_after: int = 0
    volume_neutral: bool = False
    shortcut_flag: str = "UNCHANGED"          # SHORTCUT_INTRODUCED / REDUCED / UNCHANGED
    parallel_before: int | None = None
    parallel_after: int | None = None
    repair: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "description": self.description,
            "action_params": self.action_params,
            "n_removed": len(self.removed),
            "n_added": len(self.added),
            "removed": [list(v) for v in self.removed],
            "added": [list(v) for v in self.added],
            "n_cells_before": self.n_cells_before,
            "n_cells_after": self.n_cells_after,
            "n_components_after": self.n_components_after,
            "volume_neutral": self.volume_neutral,
            "shortcut_flag": self.shortcut_flag,
            "parallel_before": self.parallel_before,
            "parallel_after": self.parallel_after,
            "repair": self.repair,
        }


def _free_and_fixed(grid: VX.VoxelGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = np.asarray(grid.mask, bool)
    fixed = np.asarray(grid.meta.get("fixed", np.zeros_like(m)), bool)
    designable = np.asarray(grid.meta.get("designable", np.ones_like(m)), bool)
    return m, fixed, (designable | m)


def _label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    return ndimage.label(np.asarray(mask, bool), structure=_STRUCT3)


def _neighbours(shape: tuple[int, int, int], idx: tuple[int, int, int]) -> Iterable[tuple[int, int, int]]:
    i, j, k = idx
    for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                       (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        p = (i + di, j + dj, k + dk)
        if 0 <= p[0] < shape[0] and 0 <= p[1] < shape[1] and 0 <= p[2] < shape[2]:
            yield p


def _grow_blob(candidates: np.ndarray, seed: tuple[int, int, int], n: int,
               rng: np.random.Generator) -> list[tuple[int, int, int]]:
    """Grow a 6-connected blob of at most ``n`` cells on ``candidates``."""
    pool = np.asarray(candidates, bool)
    picked = [seed]
    seen = np.zeros_like(pool)
    seen[seed] = True
    target = max(1, int(n))
    while len(picked) < target:
        front: list[tuple[int, int, int]] = []
        for p in picked:
            front.extend(q for q in _neighbours(pool.shape, p) if pool[q] and not seen[q])
        if not front:
            break
        q = front[int(rng.integers(len(front)))]
        seen[q] = True
        picked.append(q)
    return picked


def _pick_weighted(candidates: np.ndarray, rng: np.random.Generator,
                   guidance: np.ndarray | None, *, prefer_high: bool) -> tuple[int, int, int]:
    idx = np.argwhere(candidates)
    if idx.shape[0] == 0:
        raise ValueError("empty candidate set")
    if guidance is None or idx.shape[0] < 2:
        return tuple(int(v) for v in idx[int(rng.integers(idx.shape[0]))])
    vals = np.asarray(guidance, float)[candidates]
    vals = np.where(np.isfinite(vals), vals, 0.0)
    lo, hi = float(vals.min()), float(vals.max())
    w = (vals - lo) / (hi - lo) if hi > lo else np.ones_like(vals)
    if not prefer_high:
        w = 1.0 - w
    w = np.clip(w, 0.0, None) ** 2 + 0.05
    w = w / w.sum()
    return tuple(int(v) for v in idx[int(rng.choice(idx.shape[0], p=w))])


def _apply(mask: np.ndarray, removed: Iterable[tuple[int, int, int]],
           added: Iterable[tuple[int, int, int]]) -> np.ndarray:
    out = np.asarray(mask, bool).copy()
    for i, j, k in removed:
        out[i, j, k] = False
    for i, j, k in added:
        out[i, j, k] = True
    return out


def _legal(trial: np.ndarray, fixed: np.ndarray, *, target_cells: int) -> bool:
    if np.any(fixed & ~trial):
        return False
    if int(trial.sum()) != int(target_cells):
        return False
    labs, n = _label(trial)
    return n <= 1 and int(trial.sum()) > 0


def shortcut_metrics(grid: VX.VoxelGrid, voltage: float = 100.0) -> dict:
    """Exact independent parallel-channel count + real isothermal resistance."""
    ov = EL.layer_overlaps(grid)
    es = EL.solve_electric(grid, float(voltage))
    return {
        "min_parallel_channels": int(ov.min()),
        "median_parallel_channels": float(np.median(ov)),
        "R_cold_Ohm": float(es.resistance_Ohm),
        "three_d_excess": float(es.three_d_excess),
        "basis": "SCREEN_ONLY isothermal electric PDE; never an official verdict",
    }


def _finalise(grid: VX.VoxelGrid, kind: str, removed: list[tuple[int, int, int]],
              added: list[tuple[int, int, int]], *, description: str,
              params: dict, before_metrics: dict | None = None,
              repair: dict | None = None,
              voltage: float = 100.0) -> GlobalMove | None:
    m, fixed, _ = _free_and_fixed(grid)
    trial = _apply(m, removed, added)
    if not _legal(trial, fixed, target_cells=int(m.sum())):
        return None
    if np.array_equal(trial, m):
        return None
    labs, n = _label(trial)
    meta = dict(grid.meta)
    meta["last_global_move"] = kind
    out_grid = VX.VoxelGrid(trial, grid.h, grid.origin, meta)
    am = shortcut_metrics(out_grid, voltage)
    bm = before_metrics or shortcut_metrics(grid, voltage)
    if am["min_parallel_channels"] > bm["min_parallel_channels"]:
        flag = "SHORTCUT_INTRODUCED"
    elif am["min_parallel_channels"] < bm["min_parallel_channels"]:
        flag = "SHORTCUT_REDUCED"
    else:
        flag = "UNCHANGED"
    return GlobalMove(
        kind=kind, removed=removed, added=added, description=description,
        action_params=params, n_cells_before=int(m.sum()),
        n_cells_after=int(trial.sum()), n_components_after=int(n),
        volume_neutral=bool(trial.sum() == m.sum()), shortcut_flag=flag,
        parallel_before=bm["min_parallel_channels"],
        parallel_after=am["min_parallel_channels"],
        repair=repair or {})


# ---------------------------------------------------------------------------
# atomic global moves.  Each returns ONE legal GlobalMove or None.
# ---------------------------------------------------------------------------
def region_redistribute(grid: VX.VoxelGrid, rng: np.random.Generator, *,
                        n_cells: int | None = None,
                        guidance: np.ndarray | None = None,
                        voltage: float = 100.0,
                        attempts: int = 40) -> GlobalMove | None:
    """Move a large connected region to a distant connected void region.

    ``n_cells`` is the *only* scale knob and may be any fraction of the
    billet; no shape of either region is prescribed.
    """
    m, fixed, env = _free_and_fixed(grid)
    n_target = int(m.sum())
    if n_cells is None:
        # ~2-5 % of the billet: large enough to re-route a current path,
        # small enough that the connected annulus can accept the destination.
        n_cells = int(rng.integers(max(8, n_target // 48),
                                   max(9, n_target // 20 + 1)))
    n_cells = int(np.clip(n_cells, 2, n_target // 2))
    before = shortcut_metrics(grid, voltage)
    for _ in range(attempts):
        removable = m & ~fixed
        seed = _pick_weighted(removable, rng, guidance, prefer_high=False)
        rem = _grow_blob(removable, seed, n_cells, rng)
        rem_set = set(rem)
        # after removing the source, where can the same-size destination go?
        trial_mid = m.copy()
        for p in rem:
            trial_mid[p] = False
        touching = ndimage.binary_dilation(trial_mid, structure=_STRUCT3)
        # the seed must touch the remaining solid, but the blob may extend
        # deeper into the envelope -- restricting growth to the contact shell
        # makes large relocations impossible on a thin annulus.
        dest_cand = (~trial_mid) & env & ~fixed & touching
        if int(dest_cand.sum()) == 0:
            continue
        dest_pool = (~trial_mid) & env & ~fixed
        seed2 = _pick_weighted(dest_cand, rng, guidance, prefer_high=True)
        add = _grow_blob(dest_pool, seed2, n_cells, rng)
        if len(add) != len(rem) or set(add) & rem_set:
            continue
        # avoid a trivial back-and-forth translation
        c0 = np.mean(np.asarray(rem, float), axis=0)
        c1 = np.mean(np.asarray(add, float), axis=0)
        if np.linalg.norm(c0 - c1) < 1.5:
            continue
        trial = _apply(m, rem, add)
        if not _legal(trial, fixed, target_cells=n_target):
            continue
        mv = _finalise(
            grid, "region_redistribute", rem, add,
            description=(f"region_redistribute: {len(rem)} cells "
                         f"({len(rem) / n_target * 100:.1f}% of solid) moved "
                         f"to a new connected domain"),
            params={"n_cells": n_cells, "source_seed": list(seed),
                    "destination_seed": list(seed2),
                    "centroid_shift_cells": float(np.linalg.norm(c1 - c0))},
            before_metrics=before, voltage=voltage)
        if mv is not None:
            return mv
    return None


def path_extend(grid: VX.VoxelGrid, rng: np.random.Generator, *,
                length: int | None = None,
                guidance: np.ndarray | None = None,
                voltage: float = 100.0,
                attempts: int = 24) -> GlobalMove | None:
    """Extend a connected conducting filament and pay for it elsewhere.

    The direction is a persistent 3-D random walk; no target shape is encoded.
    """
    m, fixed, env = _free_and_fixed(grid)
    n_target = int(m.sum())
    length = int(length or rng.integers(max(6, n_target // 20),
                                        max(7, n_target // 8 + 1)))
    before = shortcut_metrics(grid, voltage)
    for _ in range(attempts):
        seeds = np.argwhere(m & ~fixed)
        if seeds.shape[0] == 0:
            return None
        seed = tuple(int(v) for v in seeds[int(rng.integers(seeds.shape[0]))])
        path = [seed]
        cur = seed
        direction = rng.normal(size=3)
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        for _step in range(length - 1):
            direction = direction * 0.75 + rng.normal(size=3) * 0.25
            direction /= max(np.linalg.norm(direction), 1e-12)
            q = tuple(int(round(cur[d] + direction[d])) for d in range(3))
            opts = [p for p in _neighbours(grid.shape, cur)
                    if (not m[p]) and env[p] and (not fixed[p]) and p not in path]
            if not opts:
                break
            # prefer the option closest to the persistent direction
            opts.sort(key=lambda p: -float(
                np.dot(np.asarray(p, float) - np.asarray(cur, float), direction)))
            q = opts[int(rng.integers(min(2, len(opts))))]
            path.append(q)
            cur = q
        add = path[1:]
        if not add:
            continue
        removable = m & ~fixed
        rem = _grow_blob(removable,
                         _pick_weighted(removable, rng, guidance, prefer_high=False),
                         len(add), rng)
        if len(rem) != len(add):
            continue
        mv = _finalise(
            grid, "path_extend", rem, add,
            description=(f"path_extend: grew a {len(add)}-cell 3-D filament "
                         f"and removed {len(rem)} cells elsewhere"),
            params={"length": length, "seed": list(seed),
                    "endpoint": list(add[-1]),
                    "straightness": float(np.linalg.norm(
                        np.asarray(add[-1], float) - np.asarray(seed, float))
                        / max(len(add), 1))},
            before_metrics=before, voltage=voltage)
        if mv is not None:
            return mv
    return None


def _rule_curve(grid: VX.VoxelGrid, kind: str, rng: np.random.Generator,
                *, turns: int = 3) -> list[tuple[int, int, int]]:
    """Shape examples for representation tests only -- never a default move."""
    nx, ny, nz = grid.shape
    cz = np.linspace(2, nz - 3, max(turns * 8, 16))
    # rule curves are placed in the *void annulus* of the D8 envelope so they
    # can actually be expressed as added material; a curve inside the solid
    # would be a no-op, which tests nothing.
    radius = min(nx, ny) * 0.38
    phase = float(rng.uniform(0, 2 * math.pi))
    if kind == "helix_test":
        ang = np.linspace(phase, phase + 2 * math.pi * turns, cz.size)
        x = (nx - 1) / 2 + radius * np.cos(ang)
        y = (ny - 1) / 2 + radius * np.sin(ang)
    else:  # serpentine_test
        # sawtooth expressed locally (numpy has no np.sawtooth)
        phase_t = np.linspace(phase, phase + turns, cz.size)
        saw = 2.0 * (phase_t - np.floor(phase_t + 0.5))
        x = (nx - 1) / 2 + radius * saw
        y = np.full_like(cz, (ny - 1) / 2)
    pts: list[tuple[int, int, int]] = []
    for xx, yy, zz in zip(x, y, cz):
        p = (int(np.clip(round(xx), 0, nx - 1)),
             int(np.clip(round(yy), 0, ny - 1)),
             int(np.clip(round(zz), 0, nz - 1)))
        if p not in pts:
            pts.append(p)
    return pts


def curve_reroute(grid: VX.VoxelGrid, rng: np.random.Generator, *,
                  curve_kind: str = "random",
                  guidance: np.ndarray | None = None,
                  voltage: float = 100.0,
                  attempts: int = 16) -> GlobalMove | None:
    """Reroute material onto a smooth 3-D curve (default: random control points).

    ``curve_kind`` may be ``random`` (default, no prescribed shape) or the
    explicitly suffixed ``helix_test`` / ``serpentine_test``, whose only purpose
    is to prove the action space can express such curves.  They are not targets.
    """
    m, fixed, env = _free_and_fixed(grid)
    n_target = int(m.sum())
    before = shortcut_metrics(grid, voltage)
    for _ in range(attempts):
        if curve_kind.endswith("_test"):
            pts = _rule_curve(grid, curve_kind, rng)
        else:
            a = tuple(int(v) for v in np.argwhere(m & ~fixed)[
                int(rng.integers((m & ~fixed).sum()))])
            b = tuple(int(v) for v in np.argwhere(m & ~fixed)[
                int(rng.integers((m & ~fixed).sum()))])
            pts = _random_curve(a, b, grid.shape, env, rng)
        tube: set[tuple[int, int, int]] = set()
        for p in pts:
            for q in _neighbours(grid.shape, p):
                if env[q] and not fixed[q]:
                    tube.add(q)
        add = [q for q in tube if not m[q]]
        if not add or len(add) > n_target // 2:
            continue
        # keep only curve cells that actually connect to the existing body;
        # detached fragments would be illegal islands and test nothing
        combined = m.copy()
        for q in add:
            combined[q] = True
        labs, _n = _label(combined)
        anchor_lab = int(labs[tuple(
            int(v) for v in np.argwhere(m)[0])])
        add = [q for q in add if int(labs[q]) == anchor_lab]
        if not add:
            continue
        rem = _grow_blob(m & ~fixed,
                         _pick_weighted(m & ~fixed, rng, guidance,
                                        prefer_high=False),
                         len(add), rng)
        if len(rem) != len(add):
            continue
        mv = _finalise(
            grid, "curve_reroute", rem, add,
            description=(f"curve_reroute[{curve_kind}]: {len(add)} cells "
                         f"placed on a smooth 3-D curve"),
            params={"curve_kind": curve_kind, "control_points": len(pts),
                    "n_cells_on_curve": len(add),
                    "note": ("rule-shaped curves are representation tests only; "
                             "never a search target")},
            before_metrics=before, voltage=voltage)
        if mv is not None:
            return mv
    return None


def _random_curve(a: tuple[int, int, int], b: tuple[int, int, int],
                  shape: tuple[int, int, int], env: np.ndarray,
                  rng: np.random.Generator, *, samples: int = 24
                  ) -> list[tuple[int, int, int]]:
    """A random smooth 3-D path with two random control points."""
    aa, bb = np.asarray(a, float), np.asarray(b, float)
    c1 = aa + (bb - aa) * 0.33 + rng.normal(size=3) * min(shape) * 0.18
    c2 = aa + (bb - aa) * 0.66 + rng.normal(size=3) * min(shape) * 0.18
    t = np.linspace(0.0, 1.0, samples)
    out: list[tuple[int, int, int]] = []
    for s in t:
        p = ((1 - s) ** 3 * aa + 3 * (1 - s) ** 2 * s * c1 +
             3 * (1 - s) * s ** 2 * c2 + s ** 3 * bb)
        q = tuple(int(np.clip(round(p[d]), 0, shape[d] - 1)) for d in range(3))
        if env[q] and q not in out:
            out.append(q)
    return out


def cross_section_change(grid: VX.VoxelGrid, rng: np.random.Generator, *,
                         guidance: np.ndarray | None = None,
                         voltage: float = 100.0,
                         attempts: int = 20) -> GlobalMove | None:
    """Change local conducting area: thin one band, thicken another."""
    m, fixed, env = _free_and_fixed(grid)
    n_target = int(m.sum())
    before = shortcut_metrics(grid, voltage)
    for _ in range(attempts):
        z0 = int(rng.integers(2, grid.shape[2] - 2))
        center = (int(rng.integers(2, grid.shape[0] - 2)),
                  int(rng.integers(2, grid.shape[1] - 2)))
        radius = int(rng.integers(1, 3))
        rem: list[tuple[int, int, int]] = []
        for i in range(max(0, center[0] - radius), min(grid.shape[0], center[0] + radius + 1)):
            for j in range(max(0, center[1] - radius), min(grid.shape[1], center[1] + radius + 1)):
                p = (i, j, z0)
                if m[p] and not fixed[p]:
                    rem.append(p)
        if not rem:
            continue
        z1 = int(rng.integers(2, grid.shape[2] - 2))
        # The solid is a full cylinder: the same (x, y) column is material at
        # every z, so a pure z-shift can never land in void.  Move the patch
        # LATERALLY into the envelope annulus (or any connected void region),
        # which is what "change local conducting area" actually means.
        void = (~m) & env & ~fixed
        if not void.any():
            continue
        seed_dest = _pick_weighted(void, rng, guidance, prefer_high=False)
        add: list[tuple[int, int, int]] = []
        for p in rem:
            q = (seed_dest[0] + (p[0] - center[0]),
                 seed_dest[1] + (p[1] - center[1]), z1 + (p[2] - z0))
            if not (0 <= q[0] < grid.shape[0] and 0 <= q[1] < grid.shape[1]
                    and 0 <= q[2] < grid.shape[2]):
                q = (seed_dest[0], seed_dest[1], z1)
            if env[q] and not fixed[q] and not m[q] and q not in add:
                add.append(q)
        if len(add) != len(rem):
            continue
        mv = _finalise(
            grid, "cross_section_change", rem, add,
            description=(f"cross_section_change: thinned a {len(rem)}-cell "
                         f"patch at z={z0}, thickened z={z1}"),
            params={"z_thin": z0, "z_thicken": z1, "radius_cells": radius,
                    "center": list(center)},
            before_metrics=before, voltage=voltage)
        if mv is not None:
            return mv
    return None


def multiscale_update(grid: VX.VoxelGrid, rng: np.random.Generator, *,
                      guidance: np.ndarray | None = None,
                      voltage: float = 100.0) -> GlobalMove | None:
    """One atomic action that combines a coarse relocation and a fine detail."""
    coarse = region_redistribute(grid, rng, guidance=guidance,
                                 voltage=voltage, attempts=12)
    if coarse is None:
        return None
    from . import moves3d as MV
    g1 = apply_global(grid, coarse)
    fine = MV.propose_move(g1, rng, kind="swap", guidance=guidance)
    if fine is None:
        return coarse
    combined = coarse
    combined.removed = list(coarse.removed) + list(fine.removed)
    combined.added = list(coarse.added) + list(fine.added)
    combined.kind = "multiscale_update"
    combined.description = (coarse.description + " + one-cell swap")
    combined.action_params = {"coarse": coarse.as_dict()["action_params"],
                              "fine": fine.as_dict()}
    combined.n_cells_before = coarse.n_cells_before
    combined.n_cells_after = coarse.n_cells_after
    combined.volume_neutral = True
    # re-validate the combined move from the ORIGINAL grid
    rem = combined.removed
    add = combined.added
    if len(rem) != len(add):
        return coarse
    m2, fixed, _ = _free_and_fixed(grid)
    trial = _apply(m2, rem, add)
    if not _legal(trial, fixed, target_cells=int(m2.sum())):
        return coarse
    check = _finalise(grid, "multiscale_update", rem, add,
                      description=combined.description,
                      params=combined.action_params,
                      before_metrics=shortcut_metrics(grid, voltage),
                      voltage=voltage)
    return check or coarse


# ---------------------------------------------------------------------------
# implicit material field -> exact, connected voxel structure
# ---------------------------------------------------------------------------
def _bridge_path(mask: np.ndarray, start: tuple[int, int, int],
                 end: tuple[int, int, int], cost: np.ndarray
                 ) -> list[tuple[int, int, int]]:
    """Dijkstra through void cells; returns cells to turn ON (excluding ends)."""
    dist = {start: 0.0}
    prev: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    pq = [(0.0, start)]
    while pq:
        d, p = heapq.heappop(pq)
        if d > dist.get(p, math.inf) + 1e-12:
            continue
        if p == end:
            break
        for q in _neighbours(mask.shape, p):
            step = 0.0 if mask[q] else max(float(cost[q]), 1e-3)
            nd = d + step
            if nd < dist.get(q, math.inf) - 1e-12:
                dist[q] = nd
                prev[q] = p
                heapq.heappush(pq, (nd, q))
    if end not in prev:
        return []
    path = [end]
    while path[-1] != start:
        path.append(prev[path[-1]])
    path.reverse()
    return [p for p in path[1:-1] if not mask[p]]


def implicit_field_update(grid: VX.VoxelGrid, field: np.ndarray,
                          rng: np.random.Generator | None = None, *,
                          target_cells: int | None = None,
                          voltage: float = 100.0,
                          max_repair: int = 6) -> GlobalMove | None:
    """Threshold a real 3-D scalar field into an exact, connected structure.

    ``field`` is owned by the caller (an RBF field, a local basis field, an
    implicit-network output, ...).  This function does not invent material: it
    only thresholds, projects onto the integer volume, and repairs electrode
    contact / connectivity.  Every repair is recorded in ``GlobalMove.repair``.

    Repair is atomic: bridge cells that are turned on are paid for by removing
    the same number of low-field cells, so the final cell count is unchanged.
    """
    m, fixed, env = _free_and_fixed(grid)
    target = int(target_cells if target_cells is not None else m.sum())
    f = np.asarray(field, float)
    if f.shape != m.shape or not np.all(np.isfinite(f)):
        return None
    before = shortcut_metrics(grid, voltage)
    cand = env & ~fixed
    need = target - int(fixed.sum())
    if need < 0 or need > int(cand.sum()):
        return None
    flat = np.where(cand, f, -np.inf).ravel()
    if need == 0:
        trial = fixed.copy()
    else:
        cut = float(np.partition(flat, flat.size - need)[flat.size - need])
        trial = fixed | (np.asarray(field, float) >= cut)
        trial = trial & env
        # exact correction if ties overshot
        while int(trial.sum()) > target:
            extra = np.argwhere(trial & ~fixed & (f <= cut))
            if extra.size == 0:
                extra = np.argwhere(trial & ~fixed)
            if extra.size == 0:
                return None
            p = extra[0]
            trial[p[0], p[1], p[2]] = False
        while int(trial.sum()) < target:
            extra = np.argwhere((~trial) & cand)
            if extra.size == 0:
                return None
            order = np.argsort(-f[extra[:, 0], extra[:, 1], extra[:, 2]])
            p = extra[order[0]]
            trial[p[0], p[1], p[2]] = True
    repair_log: list[dict] = []
    cost = 1.0 - (f - float(f[cand].min())) / max(
        float(f[cand].max()) - float(f[cand].min()), 1e-12)
    cost = np.where(cand, cost, 1.0)
    pads = np.argwhere(fixed & trial)
    if pads.shape[0] == 0:
        return None
    anchor = tuple(int(v) for v in pads[0])
    for _ in range(max_repair):
        labs, n = _label(trial)
        if n <= 1:
            # one component: verify both z faces are contacted
            if (trial[:, :, 0] & fixed[:, :, 0]).any() and (
                    trial[:, :, -1] & fixed[:, :, -1]).any():
                break
        # find the component containing the anchor and connect the others
        lab_anchor = labs[anchor]
        others = np.argwhere((labs > 0) & (labs != lab_anchor))
        if others.size:
            # keep the largest component, remove islands and spend the same
            # cells on bridge material next to the kept body
            sizes = np.bincount(labs.ravel())
            sizes[0] = 0
            keep = int(np.argmax(sizes))
            island = (labs > 0) & (labs != keep)
            n_island = int(island.sum())
            trial[island] = False
            # add back next to the kept body, preferring high field
            free = (~trial) & env & ~fixed & ndimage.binary_dilation(
                trial, structure=_STRUCT3)
            if int(free.sum()) < n_island:
                return None
            ids = np.argwhere(free)
            order = np.argsort(-f[ids[:, 0], ids[:, 1], ids[:, 2]])[:n_island]
            for idx in ids[order]:
                trial[tuple(int(v) for v in idx)] = True
            repair_log.append({"op": "merge_islands", "cells": n_island})
            continue
        # single body but one pad uncontacted: bridge to it
        padB = np.argwhere(fixed[:, :, -1])
        if padB.shape[0] == 0:
            return None
        target_pad = tuple(int(v) for v in padB[0])
        bridge = _bridge_path(trial, anchor, target_pad, cost)
        if not bridge:
            return None
        bridge_set = set(bridge)
        for p in bridge:
            trial[p] = True
        # pay for the bridge elsewhere -- never remove the bridge itself
        spend = np.asarray([p for p in np.argwhere(trial & ~fixed)
                            if tuple(int(v) for v in p) not in bridge_set],
                           dtype=int).reshape(-1, 3)
        if spend.shape[0] < len(bridge):
            return None
        order = np.argsort(f[spend[:, 0], spend[:, 1], spend[:, 2]])[:len(bridge)]
        for idx in spend[order]:
            trial[tuple(int(v) for v in idx)] = False
        repair_log.append({"op": "bridge_pad", "cells": len(bridge)})
    else:
        return None
    if not _legal(trial, fixed, target_cells=target):
        return None
    if int((trial[:, :, -1] & fixed[:, :, -1]).sum()) == 0:
        return None
    changed = np.argwhere(trial != m)
    if changed.shape[0] == 0:
        return None
    rem = [tuple(int(v) for v in p) for p in np.argwhere(m & ~trial)]
    add = [tuple(int(v) for v in p) for p in np.argwhere(trial & ~m)]
    return _finalise(
        grid, "implicit_field_update", rem, add,
        description=(f"implicit_field_update: threshold of a 3-D field "
                     f"({len(rem)} out / {len(add)} in)"),
        params={"target_cells": target,
                "field_min": float(f.min()), "field_max": float(f.max()),
                "cells_changed": int(changed.shape[0])},
        before_metrics=before, voltage=voltage,
        repair={"operations": repair_log,
                "cells_repaired": sum(v["cells"] for v in repair_log)})


# ---------------------------------------------------------------------------
GLOBAL_KINDS = ("region_redistribute", "path_extend", "curve_reroute",
                "cross_section_change", "multiscale_update",
                "implicit_field_update")


def propose_global(grid: VX.VoxelGrid, rng: np.random.Generator, *, kind: str,
                   guidance: np.ndarray | None = None,
                   field: np.ndarray | None = None,
                   voltage: float = 100.0,
                   n_cells: int | None = None,
                   curve_kind: str = "random") -> GlobalMove | None:
    if kind == "region_redistribute":
        return region_redistribute(grid, rng, n_cells=n_cells,
                                   guidance=guidance, voltage=voltage)
    if kind == "path_extend":
        return path_extend(grid, rng, guidance=guidance, voltage=voltage)
    if kind == "curve_reroute":
        return curve_reroute(grid, rng, curve_kind=curve_kind,
                             guidance=guidance, voltage=voltage)
    if kind == "cross_section_change":
        return cross_section_change(grid, rng, guidance=guidance,
                                    voltage=voltage)
    if kind == "multiscale_update":
        return multiscale_update(grid, rng, guidance=guidance,
                                 voltage=voltage)
    if kind == "implicit_field_update":
        if field is None:
            return None
        return implicit_field_update(grid, field, rng, voltage=voltage)
    raise ValueError(f"unknown global move kind {kind!r}")


def apply_global(grid: VX.VoxelGrid, move: GlobalMove) -> VX.VoxelGrid:
    m, fixed, _ = _free_and_fixed(grid)
    out = _apply(m, move.removed, move.added)
    if not _legal(out, fixed, target_cells=move.n_cells_after):
        raise ValueError("global move violates fixed pads, volume or connectivity")
    meta = dict(grid.meta)
    meta["last_global_move"] = move.as_dict()
    return VX.VoxelGrid(out, grid.h, grid.origin, meta)
