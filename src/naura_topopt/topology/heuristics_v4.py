"""Phase-8 rule-based heuristic layouts for model v4 — CONDITION AWARE.

Every rule is pure geometry (die positions, which walls are active, obstacle
positions, volume budget); **no PDE is ever called while building a rule**.  The
family is then evaluated by the same solver and the same evaluator as every
optimiser, and the best rule is chosen on the evaluation grid, so an optimiser
must beat a good hand-made answer rather than a random field.

Because v4's load case moves, a rule must know WHERE the heat is and WHICH
sinks are on.  The rules below are parameterised by
``(active dies, active walls, dominant die)`` — the same reasoning a designer
would apply, not a PDE search.

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from ..config import RunConfig
from ..physics import model_v4 as M
from ..physics.cases_v4 import Condition

Point = tuple[int, int]
_GRID_CACHE: dict[tuple[int, str], dict] = {}


# ---------------------------------------------------------------------------
def grid(cfg: RunConfig, cond: Condition) -> dict:
    """Cached design-lattice grid description (building one constructs a solver)."""
    key = (id(cfg), cond.id)
    g = _GRID_CACHE.get(key)
    if g is None:
        g = M.design_grid(cfg, cond)
        _GRID_CACHE[key] = g
    return g


def design_mask_grid(cfg: RunConfig, cond: Condition) -> np.ndarray:
    return grid(cfg, cond)["design"]


def design_size(cfg: RunConfig, cond: Condition) -> int:
    return int(design_mask_grid(cfg, cond).sum())


def fill(cfg: RunConfig, cond: Condition, f: np.ndarray) -> float:
    d = design_mask_grid(cfg, cond).ravel()
    return float(np.asarray(f)[d].mean())


# ---------------------------------------------------------------------------
def die_centres(cfg: RunConfig) -> list[int]:
    return [int((i0 + i1) // 2) for (i0, i1) in cfg.p8.source_slots]


def active_dies(cfg: RunConfig, cond: Condition) -> list[int]:
    return [k for k, p in enumerate(cond.sources_W) if p > 0]


def active_walls(cfg: RunConfig, cond: Condition) -> list[str]:
    out = []
    if cond.sink_left_h > 0:
        out.append("left")
    if cond.sink_right_h > 0:
        out.append("right")
    return out


def dominant_die(cfg: RunConfig, cond: Condition) -> int:
    return int(np.argmax(np.asarray(cond.sources_W, dtype=float)))


def wall_col(cfg: RunConfig, which: str) -> int:
    p = cfg.p8
    return int(p.design_i[0]) if which == "left" else int(p.design_i[1])


def nearest_wall(cfg: RunConfig, cond: Condition, die: int) -> str | None:
    walls = active_walls(cfg, cond)
    if not walls:
        return None
    c = die_centres(cfg)[die]
    return min(walls, key=lambda w: abs(c - wall_col(cfg, w)))


# ---------------------------------------------------------------------------
def _blank(cfg: RunConfig, cond: Condition) -> np.ndarray:
    g = grid(cfg, cond)
    return np.zeros((g["ny"], g["nx"]), dtype=bool)


def poly(cfg: RunConfig, cond: Condition, points: Iterable[Point],
         width: int = 1) -> np.ndarray:
    """2-D boolean grid with solid nodes along a rectilinear polyline."""
    g = grid(cfg, cond)
    nx, ny = g["nx"], g["ny"]
    out = np.zeros((ny, nx), dtype=bool)
    pts = list(points)
    w = max(int(width), 1)
    half = (w - 1) // 2
    for (i0, j0), (i1, j1) in zip(pts[:-1], pts[1:]):
        if i0 == i1:
            lo, hi = sorted((j0, j1))
            for j in range(lo, hi + 1):
                for d in range(-half, -half + w):
                    ii = i0 + d
                    if 0 <= ii < nx:
                        out[j, ii] = True
        elif j0 == j1:
            lo, hi = sorted((i0, i1))
            for i in range(lo, hi + 1):
                for d in range(-half, -half + w):
                    jj = j0 + d
                    if 0 <= jj < ny:
                        out[jj, i] = True
        else:
            raise ValueError(f"segment {(i0, j0)}->{(i1, j1)} is not rectilinear")
    return out


def as_design(cfg: RunConfig, cond: Condition, g2d: np.ndarray) -> np.ndarray:
    f = M.empty_design(cfg, cond)
    dmask = design_mask_grid(cfg, cond)
    f[np.asarray(g2d, dtype=bool).ravel() & dmask.ravel()] = 1.0
    return f


# ---------------------------------------------------------------------------
def trim(cfg: RunConfig, cond: Condition, f: np.ndarray, cap: float) -> np.ndarray:
    """Deterministically remove design nodes until ``fill <= cap``.

    Removal order is a documented rule: nodes farthest from the NEAREST ACTIVE
    wall go first (ties broken by distance from the nearest energised die).  It
    only makes a rule-based layout admissible; it is not a search.
    """
    out = np.asarray(f, dtype=float).copy()
    dmask = design_mask_grid(cfg, cond).ravel()
    n_des = int(dmask.sum())
    need = int(np.ceil((fill(cfg, cond, out) - cap) * n_des - 1e-9))
    if need <= 0:
        return out
    g = grid(cfg, cond)
    ii = np.meshgrid(np.arange(g["nx"]), np.arange(g["ny"]),
                     indexing="xy")[0].ravel()
    walls = active_walls(cfg, cond) or ["left"]
    cols = np.array([wall_col(cfg, w) for w in walls], dtype=float)
    d_wall = np.min(np.abs(ii[:, None] - cols[None, :]), axis=1)
    centres = ([die_centres(cfg)[k] for k in active_dies(cfg, cond)]
               or [g["nx"] // 2])
    d_src = np.min(np.abs(ii[:, None] - np.asarray(centres, dtype=float)[None, :]),
                   axis=1)
    key = d_wall + 0.05 * d_src
    cand = np.flatnonzero(dmask & (out >= 0.5))
    out[cand[np.argsort(-key[cand])][:need]] = 0.0
    return out


def match_volume(cfg: RunConfig, cond: Condition, f: np.ndarray,
                 cap: float) -> np.ndarray:
    """Force the design-domain fill to exactly ``cap`` (class-A experiments)."""
    out = np.asarray(f, dtype=float).copy()
    dmask = design_mask_grid(cfg, cond).ravel()
    n = int(dmask.sum())
    target = cap * n
    cur = float(out[dmask].sum())
    if abs(cur - target) < 1e-9:
        return out
    if cur > target:
        return trim(cfg, cond, out, cap)
    g = grid(cfg, cond)
    ii = np.meshgrid(np.arange(g["nx"]), np.arange(g["ny"]),
                     indexing="xy")[0].ravel()
    cols = [wall_col(cfg, w) for w in (active_walls(cfg, cond) or ["left"])]
    d_wall = np.min(np.abs(ii[:, None] - np.asarray(cols, dtype=float)[None, :]),
                    axis=1)
    cand = np.flatnonzero(dmask & (out < 0.5))
    n_add = int(round(target - cur))
    out[cand[np.argsort(d_wall[cand])][:n_add]] = 1.0
    return out


def fit(cfg: RunConfig, cond: Condition, f: np.ndarray, cap: float,
        mode: str) -> np.ndarray:
    if mode == "fixed":
        return match_volume(cfg, cond, f, cap)
    return (trim(cfg, cond, f, cap) if fill(cfg, cond, f) > cap
            else np.asarray(f, dtype=float))


# ---------------------------------------------------------------------------
def slab_grid(cfg: RunConfig, cond: Condition, j0: int, h: int) -> np.ndarray:
    g = _blank(cfg, cond)
    i0, i1 = int(cfg.p8.design_i[0]), int(cfg.p8.design_i[1])
    g[int(j0):int(j0) + int(h), i0:i1 + 1] = True
    return g


def stepped_grid(cfg: RunConfig, cond: Condition, j0: int, h_main: int,
                 side: str, h_side: int, cols: int) -> np.ndarray:
    g = slab_grid(cfg, cond, j0, h_main)
    i0, i1 = int(cfg.p8.design_i[0]), int(cfg.p8.design_i[1])
    if side == "left":
        g[j0:j0 + h_main + h_side, i0:i0 + cols] = True
    else:
        g[j0:j0 + h_main + h_side, i1 - cols + 1:i1 + 1] = True
    return g


def _fits(cfg: RunConfig, cond: Condition, g2d: np.ndarray,
          budget: float) -> bool:
    return (fill(cfg, cond, as_design(cfg, cond, g2d)) * design_size(cfg, cond)
            <= budget + 1e-9)


# ---------------------------------------------------------------------------
def heuristic_family(cfg: RunConfig, cond: Condition,
                     cap: float | None = None) -> dict[str, np.ndarray]:
    """All rule-based layouts for this condition, each trimmed into the cap."""
    cap = float(cfg.p8.volume_cap_design if cap is None else cap)
    j0 = int(cfg.p8.design_j[0])
    jmax = int(cfg.p8.design_j[1])
    budget = cap * design_size(cfg, cond)
    centres = die_centres(cfg)
    dies = active_dies(cfg, cond)
    walls = active_walls(cfg, cond)
    dom = dominant_die(cfg, cond)
    dom_col = wall_col(cfg, nearest_wall(cfg, cond, dom) or walls[0])
    out: dict[str, np.ndarray] = {}

    # --- 0. no spreader at all (base plate only) --------------------------
    out["H0-original"] = M.empty_design(cfg, cond)

    # --- 1. one straight trace per active die to its NEAREST active wall ---
    g = _blank(cfg, cond)
    for d in dies:
        w = nearest_wall(cfg, cond, d)
        g |= poly(cfg, cond, [(centres[d], j0), (wall_col(cfg, w), j0)])
    out["H1-nearest-trace"] = as_design(cfg, cond, g)

    # --- 2. every active die feeds BOTH active walls (T layout) -----------
    if len(walls) == 2:
        g = _blank(cfg, cond)
        for d in dies:
            for w in walls:
                g |= poly(cfg, cond, [(centres[d], j0), (wall_col(cfg, w), j0)])
        out["H2-dual-trace"] = as_design(cfg, cond, g)

    # --- 3. L-route: risers + a shared high trunk to the dominant wall ----
    jr = min(j0 + 4, jmax)
    g = _blank(cfg, cond)
    for d in dies:
        g |= poly(cfg, cond, [(centres[d], j0), (centres[d], jr)])
    g |= poly(cfg, cond, [(min(centres[d] for d in dies), jr), (dom_col, jr)])
    out["H3-L-route"] = as_design(cfg, cond, g)

    # --- 4. widest uniform slab that fits the budget ----------------------
    best = slab_grid(cfg, cond, j0, 1)
    h_main = 1
    for h in range(1, 11):
        cand = slab_grid(cfg, cond, j0, h)
        if _fits(cfg, cond, cand, budget):
            best, h_main = cand, h
        else:
            break
    out["H4-slab-fit"] = as_design(cfg, cond, best)
    # a stepped rule must SAVE budget for the step, otherwise it degenerates
    # into the uniform slab above (it did, until h_step was introduced)
    h_step = max(h_main - 1, 1)

    # --- 5. slab stepped thicker towards the DOMINANT wall ----------------
    mid = 0.5 * (int(cfg.p8.design_i[0]) + int(cfg.p8.design_i[1]))
    side = "left" if dom_col < mid else "right"
    best = stepped_grid(cfg, cond, j0, h_step, side, 0, 10)
    for extra in range(1, 9):
        cand = stepped_grid(cfg, cond, j0, h_step, side, extra, 10)
        if _fits(cfg, cond, cand, budget):
            best = cand
        else:
            break
    out["H5-stepped-dominant"] = as_design(cfg, cond, best)

    # --- 6. slab stepped towards BOTH walls (symmetric taper) ------------
    if len(walls) == 2:
        best = stepped_grid(cfg, cond, j0, h_step, "left", 0, 8)
        for extra in range(1, 9):
            cand = (stepped_grid(cfg, cond, j0, h_step, "left", extra, 8)
                    | stepped_grid(cfg, cond, j0, h_step, "right", extra, 8))
            if _fits(cfg, cond, cand, budget):
                best = cand
            else:
                break
        out["H6-dual-step"] = as_design(cfg, cond, best)

    # --- 7. wide trunk (2 nodes) on the die-top row -----------------------
    g = _blank(cfg, cond)
    for d in dies:
        w = nearest_wall(cfg, cond, d)
        g |= poly(cfg, cond, [(centres[d], j0), (wall_col(cfg, w), j0)], width=2)
    out["H7-wide-trunk"] = as_design(cfg, cond, g)

    # --- 8. full solid (reference; violates the cap by construction) -----
    lat = M.lattice_case(cfg, cond)
    f_full = np.where(lat.geom.fixed_solid, 1.0, 0.0)
    f_full[lat.geom.design] = 1.0
    out["H8-full-solid"] = f_full

    return {k: (v if k.startswith("H8") else trim(cfg, cond, v, cap))
            for k, v in out.items()}


REFERENCE = "H8-full-solid"
