"""Phase-7 rule-based heuristic layouts for model v3.

Every heuristic is built from **geometric rules only** (waypoint polylines and
widths derived from source/sink positions), never from a PDE search.  Each one
is finally evaluated by the same solver as every other method, and the family is
reported as a set so the reader can see which rule won and by how much.

The point of a *strong* heuristic baseline (phase-7 task 5) is that a complex
optimiser must beat the best of these, not a random field.
DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from ..config import RunConfig
from ..physics.model_v3 import empty_design, lattice_case

Point = tuple[int, int]      # lattice node (i, j)


# ---------------------------------------------------------------------------
def _lattice(cfg: RunConfig):
    lat = lattice_case(cfg)
    nxc, nyc = cfg.p7.lattice_cells
    return lat, nxc + 1, nyc + 1


def design_mask_grid(cfg: RunConfig) -> np.ndarray:
    """(nyc+1, nxc+1) boolean design mask on the lattice."""
    lat, nx, ny = _lattice(cfg)
    return lat.geom.design.reshape(ny, nx)


def fixed_solid_grid(cfg: RunConfig) -> np.ndarray:
    lat, nx, ny = _lattice(cfg)
    return lat.geom.fixed_solid.reshape(ny, nx)


def draw_polyline(cfg: RunConfig, points: Iterable[Point], width: int = 1
                  ) -> np.ndarray:
    """Solid nodes along a rectilinear polyline of lattice nodes.

    ``width`` grows the path symmetrically in the direction perpendicular to
    each segment (1 = single-cell trace).  Nodes outside the design domain are
    dropped later by :func:`as_design`.
    """
    _, nx, ny = _lattice(cfg)
    grid = np.zeros((ny, nx), dtype=bool)
    pts = list(points)
    w = max(int(width), 1)
    half = (w - 1) // 2
    for (i0, j0), (i1, j1) in zip(pts[:-1], pts[1:]):
        if i0 == i1:                                    # vertical segment
            lo, hi = sorted((j0, j1))
            for j in range(lo, hi + 1):
                for d in range(-half, -half + w):
                    ii = i0 + d
                    if 0 <= ii < nx:
                        grid[j, ii] = True
        elif j0 == j1:                                  # horizontal segment
            lo, hi = sorted((i0, i1))
            for i in range(lo, hi + 1):
                for d in range(-half, -half + w):
                    jj = j0 + d
                    if 0 <= jj < ny:
                        grid[jj, i] = True
        else:
            raise ValueError(f"polyline segment {(i0,j0)}->{(i1,j1)} is not "
                             "rectilinear")
    return grid.ravel()


def as_design(cfg: RunConfig, grid: np.ndarray) -> np.ndarray:
    """Empty design + the given lattice nodes, clipped to the design domain."""
    f = empty_design(cfg)
    dmask = design_mask_grid(cfg).ravel()
    f[np.asarray(grid, dtype=bool) & dmask] = 1.0
    return f


def design_size(cfg: RunConfig) -> int:
    return int(design_mask_grid(cfg).sum())


def fill(cfg: RunConfig, f: np.ndarray) -> float:
    d = design_mask_grid(cfg).ravel()
    return float(np.asarray(f)[d].mean())


def trim(cfg: RunConfig, f: np.ndarray, cap: float,
         prefer: str = "far_from_sink") -> np.ndarray:
    """Deterministically remove design nodes until ``fill(f) <= cap``.

    Removal order is a documented rule (not random): nodes farthest from the
    sink go first, ties broken by distance from the nearest die.  This only
    makes a rule-based layout admissible; it is not a search.
    """
    lat, nx, ny = _lattice(cfg)
    out = np.asarray(f, dtype=float).copy()
    dmask = design_mask_grid(cfg).ravel()
    n_des = int(dmask.sum())
    need = int(np.ceil((fill(cfg, out) - cap) * n_des - 1e-9))
    if need <= 0:
        return out
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    sink_i = cfg.p7.cold_i[0]
    dist_sink = (sink_i - ii).ravel().astype(float)
    src_i = np.concatenate([np.arange(cfg.p7.source1_i[0], cfg.p7.source1_i[1] + 1),
                            np.arange(cfg.p7.source2_i[0], cfg.p7.source2_i[1] + 1)])
    dist_src = np.min(np.abs(ii.ravel()[:, None] - src_i[None, :]), axis=1).astype(float)
    if prefer == "far_from_sink":
        key = dist_sink + 0.05 * dist_src
    else:
        key = dist_src + 0.05 * dist_sink
    cand = np.flatnonzero(dmask & (out >= 0.5))
    order = cand[np.argsort(-key[cand])]
    out[order[:need]] = 0.0
    return out


# ---------------------------------------------------------------------------
def _die_centres(cfg: RunConfig) -> tuple[int, int]:
    p = cfg.p7
    c1 = (p.source1_i[0] + p.source1_i[1]) // 2
    c2 = (p.source2_i[0] + p.source2_i[1]) // 2
    return int(c1), int(c2)


def _top_row(cfg: RunConfig, die_i0: int = 0, die_i1: int | None = None) -> int:
    return int(cfg.p7.device_j[1] + 1)      # first design row above the dies


def _barrier_clear_row(cfg: RunConfig) -> int:
    """First design row above the creepage barrier (where the two sides merge)."""
    return int(cfg.p7.barrier_j[1] + 1)


def _wall_col(cfg: RunConfig) -> int:
    return int(cfg.p7.cold_i[0] - 1)


def band_grid(cfg: RunConfig, j0: int, j1: int, i0: int | None = None,
              i1: int | None = None) -> np.ndarray:
    """Boolean lattice grid of the rectangle [j0..j1] x [i0..i1]."""
    nxc, nyc = cfg.p7.lattice_cells
    p = cfg.p7
    i0 = p.design_i[0] if i0 is None else int(i0)
    i1 = _wall_col(cfg) if i1 is None else int(i1)
    g = np.zeros((nyc + 1, nxc + 1), dtype=bool)
    g[int(j0):int(j1) + 1, int(i0):int(i1) + 1] = True
    return g


def band(cfg: RunConfig, j0: int, j1: int, i0: int | None = None,
         i1: int | None = None) -> np.ndarray:
    """Solid rectangle [j0..j1] x [i0..i1], materialised as a design field."""
    return as_design(cfg, band_grid(cfg, j0, j1, i0, i1).ravel())


def slab_fit(cfg: RunConfig, budget: float, j0: int | None = None
             ) -> np.ndarray:
    """Widest uniform slab (in whole design rows) that fits ``budget`` nodes.

    A real designer starts here: spread the available volume as a continuous
    layer from the die faces to the wall.  The layer must touch the die faces to
    conduct at all, so it starts at the first design row.
    """
    j0 = _top_row(cfg) if j0 is None else int(j0)
    best = band(cfg, j0, j0)
    for h in range(1, 8):
        f = band(cfg, j0, j0 + h - 1)
        if fill(cfg, f) * design_size(cfg) <= budget + 1e-9:
            best = f
        else:
            break
    return best


def stepped_slab(cfg: RunConfig, budget: float, thick_cols: int = 12
                 ) -> np.ndarray:
    """Two-step slab: thicker near the sink, where the total flux is largest.

    With a limited volume the cross-section should grow towards the wall because
    every die's heat passes through the downstream section.  This rule encodes
    that reasoning without any PDE search.
    """
    j0 = _top_row(cfg)
    jw = _wall_col(cfg)
    thin = band_grid(cfg, j0, j0)
    for h in range(2, 7):
        cand = band_grid(cfg, j0, j0 + h - 1, i0=jw - thick_cols, i1=jw) | thin
        if fill(cfg, as_design(cfg, cand.ravel())) * design_size(cfg) <= budget + 1e-9:
            thin = cand
        else:
            break
    return as_design(cfg, thin.ravel())


def heuristic_family(cfg: RunConfig, cap: float | None = None
                     ) -> dict[str, np.ndarray]:
    """All rule-based layouts, each fitted into the volume cap.

    ``cap`` is the DESIGN-DOMAIN fill fraction (upper bound).  Layouts are named
    by the geometric rule that produced them so the report can state which rule
    won and by how much.  Rules are pure geometry (source/sink positions,
    obstacle positions, volume budget) — no PDE is called while building them.
    """
    cap = float(cfg.p7.volume_cap_design if cap is None else cap)
    p = cfg.p7
    c1, c2 = _die_centres(cfg)
    j0 = _top_row(cfg)
    jb = _barrier_clear_row(cfg)
    jw = _wall_col(cfg)
    budget = cap * design_size(cfg)
    out: dict[str, np.ndarray] = {}

    # --- 0. no spreader at all (housing base plate only) ------------------
    out["H0-original"] = empty_design(cfg)

    # --- 1. one straight trace along the die-top row ----------------------
    out["H1-trace-die2"] = as_design(cfg, draw_polyline(
        cfg, [(c2, j0), (jw, j0)], width=1))

    # --- 2. one straight trace from die 1 (cut by the barrier) -----------
    out["H2-trace-die1"] = as_design(cfg, draw_polyline(
        cfg, [(c1, j0), (jw, j0)], width=1))

    # --- 3. two parallel traces, one per die, on the die-top row ----------
    out["H3-two-traces"] = as_design(
        cfg, (draw_polyline(cfg, [(c1, j0), (jw, j0)], width=1)
              | draw_polyline(cfg, [(c2, j0), (jw, j0)], width=1)))

    # --- 4. L-route: riser over the barrier, then a shared high trunk -----
    out["H4-L-route"] = as_design(
        cfg, (draw_polyline(cfg, [(c1, j0), (c1, jb), (jw, jb)], width=1)
              | draw_polyline(cfg, [(c2, j0), (jw, j0)], width=1)))

    # --- 5. dogleg: over the barrier, down at the boss, then to the wall --
    out["H5-dogleg"] = as_design(
        cfg, (draw_polyline(cfg, [(c1, j0), (c1, jb), (jw, jb), (jw, j0)], width=1)
              | draw_polyline(cfg, [(c2, j0), (jw, j0)], width=1)))

    # --- 6. Y-branch: trunk at mid-height, one riser per die --------------
    jm = int(round(0.5 * (jb + p.duct_j[0] - 1)))
    out["H6-Y-branch"] = as_design(
        cfg, (draw_polyline(cfg, [(jw, jm), (c1, jm), (c1, j0)], width=1)
              | draw_polyline(cfg, [(c2, jm), (c2, j0)], width=1)))

    # --- 7. widest uniform slab that fits the budget ---------------------
    out["H7-slab-fit"] = slab_fit(cfg, budget)

    # --- 8. stepped slab (thicker towards the sink) ----------------------
    out["H8-stepped-slab"] = stepped_slab(cfg, budget, thick_cols=12)

    # --- 9. slab + riser over the barrier (serves both dies) ------------
    g = (slab_fit(cfg, budget * 0.6) >= 0.5)
    out["H9-slab-plus-riser"] = as_design(
        cfg, (g | draw_polyline(cfg, [(c1, j0), (c1, jb), (jw, jb)], width=1)))

    # --- 10. wide trunk (2-3 cells) on the die-top row ------------------
    for w in (2, 3):
        out[f"H10-trunk-w{w}"] = as_design(cfg, draw_polyline(
            cfg, [(c1, j0), (jw, j0)], width=w))

    # --- 11. full solid (reference, violates the cap by construction) ----
    lat, nx, ny = _lattice(cfg)
    f_full = np.where(lat.geom.fixed_solid, 1.0, 0.0)
    f_full[lat.geom.design] = 1.0
    out["H11-full-solid"] = f_full

    # H11 is a REFERENCE that violates the cap by construction; trimming it
    # would turn it into an arbitrary subset and hide that fact.
    return {k: (v if k.startswith("H11") else trim(cfg, v, cap))
            for k, v in out.items()}
