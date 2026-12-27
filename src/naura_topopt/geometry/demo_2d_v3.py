"""Phase-7 model v3 — two-die power module on a side-cooled base plate.

DEMO / NOT OFFICIAL.

Why a v3 geometry exists
------------------------
Model v2 (``demo_2d_v2``) is physically well posed but has almost no *layout*
freedom: one die, one straight corridor to a top cold plate, and a 900:1
conductivity contrast.  Phase 6 measured the consequence — 64.66 K of the
available gain comes from "is there a connected path at all" and only 3.30 K
from "how is that path arranged" (``reports/phase6_v2_benchmark.md``), which is
below the 3.78 K discretisation uncertainty.  Optimising the *layout* is
therefore not a meaningful problem on v2.

v3 keeps the same solver, material law and discretisation but changes the
engineering scenario so that layout is physically consequential:

    y = 80 mm  ┌──────────────── clearance to lid (still air) ─────────────┐
               │                                                         │
               │   design domain            ┌──────┐          cold wall   │
               │   (spreader volume)        │ boss │          T = 300 K   │
               │            cable duct      │(void)│                      │
    y = 12 mm  ├────────────────────────────┴──────┴──────────────────────┤
               │  die 1 (20 mm) │trench│  die 2 (20 mm) │ gap │            │
    y =  0 mm  └──── housing base plate (must-keep mechanical link) ───────┘
                 x = 0                                              x = 120 mm

Key differences from v2, each with an engineering reason:

1. **Two dies at different distances from the sink.**  A single die admits a
   "one shortest path" answer; two dies force a *volume allocation* decision
   between a short and a long route, and the max-temperature objective makes
   the allocation non-trivial (serving die 2 better can leave die 1 hotter).
2. **Side cooling wall instead of a top cold plate.**  Heat must travel
   laterally, so path *length* and *width taper* enter the objective — the
   classical heat-spreader problem rather than a through-thickness one.
3. **A clamping boss and a cable duct inside the design domain.**  Both are
   voids the material cannot occupy (M6 bolt / sensor well, and a lead-through
   for cabling), so the two corridors have different lengths and the route
   around the boss is constriction-limited.  They are fixed by the mechanical
   layout and are not tuned to defeat any particular algorithm.
4. **A housing base plate that already links every die to the wall.**  This is
   the must-keep mechanical connection (the module is bolted to the housing).
   It removes the degenerate "empty design = catastrophic" case, so the
   comparison measures *layout quality* rather than *whether a path exists*.
5. **Higher, but physically motivated, die-attach heat flux** (1.5 W per
   20 x 8 mm die at 5 mm thickness = 0.94 W/cm^2, a normal power-module value)
   so that conduction *inside the metal* matters.  At the v2 load level any
   4 mm metal strip is a short circuit, which is exactly why layout did not
   matter there.

Everything is defined as NODE INDEX RANGES on the coarse 30 x 20 lattice; the
lattice is a subset of every evaluation grid in the nested family
(31x21 / 61x41 / 121x81 / 241x161), so refining the grid never changes the
physical geometry, the source area or the boundary area.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from scipy import ndimage

from ..config import GeometryConfig, Phase7Config
from .demo_2d import DemoGeometry

GEOMETRY_VERSION = "demo_2d_v3_dual_die"

Region = tuple[tuple[int, int] | None, tuple[int, int] | None]


# ---------------------------------------------------------------------------
def lattice_shape(p7: Phase7Config) -> tuple[int, int]:
    """(nxc, nyc) cells of the coarse design lattice."""
    return int(p7.lattice_cells[0]), int(p7.lattice_cells[1])


def lattice_nodes(p7: Phase7Config) -> tuple[int, int]:
    nxc, nyc = lattice_shape(p7)
    return nxc + 1, nyc + 1


def lattice_coords(gcfg: GeometryConfig, p7: Phase7Config
                   ) -> tuple[np.ndarray, np.ndarray]:
    nxc, nyc = lattice_shape(p7)
    return (np.linspace(0.0, gcfg.length, nxc + 1),
            np.linspace(0.0, gcfg.width, nyc + 1))


def region_rect(gcfg: GeometryConfig, p7: Phase7Config, reg: Region
                ) -> tuple[float, float, float, float]:
    """Physical box covering the given lattice NODE ranges (metres)."""
    xl, yl = lattice_coords(gcfg, p7)
    i, j = reg
    x0, x1 = (0.0, gcfg.length) if i is None else (float(xl[i[0]]), float(xl[i[1]]))
    y0, y1 = (0.0, gcfg.width) if j is None else (float(yl[j[0]]), float(yl[j[1]]))
    return x0, x1, y0, y1


REGIONS: dict[str, tuple[Region, str, str]] = {
    "cold_wall":      ((None, None), "fixed_solid", "liquid-cooled right wall, Dirichlet"),
    "base_plate":     (("base_i", "base_j"), "fixed_solid",
                       "housing base plate, must-keep mechanical link"),
    "device_band":    (("device_i", "device_j"), "fixed_solid", "die carrier"),
    "trench":         (("trench_i", "device_j"), "fixed_void", "die-to-die isolation gap"),
    "barrier":        (("barrier_i", "barrier_j"), "fixed_void",
                       "phase-to-phase creepage barrier above the trench"),
    "clearance":      (("clearance_i", "device_j"), "fixed_void", "creepage gap to the wall"),
    "side_gap":       (("side_i", "side_j"), "fixed_void", "left side clearance"),
    "design_domain":  (("design_i", "design_j"), "design", "spreader volume"),
    "boss":           (("boss_i", "boss_j"), "fixed_void", "M6 clamping boss / sensor well"),
    "duct":           (("duct_i", "duct_j"), "fixed_void", "cable / optical lead-through"),
    "source_die1":    (("source1_i", "device_j"), "fixed_solid", "heat source 1"),
    "source_die2":    (("source2_i", "device_j"), "fixed_solid", "heat source 2"),
}


def _resolve(p7: Phase7Config, key: Region) -> Region:
    out: list[tuple[int, int] | None] = []
    for side in key:
        if side is None or isinstance(side, tuple):
            out.append(side)
        else:
            out.append(getattr(p7, side))
    return out[0], out[1]


def region_table(gcfg: GeometryConfig, p7: Phase7Config) -> dict[str, dict[str, Any]]:
    """Physical description of every region (metres) — used by reports/figures."""
    out: dict[str, dict[str, Any]] = {}
    for name, (key, kind, why) in REGIONS.items():
        if name == "cold_wall":
            i, j = p7.cold_i, None
        elif name == "base_plate":
            i, j = p7.base_i, p7.base_j
        else:
            i, j = _resolve(p7, key)
        x0, x1, y0, y1 = region_rect(gcfg, p7, (i, j))
        out[name] = {
            "kind": kind, "why": why,
            "x_m": [x0, x1], "y_m": [y0, y1],
            "size_mm": [(x1 - x0) * 1e3, (y1 - y0) * 1e3],
            "i_nodes": None if i is None else list(i),
            "j_nodes": None if j is None else list(j),
            "area_mm2": (x1 - x0) * (y1 - y0) * 1e6,
        }
    return out


# ---------------------------------------------------------------------------
def build_geometry_v3(gcfg: GeometryConfig, p7: Phase7Config,
                      power_ratio: float = 1.0,
                      power_scale: float = 1.0) -> DemoGeometry:
    """Build the v3 geometry on the grid described by ``gcfg``.

    ``power_ratio`` scales die 2 against die 1 (1.0 = symmetric load);
    ``power_scale`` scales both.  Per-node source weights are stored on the
    geometry (``meta['source_weight']``) so the solver injects exactly
    ``q_die * A_die * t`` into each die, independent of the grid.
    """
    nx, ny = gcfg.nx, gcfg.ny
    xs = np.linspace(0.0, gcfg.length, nx)
    ys = np.linspace(0.0, gcfg.width, ny)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    xf, yf = X.ravel(), Y.ravel()
    n = nx * ny

    def box(reg: Region) -> np.ndarray:
        x0, x1, y0, y1 = region_rect(gcfg, p7, reg)
        return ((xf >= x0 - 1e-12) & (xf <= x1 + 1e-12)
                & (yf >= y0 - 1e-12) & (yf <= y1 + 1e-12))

    cold = box((p7.cold_i, None))
    base = box((p7.base_i, p7.base_j))
    device = box((p7.device_i, p7.device_j))
    trench = box((p7.trench_i, p7.device_j))
    barrier = box((p7.barrier_i, p7.barrier_j))
    clearance = box((p7.clearance_i, p7.device_j))
    side = box((p7.side_i, p7.side_j))
    boss = box((p7.boss_i, p7.boss_j))
    duct = box((p7.duct_i, p7.duct_j))
    design_box = box((p7.design_i, p7.design_j))
    s1 = box((p7.source1_i, p7.device_j))
    s2 = box((p7.source2_i, p7.device_j))

    fixed_solid = cold | base | device
    fixed_void = (trench | barrier | clearance | side | boss | duct) & ~fixed_solid
    design = design_box & ~fixed_solid & ~fixed_void
    fixed_void = fixed_void | ~(design | fixed_solid | fixed_void)

    source = (s1 | s2) & ~design
    if not source.any() or not s1.any() or not s2.any():
        raise ValueError(
            "v3 geometry: a die selected no node — the grid is too coarse for "
            f"nx={nx}, ny={ny}; the design lattice is {lattice_nodes(p7)}")

    yl = lattice_coords(gcfg, p7)[1]
    y_top = float(yl[p7.device_j[1]])
    eval_surface = source & (np.abs(yf - y_top) <= 1e-12)
    if not eval_surface.any():
        raise ValueError("v3 geometry: empty working surface — check device_j")

    q_ref = float(p7.q_source1)
    w = np.zeros(n, dtype=float)
    w[s1] = (p7.q_source1 * power_scale) / q_ref
    w[s2] = (p7.q_source2 * power_ratio * power_scale) / q_ref

    # true (grid-independent) die areas and powers
    r1 = region_rect(gcfg, p7, (p7.source1_i, p7.device_j))
    r2 = region_rect(gcfg, p7, (p7.source2_i, p7.device_j))
    a1 = (r1[1] - r1[0]) * (r1[3] - r1[2])
    a2 = (r2[1] - r2[0]) * (r2[3] - r2[2])
    t = gcfg.thickness
    p1 = p7.q_source1 * power_scale * a1 * t
    p2 = p7.q_source2 * power_ratio * power_scale * a2 * t

    xl = lattice_coords(gcfg, p7)[0]
    meta = {
        "geometry_version": GEOMETRY_VERSION,
        "lattice_cells": list(lattice_shape(p7)),
        "lattice_nodes": list(lattice_nodes(p7)),
        "cell_size_m": [float(xl[1] - xl[0]), float(yl[1] - yl[0])],
        "power_ratio_die2_over_die1": float(power_ratio),
        "power_scale": float(power_scale),
        "q_source1_W_m3": float(p7.q_source1 * power_scale),
        "q_source2_W_m3": float(p7.q_source2 * power_ratio * power_scale),
        "power_die1_W": float(p1),
        "power_die2_W": float(p2),
        "power_total_W": float(p1 + p2),
        "die_area_m2": [float(a1), float(a2)],
        "die_flux_W_cm2": [float(p1 / (a1 * 1e4)), float(p2 / (a2 * 1e4))],
        "eval_row_y_m": y_top,
        "eval_role": "die-attach interface (top face of both dies)",
        "sink_role": "liquid-cooled right wall, Dirichlet 300 K",
        "must_keep_mechanical": "housing base plate (j = 0) + device carrier",
        "convection": "disabled (heat crosses the base plate / design domain)",
        "source_weight": w,
    }
    return DemoGeometry(
        cfg=gcfg, xs=xs, ys=ys, design=design, fixed_solid=fixed_solid,
        fixed_void=fixed_void, source=source, eval_surface=eval_surface,
        clamp=base.copy(), free_design_idx=np.flatnonzero(design),
        source_rect=None, cold=cold, meta=meta, source_groups=[s1, s2])


# ---------------------------------------------------------------------------
# lattice <-> field mapping (exact node replication, no interpolation)
# ---------------------------------------------------------------------------
def refine_ratio(gcfg: GeometryConfig, p7: Phase7Config) -> tuple[int, int]:
    nxc, nyc = lattice_shape(p7)
    if (gcfg.nx - 1) % nxc or (gcfg.ny - 1) % nyc:
        raise ValueError(
            f"grid {gcfg.nx}x{gcfg.ny} is not a refinement of the "
            f"{nxc}x{nyc} lattice ((nx-1) and (ny-1) must be multiples)")
    return (gcfg.nx - 1) // nxc, (gcfg.ny - 1) // nyc


def replicate_lattice(f_lat: np.ndarray, gcfg: GeometryConfig,
                      p7: Phase7Config) -> np.ndarray:
    """Exact node replication from the design lattice to ``gcfg``'s grid.

    Each lattice node is copied to the ``sx x sy`` fine nodes it represents, so
    the solid NODE SET — and therefore the material area, the conductive network
    and every interface area — is preserved exactly.  No thresholding and no
    interpolation: a continuous lattice field stays continuous, a 0/1 field
    stays 0/1.
    """
    nxc, nyc = lattice_shape(p7)
    sx, sy = refine_ratio(gcfg, p7)
    a = np.asarray(f_lat, dtype=float).ravel()
    if a.size != (nxc + 1) * (nyc + 1):
        raise ValueError(f"lattice field must have {(nxc+1)*(nyc+1)} entries, "
                         f"got {a.size}")
    a = a.reshape(nyc + 1, nxc + 1)
    ix = np.arange(gcfg.nx) // sx
    iy = np.arange(gcfg.ny) // sy
    return a[np.ix_(iy, ix)].ravel()


def to_lattice(f_field: np.ndarray, gcfg: GeometryConfig,
               p7: Phase7Config) -> np.ndarray:
    """Sample a grid field back onto the design lattice (reporting only)."""
    nxc, nyc = lattice_shape(p7)
    sx, sy = refine_ratio(gcfg, p7)
    a = np.asarray(f_field, dtype=float).reshape(gcfg.ny, gcfg.nx)
    return a[np.ix_(np.arange(nyc + 1) * sy, np.arange(nxc + 1) * sx)].ravel()


def lattice_geometry(gcfg: GeometryConfig, p7: Phase7Config,
                     power_ratio: float = 1.0, power_scale: float = 1.0
                     ) -> DemoGeometry:
    """Geometry on the coarse design lattice — the design representation."""
    nx, ny = lattice_nodes(p7)
    return build_geometry_v3(gcfg.model_copy(update={"nx": nx, "ny": ny}),
                             p7, power_ratio, power_scale)


def _replicate_masks(geom: DemoGeometry, gcfg: GeometryConfig,
                     p7: Phase7Config, power_ratio: float,
                     power_scale: float) -> DemoGeometry:
    """Rebuild every mask by EXACT node replication of the design lattice.

    A refined grid must be a strict copy of the lattice, otherwise the physical
    geometry silently changes with the mesh: a ``<=``-style coordinate test
    includes or excludes a boundary node depending on the grid, so a 3 % volume
    drift appears between 4 mm and 1 mm.  Replicating the lattice masks makes
    the solid volume, the source area, the boundary areas and the whole
    conductive network identical on every grid by construction.
    """
    gl = lattice_geometry(gcfg, p7, power_ratio, power_scale)
    out = geom.model_copy(deep=True) if hasattr(geom, "model_copy") else geom
    for name in ("design", "fixed_solid", "fixed_void", "source", "cold",
                 "eval_surface", "clamp"):
        src = getattr(gl, name, None)
        if src is None:
            continue
        rep = replicate_lattice(np.asarray(src, dtype=float), gcfg, p7) >= 0.5
        out.__dict__[name] = rep
    out.__dict__["free_design_idx"] = np.flatnonzero(out.design)
    if getattr(gl, "source_groups", None):
        out.__dict__["source_groups"] = [
            replicate_lattice(g.astype(float), gcfg, p7) >= 0.5
            for g in gl.source_groups]
    out.__dict__["meta"] = dict(geom.meta)
    out.meta["masks_from_lattice"] = True
    out.meta["lattice_nodes_total"] = int(gl.n_nodes)
    return out


def scaled_geometry(gcfg: GeometryConfig, p7: Phase7Config, cells: int,
                    power_ratio: float = 1.0, power_scale: float = 1.0
                    ) -> tuple[DemoGeometry, GeometryConfig]:
    """Geometry on a grid with ``cells`` cells in x (nested family).

    The masks are replicated from the design lattice, never re-derived from
    coordinates, so the physical problem is identical on every grid.
    """
    nxc, nyc = lattice_shape(p7)
    if cells % nxc:
        raise ValueError(f"cells={cells} must be a multiple of the lattice "
                         f"x-cells ({nxc})")
    f = cells // nxc
    gcfg2 = gcfg.model_copy(update={"nx": cells + 1, "ny": nyc * f + 1})
    g = build_geometry_v3(gcfg2, p7, power_ratio, power_scale)
    return _replicate_masks(g, gcfg2, p7, power_ratio, power_scale), gcfg2


# ---------------------------------------------------------------------------
def geometry_hash(geom: DemoGeometry, p7: Phase7Config) -> str:
    """Stable hash of the physical region masks (evaluated on the lattice)."""
    lat = lattice_geometry(geom.cfg, p7,
                           geom.meta.get("power_ratio_die2_over_die1", 1.0),
                           geom.meta.get("power_scale", 1.0))
    h = hashlib.sha256()
    for name in ("design", "fixed_solid", "fixed_void", "source",
                 "eval_surface", "cold"):
        h.update(np.packbits(np.asarray(getattr(lat, name),
                                        dtype=bool).ravel()).tobytes())
    return h.hexdigest()[:16]


def describe_v3(geom: DemoGeometry, p7: Phase7Config) -> dict[str, Any]:
    """Audit what the discretisation actually built (not what was intended)."""
    hx = (geom.xs[-1] - geom.xs[0]) / (geom.nx - 1)
    hy = (geom.ys[-1] - geom.ys[0]) / (geom.ny - 1)
    t = geom.cfg.thickness
    ny = geom.ny
    X, Y = geom.meshgrid()
    yf = Y.ravel()

    allowed = geom.fixed_solid | geom.design
    lab, ncomp = ndimage.label(allowed.reshape(ny, geom.nx),
                               structure=np.ones((3, 3), dtype=int))
    lab = lab.ravel()

    groups = geom.source_groups or [geom.source]
    conn = []
    for g in groups:
        conn.append(bool(g.any() and geom.cold is not None
                         and np.any(geom.cold & np.isin(lab, np.unique(lab[g])))))

    reach = (np.isin(lab, np.unique(lab[geom.cold])) if geom.cold is not None
             and geom.cold.any() else np.zeros(geom.n_nodes, dtype=bool))

    # does the base plate physically touch the cold wall?
    y_plate_top = float(lattice_coords(geom.cfg, p7)[1][p7.base_j[1]])
    base = geom.fixed_solid & (yf <= y_plate_top + 1e-12)
    if geom.cold is not None:
        base = base & ~geom.cold
    base_touches_wall = _adjacent(base, geom.cold, geom.nx, ny)

    meta = geom.meta
    cell = float(meta.get("cell_size_m", [hx, hy])[0])
    return {
        "version": meta.get("geometry_version"),
        "grid": {"nx": geom.nx, "ny": ny, "hx_mm": hx * 1e3, "hy_mm": hy * 1e3,
                 "thickness_mm": t * 1e3, "nodes": geom.n_nodes,
                 "refine_ratio": [round((geom.nx - 1) / lattice_shape(p7)[0], 6),
                                  round((ny - 1) / lattice_shape(p7)[1], 6)]},
        "counts": {
            "design": int(geom.design.sum()),
            "free_design": int(geom.free_design_idx.size),
            "fixed_solid": int(geom.fixed_solid.sum()),
            "fixed_void": int(geom.fixed_void.sum()),
            "source": int(geom.source.sum()),
            "cold": int(geom.cold.sum()) if geom.cold is not None else 0,
            "eval": int(geom.eval_surface.sum()),
        },
        "areas_mm2": {
            "domain": (geom.xs[-1] - geom.xs[0]) * (geom.ys[-1] - geom.ys[0]) * 1e6,
            "design": float(geom.design.sum() * hx * hy * 1e6),
            "cold_wall": float((geom.cold.sum() if geom.cold is not None else 0)
                               * hx * hy * 1e6),
            "source_total": float(geom.source.sum() * hx * hy * 1e6),
        },
        "heat": {
            "power_die1_W": meta.get("power_die1_W"),
            "power_die2_W": meta.get("power_die2_W"),
            "power_total_W": meta.get("power_total_W"),
            "die_flux_W_cm2": meta.get("die_flux_W_cm2"),
            "power_ratio_die2_over_die1": meta.get("power_ratio_die2_over_die1"),
            "power_scale": meta.get("power_scale"),
        },
        "checks": {
            "source_in_design": int((geom.source & geom.design).sum()),
            "source_in_void": int((geom.source & geom.fixed_void).sum()),
            "eval_subset_of_source": bool(np.all(geom.eval_surface <= geom.source)),
            "eval_adjacent_to_design": _adjacent(geom.eval_surface, geom.design,
                                                 geom.nx, ny),
            "eval_row_y_mm": float(meta.get("eval_row_y_m", 0.0)) * 1e3,
            "eval_row_is_single_plane": bool(
                np.unique(np.round(yf[geom.eval_surface], 12)).size == 1),
            "each_die_connected_to_sink": conn,
            "all_dies_connected": bool(all(conn)),
            "base_plate_touches_cold_wall": bool(base_touches_wall),
            "design_nodes_reachable_from_sink": int((geom.design & reach).sum()),
            "design_nodes_total": int(geom.design.sum()),
            "solid_components": int(ncomp),
            "min_feature_design_cells": 1.0,
            "min_feature_grid_cells": float(cell / max(hx, hy)),
            "cold_wall_at_right_edge": bool(
                geom.cold is not None and geom.cold.any()
                and float(X.ravel()[geom.cold].min())
                >= geom.xs[-1] - 2.0 * cell - 1e-9),
            "cold_wall_x_range_mm": (
                [float(X.ravel()[geom.cold].min() * 1e3),
                 float(X.ravel()[geom.cold].max() * 1e3)]
                if geom.cold is not None and geom.cold.any() else None),
        },
        "geometry_hash": geometry_hash(geom, p7),
    }


def _adjacent(a: np.ndarray, b: np.ndarray | None, nx: int, ny: int) -> bool:
    """True if some node of ``a`` is a 4-neighbour of a node of ``b``."""
    if b is None or not np.any(b):
        return False
    A = a.reshape(ny, nx); B = b.reshape(ny, nx)
    up = np.zeros_like(A); up[:-1, :] = B[1:, :]
    dn = np.zeros_like(A); dn[1:, :] = B[:-1, :]
    lf = np.zeros_like(A); lf[:, :-1] = B[:, 1:]
    rt = np.zeros_like(A); rt[:, 1:] = B[:, :-1]
    return bool(np.any(A & (up | dn | lf | rt)))
