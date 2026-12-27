"""Phase-8 model v4 — three switchable dies on a plate cooled from BOTH ends.

DEMO / NOT OFFICIAL.

Why a v4 geometry exists
------------------------
Model v3 (``demo_2d_v3``) answered "is layout consequential at all" — yes, but
only 0.383 K / 7.1 % of the objective, and the optimal layout did not change
when the *ratio* of the two die powers changed.  Phase 7 therefore could not
decide whether a policy would ever be useful, because the only varied condition
(``die2/die1`` power ratio) left the topology invariant.

v4 keeps the v3 solver, material law, lattice representation and every
grid-invariance rule, and changes only the *engineering scenario* in ways that
make the load case itself a first-class variable:

    y = 80 mm  ┌─────────────── clearance to lid (still air) ──────────────┐
               │                                                        │
               │  design domain (spreader)          ┌──────┐             │
               │                                    │ boss │             │
    y = 12 mm  ├────────────────────────────────────┴──────┴─────────────┤
               │  die 1   ┊   die 2   ┊   die 3   ┊      ┊                │
    y =  0 mm  └────────── housing base plate (must-keep link) ───────────┘
              x=0                                                       x=120
               ▓▓                                                       ▓▓
            left cold plate                                    right cold plate

1. **Three identical dies** at x = 28 / 60 / 92 mm.  A single die has one
   answer; two dies have two; three dies let "left", "centre", "right",
   "both ends" and "uneven" be *physically different* heat-load cases with the
   same total power.
2. **Two real cooling interfaces**, one at each end, modelled as Robin
   boundaries (``1/h_eq = 1/h_fluid + R_contact``) with an explicit contact
   area.  Switching a wall off means setting ``h = 0`` on a surface that
   genuinely exists, **not** pinning a Dirichlet temperature on a surface with
   no cold plate behind it.  Each wall therefore reports its own rejected
   power, and the energy balance is checked per wall.
3. **The die set is mirror-symmetric about x = 60 mm**, the midpoint of the two
   wall faces (x = 8 mm and x = 112 mm).  "Left-dominant" and "right-dominant"
   loads are therefore geometrically interchangeable, so any measured
   left/right asymmetry is a numerical artefact that can be quantified rather
   than a modelling bias that cannot.
4. **The v3 isolation-trench defect is fixed.**  In v3 the trench lay *inside*
   the carrier box, so ``trench & ~fixed_solid`` was empty and the two dies
   stayed thermally shorted through a solid 4 mm carrier strip.  In v4 the
   carrier is explicitly built **minus** the isolation gaps, so the dies
   exchange heat only through the base plate and through whatever the design
   domain connects.  (v3 is frozen and is not modified.)

Everything is defined as NODE INDEX RANGES on the coarse 30 x 20 lattice, and
every evaluation grid is an exact integer refinement of that lattice, so the
physical geometry, source area and cooling area are identical on 31x21, 61x41,
121x81 and 241x161.
"""
from __future__ import annotations

import copy
import hashlib
from typing import Any, Iterable

import numpy as np
from scipy import ndimage

from ..config import GeometryConfig, Phase8Config
from .demo_2d import DemoGeometry
from .demo_2d_v3 import (lattice_coords, lattice_nodes, lattice_shape,
                         refine_ratio, region_rect, replicate_lattice,
                         to_lattice)

GEOMETRY_VERSION = "demo_2d_v4_three_die_dual_sink"

Region = tuple[tuple[int, int] | None, tuple[int, int] | None]


# ---------------------------------------------------------------------------
def slot_rects(gcfg: GeometryConfig, p8: Phase8Config
               ) -> list[tuple[float, float, float, float]]:
    """Physical box of each die slot (metres), in slot order."""
    return [region_rect(gcfg, p8, (sl, p8.device_j)) for sl in p8.source_slots]


def slot_areas_m2(gcfg: GeometryConfig, p8: Phase8Config) -> list[float]:
    out = []
    for (x0, x1, y0, y1) in slot_rects(gcfg, p8):
        out.append((x1 - x0) * (y1 - y0))
    return out


def region_table(gcfg: GeometryConfig, p8: Phase8Config) -> dict[str, dict[str, Any]]:
    """Physical description of every region (used by reports and figures)."""
    specs: dict[str, tuple[Region, str, str]] = {
        "cold_left":   ((p8.cold_left_i, None), "fixed_solid",
                        "left liquid cold plate face (Robin, switchable)"),
        "cold_right":  ((p8.cold_right_i, None), "fixed_solid",
                        "right liquid cold plate face (Robin, switchable)"),
        "base_plate":  ((p8.base_i, p8.base_j), "fixed_solid",
                        "housing base plate, must-keep mechanical link"),
        "device_band": ((p8.device_i, p8.device_j), "fixed_solid",
                        "die carrier (isolation gaps subtracted)"),
        "design_domain": ((p8.design_i, p8.design_j), "design",
                          "heat-spreader volume"),
    }
    for k, (i0, i1) in enumerate(p8.source_slots):
        specs[f"source_slot{k + 1}"] = ((p8.source_slots[k], p8.device_j),
                                        "fixed_solid", f"die slot {k + 1}")
    for k, (j0, j1) in enumerate(isolation_gaps(p8)):
        # the gaps are full-width strips, so only the j (y) range is constrained
        specs[f"isolation_gap{k + 1}"] = ((None, (j0, j1)), "fixed_void",
                                          f"die-to-die isolation gap {k + 1}")
    for k, (i0, i1, j0, j1) in enumerate(p8.obstacles):
        specs[f"obstacle_{k + 1}"] = (((i0, i1), (j0, j1)), "fixed_void",
                                      f"cannot-fill obstacle {k + 1}")
    out: dict[str, dict[str, Any]] = {}
    for name, (key, kind, why) in specs.items():
        x0, x1, y0, y1 = region_rect(gcfg, p8, key)
        out[name] = {"kind": kind, "why": why,
                     "x_m": [x0, x1], "y_m": [y0, y1],
                     "size_mm": [(x1 - x0) * 1e3, (y1 - y0) * 1e3],
                     "area_mm2": (x1 - x0) * (y1 - y0) * 1e6}
    return out


def isolation_gaps(p8: Phase8Config) -> list[tuple[int, int]]:
    """Node ranges strictly between consecutive die slots."""
    slots = sorted(p8.source_slots)
    return [(slots[k][1] + 1, slots[k + 1][0] - 1)
            for k in range(len(slots) - 1)]


# ---------------------------------------------------------------------------
def build_geometry_v4(gcfg: GeometryConfig, p8: Phase8Config,
                      powers_W: Iterable[float] | None = None,
                      sink_left_h: float | None = None,
                      sink_right_h: float | None = None) -> DemoGeometry:
    """Build the v4 geometry for ONE operating condition on ``gcfg``'s grid.

    ``powers_W`` is the absolute power of each die slot (0 = not energised).
    Only energised slots emit heat and only they define the working surface;
    every slot stays solid because the silicon die is still there mechanically.

    Per-node source weights are stored on the geometry
    (``meta['source_weight_full']``) so the solver injects exactly ``P_k`` into
    slot ``k`` on ANY grid.
    """
    nx, ny = gcfg.nx, gcfg.ny
    xs = np.linspace(0.0, gcfg.length, nx)
    ys = np.linspace(0.0, gcfg.width, ny)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    xf, yf = X.ravel(), Y.ravel()
    n = nx * ny

    def box(reg: Region) -> np.ndarray:
        x0, x1, y0, y1 = region_rect(gcfg, p8, reg)
        return ((xf >= x0 - 1e-12) & (xf <= x1 + 1e-12)
                & (yf >= y0 - 1e-12) & (yf <= y1 + 1e-12))

    powers = list(powers_W if powers_W is not None else
                  [p8.total_power_W / len(p8.source_slots)] * len(p8.source_slots))
    if len(powers) != len(p8.source_slots):
        raise ValueError(f"powers_W has {len(powers)} entries but the geometry "
                         f"defines {len(p8.source_slots)} die slots")
    if sum(powers) <= 0:
        raise ValueError("v4: at least one die must be energised")

    h_left = float(p8.sink_nominal_h if sink_left_h is None else sink_left_h)
    h_right = float(p8.sink_nominal_h if sink_right_h is None else sink_right_h)
    if h_left <= 0 and h_right <= 0:
        raise ValueError("v4: at least one cooling wall must be active, "
                         "otherwise the steady problem has no sink")

    cold_left = box((p8.cold_left_i, None))
    cold_right = box((p8.cold_right_i, None))
    base = box((p8.base_i, p8.base_j))
    device = box((p8.device_i, p8.device_j))
    obstacles = np.zeros(n, dtype=bool)
    for (i0, i1, j0, j1) in p8.obstacles:
        obstacles |= box(((i0, i1), (j0, j1)))
    design_box = box((p8.design_i, p8.design_j))
    slots = [box((sl, p8.device_j)) for sl in p8.source_slots]
    gaps = [box((gp, p8.device_j)) for gp in isolation_gaps(p8)]

    # ---- FIX vs v3: the isolation gaps must be SUBTRACTED from the carrier --
    # In v3 the trench sat inside the carrier box and `fixed_void = trench &
    # ~fixed_solid` was empty, so the dies were shorted by the carrier itself.
    gap_any = np.zeros(n, dtype=bool)
    for g in gaps:
        gap_any |= g
    device = device & ~gap_any

    fixed_solid = cold_left | cold_right | base | device
    for s in slots:
        fixed_solid = fixed_solid | s
    fixed_void = (gap_any | obstacles) & ~fixed_solid
    design = design_box & ~fixed_solid & ~fixed_void
    # everything not classified becomes void (guarantees a partition)
    fixed_void = fixed_void | ~(design | fixed_solid | fixed_void)

    active = [s & (p > 0) for s, p in zip(slots, powers)]
    group_list = [(k, active[k]) for k in range(len(slots))
                  if float(powers[k]) > 0.0 and bool(active[k].any())]
    if not group_list:
        raise ValueError("v4 geometry: no active die selected any node — the "
                         f"grid is too coarse for nx={nx}, ny={ny}")
    groups = [g for _, g in group_list]
    group_powers = [float(powers[k]) for k, _ in group_list]
    source = np.zeros(n, dtype=bool)
    for g in groups:
        source |= g

    yl = lattice_coords(gcfg, p8)[1]
    y_top = float(yl[p8.device_j[1]])
    eval_surface = source & (np.abs(yf - y_top) <= 1e-12)
    if not eval_surface.any():
        raise ValueError("v4 geometry: empty working surface — check device_j")

    # ---- grid-invariant source weights -----------------------------------
    a_slots = slot_areas_m2(gcfg, p8)
    t = float(gcfg.thickness)
    q_ref = float(sum(powers)) / (sum(a_slots) * t)
    hx = float(xs[1] - xs[0]); hy = float(ys[1] - ys[0])
    cell_area = hx * hy * t
    w = np.zeros(n, dtype=float)
    for g, p in zip(groups, group_powers):
        w[g] = p / (q_ref * cell_area * int(g.sum()))

    meta = {
        "geometry_version": GEOMETRY_VERSION,
        "lattice_cells": list(lattice_shape(p8)),
        "lattice_nodes": list(lattice_nodes(p8)),
        "slot_powers_W": [float(p) for p in powers],
        "group_powers_W": group_powers,
        "slot_areas_m2": [float(a) for a in a_slots],
        "slot_flux_W_cm2": [float(p) / (a * 1e4) if a > 0 else 0.0
                            for p, a in zip(powers, a_slots)],
        "power_total_W": float(sum(powers)),
        "n_active_dies": int(len(groups)),
        "active_slot_index": [int(k) for k, _ in group_list],
        "sink_left_h_W_m2K": h_left,
        "sink_right_h_W_m2K": h_right,
        "wall_area_m2": float(p8.wall_area_m2),
        "T_coolant_K": float(p8.T_coolant_K),
        "eval_row_y_m": y_top,
        "eval_role": "die-attach interface of the ENERGIZED dies",
        "must_keep_mechanical": "housing base plate (j = 0..1) + die carrier",
        "convection": "disabled (cooling is Robin on the two end walls)",
        "source_weight_full": w,
        "gap_mask": gap_any,
        "q_ref_W_m3": q_ref,
        "cell_volume_m3": cell_area,
    }
    geom = DemoGeometry(
        cfg=gcfg, xs=xs, ys=ys, design=design, fixed_solid=fixed_solid,
        fixed_void=fixed_void, source=source, eval_surface=eval_surface,
        clamp=base.copy(), free_design_idx=np.flatnonzero(design),
        source_rect=None, cold=(cold_left | cold_right), meta=meta,
        source_groups=groups)
    return geom


# ---------------------------------------------------------------------------
def wall_groups(geom: DemoGeometry, p8: Phase8Config) -> list[dict[str, Any]]:
    """Robin group per ACTIVE cooling wall, on the grid's outer face.

    The cooled surface is the **outer face** of each end wall (only the nodes
    with ``i = 0`` / ``i = nx-1``).  Applying the equivalent conductance there
    lets the 8 mm of wall metal conduct, which is what a real cold plate does,
    and keeps the total surface conductance ``h * A`` identical on every grid.
    """
    nx, ny = geom.nx, geom.ny
    idx = np.arange(geom.n_nodes).reshape(ny, nx)
    T = float(p8.T_coolant_K)
    out: list[dict[str, Any]] = []
    for name, h in (("cold_left", float(geom.meta["sink_left_h_W_m2K"])),
                    ("cold_right", float(geom.meta["sink_right_h_W_m2K"]))):
        if h <= 0.0:
            continue
        face = idx[:, 0] if name == "cold_left" else idx[:, -1]
        out.append({"name": name, "idx": face.ravel(), "T_inf": T,
                    "h": h, "area_m2": float(p8.wall_area_m2),
                    "g_total": h * float(p8.wall_area_m2)})
    return out


def replicate_lattice_v4(f_lat: np.ndarray, gcfg: GeometryConfig,
                         p8: Phase8Config) -> np.ndarray:
    """Exact node replication (lattice -> grid), kept on the v3 ``floor`` map.

    Two properties are wanted at once: (a) every lattice node is copied to the
    SAME number of fine nodes, so the replicated mask keeps the coarse mask's
    material area and the cold-wall columns keep their thickness, and (b) the
    map is mirror-consistent, so a symmetric lattice mask stays symmetric.

    They cannot both hold.  ``n = n_coarse * s + 1`` fine nodes over
    ``n_coarse + 1`` lattice nodes forces exactly one lattice node to receive
    ``s - 1`` nodes instead of ``s``.  ``floor(k/s)`` puts that light node at the
    far end (the outer cold-wall face); moving it to the mirror axis makes the
    masks exactly symmetric but redistributes nodes mid-domain, which was
    measured to break the left/right physics far more (A1-left vs A2-right gap
    grew from 0.036 K to 14.5 K at 60 cells) than the end effect it removes.

    So v4 keeps the uniform ``floor`` map — identical to v3, so the frozen v3
    results and this one share one discretisation — and instead DISCLOSES the
    residual asymmetry with its measured physical consequence (audit W7).  A
    left/right difference smaller than that floor is not called real anywhere in
    the phase-8 reports.
    """
    return replicate_lattice(np.asarray(f_lat, dtype=float), gcfg, p8)


def scaled_geometry_v4(gcfg: GeometryConfig, p8: Phase8Config, cells: int,
                       powers_W: Iterable[float] | None = None,
                       sink_left_h: float | None = None,
                       sink_right_h: float | None = None
                       ) -> tuple[DemoGeometry, GeometryConfig]:
    """Geometry on a grid with ``cells`` cells in x (nested family), masks replicated."""
    nxc, nyc = lattice_shape(p8)
    if cells % nxc:
        raise ValueError(f"cells={cells} must be a multiple of the lattice "
                         f"x-cells ({nxc})")
    f = cells // nxc
    gcfg2 = gcfg.model_copy(update={"nx": cells + 1, "ny": nyc * f + 1})
    g = build_geometry_v4(gcfg2, p8, powers_W, sink_left_h, sink_right_h)
    lat = build_geometry_v4(
        gcfg.model_copy(update={"nx": nxc + 1, "ny": nyc + 1}),
        p8, powers_W, sink_left_h, sink_right_h)
    out = copy.deepcopy(g)
    for name in ("design", "fixed_solid", "fixed_void", "source",
                 "eval_surface", "cold", "clamp"):
        src = getattr(lat, name, None)
        if src is None:
            continue
        out.__dict__[name] = replicate_lattice_v4(
            np.asarray(src, dtype=float), gcfg2, p8) >= 0.5
    out.__dict__["free_design_idx"] = np.flatnonzero(out.design)
    out.__dict__["source_groups"] = [
        replicate_lattice_v4(gr.astype(float), gcfg2, p8) >= 0.5
        for gr in lat.source_groups]
    out.__dict__["meta"] = dict(g.meta)
    out.meta["masks_from_lattice"] = True
    out.meta["lattice_nodes_total"] = int(lat.n_nodes)
    out.meta["replication"] = "uniform_floor"
    return out, gcfg2


# ---------------------------------------------------------------------------
def geometry_hash(geom: DemoGeometry, p8: Phase8Config) -> str:
    """Stable hash of the physical masks + the load/cooling condition."""
    nxc, nyc = lattice_shape(p8)
    lat = build_geometry_v4(
        geom.cfg.model_copy(update={"nx": nxc + 1, "ny": nyc + 1}), p8,
        geom.meta.get("slot_powers_W"),
        geom.meta.get("sink_left_h_W_m2K"),
        geom.meta.get("sink_right_h_W_m2K"))
    h = hashlib.sha256()
    h.update(np.asarray(GEOMETRY_VERSION, dtype="S").tobytes())
    for name in ("design", "fixed_solid", "fixed_void", "source",
                 "eval_surface", "cold"):
        h.update(np.packbits(np.asarray(getattr(lat, name),
                                        dtype=bool).ravel()).tobytes())
    h.update(np.asarray(lat.meta["slot_powers_W"], dtype=float).tobytes())
    h.update(np.asarray([lat.meta["sink_left_h_W_m2K"],
                         lat.meta["sink_right_h_W_m2K"]], dtype=float).tobytes())
    return h.hexdigest()[:16]


def describe_v4(geom: DemoGeometry, p8: Phase8Config) -> dict[str, Any]:
    """Audit what the discretisation actually built (not what was intended)."""
    hx = (geom.xs[-1] - geom.xs[0]) / (geom.nx - 1)
    hy = (geom.ys[-1] - geom.ys[0]) / (geom.ny - 1)
    X, Y = geom.meshgrid()
    yf = Y.ravel()
    allowed = geom.fixed_solid | geom.design
    lab, ncomp = ndimage.label(allowed.reshape(geom.ny, geom.nx),
                               structure=np.ones((3, 3), dtype=int))
    lab = lab.ravel()
    groups = geom.source_groups or [geom.source]
    reach = (np.isin(lab, np.unique(lab[geom.cold]))
             if geom.cold is not None and geom.cold.any()
             else np.zeros(geom.n_nodes, dtype=bool))
    conn = [bool(g.any() and geom.cold is not None
                 and np.any(geom.cold & np.isin(lab, np.unique(lab[g]))))
            for g in groups]
    meta = geom.meta
    return {
        "version": meta.get("geometry_version"),
        "grid": {"nx": geom.nx, "ny": geom.ny, "hx_mm": hx * 1e3,
                 "hy_mm": hy * 1e3, "thickness_mm": geom.cfg.thickness * 1e3,
                 "nodes": geom.n_nodes},
        "counts": {"design": int(geom.design.sum()),
                   "fixed_solid": int(geom.fixed_solid.sum()),
                   "fixed_void": int(geom.fixed_void.sum()),
                   "source": int(geom.source.sum()),
                   "cold": int(geom.cold.sum()),
                   "eval": int(geom.eval_surface.sum())},
        "regions_mm2": {k: v["area_mm2"]
                        for k, v in region_table(geom.cfg, p8).items()},
        "heat": {"slot_powers_W": meta.get("slot_powers_W"),
                 "power_total_W": meta.get("power_total_W"),
                 "slot_flux_W_cm2": meta.get("slot_flux_W_cm2"),
                 "n_active_dies": meta.get("n_active_dies"),
                 "sink_left_h_W_m2K": meta.get("sink_left_h_W_m2K"),
                 "sink_right_h_W_m2K": meta.get("sink_right_h_W_m2K"),
                 "wall_area_m2": meta.get("wall_area_m2")},
        "checks": {
            "source_in_design": int((geom.source & geom.design).sum()),
            "source_in_void": int((geom.source & geom.fixed_void).sum()),
            "eval_subset_of_source": bool(np.all(geom.eval_surface <= geom.source)),
            "eval_is_single_row": bool(
                np.unique(np.round(yf[geom.eval_surface], 12)).size == 1),
            "each_active_die_connected_to_a_wall": conn,
            "design_nodes_reachable_from_walls": int((geom.design & reach).sum()),
            "design_nodes_total": int(geom.design.sum()),
            "isolation_gaps_are_void": bool(
                not np.any(np.asarray(meta.get("gap_mask"), dtype=bool)
                           & geom.fixed_solid)),
            "solid_components": int(ncomp),
        },
        "geometry_hash": geometry_hash(geom, p8),
    }


def mirror_check(geom: DemoGeometry) -> dict[str, Any]:
    """Quantify how far the built masks are from exact left/right symmetry."""
    nx, ny = geom.nx, geom.ny
    out: dict[str, Any] = {}
    for name in ("design", "fixed_solid", "source", "cold", "eval_surface"):
        m = np.asarray(getattr(geom, name), dtype=bool).reshape(ny, nx)
        mirrored = m[:, ::-1]
        out[name] = {"symmetric": bool(np.array_equal(m, mirrored)),
                     "differing_nodes": int(np.sum(m != mirrored))}
    return out
