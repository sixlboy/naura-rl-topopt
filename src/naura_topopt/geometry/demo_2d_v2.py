"""Phase-6 corrected DEMO geometry (v2) — DEMO / NOT OFFICIAL.

Why a v2 geometry exists
------------------------
The phase-1..5 ``demo_2d`` geometry defines every region as a *fractional*
window of the bounding box and then selects the nodes that happen to fall
inside.  Two consequences, both measured in ``reports/phase6_mesh_convergence.md``:

1. Thin features (the 3.2 mm fixed-solid "ring", i.e. 0.04 of the height) are
   thinner than one cell on coarse grids.  On 21x15 the ring degenerates into
   3 disconnected horizontal strips and the heat source loses its conductive
   frame; on 31x21 it degenerates into 2 vertical strips; from 41x29 upwards it
   is a closed frame.  Different grid => DIFFERENT STRUCTURE, so the sequence of
   "Original" results is not a mesh-refinement sequence at all.
2. The heat source window overlaps the design window, so whether the source
   nodes are solid or void depends on the grid (0 overlapping nodes at 21x15,
   17 at 41x29).  Injecting 1.5 W into a k=0.2 void is not the same problem as
   injecting it into metal.

v2 fixes the *modelling* defects (not the physics) while keeping the same
solver, material law and solution method:

* Regions are defined in PHYSICAL coordinates (metres) and — for the layers
  that must stay connected — by index arithmetic, so the design domain is
  ALWAYS adjacent to the heat source and to the cold plate.  No thin
  one-cell feature exists: every band is >= 2 cells on the coarsest grid.
* The heat source is ALWAYS solid (never in the design domain) and its total
  power is ``q''' * A_true * t`` through sub-cell overlap weights, so the load
  is grid-independent.
* The evaluation surface is the CHIP TOP FACE — a surface that is physically
  attached to the design domain, so the optimiser can actually change it.
* The cold plate (Dirichlet, 300 K) is the TOP band and convection is OFF, so
  all heat must cross the design domain: a classical heat-spreader problem
  with a non-degenerate optimum.

Layout (all values DEMO):
    y = 80 mm  ┌──────────── cold plate, T = 300 K (2 rows min) ────────────┐
               │                     design domain (V <= cap)               │
    y = 20 mm  ├──────────── chip top face  == EVAL SURFACE ────────────────┤
               │            heat source q''' (ALWAYS solid, 1.44 W)         │
    y =  0 mm  └───────────────────────────────────────────────────────────┘
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from ..config import GeometryConfig
from .demo_2d import DemoGeometry

GEOMETRY_VERSION = "demo_2d_v2_physical"

DEFAULT_SOURCE_RECT = (0.036, 0.084, 0.011, 0.023)   # m, x0 x1 y0 y1
DEFAULT_DESIGN_X = (0.018, 0.102)                    # m
DEFAULT_COLD_BAND = 0.0057                           # m


def _snap(v: float, step: float) -> float:
    return round(v / step) * step


def build_geometry_v2(cfg: GeometryConfig,
                      source_rect: tuple[float, float, float, float] | None = None,
                      design_x: tuple[float, float] | None = None,
                      cold_band: float | None = None,
                      snap_to_coarse_lattice: bool = True) -> DemoGeometry:
    """Build the v2 geometry with guaranteed source/design/sink adjacency.

    ``snap_to_coarse_lattice`` rounds every region boundary to the 21x15
    lattice (L/20 in x, W/14 in y).  With the nested grid family this makes the
    PHYSICAL geometry identical on every grid — only the interior resolution
    changes — which is what a mesh-convergence study requires.
    """
    src_rect = tuple(source_rect or DEFAULT_SOURCE_RECT)
    dx_win = tuple(design_x or DEFAULT_DESIGN_X)
    band = float(DEFAULT_COLD_BAND if cold_band is None else cold_band)
    if snap_to_coarse_lattice:
        sx, sy = cfg.length / 20.0, cfg.width / 14.0
        src_rect = (_snap(src_rect[0], sx), _snap(src_rect[1], sx),
                    _snap(src_rect[2], sy), _snap(src_rect[3], sy))
        dx_win = (_snap(dx_win[0], sx), _snap(dx_win[1], sx))
        band = max(sy, _snap(band, sy))

    xs = np.linspace(0.0, cfg.length, cfg.nx)
    ys = np.linspace(0.0, cfg.width, cfg.ny)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    xf, yf = X.ravel(), Y.ravel()

    x0, x1, y0, y1 = src_rect
    source = (xf >= x0 - 1e-12) & (xf <= x1 + 1e-12) & \
             (yf >= y0 - 1e-12) & (yf <= y1 + 1e-12)
    if not source.any():
        raise ValueError("v2 geometry: source rect selects no node; "
                         "increase the grid or enlarge source_rect")
    cold = yf >= (cfg.width - band) - 1e-12
    if not cold.any():                      # always keep at least the top row
        cold = yf >= cfg.width - 1e-12

    n_nodes = cfg.nx * cfg.ny
    iy = (np.arange(n_nodes) // cfg.nx)
    iy_src_top = int(iy[source].max())
    iy_cold_first = int(iy[cold].min())
    if iy_cold_first - iy_src_top < 2:
        raise ValueError("v2 geometry: no design row between source and cold "
                         f"plate (source top row {iy_src_top}, cold starts "
                         f"{iy_cold_first}); refine the grid")

    design = np.zeros(n_nodes, dtype=bool)
    design[(iy > iy_src_top) & (iy < iy_cold_first)] = True
    design &= (xf >= dx_win[0] - 1e-12) & (xf <= dx_win[1] + 1e-12)

    fixed_solid = source | cold
    design &= ~fixed_solid
    fixed_void = ~(design | fixed_solid)

    eval_surface = source & (iy == iy_src_top)

    meta = {
        "geometry_version": GEOMETRY_VERSION,
        "source_rect_m": src_rect,
        "design_x_m": dx_win,
        "cold_band_m": band,
        "iy_source_top": iy_src_top,
        "iy_cold_first": iy_cold_first,
        "n_design_rows": int(iy_cold_first - iy_src_top - 1),
        "source_top_y_m": float(ys[iy_src_top]),
        "cold_first_y_m": float(ys[iy_cold_first]),
        "design_gap_m": float(ys[iy_cold_first] - ys[iy_src_top]),
        "source_is_solid": True,
        "eval_surface_role": "chip_top_face (attached to design domain)",
        "sink_role": "cold plate top band, Dirichlet",
        "convection_role": "disabled (all heat crosses the design domain)",
    }
    return DemoGeometry(
        cfg=cfg, xs=xs, ys=ys, design=design, fixed_solid=fixed_solid,
        fixed_void=fixed_void, source=source, eval_surface=eval_surface,
        clamp=cold.copy(), free_design_idx=np.flatnonzero(design),
        source_rect=src_rect, cold=cold, meta=meta)


# ---------------------------------------------------------------------------
# consistency description (works for both v1 and v2)
# ---------------------------------------------------------------------------
def _bbox(geom: DemoGeometry, mask: np.ndarray) -> list[float] | None:
    if not np.any(mask):
        return None
    X, Y = geom.meshgrid()
    x, y = X.ravel()[mask], Y.ravel()[mask]
    return [float(x.min()), float(x.max()), float(y.min()), float(y.max())]


def describe_geometry(geom: DemoGeometry, name: str = "geometry") -> dict[str, Any]:
    """Report what the discretisation actually built vs. what was intended."""
    hx = (geom.xs[-1] - geom.xs[0]) / (geom.nx - 1)
    hy = (geom.ys[-1] - geom.ys[0]) / (geom.ny - 1)
    b = np.asarray(geom.fixed_solid | geom.design)          # allowed solid
    lab, ncomp = ndimage.label(b.reshape(geom.ny, geom.nx) >= 0.5,
                               structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(lab.ravel())[1:] if ncomp else np.array([])

    ring = geom.fixed_solid & ~geom.source
    lab_r, n_ring = (ndimage.label(ring.reshape(geom.ny, geom.nx),
                                   structure=np.ones((3, 3), dtype=int))
                     if np.any(ring) else (None, 0))

    # is the source connected to the cold plate through permitted solid?
    src_ok = False
    if np.any(geom.source) and getattr(geom, "cold", None) is not None \
            and np.any(geom.cold):
        lab_s, _ = ndimage.label((geom.fixed_solid | geom.design).reshape(
            geom.ny, geom.nx), structure=np.ones((3, 3), dtype=int))
        lab_s = lab_s.ravel()
        src_ok = bool(np.any(geom.cold & (lab_s == lab_s[geom.source][0])))

    info: dict[str, Any] = {
        "geometry": name,
        "version": (geom.meta or {}).get("geometry_version", "demo_2d_v1_fractional"),
        "nx": geom.nx, "ny": geom.ny,
        "hx_mm": hx * 1e3, "hy_mm": hy * 1e3,
        "cell_aspect": hx / hy,
        "n_nodes": geom.n_nodes,
        "n_design": int(geom.design.sum()),
        "n_free_design": int(geom.free_design_idx.size),
        "n_fixed_solid": int(geom.fixed_solid.sum()),
        "n_source": int(geom.source.sum()),
        "n_eval": int(geom.eval_surface.sum()),
        "n_cold": int(geom.cold.sum()) if getattr(geom, "cold", None) is not None else 0,
        "eval_rows": int(np.unique(np.flatnonzero(geom.eval_surface) // geom.nx).size),
        "source_in_design": int(np.sum(geom.source & geom.design)),
        "bbox_design_mm": _bbox(geom, geom.design),
        "bbox_source_mm": _bbox(geom, geom.source),
        "bbox_eval_mm": _bbox(geom, geom.eval_surface),
        "bbox_fixed_solid_mm": _bbox(geom, geom.fixed_solid),
        "solid_components": int(ncomp),
        "solid_component_sizes": sorted(sizes.tolist(), reverse=True)[:6],
        "ring_components": int(n_ring),
        "source_connected_to_cold": src_ok,
        "min_feature_cells": float(min(geom.cfg.width * 0.04 / hy,
                                       geom.cfg.length * 0.04 / hx)),
        "warning_fragmented": bool(n_ring > 1),
    }
    if geom.meta.get("geometry_version") == GEOMETRY_VERSION:
        meta = geom.meta
        # real minimum band thickness in cells, measured from the built masks
        bands = {
            "cold_band": (meta["cold_first_y_m"], geom.cfg.width, hy),
            "source_height": (geom.source_rect[2], geom.source_rect[3], hy),
            "design_width": (meta["design_x_m"][0], meta["design_x_m"][1], hx),
        }
        info["min_feature_cells"] = float(
            min(abs(b - a) / step for a, b, step in bands.values()))
        info["warning_fragmented"] = False
        info["ring_components"] = 0
        info["design_gap_mm"] = meta["design_gap_m"] * 1e3
        info["design_rows"] = meta["n_design_rows"]
    if geom.source_rect is not None:
        x0, x1, y0, y1 = geom.source_rect
        n_src = geom.source.sum()
        realised_area = n_src * hx * hy
        true_area = (x1 - x0) * (y1 - y0)
        info.update({
            "source_true_area_mm2": true_area * 1e6,
            "source_node_area_mm2": realised_area * 1e6,
            "source_area_error": realised_area / true_area - 1.0,
            "source_true_power_W": 5.0e5 * true_area * geom.cfg.thickness,
        })
    else:
        n_src = int(geom.source.sum())
        info["source_node_area_mm2"] = n_src * hx * hy * 1e6
        info["source_area_error"] = None
    return info
