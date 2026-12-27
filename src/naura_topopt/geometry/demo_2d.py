"""Configurable 2D thermal-control-part DEMO geometry (NOT OFFICIAL).

Structured nodal grid.  Region masks are boolean arrays of shape (ny, nx)
flattened in row-major C order (index = iy*nx + ix).  The design grid and the
solver grid coincide 1:1 in the DEMO; :meth:`design_to_field` performs the
mapping and :meth:`field_to_design` its inverse so the interface is explicit
and can later be generalised to a non-matching design mesh.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..constants import DEMO
from ..config import GeometryConfig


@dataclass
class DemoGeometry:
    cfg: GeometryConfig
    xs: np.ndarray                 # (nx,) node x coords, m
    ys: np.ndarray                 # (ny,) node y coords, m
    design: np.ndarray             # (N,) bool, topological design nodes
    fixed_solid: np.ndarray        # (N,) bool, never removed
    fixed_void: np.ndarray         # (N,) bool, always void
    source: np.ndarray             # (N,) bool, volumetric heat region
    eval_surface: np.ndarray       # (N,) bool, temperature evaluation nodes
    clamp: np.ndarray              # (N,) bool, mechanical constraint (COMSOL)
    free_design_idx: np.ndarray    # indices of design nodes that may vary
    # -- phase-6 additions (default None keeps phase-1..5 behaviour) --------
    source_rect: tuple[float, float, float, float] | None = None  # m, x0,x1,y0,y1
    cold: np.ndarray | None = None      # (N,) bool, cold-plate (Dirichlet) nodes
    meta: dict[str, Any] = field(default_factory=dict)
    # -- phase-7 additions -------------------------------------------------
    # one boolean mask per heat source group, so per-source power and per-source
    # temperature can be reported separately (v3 has two dies).
    source_groups: list[np.ndarray] | None = None

    @property
    def nx(self) -> int:
        return len(self.xs)

    @property
    def ny(self) -> int:
        return len(self.ys)

    @property
    def n_nodes(self) -> int:
        return self.nx * self.ny

    @property
    def n_design(self) -> int:
        return int(self.free_design_idx.size)

    # -- coordinate helpers -------------------------------------------------
    def meshgrid(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.xs, self.ys, indexing="xy")

    def xy(self, idx: int | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
        flat = np.asarray(idx)
        iy = flat // self.nx
        ix = flat % self.nx
        return self.xs[ix], self.ys[iy]

    def _window_mask(self, window: tuple[float, float, float, float]) -> np.ndarray:
        """window given as fractions (x0,x1,y0,y1) of domain -> flat bool."""
        X, Y = self.meshgrid()
        x0, x1, y0, y1 = window
        fx = (X - self.xs[0]) / (self.xs[-1] - self.xs[0])
        fy = (Y - self.ys[0]) / (self.ys[-1] - self.ys[0])
        m = (fx >= x0 - 1e-12) & (fx <= x1 + 1e-12) & \
            (fy >= y0 - 1e-12) & (fy <= y1 + 1e-12)
        return m.ravel()

    # -- design <-> field mapping -------------------------------------------
    def design_to_field(self, rho_design: np.ndarray,
                        fill_solid: float = 1.0, fill_void: float = 0.0) -> np.ndarray:
        """Map a free-design vector to a full nodal density field."""
        field = np.full(self.n_nodes, fill_void, dtype=float)
        field[self.fixed_solid] = fill_solid
        field[self.fixed_void] = fill_void
        field[self.design] = 0.0
        field[self.free_design_idx] = np.asarray(rho_design, dtype=float)
        return field

    def field_to_design(self, field: np.ndarray) -> np.ndarray:
        return np.asarray(field).ravel()[self.free_design_idx]

    def summary(self) -> dict[str, Any]:
        return {
            "geometry_kind": self.cfg.kind,
            "provenance": DEMO,
            "nx": self.nx, "ny": self.ny,
            "domain_m": [float(self.xs[-1]-self.xs[0]),
                         float(self.ys[-1]-self.ys[0])],
            "n_design_nodes": self.n_design,
            "n_fixed_solid": int(self.fixed_solid.sum()),
            "n_fixed_void": int(self.fixed_void.sum()),
            "n_source": int(self.source.sum()),
            "n_eval": int(self.eval_surface.sum()),
            "n_clamp": int(self.clamp.sum()),
        }


def build_geometry(cfg: GeometryConfig) -> DemoGeometry:
    """Build a DEMO rectangular/disc geometry from config."""
    if cfg.kind == "rectangle":
        xs = np.linspace(0.0, cfg.length, cfg.nx)
        ys = np.linspace(0.0, cfg.width, cfg.ny)
    else:  # disc representative section -> bounding box with circular masks
        xs = np.linspace(-cfg.length/2, cfg.length/2, cfg.nx)
        ys = np.linspace(-cfg.width/2, cfg.width/2, cfg.ny)

    g0 = object.__new__(DemoGeometry)
    g0.cfg = cfg
    g0.xs, g0.ys = xs, ys

    design = g0._window_mask(cfg.design_window)
    # fixed solid: a ring just outside the design window + source region
    x0, x1, y0, y1 = cfg.design_window
    b = cfg.fixed_solid_border
    ring = g0._window_mask((x0-b, x1+b, y0-b, y1+b)) & ~design
    source = g0._window_mask(cfg.source_window)
    fixed_solid = ring | source
    fixed_solid &= ~design  # design stays design
    eval_surface = g0._window_mask(cfg.eval_window)
    clamp = g0._window_mask(cfg.clamp_window)
    # DEMO fixed void: bottom-left corner triangular-ish region, kept out of
    # design/source/eval to demonstrate masking. Marked as DEMO feature.
    X, Y = g0.meshgrid()
    fx = ((X - xs[0]) / (xs[-1] - xs[0])).ravel()
    fy = ((Y - ys[0]) / (ys[-1] - ys[0])).ravel()
    fixed_void = (fx < 0.08) & (fy < 0.10) & ~design & ~source

    free = design & ~fixed_solid & ~fixed_void
    return DemoGeometry(
        cfg=cfg, xs=xs, ys=ys, design=design, fixed_solid=fixed_solid,
        fixed_void=fixed_void, source=source, eval_surface=eval_surface,
        clamp=clamp, free_design_idx=np.flatnonzero(free),
    )
