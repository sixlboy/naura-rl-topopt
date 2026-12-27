"""P1 — 3-D voxel geometry: material occupancy, surface facets, connectivity.

Design choices that matter
--------------------------
1. **The design lattice is the official 0.1 mm grid.**  ``mask`` is a bool
   array on that lattice; material volume is an exact integer count times
   ``h^3``, so the "volume strictly equal" constraint is enforced on integers
   and can never drift.
2. **The solver mesh is an integer coarsening of the design lattice**
   (:meth:`VoxelGrid.coarsen`).  This is what the task asks for when it says
   "明确区分设计分辨率与物理求解网格".  A coarse cell is solid only if the
   majority of its design voxels are solid, so the coarse geometry stays
   *binary* — no fictitious intermediate densities are invented.
3. **The design envelope is a modelling choice, not an official boundary.**
   The official text names an initial billet and lists additive actions, but
   gives no final spatial bound.  Restricting the design domain to the initial
   cylinder would make volume equality plus non-trivial topology change
   mathematically impossible; a project envelope is therefore necessary for a
   non-trivial optimization.  Its size and anchoring are
   ``PROJECT_ASSUMPTION`` -- see ``spec.UNVERIFIED['ENVELOPE']`` and
   ``official3d.geometry_domains``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

# face order: -x, +x, -y, +y, -z, +z
_AXIS = np.array([0, 0, 1, 1, 2, 2])
_SIGN = np.array([-1, 1, -1, 1, -1, 1])


def _neighbour_count_of(m: np.ndarray) -> np.ndarray:
    """6-connected solid-neighbour count of a boolean occupancy array."""
    mp = np.pad(m, 1, constant_values=False).astype(np.int8)
    nb = (mp[0:-2, 1:-1, 1:-1] + mp[2:, 1:-1, 1:-1]
          + mp[1:-1, 0:-2, 1:-1] + mp[1:-1, 2:, 1:-1]
          + mp[1:-1, 1:-1, 0:-2] + mp[1:-1, 1:-1, 2:])
    return nb.astype(np.int16)


@dataclass
class FacetSet:
    """Exposed boundary faces of a voxel structure.

    ``cells`` are (i,j,k) indices of the solid cell that owns the face,
    ``normals`` are outward unit normals, ``areas`` are ``h^2`` each.
    """

    cells: np.ndarray          # (Nf, 3) int
    axis: np.ndarray           # (Nf,) int in {0,1,2}
    sign: np.ndarray           # (Nf,) int in {-1,+1}
    centers: np.ndarray        # (Nf, 3) float
    normals: np.ndarray        # (Nf, 3) float
    areas: np.ndarray          # (Nf,) float
    h: float
    shape: tuple[int, int, int] = (0, 0, 0)

    def __len__(self) -> int:
        return int(self.cells.shape[0])

    @property
    def total_area(self) -> float:
        return float(self.areas.sum())

    def key_index(self) -> dict:
        """(flat_cell, axis, sign) -> facet id, used by the ray caster."""
        flat = np.ravel_multi_index(self.cells.T, self.shape)
        return {(int(f), int(a), int(s)): i
                for i, (f, a, s) in enumerate(zip(flat, self.axis, self.sign))}


class VoxelGrid:
    """A binary material distribution on a uniform Cartesian lattice.

    Axis convention: ``x`` and ``y`` are radial, ``z`` is the cylinder axis.
    The envelope is a box centred on ``x = y = 0`` spanning ``z in [0, H]``.
    """

    __slots__ = ("mask", "h", "origin", "meta")

    def __init__(self, mask: np.ndarray, h: float,
                 origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 meta: dict | None = None):
        mask = np.ascontiguousarray(mask, dtype=bool)
        if mask.ndim != 3:
            raise ValueError("mask must be 3-D")
        self.mask = mask
        self.h = float(h)
        self.origin = tuple(float(v) for v in origin)
        self.meta = dict(meta or {})

    # -- basic properties --------------------------------------------------
    @property
    def shape(self) -> tuple[int, int, int]:
        return self.mask.shape

    @property
    def n_cells(self) -> int:
        return int(self.mask.sum())

    @property
    def volume(self) -> float:
        return self.n_cells * self.h ** 3

    @property
    def cell_centers(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nx, ny, nz = self.shape
        x = self.origin[0] + (np.arange(nx) + 0.5) * self.h
        y = self.origin[1] + (np.arange(ny) + 0.5) * self.h
        z = self.origin[2] + (np.arange(nz) + 0.5) * self.h
        return x, y, z

    def cell_volume_array(self) -> np.ndarray:
        return np.full(self.shape, self.h ** 3)

    def copy(self) -> "VoxelGrid":
        return VoxelGrid(self.mask.copy(), self.h, self.origin, dict(self.meta))

    # -- volume bookkeeping ------------------------------------------------
    def volume_error_vs(self, v_ref: float) -> dict:
        v = self.volume
        return {
            "volume_m3": v,
            "reference_m3": v_ref,
            "absolute_error_m3": v - v_ref,
            "relative_error": (v - v_ref) / v_ref if v_ref else float("nan"),
            "n_cells": self.n_cells,
            "cell_volume_m3": self.h ** 3,
        }

    # -- connectivity ------------------------------------------------------
    def label_components(self) -> tuple[np.ndarray, int]:
        """6-connected components of the solid phase."""
        lab, n = ndimage.label(self.mask, structure=ndimage.generate_binary_structure(3, 1))
        return lab, int(n)

    def component_sizes(self) -> np.ndarray:
        lab, n = self.label_components()
        if n == 0:
            return np.zeros(0, dtype=int)
        return np.bincount(lab.ravel())[1:]

    def is_single_component(self) -> bool:
        return bool(self.component_sizes().size <= 1 or
                    (self.component_sizes() > 0).sum() <= 1)

    def isolated_cells(self) -> int:
        """Number of solid cells that belong to a component not touching an electrode."""
        if self.n_cells == 0:
            return 0
        lab, n = self.label_components()
        pads = self.meta.get("electrode_cell_labels")
        if pads is None:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            biggest = int(np.argmax(sizes))
            return int(self.n_cells - sizes[biggest])
        keep = set(int(v) for v in pads if v > 0)
        sizes = np.bincount(lab.ravel())
        total_keep = sum(int(sizes[k]) for k in keep if k < sizes.size)
        return int(self.n_cells - total_keep)

    def eroded_core(self, radius_cells: int = 1) -> np.ndarray:
        """Cells that survive erosion by a ``(2r+1)^3`` box (min-feature test)."""
        r = int(radius_cells)
        if r <= 0:
            return self.mask.copy()
        st = np.ones((2 * r + 1,) * 3, dtype=bool)
        return ndimage.binary_erosion(self.mask, structure=st, border_value=0)

    # -- exact integer volume projection -----------------------------------
    def neighbour_count(self) -> np.ndarray:
        """Number of 6-connected solid neighbours per cell (0..6)."""
        return _neighbour_count_of(self.mask)

    def match_cell_count(self, target_cells: int,
                         envelope: np.ndarray | None = None,
                         freeze: np.ndarray | None = None,
                         max_sweeps: int = 4000) -> tuple["VoxelGrid", dict]:
        """Force the **integer** solid-cell count to ``target_cells`` exactly.

        The official volume constraint is "the volume must be strictly equal to
        the raw-material volume".  On a lattice that is an integer statement:
        ``n_cells == n_target``.  A shape generated from a formula (a barrel,
        a fillet, anything with a curved boundary) will almost never hit that
        integer, so the shape has to be *projected* onto the constraint after
        it is rasterised.  This method does exactly that, and it does it in the
        least destructive way available:

        * **removal** takes first the cells with the largest number of exposed
          faces, i.e. the ones sticking out of the surface, so a smooth boundary
          stays smooth;
        * **addition** takes first the cells with the largest number of solid
          neighbours, i.e. the ones filling a concavity, so no whisker is grown.

        Removal is preferred when the sign of the error is not forced, because
        material may never be added outside ``envelope``.  ``freeze`` marks cells
        that may never be removed (the electrode pads).

        Returns the projected grid and a report.  The report is part of the
        deliverable: a projection that moved a lot of material means the shape
        formula and the lattice disagree, which must be visible.
        """
        target = int(target_cells)
        freeze = (np.zeros(self.shape, bool) if freeze is None
                  else np.asarray(freeze, bool))
        if envelope is None:
            envelope = self.meta.get("designable")
        envelope = (np.ones(self.shape, bool) if envelope is None
                    else np.asarray(envelope, bool))
        envelope = envelope | self.mask           # never lose what already exists
        m = self.mask.copy()
        n0 = int(m.sum())
        removed = added = 0
        sweeps = 0
        for sweeps in range(1, max_sweeps + 1):
            n = int(m.sum())
            if n == target:
                break
            nb = _neighbour_count_of(m)
            if n > target:
                cand = m & (~freeze)
                if not cand.any():
                    break
                exposure = 6 - nb
                score = np.where(cand, exposure, -1)
                best = int(score.max())
                if best < 0:
                    break
                take = np.argwhere(score == best)
                k = min(n - target, take.shape[0])
                m[take[:k, 0], take[:k, 1], take[:k, 2]] = False
                removed += k
            else:
                cand = (~m) & envelope & (~freeze)
                if not cand.any():
                    break
                score = np.where(cand, nb, -1)
                best = int(score.max())
                if best <= 0:
                    break
                take = np.argwhere(score == best)
                k = min(target - n, take.shape[0])
                m[take[:k, 0], take[:k, 1], take[:k, 2]] = True
                added += k
        lab, nc = ndimage.label(m, structure=ndimage.generate_binary_structure(3, 1))
        n1 = int(m.sum())
        meta = dict(self.meta)
        meta["volume_projection"] = {
            "target_cells": target, "cells_before": n0, "cells_after": n1,
            "removed": removed, "added": added, "sweeps": sweeps,
            "exact": bool(n1 == target), "n_components": int(nc),
        }
        return VoxelGrid(m, self.h, self.origin, meta), meta["volume_projection"]

    def thin_fraction(self, radius_cells: int = 1) -> float:
        """Share of material that is thinner than ``2*radius_cells`` voxels."""
        if self.n_cells == 0:
            return 0.0
        core = self.eroded_core(radius_cells)
        return float(1.0 - core.sum() / self.n_cells)

    # -- surface -----------------------------------------------------------
    def facets(self, area_model: str = "subcell",
               coarea_sigma: float = 0.7) -> FacetSet:
        """Exposed boundary faces.

        ``area_model='raw'``   every facet is exactly ``h^2``.  A staircase
                               approximation of a curved surface then
                               overestimates the area by the ratio
                               ``E|n|_1`` (4/pi = 1.27 for a cylinder,
                               1.5 for a sphere), which is a first-order
                               geometric artefact.  It is **exact** for
                               axis-aligned flat faces.
        ``area_model='subcell'``
                               each facet area is divided by ``|n|_1`` of the
                               smoothed surface normal, which restores the true
                               area of the underlying smooth surface.  This is
                               the default because radiative power is directly
                               proportional to area.
        ``area_model='coarea'``
                               the area of each cell is taken from the coarea
                               formula ``|grad phi| h^2`` on the smoothed
                               occupancy field and split among that cell's
                               facets.  This is far less sensitive to where the
                               staircase happens to fall (measured on a
                               cylinder: 0.6 % spread over four lattice phases
                               at 0.5 mm, versus 11 % for ``subcell``), but it
                               rounds sharp edges, so it **underestimates**
                               edge-dominated bodies by ~15 % at 0.5 mm.

        There is no model that is accurate for both curved surfaces and sharp
        edges: that is a property of voxel geometry, not of this code.  The
        audit in ``audit.check_area_model`` reports the numbers so the choice
        can be made explicitly instead of by accident.
        """
        m = self.mask
        nx, ny, nz = m.shape
        mp = np.pad(m, 1, constant_values=False)
        nb = {
            (0, -1): mp[0:-2, 1:-1, 1:-1],
            (0, +1): mp[2:, 1:-1, 1:-1],
            (1, -1): mp[1:-1, 0:-2, 1:-1],
            (1, +1): mp[1:-1, 2:, 1:-1],
            (2, -1): mp[1:-1, 1:-1, 0:-2],
            (2, +1): mp[1:-1, 1:-1, 2:],
        }
        cells, axes, signs = [], [], []
        for ax in range(3):
            for sg in (-1, 1):
                exposed = m & (~nb[(ax, sg)])
                idx = np.argwhere(exposed)
                if idx.size:
                    cells.append(idx)
                    axes.append(np.full(idx.shape[0], ax, dtype=np.int8))
                    signs.append(np.full(idx.shape[0], sg, dtype=np.int8))
        if not cells:
            empty = np.zeros((0, 3))
            return FacetSet(empty.astype(int), np.zeros(0, int), np.zeros(0, int),
                            empty, empty, np.zeros(0), self.h, m.shape)
        cells = np.concatenate(cells)
        axis = np.concatenate(axes).astype(int)
        sign = np.concatenate(signs).astype(int)
        o = np.array(self.origin)
        centers = o + (cells + 0.5) * self.h + 0.5 * sign[:, None] * self.h * np.eye(3)[axis]
        normals = sign[:, None] * np.eye(3)[axis]

        if area_model == "raw":
            areas = np.full(cells.shape[0], self.h ** 2)
        elif area_model == "subcell":
            gx, gy, gz = self.smoothed_normals()
            g = np.abs(gx[cells[:, 0], cells[:, 1], cells[:, 2]]) \
                + np.abs(gy[cells[:, 0], cells[:, 1], cells[:, 2]]) \
                + np.abs(gz[cells[:, 0], cells[:, 1], cells[:, 2]])
            g = np.maximum(g, 1.0)
            areas = self.h ** 2 / g
        elif area_model == "coarea":
            # Keep the smooth per-facet distribution of the sub-cell model but
            # rescale it so the **total** matches the coarea estimate, which is
            # the phase-robust one.  Splitting the coarea density per cell does
            # not work: part of |grad phi| lands in cells that own no facet, so
            # the mass does not add up.
            gx, gy, gz = self.smoothed_normals()
            g = np.abs(gx[cells[:, 0], cells[:, 1], cells[:, 2]]) \
                + np.abs(gy[cells[:, 0], cells[:, 1], cells[:, 2]]) \
                + np.abs(gz[cells[:, 0], cells[:, 1], cells[:, 2]])
            g = np.maximum(g, 1.0)
            sub = self.h ** 2 / g
            total_coarea = float(self.coarea_density(coarea_sigma).sum()
                                 * self.h ** 2)
            total_sub = float(sub.sum())
            areas = sub * (total_coarea / total_sub if total_sub > 0 else 1.0)
        else:
            raise ValueError(f"unknown area_model {area_model!r}")
        return FacetSet(cells, axis, sign, centers, normals, areas, self.h, m.shape)

    def coarea_density(self, sigma_cells: float = 0.7) -> np.ndarray:
        """``|grad phi|`` per cell of the smoothed occupancy field (1/index).

        ``sum(d) * h^2`` is the coarea estimate of the surface area.  The
        gradient is taken per index, not per metre, which is why the factor is
        ``h^2`` and not ``h^3``.
        """
        phi = ndimage.gaussian_filter(self.mask.astype(np.float32),
                                      sigma=float(sigma_cells))
        pp = np.pad(phi, 1, mode="edge")
        gx, gy, gz = np.gradient(pp)
        gx = gx[1:-1, 1:-1, 1:-1]
        gy = gy[1:-1, 1:-1, 1:-1]
        gz = gz[1:-1, 1:-1, 1:-1]
        return np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)

    def smoothed_normals(self, sigma_cells: float = 1.0):
        """Unit-normal components of the smoothed occupancy field, per cell.

        Used for the sub-cell area correction: a staircase patch with normal
        ``n`` exposes faces whose total area exceeds the true area by
        ``|n_x|+|n_y|+|n_z|``, so dividing each facet area by that factor
        restores the area of the underlying smooth surface.
        """
        phi = ndimage.gaussian_filter(self.mask.astype(np.float32),
                                      sigma=float(sigma_cells))
        # pad so that np.gradient works even when a grid dimension is 1
        pp = np.pad(phi, 1, mode="edge")
        gx, gy, gz = np.gradient(pp)
        gx = gx[1:-1, 1:-1, 1:-1]
        gy = gy[1:-1, 1:-1, 1:-1]
        gz = gz[1:-1, 1:-1, 1:-1]
        nn = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
        nn = np.maximum(nn, 1e-9)
        return gx / nn, gy / nn, gz / nn

    # -- meshing -----------------------------------------------------------
    def coarsen(self, k: int, rule: str = "majority") -> "VoxelGrid":
        """Integer coarsening to a solver mesh (``k`` design voxels per cell).

        ``rule='majority'`` keeps the solid phase binary: a coarse cell is
        solid iff at least half of its ``k^3`` design voxels are solid.
        ``rule='any'`` / ``'all'`` are available for sensitivity studies.
        """
        k = int(k)
        if k <= 0:
            raise ValueError("coarsening factor must be >= 1")
        if k == 1:
            return self.copy()
        nx, ny, nz = self.shape
        if nx % k or ny % k or nz % k:
            raise ValueError(
                f"grid {self.shape} is not divisible by k={k}; choose a solve "
                f"resolution that is an integer multiple of the design "
                f"resolution (official 0.1 mm).")
        blocks = self.mask.reshape(nx // k, k, ny // k, k, nz // k, k)
        cnt = blocks.sum(axis=(1, 3, 5))
        need = k ** 3
        if rule == "majority":
            out = cnt * 2 >= need
        elif rule == "any":
            out = cnt > 0
        elif rule == "all":
            out = cnt == need
        else:
            raise ValueError(f"unknown coarsening rule {rule!r}")
        meta = dict(self.meta)
        meta["coarsened_from"] = (self.shape, self.h)
        meta["coarsening_rule"] = rule
        meta["design_volume_m3"] = self.volume
        # 3-D masks stored in meta belong to the *design* lattice; carrying them
        # over unchanged would silently mismatch the coarse shape.
        for key in ("fixed", "designable"):
            arr = meta.get(key)
            if isinstance(arr, np.ndarray) and arr.ndim == 3 and arr.shape == self.shape:
                b = arr.astype(bool).reshape(nx // k, k, ny // k, k, nz // k, k)
                meta[key] = b.sum(axis=(1, 3, 5)) * 2 >= k ** 3
        # component labels are meaningless on a different lattice
        meta.pop("electrode_cell_labels", None)
        g = VoxelGrid(out, self.h * k, self.origin, meta)
        meta["solve_volume_m3"] = g.volume
        return g

    # -- description -------------------------------------------------------
    def describe(self) -> dict:
        sizes = self.component_sizes()
        fs = self.facets()
        return {
            "shape": list(self.shape),
            "h_m": self.h,
            "n_cells": self.n_cells,
            "volume_m3": self.volume,
            "n_components": int(sizes.size),
            "largest_component_cells": int(sizes.max()) if sizes.size else 0,
            "surface_facets": len(fs),
            "surface_area_m2": float(fs.total_area),
            "thin_fraction_r1": self.thin_fraction(1),
        }


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------
def _envelope_shape(envelope_d: float, height: float, h: float) -> tuple[int, int, int]:
    n = int(round(envelope_d / h))
    nz = int(round(height / h))
    if n % 2:
        n += 1
    return n, n, nz


def solid_cylinder(h: float, diameter: float = 5.0e-3, height: float = 15.0e-3,
                   envelope_diameter: float | None = None,
                   electrode_radius: float | None = None,
                   phase: tuple[float, float] = (0.0, 0.0)) -> VoxelGrid:
    """Initial billet: a solid cylinder inside a larger cylindrical envelope.

    The ``electrode`` pad (a disc of ``electrode_radius`` on both end faces,
    one cell thick) is recorded in ``meta['fixed']``: those cells are not
    designable, which is how the official "electrode relative position fixed"
    constraint is enforced geometrically rather than by a penalty.

    ``phase`` shifts the *sampling* of the same analytic cylinder by that
    fraction of a cell in ``x`` and ``y``.  It changes nothing physical and
    everything about where the staircase steps fall, which makes it the correct
    probe for "does the answer depend on the voxel orientation?"
    """
    env = envelope_diameter if envelope_diameter is not None else diameter
    nx, ny, nz = _envelope_shape(env, height, h)
    px, py = float(phase[0]), float(phase[1])
    x = (np.arange(nx) + 0.5 + px) * h - 0.5 * nx * h
    y = (np.arange(ny) + 0.5 + py) * h - 0.5 * ny * h
    z = (np.arange(nz) + 0.5) * h
    X, Y, _ = np.meshgrid(x, y, z, indexing="ij")
    r2 = X ** 2 + Y ** 2
    R = 0.5 * diameter
    env_R = 0.5 * env
    mask = (r2 <= R ** 2) & (r2 <= env_R ** 2)

    Re = electrode_radius if electrode_radius is not None else R
    pad = np.zeros_like(mask)
    pad[:, :, 0] = r2[:, :, 0] <= Re ** 2
    pad[:, :, -1] = r2[:, :, -1] <= Re ** 2
    # the pad is forced solid: an electrode contact must exist after any redesign
    mask = mask | pad

    g = VoxelGrid(mask, h, (-0.5 * nx * h, -0.5 * ny * h, 0.0),
                  meta={"kind": "solid_cylinder", "diameter_m": diameter,
                        "height_m": height, "envelope_diameter_m": env,
                        "electrode_radius_m": Re,
                        "designable": (~pad) & (r2 <= env_R ** 2),
                        "fixed": pad})
    g.meta["designable"] = g.meta["designable"] & mask
    return g


def cylinder_envelope(h: float, diameter: float = 5.0e-3, height: float = 15.0e-3,
                      envelope_diameter: float | None = None,
                      electrode_radius: float | None = None) -> np.ndarray:
    """Boolean design envelope (where material is allowed to exist)."""
    env = envelope_diameter if envelope_diameter is not None else diameter
    nx, ny, nz = _envelope_shape(env, height, h)
    x = (np.arange(nx) + 0.5) * h - 0.5 * nx * h
    y = (np.arange(ny) + 0.5) * h - 0.5 * ny * h
    z = (np.arange(nz) + 0.5) * h
    X, Y, _ = np.meshgrid(x, y, z, indexing="ij")
    return (X ** 2 + Y ** 2) <= (0.5 * env) ** 2


def box(h: float, lx: float, ly: float, lz: float) -> VoxelGrid:
    nx = max(1, int(round(lx / h)))
    ny = max(1, int(round(ly / h)))
    nz = max(1, int(round(lz / h)))
    return VoxelGrid(np.ones((nx, ny, nz), bool), h,
                     (-0.5 * nx * h, -0.5 * ny * h, 0.0), meta={"kind": "box"})


def sphere(h: float, diameter: float) -> VoxelGrid:
    n = max(3, int(round(diameter / h)))
    if n % 2:
        n += 1
    x = (np.arange(n) + 0.5) * h - 0.5 * n * h
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    m = (X ** 2 + Y ** 2 + Z ** 2) <= (0.5 * diameter) ** 2
    return VoxelGrid(m, h, (-0.5 * n * h,) * 3, meta={"kind": "sphere"})


def tube(h: float, outer_d: float, inner_d: float, height: float) -> VoxelGrid:
    """Annular shell: same axial length, less cross-section, higher resistance."""
    nx, ny, nz = _envelope_shape(outer_d, height, h)
    x = (np.arange(nx) + 0.5) * h - 0.5 * nx * h
    z = (np.arange(nz) + 0.5) * h
    X, Y, _ = np.meshgrid(x, x, z, indexing="ij")
    r2 = X ** 2 + Y ** 2
    m = (r2 <= (0.5 * outer_d) ** 2) & (r2 >= (0.5 * inner_d) ** 2)
    return VoxelGrid(m, h, (-0.5 * nx * h, -0.5 * nx * h, 0.0),
                     meta={"kind": "tube", "outer_d": outer_d, "inner_d": inner_d})


def barrel(h: float, diameter: float = 5.0e-3, height: float = 15.0e-3,
           amplitude: float = 0.5, envelope_diameter: float | None = None,
           electrode_radius: float | None = None) -> VoxelGrid:
    """Volume-preserving barrel / hourglass: ``r(z) = R sqrt(1 + a cos(2 pi z/H))``.

    Because ``int_0^H r^2 dz = R^2 H`` for **any** ``a`` in ``(-1, 1)``, the
    material volume is exactly the billet volume while the axial cross-section
    is no longer constant.  The DC resistance is then analytic too::

        R = (rho / pi) int dz / r(z)^2 = rho H / (pi R^2 sqrt(1 - a^2))

    which makes this family a genuine, exactly-solvable 3-D shape test rather
    than an arbitrary decoration.  ``a > 0`` gives a barrel (thinner at the
    ends, fatter in the middle); ``a < 0`` gives an hourglass.
    """
    if not (-0.95 < amplitude < 0.95):
        raise ValueError("amplitude must be in (-0.95, 0.95)")
    env = envelope_diameter if envelope_diameter is not None else diameter
    nx, ny, nz = _envelope_shape(env, height, h)
    x = (np.arange(nx) + 0.5) * h - 0.5 * nx * h
    y = (np.arange(ny) + 0.5) * h - 0.5 * ny * h
    z = (np.arange(nz) + 0.5) * h
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    R = 0.5 * diameter
    r_local = R * np.sqrt(np.maximum(1.0 + amplitude * np.cos(2 * np.pi * Z / height), 0.0))
    mask = (X ** 2 + Y ** 2) <= r_local ** 2
    Re = electrode_radius if electrode_radius is not None else R
    pad = np.zeros_like(mask)
    pad[:, :, 0] = (X ** 2 + Y ** 2)[:, :, 0] <= Re ** 2
    pad[:, :, -1] = (X ** 2 + Y ** 2)[:, :, -1] <= Re ** 2
    mask = mask | pad
    return VoxelGrid(mask, h, (-0.5 * nx * h, -0.5 * ny * h, 0.0),
                     meta={"kind": "barrel", "amplitude": amplitude,
                           "diameter_m": diameter, "height_m": height,
                           "envelope_diameter_m": env,
                           "electrode_radius_m": Re,
                           "fixed": pad})


def barrel_resistance_factor(amplitude: float) -> float:
    """``R_barrel / R_solid = 1 / sqrt(1 - a^2)`` for the exact shape."""
    return 1.0 / math.sqrt(max(1.0 - amplitude ** 2, 1e-12))


def serpentine(h: float, n_passes: int, width: float, height: float,
               depth: float, gap: float | None = None) -> VoxelGrid:
    """A generic serpentine strip -- a DIAGNOSTIC specimen for R(path length).

    This is **not** a target topology and is never produced by an optimiser.
    It exists only to measure how the DC resistance scales with the electrical
    path length at fixed material volume, which is the physics behind
    question 2 of the phase-9 task list.

    Passes run along ``y`` (height), are spaced ``width + gap`` apart in ``x``,
    and are joined at alternating ends.  Current therefore enters at the +z
    face of pass 0 and leaves at the +z face of the last pass, so the path
    length is ``n_passes * height`` instead of ``height``.
    """
    gap = gap if gap is not None else width
    pitch = width + gap
    wc = max(1, int(round(width / h)))
    gcnt = max(1, int(round(gap / h)))
    nx = int(round((n_passes * pitch) / h)) + 1
    ny = int(round(height / h))
    nz = max(1, int(round(depth / h)))
    m = np.zeros((nx, ny, nz), bool)
    for p in range(n_passes):
        i0 = int(round((p * pitch) / h))
        m[i0:i0 + wc, :, :] = True
    for p in range(n_passes - 1):
        iA = int(round((p * pitch) / h)) + wc          # right edge of pass p
        iB = int(round(((p + 1) * pitch) / h))         # left edge of pass p+1
        j0 = ny - gcnt if p % 2 == 0 else 0
        m[iA:iB, j0:j0 + gcnt, :] = True
    return VoxelGrid(m, h, (0.0, 0.0, 0.0), meta={"kind": "serpentine",
                                                  "n_passes": n_passes,
                                                  "width_m": width,
                                                  "gap_m": gap})


def plates_pair(h: float, side: float, separation: float) -> VoxelGrid:
    """Two parallel square plates, gap = ``separation`` -- analytic VF benchmark."""
    n = int(round(side / h))
    s = max(1, int(round(separation / h)))
    m = np.zeros((n, n, s + 1), bool)
    m[:, :, 0] = True
    m[:, :, s] = True
    return VoxelGrid(m, h, (0.0, 0.0, 0.0), meta={"kind": "plates_pair",
                                                  "side_m": side,
                                                  "separation_m": separation})


def plate_shadow(h: float, side: float, separation: float) -> VoxelGrid:
    """A small plate directly under a large plate -- occlusion benchmark."""
    n = int(round(side / h))
    s = int(round(separation / h))
    m = np.zeros((n, n, s + 1), bool)
    m[:, :, 0] = True
    h2 = n // 2
    m[h2 - 1:h2 + 1, h2 - 1:h2 + 1, s] = True
    return VoxelGrid(m, h, (0.0, 0.0, 0.0), meta={"kind": "plate_shadow"})


def plates_with_shield(h: float, side: float, gap: float) -> VoxelGrid:
    """Two plates separated by ``2*gap`` with a full-area shield between them.

    The shield must reduce the plate-to-plate view factor to essentially zero:
    an exact, decisive test of whether the ray tracer resolves occlusion rather
    than only convex escape.
    """
    n = int(round(side / h))
    s = max(1, int(round(gap / h)))
    m = np.zeros((n, n, 2 * s + 1), bool)
    m[:, :, 0] = True
    m[:, :, s] = True
    m[:, :, 2 * s] = True
    return VoxelGrid(m, h, (0.0, 0.0, 0.0), meta={"kind": "plates_with_shield",
                                                  "side_m": side, "gap_m": gap})


def view_factor_parallel_squares(a: float, d: float) -> float:
    """Exact F_12 for two coaxial parallel equal squares of side ``a``.

    Incropera/DeWitt Table 13.2 (two coaxial parallel squares), with
    ``X = Y = a/d``::

        F = 2/(pi X Y) * [ 0.5 ln( (1+X^2)(1+Y^2)/(1+X^2+Y^2) )
            + X sqrt(1+Y^2) atan(X/sqrt(1+Y^2))
            + Y sqrt(1+X^2) atan(Y/sqrt(1+X^2))
            - X atan X - Y atan Y ]

    Limits used as tests: ``F -> a^2/(pi d^2)`` as ``d/a -> inf`` and
    ``F(4 mm, 4 mm) = 0.1998``, both reproduced to 4 digits.
    """
    X = a / d
    Y = a / d
    bracket = (0.5 * math.log((1 + X ** 2) * (1 + Y ** 2) / (1 + X ** 2 + Y ** 2))
               + X * math.sqrt(1 + Y ** 2) * math.atan(X / math.sqrt(1 + Y ** 2))
               + Y * math.sqrt(1 + X ** 2) * math.atan(Y / math.sqrt(1 + X ** 2))
               - X * math.atan(X) - Y * math.atan(Y))
    return max(0.0, min(1.0, 2.0 / (math.pi * X * Y) * bracket))
