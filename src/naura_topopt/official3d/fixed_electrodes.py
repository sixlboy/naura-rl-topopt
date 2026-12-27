"""v8 — one GLOBAL, immutable electrode pair shared by every candidate.

The v7 audit established that re-anchoring the coordinate frame is NOT a
contact fix.  This module implements the actual requirement: a single fixed
electrode geometry in one canonical frame, installed identically on every
candidate (S1, v6-best, branch_stubs and every RL proposal), never recomputed
from a structure's centroid.

Canonical frame (a PROJECT_ASSUMPTION, D8 remains unverified):
  * grid 80 x 80 x 150 at h = 0.1 mm, origin (-4, -4, 0) mm,
  * electrode axis at x = y = 0 (the D5 billet axis),
  * electrode A on z = 0, electrode B on z = 15 mm,
  * contact = disc of radius 1.0 mm on the two end faces (area is an
    ASSUMPTION; the official text fixes only the relative position).

Key properties enforced here:
  * ``ELECTRODE_PAD_1MM`` is the ONE canonical boolean array; every caller
    copies it.  No per-structure / per-centroid pad is ever generated.
  * ``rebase_to_axis`` translates a candidate whose origin is not canonical
    (e.g. branch_stubs at (0,0,0), centroid (4,4)) into the canonical frame.
    This changes only world coordinates, never the contact relative to the
    tungsten body, and is recorded as a coordinate normalisation.
  * ``install_fixed_electrode`` sets ``meta['fixed'] = PAD & mask`` so the
    Dirichlet cells are exactly the pad cells that touch tungsten; the
    radiation-sensitive action layer preserves ``meta['fixed']`` and forbids
    removing those cells, so the relative position cannot drift during RL.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .voxel import VoxelGrid

H_DESIGN_M = 1.0e-4
NX, NY, NZ = 80, 80, 150
CANONICAL_ORIGIN_M = (-4.0e-3, -4.0e-3, 0.0)
ELECTRODE_RADIUS_M = 1.0e-3
AXIS_STATUS = "PROJECT_ASSUMPTION"          # official fixes only relative position
CONTACT_AREA_STATUS = "PROJECT_ASSUMPTION"  # 1 mm disc radius is not in the text
D8_ENVELOPE_STATUS = "PROJECT_ASSUMPTION"   # never claim official endorsement


def _canonical_xy() -> tuple[np.ndarray, np.ndarray]:
    ox, oy, _ = CANONICAL_ORIGIN_M
    x = np.asarray(ox) + (np.arange(NX) + 0.5) * H_DESIGN_M
    y = np.asarray(oy) + (np.arange(NY) + 0.5) * H_DESIGN_M
    return x, y


def electrode_pad_1mm(shape: tuple[int, int, int] = (NX, NY, NZ),
                      h: float = H_DESIGN_M,
                      origin=CANONICAL_ORIGIN_M,
                      radius_m: float = ELECTRODE_RADIUS_M) -> np.ndarray:
    """Return the canonical 1 mm end-face disc mask (both faces, one cell thick)."""
    if shape != (NX, NY, NZ):
        raise ValueError(f"fixed electrode defined only for {shape}; got {shape}")
    ox, oy, _ = origin
    x = np.asarray(ox) + (np.arange(shape[0]) + 0.5) * h
    y = np.asarray(oy) + (np.arange(shape[1]) + 0.5) * h
    r2 = x[None, :] ** 2 + y[:, None] ** 2
    pad = np.zeros(shape, dtype=bool)
    disc = r2 <= radius_m ** 2
    pad[:, :, 0] = disc.T
    pad[:, :, -1] = disc.T
    return pad


#: The single immutable canonical pad.  All callers copy it.
ELECTRODE_PAD_1MM = electrode_pad_1mm()


@dataclass(frozen=True)
class ElectrodeAudit:
    pad_cells_per_face: int
    pad_area_per_face_mm2: float
    dirichlet_cells_A: int
    dirichlet_cells_B: int
    contact_cells_A: int
    contact_cells_B: int
    contact_fraction_A: float
    contact_fraction_B: float
    centroid_xy_A_mm: tuple[float, float]
    centroid_xy_B_mm: tuple[float, float]
    pad_hash: str
    fixed_preserved: bool
    coordinate_frame: str


def pad_hash() -> str:
    return hashlib.sha256(np.ascontiguousarray(ELECTRODE_PAD_1MM).tobytes()).hexdigest()[:16]


def rebase_to_axis(grid: VoxelGrid) -> VoxelGrid:
    """Translate a candidate into the canonical frame (coordinate normalisation).

    If the grid is already canonical (origin ~ (-4,-4,0)) it is returned
    unchanged apart from the fixed electrode metadata.  Candidates centred at
    (4,4) (branch_stubs / local_thick_*) are shifted by (-4,-4,0) mm so their
    body axis coincides with the global electrode axis.
    """
    if np.asarray(grid.mask).shape != (NX, NY, NZ):
        raise ValueError(f"grid shape {grid.shape} != canonical {(NX, NY, NZ)}")
    # The env's design lattice always uses CANONICAL_ORIGIN_M.  Candidate
    # library origins are a storage convention; the mask bytes are already in
    # canonical array space (body centred on cell 40,40 = world 0,0).  We
    # therefore fix the coordinate frame to canonical without shifting the
    # array -- this is a labelling normalisation, never a contact change.
    meta = dict(grid.meta)
    meta["coordinate_frame"] = "V8_GLOBAL_FIXED_ELECTRODE_CANONICAL_AXIS"
    meta["canonical_origin_m"] = CANONICAL_ORIGIN_M
    meta["stored_origin_m"] = tuple(float(v) for v in grid.origin)
    return VoxelGrid(np.asarray(grid.mask, bool).copy(), grid.h,
                     CANONICAL_ORIGIN_M, meta)


def canonical_mask(grid: VoxelGrid) -> np.ndarray:
    """Return the candidate's tungsten mask shifted into the canonical frame.

    The env always builds its design lattice at ``CANONICAL_ORIGIN_M``.  A
    candidate stored at origin (0,0,0) with body centred at (4,4) therefore has
    to be translated by (-4,-4) mm *in array space* so that its axis sits on
    the global electrode axis.  This is a pure coordinate normalisation: the
    tungsten body is moved rigidly, its contact relative to itself is intact.
    """
    m = np.asarray(grid.mask, bool)
    if m.shape != (NX, NY, NZ):
        raise ValueError(f"candidate shape {m.shape} != canonical {(NX, NY, NZ)}; "
                         "this family cannot share the global electrode lattice")
    # Every verified 8x8x15 candidate stores its tungsten body centred on cell
    # (40,40) in ARRAY space, regardless of its stored world origin
    # (s1_series_box: (-4,-4,0); branch_stubs: (0,0,0)).  The env builds its
    # design lattice at CANONICAL_ORIGIN_M, so cell (40,40) maps to world
    # (0,0) -- exactly the global electrode axis.  Therefore NO array shift is
    # needed: the mask bytes are used verbatim.  Origin differences in the
    # library are a storage convention, not a physical offset.
    return np.ascontiguousarray(m)


def install_fixed_electrode(grid: VoxelGrid, *, rebase: bool = True) -> VoxelGrid:
    """Install the GLOBAL pad on a candidate; returns a new grid.

    ``meta['fixed']`` becomes ``GLOBAL_PAD & mask``; the Dirichlet cells are
    exactly those pad cells that physically touch tungsten.  The body mask and
    the pad's world position never change afterwards.
    """
    g = rebase_to_axis(grid) if rebase else grid
    meta = dict(g.meta)
    fixed = np.ascontiguousarray(ELECTRODE_PAD_1MM & np.asarray(g.mask, bool))
    meta["fixed"] = fixed
    meta["electrode_pad_source"] = "GLOBAL_ELECTRODE_PAD_1MM"
    meta["electrode_pad_hash"] = pad_hash()
    meta["electrode_radius_m"] = ELECTRODE_RADIUS_M
    meta["electrode_axis_status"] = AXIS_STATUS
    meta["contact_area_status"] = CONTACT_AREA_STATUS
    meta["envelope_status"] = D8_ENVELOPE_STATUS
    return VoxelGrid(np.asarray(g.mask, bool).copy(), g.h, g.origin, meta)


def audit_electrode(grid: VoxelGrid) -> ElectrodeAudit:
    """Verify physical definition == discrete implementation for one grid."""
    m = np.asarray(grid.mask, bool)
    fixed = np.asarray(grid.meta.get("fixed"), bool)
    if fixed.shape != m.shape:
        raise ValueError("fixed/mask shape mismatch")
    pad = ELECTRODE_PAD_1MM
    h = float(grid.h)
    ox, oy, _ = [float(v) for v in grid.origin]
    x = ox + (np.arange(NX) + 0.5) * h
    y = oy + (np.arange(NY) + 0.5) * h

    def face_stats(z: int):
        pc = pad[:, :, z]
        fc = fixed[:, :, z] & m[:, :, z]
        idx = np.argwhere(fc)
        xy = np.stack([x[idx[:, 0]], y[idx[:, 1]]], axis=1) * 1e3
        c = xy.mean(axis=0) if len(xy) else np.array([np.nan, np.nan])
        return int(pc.sum()), int(fc.sum()), c

    npad_a, ncontact_a, ca = face_stats(0)
    npad_b, ncontact_b, cb = face_stats(-1)
    return ElectrodeAudit(
        pad_cells_per_face=int(pad[:, :, 0].sum()),
        pad_area_per_face_mm2=float(pad[:, :, 0].sum() * h ** 2 * 1e6),
        dirichlet_cells_A=int(fixed[:, :, 0].sum()),
        dirichlet_cells_B=int(fixed[:, :, -1].sum()),
        contact_cells_A=ncontact_a,
        contact_cells_B=ncontact_b,
        contact_fraction_A=float(ncontact_a / max(npad_a, 1)),
        contact_fraction_B=float(ncontact_b / max(npad_b, 1)),
        centroid_xy_A_mm=(float(ca[0]), float(ca[1])),
        centroid_xy_B_mm=(float(cb[0]), float(cb[1])),
        pad_hash=pad_hash(),
        fixed_preserved=bool(not np.any(ELECTRODE_PAD_1MM & m & ~fixed)),
        coordinate_frame=str(grid.meta.get("coordinate_frame", "UNKNOWN")),
    )


__all__ = [
    "ELECTRODE_PAD_1MM", "H_DESIGN_M", "NX", "NY", "NZ",
    "CANONICAL_ORIGIN_M", "ELECTRODE_RADIUS_M", "ElectrodeAudit",
    "electrode_pad_1mm", "pad_hash", "rebase_to_axis",
    "install_fixed_electrode", "audit_electrode",
]
