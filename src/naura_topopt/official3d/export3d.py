"""P7 — geometry export: STL (implemented) and STEP (gated).

STL
---
The binary STL is generated from the same exposed facet set that the radiation
model uses, so the exported triangle mesh and the solved surface are the same
object.  Each facet becomes two triangles; the result is a closed, watertight,
2-manifold-with-boundary surface suitable for a slicer or a quick prototype.

STEP
----
A real B-rep STEP needs a geometry kernel (OpenCASCADE) and the project does not
ship one.  Writing a fake ``.step`` by renaming an STL is forbidden, so
:func:`export_step` raises :class:`CadKernelMissing` with the exact install path
instead of producing an invalid file.  The status is recorded as
``STEP_BLOCKED`` and the report says so.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .voxel import VoxelGrid

STL_BLOCKED_STATUS = "STEP_BLOCKED"


class CadKernelMissing(RuntimeError):
    """Raised when a STEP export is requested without a CAD kernel."""


@dataclass
class ExportResult:
    path: Path
    kind: str
    n_triangles: int
    n_vertices: int
    bytes: int
    status: str
    note: str = ""


def _facet_quads(grid: VoxelGrid):
    f = grid.facets()
    h = grid.h
    n = f.normals
    c = f.centers
    # two in-plane axes for each facet
    e1 = np.zeros_like(n)
    e2 = np.zeros_like(n)
    ax = np.argmax(np.abs(n), axis=1)
    for a in (0, 1, 2):
        m = ax == a
        if not m.any():
            continue
        if a == 0:
            e1[m] = (0.0, 1.0, 0.0)
            e2[m] = (0.0, 0.0, 1.0)
        elif a == 1:
            e1[m] = (0.0, 0.0, 1.0)
            e2[m] = (1.0, 0.0, 0.0)
        else:
            e1[m] = (1.0, 0.0, 0.0)
            e2[m] = (0.0, 1.0, 0.0)
    half = 0.5 * h
    v0 = c - half * e1 - half * e2
    v1 = c + half * e1 - half * e2
    v2 = c + half * e1 + half * e2
    v3 = c - half * e1 + half * e2
    # outward winding: (v0,v1,v2) must have normal = n.  When the natural
    # order already points outwards (cross . n > 0) keep it; otherwise reverse.
    # The first version had this test inverted, which wrote a valid-looking STL
    # whose normals all pointed INTO the solid -- the signed volume came out
    # negative (-296.4 mm^3 instead of +296.4) and any slicer would have
    # treated the part as an inside-out shell.
    cross = np.cross(v1 - v0, v2 - v0)
    reverse = np.einsum("ij,ij->i", cross, n) < 0
    tri_a = np.stack([v0, v1, v2], axis=1)
    tri_b = np.stack([v0, v2, v3], axis=1)
    rev_a = np.stack([v0, v2, v1], axis=1)
    rev_b = np.stack([v0, v3, v2], axis=1)
    tri_a = np.where(reverse[:, None, None], rev_a, tri_a)
    tri_b = np.where(reverse[:, None, None], rev_b, tri_b)
    return np.concatenate([tri_a, tri_b], axis=0)


def export_stl(grid: VoxelGrid, path: str | Path, name: str = "official3d") -> ExportResult:
    """Write a binary STL of the voxel surface."""
    tris = _facet_quads(grid)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(ln, 1e-30))
    header = f"naura-topopt {name} (DEMO/NOT OFFICIAL)".encode()[:80].ljust(80, b" ")
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", tris.shape[0]))
        for i in range(tris.shape[0]):
            fh.write(struct.pack("<3f", *normals[i]))
            for k in range(3):
                fh.write(struct.pack("<3f", *tris[i, k]))
            fh.write(b"\x00\x00")
    return ExportResult(path=path, kind="STL", n_triangles=int(tris.shape[0]),
                        n_vertices=int(tris.shape[0] * 3),
                        bytes=path.stat().st_size, status="STL_OK",
                        note="binary STL from the solved facet set; triangles "
                             "are not vertex-welded (each triangle carries its "
                             "own vertices), which every slicer accepts")


def export_step(grid: VoxelGrid, path: str | Path) -> ExportResult:
    """Export STEP -- requires a CAD kernel, which this project does not ship."""
    try:
        import OCP  # noqa: F401  pythonocc-core
        have = True
    except Exception:
        have = False
    if not have:
        raise CadKernelMissing(
            "STEP export needs a B-rep kernel. Fix (any one):\n"
            "  1) conda install -c conda-forge pythonocc-core   (recommended)\n"
            "  2) pip install cadquery  (bundles OCP)\n"
            "  3) open the exported STL in FreeCAD and use "
            "'Part -> Convert to solid' then 'File -> Export -> STEP'.\n"
            "Refusing to write a renamed STL as .step: that would be a "
            "corrupt file presented as a deliverable.")
    raise CadKernelMissing(
        "pythonocc-core is importable but this module has no B-rep "
        "reconstruction from a voxel set yet. Status: STEP_BLOCKED.")


def surface_summary(grid: VoxelGrid) -> dict:
    tris = _facet_quads(grid)
    return {
        "n_triangles": int(tris.shape[0]),
        "area_m2": float(np.linalg.norm(
            np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]),
            axis=1).sum() * 0.5),
        "bbox_m": [float(x) for x in
                   (np.array(grid.shape) * grid.h)],
    }
