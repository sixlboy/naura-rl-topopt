"""Binary-structure post-processing and geometry export (STL / NPZ / JSON).

STEP export is BLOCKED without a CAD kernel; we never rename STL to STEP.
2D DEMO extrusion is explicitly labelled as such.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import BLOCKED, DEMO
from ..geometry.demo_2d import DemoGeometry
from ..runtime import write_json


@dataclass
class GeometryQuality:
    threshold: float
    n_solid_cells: int
    n_components: int
    n_isolated_removed: int
    min_feature_cells: int
    holes_detected: bool
    valid: bool
    notes: str = ""
    provenance: str = DEMO


def binary_structure(rho: np.ndarray, threshold: float = 0.5,
                     min_feature: int = 2) -> tuple[np.ndarray, GeometryQuality]:
    """Threshold, remove isolated components, report connectivity/features."""
    from scipy import ndimage
    arr = np.asarray(rho)
    flat = arr.reshape(-1)
    b = flat >= threshold
    # support both 1-D density vectors and 2-D fields
    structure = np.ones((3,) * b.ndim, dtype=int)
    lab, n = ndimage.label(b, structure=structure)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    keep = sizes >= max(1, min_feature)
    removed = int(np.sum(~keep[lab] & b))
    out = keep[lab]
    lab2, n2 = ndimage.label(out, structure=structure)
    # holes: background components not touching the border (2-D fields only)
    holes = False
    if arr.ndim == 2:
        grid = out.reshape(arr.shape)
        inv = ~grid
        labi, ni = ndimage.label(inv, structure=np.ones((3, 3), dtype=int))
        border = set(np.unique(np.concatenate([labi[0, :], labi[-1, :],
                                               labi[:, 0], labi[:, -1]])))
        holes = any(i not in border for i in range(1, ni + 1))
    q = GeometryQuality(
        threshold=threshold, n_solid_cells=int(out.sum()),
        n_components=int(n2), n_isolated_removed=removed,
        min_feature_cells=min_feature, holes_detected=bool(holes),
        valid=bool(out.sum() > 0 and n2 <= 4),
        notes="2D DEMO extrusion; not a true 3D topology optimisation.")
    return out, q


def _write_stl(binary: np.ndarray, geom: DemoGeometry, path: Path) -> str:
    """Write a binary STL by triangulating the extruded 2D mask."""
    nx, ny = geom.nx, geom.ny
    mask = binary.reshape(ny, nx)
    hx = (geom.xs[-1] - geom.xs[0]) / (nx - 1)
    hy = (geom.ys[-1] - geom.ys[0]) / (ny - 1)
    t = geom.cfg.thickness
    tris: list[np.ndarray] = []
    z0, z1 = 0.0, t
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            if not mask[iy, ix]:
                continue
            x0, x1 = geom.xs[ix], geom.xs[ix + 1]
            y0, y1 = geom.ys[iy], geom.ys[iy + 1]
            p = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                 (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
            # top & bottom quads, then skip internal shared faces (DEMO approx)
            for quad in [(0, 1, 2, 0, 2, 3), (4, 7, 6, 4, 6, 5)]:
                a, b_, c, d, e, f = quad
                tris.append(np.array([p[a], p[b_], p[c]], dtype=np.float32))
                tris.append(np.array([p[d], p[e], p[f]], dtype=np.float32))
    with path.open("wb") as fh:
        fh.write(b"binary STL - NAURA DEMO 2D extrusion".ljust(80, b" "))
        fh.write(int(len(tris)).to_bytes(4, "little"))
        for tri in tris:
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            norm = np.linalg.norm(n)
            n = n / norm if norm > 0 else n
            fh.write(np.asarray(n, dtype=np.float32).tobytes())
            for v in tri:
                fh.write(np.asarray(v, dtype=np.float32).tobytes())
            fh.write((0).to_bytes(2, "little"))
    return str(path)


def export_geometry(rho: np.ndarray, geom: DemoGeometry, outdir: str | Path,
                    threshold: float = 0.5, min_feature: int = 2) -> dict[str, Any]:
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    binary, quality = binary_structure(rho, threshold, min_feature)
    np.savez_compressed(out / "density_field.npz", rho=np.asarray(rho),
                        binary=binary)
    params = {
        "threshold": threshold, "min_feature_cells": min_feature,
        "extrusion_thickness_m": geom.cfg.thickness,
        "note": "2D DEMO extrusion, NOT official 3D design", "provenance": DEMO,
    }
    write_json(out / "design_parameters.json", params)
    write_json(out / "geometry_quality.json", asdict(quality))
    stl = _write_stl(binary, geom, out / "structure_demo_2d_extruded.stl")
    return {
        "stl": stl,
        "npz": str(out / "density_field.npz"),
        "quality": asdict(quality),
        "step_status": f"{BLOCKED}_CAD_EXPORT: no CAD kernel; STL preserved, "
                       "not renamed to STEP.",
    }
