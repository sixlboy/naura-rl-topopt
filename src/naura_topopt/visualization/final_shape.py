"""Draw the mandatory ``final_shape.png`` using the existing Phase 9v renderer.

This is a thin adapter, NOT a new visualisation system: all geometry, camera,
lighting, electrode marking, aspect ratio and styling come from
``visualization/render_3d.py`` and ``visualization/field_views.py``.  The only
new behaviour is the fixed ~45 degree isometric camera required by the user
and the explicit provenance/feasibility caption.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import field_views as FV
from ..official3d.voxel import VoxelGrid

# True isometric elevation arctan(1/sqrt(2)) = 35.264 deg; azimuth -45 deg.
ISOMETRIC_CAMERA = {"elev": 35.264, "azim": -45.0}


def render_final_shape(mask_path: str | Path, out_path: str | Path, *,
                       source: str, feasibility: str,
                       detail: str = "", h: float = 0.1e-3,
                       origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
                       electrode_mask: np.ndarray | None = None) -> dict[str, Any]:
    """Render a REAL saved design mask; nothing is generated or interpolated.

    ``feasibility`` must be one of the honest states, e.g. ``SCREEN_ONLY``,
    ``FEASIBLE`` or ``PHYSICALLY_FEASIBLE_UNDVERIFIED_ASSUMPTIONS``.  Passing a
    stronger label than the physics supports is a caller error, not a drawing
    detail (AGENTS #81, #114, #115).
    """
    mask_path = Path(mask_path)
    out_path = Path(out_path)
    m = np.asarray(np.load(mask_path), dtype=bool)
    if m.ndim != 3:
        raise ValueError(f"{mask_path}: expected a 3-D boolean mask")
    meta_path = mask_path.parent / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "mesh_m" in meta:
            h = float(meta["mesh_m"])
        if "origin_m" in meta:
            origin = tuple(float(v) for v in meta["origin_m"])
        if electrode_mask is None:
            fixed = meta.get("grid_meta", {}).get("fixed")
            if fixed is not None:
                electrode_mask = np.asarray(fixed, dtype=bool) & m
    grid = VoxelGrid(m, h, origin, {"source": source,
                                    "feasibility": feasibility})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    title = "Final optimized 3-D structure"
    subtitle = f"{source} · {feasibility}"
    note = detail if len(detail) <= 110 else detail[:107] + "..."
    FV.render_geometry(
        grid, out_path, name=title,
        subtitle=subtitle,
        electrode_mask=electrode_mask,
        badges=(),
        camera=dict(ISOMETRIC_CAMERA),
        footer="REAL OPTIMIZATION RESULT · Phase 9v renderer · no interpolation",
        verdict=note or None,
        verdict_color=("#1B6B3A" if feasibility == "FEASIBLE" else "#8C1D1D"),
    )
    return {
        "image": str(out_path.resolve()),
        "mask": str(mask_path.resolve()),
        "geometry_hash_sha256": __import__("hashlib").sha256(
            np.ascontiguousarray(m, dtype=np.uint8).tobytes()).hexdigest()[:20],
        "shape": list(m.shape),
        "cells": int(m.sum()),
        "camera": dict(ISOMETRIC_CAMERA),
        "source": source,
        "feasibility": feasibility,
        "renderer": "visualization/field_views.py::render_geometry (Phase 9v)",
    }
