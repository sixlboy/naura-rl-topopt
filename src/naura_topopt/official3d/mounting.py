"""Geometric checks for coaxial insertion through a round bore."""
from __future__ import annotations

import numpy as np


def outer_corner_radius_m(shape, h_m, origin_m, axis_xy_m=(0.0, 0.0)):
    """Return the furthest radius of each complete XY voxel footprint."""
    x = origin_m[0] + (np.arange(shape[0]) + 0.5) * h_m - axis_xy_m[0]
    y = origin_m[1] + (np.arange(shape[1]) + 0.5) * h_m - axis_xy_m[1]
    return np.hypot(np.abs(x[:, None]) + h_m / 2, np.abs(y[None, :]) + h_m / 2)


def round_bore_design_mask(shape, h_m, origin_m, bore_mm, clearance_mm, axis_xy_m=(0.0, 0.0)):
    """Restrict additions to complete voxels inside the available bore radius."""
    radius_mm = bore_mm / 2 - clearance_mm
    if not np.isfinite(radius_mm) or not np.isfinite(clearance_mm) or radius_mm <= 0 or clearance_mm < 0:
        raise ValueError("Bore diameter and nonnegative radial clearance must leave a positive radius")
    outer = outer_corner_radius_m(shape, h_m, origin_m, axis_xy_m)
    inside_xy = outer <= np.nextafter(radius_mm * 1e-3, np.inf)
    return np.broadcast_to(inside_xy[:, :, None], shape)


def round_bore_check(grid, bore_mm, clearance_mm, axis_xy_m=(0.0, 0.0)):
    """Check a fixed-axis fit, without changing placement, shape or volume."""
    mask = np.asarray(grid.mask, dtype=bool)
    occupied_xy = mask.any(axis=2)
    if not occupied_xy.any():
        raise ValueError("An empty geometry has no bore requirement")
    allowed = round_bore_design_mask(grid.shape, grid.h, grid.origin,
                                    bore_mm, clearance_mm, axis_xy_m)
    radius_m = outer_corner_radius_m(grid.shape, grid.h, grid.origin, axis_xy_m)
    outer_diameter_mm = 2e3 * radius_m[occupied_xy].max()
    outside = int(np.count_nonzero(mask & ~allowed))
    return {"body_diameter_mm": float(outer_diameter_mm),
            "required_bore_mm": float(outer_diameter_mm + 2 * clearance_mm),
            "outside_cells": outside, "fits_geometrically": outside == 0,
            "allowed_design_cells": int(np.count_nonzero(allowed))}
