"""Official surface-instability perturbation scenario (task 9).

The official statement gives a 200 um-amplitude, 500 um-period sinusoidal
initial surface ripple as a FAILURE-MECHANISM scenario (advanced task 2),
NOT as a target morphology.  This module builds the comparison:

* unperturbed structure
* structure with the official ripple applied
* temperature change (only where a real solve exists)
* local evaporation-flux change (only with a trusted evaporation model)
* whether the ripple AMPLIFIES (area-ratio > 1 concentrates flux at pits)
* design-dependent disturbance resistance

The ripple is applied on a FINER verification grid than the 0.1 mm design
lattice where needed (500 um period = 5 design cells; amplitude 200 um =
2 cells -- resolvable, but curvature estimates use the finer ``rippled_tile``
unit cell from official3d.evaporate).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .problem_spec import OfficialProblemSpec, official_problem_spec
from .contracts import L0, L4, SOURCE_OFFICIAL, SOURCE_DERIVED, MASKED_UNVERIFIED


def official_ripple_parameters(cfg: OfficialProblemSpec | None = None
                               ) -> dict[str, Any]:
    cfg = cfg or official_problem_spec()
    h = cfg.spec.design_resolution_m
    amp = 200e-6
    per = 500e-6
    return {
        "amplitude_m": amp, "period_m": per,
        "amplitude_design_cells": amp / h,
        "period_design_cells": per / h,
        "resolvable_on_design_grid": (amp / h >= 1.0 and per / h >= 2.0),
        "source": "OFFICIAL advanced task 2 (part_009-010)",
        "note": "NOT a target shape; an initial-condition perturbation for "
                "failure-mechanism analysis",
    }


def apply_ripple(mask: np.ndarray, h_m: float, *, axis: int = 2,
                 amplitude_m: float = 200e-6,
                 period_m: float = 500e-6) -> np.ndarray:
    """Apply a 1-D sinusoidal ripple to the free surface of a binary mask.

    The ripple shifts the material boundary along ``axis`` as a function of
    the transverse coordinate (the official 1-D initial-undulation model).
    Fixed electrode cells are NOT re-derivable here; callers must re-run
    the electrode projection afterwards.
    """
    m = np.asarray(mask, bool).copy()
    amp_cells = amplitude_m / h_m
    per_cells = max(period_m / h_m, 2.0)
    trans = [a for a in range(3) if a != axis]
    coords = np.arange(m.shape[trans[0]], dtype=float)
    shift = amp_cells * np.sin(2.0 * np.pi * coords / per_cells)
    for j, s in enumerate(shift):
        s = int(round(s))
        if s == 0:
            continue
        sl = [slice(None)] * 3
        sl[trans[0]] = j
        col = m[tuple(sl)]
        # shift the material column along the axis direction
        moved = np.zeros_like(col)
        if s > 0:
            moved[s:, ...] = col[:-s, ...] if s < col.shape[0] else False
        elif s < 0:
            moved[:s, ...] = col[-s:, ...]
        m[tuple(sl)] = moved
    return m


def ripple_amplification(cfg: OfficialProblemSpec | None = None
                         ) -> dict[str, Any]:
    """Does the official ripple amplify itself (pits deepen)?

    Uses the REAL official3d.evaporate unit-cell study: analytic area ratio
    and self-view/escape effects of a rippled vs smooth tile at
    evaporation-relevant temperature.  Untrusted parts stay masked.
    """
    from ..official3d import evaporate as EV
    cfg = cfg or official_problem_spec()
    study = EV.ripple_study(h=50e-6, n_rays=128)
    area_ratio = float(study.get("area_ratio_analytic",
                                 study.get("area_ratio_model")))
    return {
        "status": study.get("status", "RIPPLE_UNIT_CELL"),
        "area_ratio_analytic": area_ratio,
        "area_ratio_model": study.get("area_ratio_model"),
        "area_ratio_error": study.get("area_ratio_error"),
        "escape_per_area_rippled": study.get("escape_per_area_rippled"),
        "escape_per_area_smooth": study.get("escape_per_area_smooth"),
        "evaporation_enhancement_area_only":
            study.get("evaporation_enhancement_area_only"),
        "amplification_conclusion": (
            "RIPPLE_AMPLIFIES_LOCAL_FLUX" if area_ratio and area_ratio > 1.02
            else "NEGLIGIBLE"),
        "evaporation_flux_comparison": "MASKED_UNVERIFIED (EVAP_SIGN)",
        "note": "unit-cell study is real; absolute fluxes stay masked until "
                "the evaporation sign conflict is resolved",
    }


def compare_unperturbed_vs_rippled(grid, *,
                                   cfg: OfficialProblemSpec | None = None
                                   ) -> dict[str, Any]:
    """Structure-level comparison.  Temperature/flux deltas are computed
    ONLY from real solves the caller provides; absent -> masked."""
    cfg = cfg or official_problem_spec()
    from ..official3d import multires3d as MR
    params = official_ripple_parameters(cfg)
    m = np.asarray(grid.mask, bool)
    m_rip = apply_ripple(m, grid.h)
    from ..official3d.voxel import VoxelGrid
    g_rip = VoxelGrid(np.ascontiguousarray(m_rip, bool), grid.h, grid.origin,
                      dict(grid.meta))
    dm0 = MR.design_metrics(grid, cfg.spec)
    dm1 = MR.design_metrics(g_rip, cfg.spec)
    return {
        "ripple_params": params,
        "n_cells_before": int(m.sum()),
        "n_cells_after": int(m_rip.sum()),
        "cells_changed": int(np.count_nonzero(m ^ m_rip)),
        "connectivity_preserved": bool(dm1["connectivity_ok"] and
                                       dm0["connectivity_ok"]),
        "electrode_status_after": "MUST_REPROJECT (ripple moves the "
                                  "boundary; electrode pads must be "
                                  "restored before any solve)",
        "temperature_change_K": None,
        "temperature_change_status": "MASKED_UNVERIFIED (no verified 100 V "
                                     "steady state exists)",
        "local_flux_change": None,
        "local_flux_change_status": "MASKED_UNVERIFIED (EVAP_SIGN)",
        "resistance_change_Ohm": None,
        "resistance_change_status": "computable on request at L2 (real "
                                    "isothermal PDE) -- not run here",
        "design_resistance_to_disturbance": "comparable across designs "
                                            "via cells_changed and "
                                            "connectivity_preserved",
        "note": "this is a VERIFICATION scenario, not an RL target; RL is "
                "never asked to generate a sinusoidal or spiral shape",
    }
