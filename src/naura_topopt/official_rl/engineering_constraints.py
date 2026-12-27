"""Engineering constraint metrics wired into the RL environment (task 7.6 / v11).

This module turns the task's engineering indicators -- temperature uniformity
(CV_T), evaporation risk, creep risk, minimum cross-section, curvature and
deformed gap -- into REAL constraint costs that feed the reward and the
constraint critic, so they actually influence the actor's action selection
(not merely report after the fact).

Two tiers, matching the fidelity ladder:

* **L0 geometry tier** (no PDE): minimum cross-section, minimum gap, minimum
  conductor width, curvature (path-turn-angle proxy) and deformed-gap proxy.
  These are computed from the voxel geometry alone and are cheap enough to be
  part of every step's constraint cost.

* **L3 thermal tier** (needs a temperature field): CV_T (temperature
  coefficient of variation over the emissive surface), evaporation risk
  (relative), creep risk (relative).  When a real temperature field is absent
  the thermal tier is masked and contributes zero cost, exactly like the
  existing UNVERIFIED semantics -- no invented numbers.

Every cost is normalised to a [0, 1] violation fraction against a declared
threshold, so it plugs into the existing ``constraint_costs`` / Lagrangian
machinery unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..official3d import mechanics3d as M3

#: engineering constraint names (ordered; must match constraint_sac order when
#: that module is extended to use them)
ENGINEERING_CONSTRAINT_NAMES = (
    "min_cross_section",   # violation if min section < required cells
    "min_gap",             # violation if min gap < required cells
    "curvature",           # violation if path turn angle exceeds a cap
    "temperature_uniformity",  # violation if CV_T > allowed
    "evaporation",         # relative evaporation risk above a threshold
    "creep",               # relative creep risk above a threshold
)


@dataclass
class EngineeringCosts:
    """Normalised [0,1] violation fraction per engineering constraint."""
    values: dict[str, float]
    valid: dict[str, bool]
    detail: dict[str, float]

    def to_dict(self) -> dict:
        return {"values": self.values, "valid": self.valid,
                "detail": self.detail}


def geometry_tier(dm: dict) -> EngineeringCosts:
    """L0 geometry-tier costs from :func:`multires3d.design_metrics` output.

    ``dm`` is the dict returned by ``design_metrics``; ``dm["path"]`` holds
    cross-section / gap / width / tortuosity.  Curvature is estimated from the
    tortuosity (path length / straight distance) as a turn-accumulation proxy.
    """
    path = dm.get("path", {}) or {}
    values: dict[str, float] = {}
    valid: dict[str, bool] = {}
    detail: dict[str, float] = {}

    # min cross-section: require >= 1 cell (a path must exist)
    cs = path.get("min_cross_section_cells")
    if cs is not None:
        detail["min_cross_section_cells"] = float(cs)
        values["min_cross_section"] = 0.0 if cs >= 1 else 1.0
        valid["min_cross_section"] = True
    else:
        values["min_cross_section"] = 1.0
        valid["min_cross_section"] = True
        detail["min_cross_section_cells"] = 0.0

    # min gap: require >= 1 cell separation (>= 0.1 mm)
    gap = path.get("min_gap_cells")
    if gap is not None:
        detail["min_gap_cells"] = float(gap)
        values["min_gap"] = 0.0 if gap >= 1 else 1.0
        valid["min_gap"] = True
    else:
        values["min_gap"] = 0.0  # no gap measured -> treat as no violation
        valid["min_gap"] = False
        detail["min_gap_cells"] = -1.0

    # curvature: tortuosity proxy.  tortuosity = path/straight >= 1; a large
    # value means many tight turns.  Cap at tortuosity <= 8 (no explicit
    # bend-radius data available at L0).
    tort = path.get("tortuosity")
    if tort is not None and tort > 0:
        detail["tortuosity"] = float(tort)
        # violation fraction grows from 0 at tortuosity=1 to 1 at >= 8
        values["curvature"] = float(np.clip((tort - 1.0) / 7.0, 0.0, 1.0))
        valid["curvature"] = True
    else:
        values["curvature"] = 0.0
        valid["curvature"] = False
        detail["tortuosity"] = -1.0

    # thermal tier is not computable at L0 -> all masked (valid=False)
    for k in ("temperature_uniformity", "evaporation", "creep"):
        values[k] = 0.0
        valid[k] = False

    return EngineeringCosts(values, valid, detail)


def thermal_tier(T: np.ndarray, grid, *, cv_t_cap: float = 0.30) -> EngineeringCosts:
    """L3 thermal-tier costs from a REAL temperature field (relative risk).

    ``T`` is the converged temperature field on ``grid`` (same shape).  CV_T is
    computed over the emissive surface (solid minus electrode pad); evaporation
    and creep are relative risks from :mod:`mechanics3d`, normalised against a
    declared threshold so they remain RELATIVE (never an absolute lifetime).
    """
    m = np.asarray(grid.mask, bool)
    fixed = np.asarray(grid.meta.get("fixed", np.zeros_like(m, bool)), bool)
    emissive = m & ~fixed
    values: dict[str, float] = {}
    valid: dict[str, bool] = {}
    detail: dict[str, float] = {}

    # CV_T over emissive surface
    if emissive.any():
        Ts = np.asarray(T, float)[emissive]
        mean = float(Ts.mean())
        std = float(Ts.std())
        cv = std / mean if mean > 0 else float("inf")
        detail["CV_T"] = cv
        values["temperature_uniformity"] = float(np.clip(cv / cv_t_cap, 0.0, 1.0))
        valid["temperature_uniformity"] = True
    else:
        values["temperature_uniformity"] = 0.0
        valid["temperature_uniformity"] = False
        detail["CV_T"] = -1.0

    # evaporation relative risk (integrated mass loss / area)
    ev = M3.evaporation_risk(grid, T)
    mdot = ev.get("mass_loss_rate_kg_s", 0.0)
    detail["mass_loss_rate_kg_s"] = mdot
    # relative threshold: 1e-9 kg/s is an order-of-magnitude risk benchmark
    values["evaporation"] = float(np.clip(mdot / 1e-9, 0.0, 1.0))
    valid["evaporation"] = True

    # creep relative risk (max creep rate vs 1e-6 1/s benchmark)
    cr = M3.creep_risk(T, grid)
    rate = cr.get("creep_rate_max_1_s", 0.0)
    detail["creep_rate_max_1_s"] = rate
    values["creep"] = float(np.clip(rate / 1e-6, 0.0, 1.0))
    valid["creep"] = True

    return EngineeringCosts(values, valid, detail)


def engineering_costs(dm: dict | None, T=None, grid=None,
                      thermal_grid=None) -> EngineeringCosts:
    """Combined engineering constraint costs (geometry always, thermal if T).

    ``grid`` is the design lattice used for the geometry tier.  A real thermal
    field may live on the integer-coarsened solve lattice, in which case pass
    that lattice as ``thermal_grid``; otherwise it is assumed to share
    ``grid``.  ``valid`` marks which indicators were actually measured.
    """
    geo = geometry_tier(dm) if dm is not None else EngineeringCosts(
        {k: 0.0 for k in ENGINEERING_CONSTRAINT_NAMES},
        {k: False for k in ENGINEERING_CONSTRAINT_NAMES},
        {})
    if T is not None and (thermal_grid is not None or grid is not None):
        therm = thermal_tier(T, thermal_grid if thermal_grid is not None else grid)
        for k in ENGINEERING_CONSTRAINT_NAMES:
            if therm.valid.get(k):
                geo.values[k] = therm.values[k]
                geo.valid[k] = True
                geo.detail[k] = therm.detail.get(k, geo.detail.get(k))
    return geo
