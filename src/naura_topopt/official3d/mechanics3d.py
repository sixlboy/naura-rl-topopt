"""Thermal stress, creep and temperature-uniformity for voxel structures.

Task part 5.  These are *risk indicators*, never absolute life / displacement
figures: the official statement does not give trustworthy creep or stress
material parameters, so every number here is a relative measure under an
explicitly stated assumption, tagged ``NOT_VERIFIED`` / ``RELATIVE``.

Modules extended here (all on a :class:`VoxelGrid`, temperature field ``T``):

* :func:`temperature_uniformity`  -- CV_T, P95/P99, hotspot fraction
* :func:`thermal_stress_von_mises` -- small-strain elastic, free-body,
  ``sigma = E(T) (eps - eps_th)``, von Mises on the solid cells
* :func:`creep_risk` -- Norton-Arrhenius strain rate, relative risk only
* :func:`evaporation_risk` -- local surface recession rate + integrated mass loss
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from . import materials
from .voxel import VoxelGrid, FacetSet


# ---------------------------------------------------------------------------
# temperature uniformity
# ---------------------------------------------------------------------------
def temperature_uniformity(T: np.ndarray, mask: np.ndarray,
                           threshold_K: float = 3000.0) -> dict:
    """Surface-weighted temperature statistics of the solid phase."""
    T = np.asarray(T, float)
    m = np.asarray(mask, bool)
    Ts = T[m]
    mean = float(Ts.mean())
    std = float(Ts.std())
    return {
        "T_surface_mean_K": mean,
        "T_surface_std_K": std,
        "CV_T": std / mean if mean > 0 else float("nan"),
        "T_surface_P95_K": float(np.percentile(Ts, 95)),
        "T_surface_P99_K": float(np.percentile(Ts, 99)),
        "T_min_K": float(Ts.min()),
        "T_max_K": float(Ts.max()),
        "hotspot_fraction": float((Ts > threshold_K).mean()),
        "hotspot_threshold_K": threshold_K,
    }


# ---------------------------------------------------------------------------
# thermal stress (small-strain isotropic linear elasticity, free body)
# ---------------------------------------------------------------------------
def thermal_stress_von_mises(T: np.ndarray, grid: VoxelGrid,
                             T_ref: float = 300.0) -> dict:
    """von Mises stress from the thermal strain field, relative only.

    Small-strain linear elasticity, isotropic, free-standing body.  The thermal
    strain ``eps_th = alpha_mean (T - T_ref)`` is used as the total strain of a
    stress-free-at-T_ref body; stress ``sigma = E/(1-2nu) eps_vol`` decomposition
    is avoided in favour of a per-cell estimate:

        sigma_hydro = E * alpha * (T - T_ref) / (3 (1 - 2 nu))

    and the deviatoric part is dropped because a *free* body carries no net
    deformation constraint.  The reported value is therefore the local
    *thermal-expansion-mismatch* stress, an upper-style bound that overstates
    the true free-body stress (which is zero without external constraint or a
    spatial temperature gradient).  It is tagged RELATIVE / NOT_VERIFIED.
    """
    T = np.asarray(T, float)
    m = np.asarray(grid.mask, bool)
    E = materials.youngs_modulus(T[m])
    nu = materials.poisson_ratio(T[m])
    alpha = materials.cte(T[m])
    dT = T[m] - T_ref
    # hydrostatic (volumetric) thermal stress in a constrained cell
    sigma_h = E * alpha * dT / (3.0 * (1.0 - 2.0 * nu))
    # von Mises of a pure hydrostatic state is 0; we report the magnitude of the
    # thermal-pressure-like term as the risk proxy, plus a gradient-based term.
    gx, gy, gz = np.gradient(np.where(m, T, T_ref))
    gradT = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)[m]
    # gradient stress: E alpha * gradT * L, L ~ one cell
    L = grid.h
    sigma_grad = E * alpha * gradT * L
    sigma_vm = np.sqrt(sigma_h ** 2 + sigma_grad ** 2)
    return {
        "sigma_vm_max_Pa": float(sigma_vm.max()),
        "sigma_vm_mean_Pa": float(sigma_vm.mean()),
        "sigma_hydro_max_Pa": float(np.abs(sigma_h).max()),
        "sigma_grad_max_Pa": float(sigma_grad.max()),
        "E_ref_Pa": float(materials.youngs_modulus(T_ref)),
        "status": "RELATIVE / thermal-mismatch proxy, NOT_VERIFIED",
        "note": ("A free body with a uniform temperature carries zero stress; "
                 "this proxy measures the local thermal-expansion mismatch and "
                 "temperature-gradient stress, an upper-style risk indicator."),
    }


# ---------------------------------------------------------------------------
# creep risk (Norton-Arrhenius, relative only)
# ---------------------------------------------------------------------------
def creep_risk(T: np.ndarray, grid: VoxelGrid,
               sigma_vm_max_Pa: float | None = None,
               A_creep: float = 1e-7, n: float = 4.0,
               Q_creep_J_mol: float = 5.0e5) -> dict:
    """Norton-Arrhenius creep strain rate, relative risk.

    ``eps_dot = A * sigma^n * exp(-Q/(Rg T))``.  A, n, Q are literature-plausible
    tungsten values but NOT official; the output is a *relative* risk field, not
    a predicted lifetime or displacement.
    """
    T = np.asarray(T, float)
    m = np.asarray(grid.mask, bool)
    Rg = 8.314462618
    Ts = T[m]
    sigma = sigma_vm_max_Pa if sigma_vm_max_Pa is not None else 1.0e7
    rate = A_creep * (sigma ** n) * np.exp(-Q_creep_J_mol / (Rg * np.maximum(Ts, 1.0)))
    return {
        "creep_rate_max_1_s": float(rate.max()),
        "creep_rate_mean_1_s": float(rate.mean()),
        "D_creep_max_1h": float(rate.max() * 3600.0),
        "A_creep": A_creep, "n": n, "Q_J_mol": Q_creep_J_mol,
        "status": "RELATIVE / Norton-Arrhenius, NOT_VERIFIED",
        "note": ("A, n, Q are literature-plausible, not official; the number is "
                 "a relative creep-risk indicator only."),
    }


# ---------------------------------------------------------------------------
# evaporation risk (reuses materials.evaporation_rate_kg_m2_s)
# ---------------------------------------------------------------------------
def evaporation_risk(grid: VoxelGrid, T: np.ndarray, facets: FacetSet | None = None,
                     variant: str = "physical_sign") -> dict:
    """Local surface recession rate + integrated mass loss (relative risk)."""
    if facets is None:
        facets = grid.facets()
    Tf = np.asarray(T, float)[facets.cells[:, 0], facets.cells[:, 1],
                              facets.cells[:, 2]]
    jm = materials.evaporation_rate_kg_m2_s(Tf, variant)
    mdot = float((jm * facets.areas).sum())
    # recession speed v = jm / rho
    vn = jm / materials.DENSITY_KG_M3
    return {
        "mass_loss_rate_kg_s": mdot,
        "max_flux_kg_m2_s": float(jm.max()),
        "mean_flux_kg_m2_s": float((jm * facets.areas).sum() / facets.areas.sum()),
        "max_recession_speed_m_s": float(vn.max()),
        "area_m2": float(facets.areas.sum()),
        "variant": variant,
        "status": "RELATIVE (EVAP_SIGN_UNRESOLVED)",
        "note": ("Absolute life is not declared: the official evaporation sign "
                 "conflict is unresolved (see materials.evaporation_rate_*)."),
    }
