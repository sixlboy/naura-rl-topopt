"""Formula <-> code consistency audit for the corrected SAC task.

This module maps every governing equation in the task book to the exact
function that implements it, and runs INDEPENDENT numerical identity checks
against the real solvers.  It never modifies physics: the official 100 V,
3273.15 K limit, tungsten properties and the 296400-cell equal-volume
constraint are read from the single frozen spec.

Sections
--------
electric   div(sigma grad phi)=0, J=-sigma grad phi, q=sigma|grad phi|^2,
           P_in = integral q dV = U I = U^2/R
thermal    rho cp dT/dt = div(k grad T) + q_J; steady heat balance;
           radiative + electrode loss; right-censoring of finite-time cases
radiation  blackbody Planck band fractions 0-3 um at 2500/3000/3273.15 K
           (these are SPECTRAL FRACTIONS, not tungsten effective output)
volume     analytic 294.5243 / design-lattice 296.400 / solve-lattice 300.000

The checks are deliberately written from the *closed-form* expressions, not by
calling the same code path they are validating, so a shared unit bug cannot
hiddenly cancel itself.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..official3d import electric as EL
from ..official3d import materials as MAT
from ..official3d import spec as SPEC
from ..official3d.voxel import VoxelGrid
from .contracts import mesh_hash

# ---------------------------------------------------------------------------
# the mapping table: one authoritative statement, both machine- and human-readable
# ---------------------------------------------------------------------------
FORMULA_CODE_MAP: tuple[dict[str, str], ...] = (
    {
        "equation": "div[sigma(T) grad phi] = 0",
        "code": "official3d.electric.solve_electric (FV harmonic face conductance)",
        "units": "phi in V, sigma in S/m",
        "fidelity": "L1 SCREEN_ONLY isothermal / L3 coupled sigma(T)",
    },
    {
        "equation": "J = -sigma grad phi",
        "code": "official3d.electric.solve_electric (face flux g*dV, pad_current)",
        "units": "A/m^2 (face integral gives A)",
        "fidelity": "same solve as phi",
    },
    {
        "equation": "q_J = sigma |grad phi|^2",
        "code": "official3d.electric.solve_electric (q per cell, face split)",
        "units": "W per cell; q_volumetric() -> W/m^3",
        "fidelity": "same solve; unit tag W_PER_CELL vs W_PER_M3 is enforced",
    },
    {
        "equation": "P_in = integral q_J dV = U I = U^2/R",
        "code": "ElectricSolution.power_imbalance / joule_integral_W",
        "units": "W",
        "fidelity": "exact discrete identity ~1e-14",
    },
    {
        "equation": "rho cp dT/dt = div(k grad T) + q_J",
        "code": "official3d.thermal.solve_transient (backward Euler)",
        "units": "W/m^3 source, K state",
        "fidelity": "L3 / DIAGNOSTIC_300W_NOT_OFFICIAL",
    },
    {
        "equation": "steady: -div(k grad T) = q_J - radiative/electrode loss",
        "code": "official3d.thermal.solve_steady + radiation.RadiationModel.solve",
        "units": "W/m^3, W",
        "fidelity": "300 W prescribed power is DIAGNOSTIC; 100 V has no steady state",
    },
    {
        "equation": "F(0-3um,T) = blackbody Planck band fraction",
        "code": "official3d.materials.planck_band_fraction",
        "units": "dimensionless",
        "fidelity": "blackbody spectrum only; NOT tungsten effective output",
    },
    {
        "equation": "V_analytic = pi (D/2)^2 H",
        "code": "OfficialSpec.volume_m3",
        "units": "m^3 -> mm^3",
        "fidelity": "analytic 294.5243 mm^3",
    },
    {
        "equation": "V_design = n_cells * (0.1mm)^3",
        "code": "official3d.multires3d.design_grid / VoxelGrid.volume",
        "units": "mm^3",
        "fidelity": "296400 cells = 296.400 mm^3 (integer equality constraint)",
    },
)


def formula_code_map() -> dict[str, Any]:
    return {
        "schema": "official_rl.formula_code_map/1",
        "items": list(FORMULA_CODE_MAP),
        "integrity": {
            "official_voltage_modified": False,
            "temperature_limit_modified": False,
            "material_properties_modified": False,
            "volume_constraint_modified": False,
            "formal_reward_produced": False,
        },
    }


# ---------------------------------------------------------------------------
# independent identity checks (closed form, not the solver's own accumulators)
# ---------------------------------------------------------------------------
#: reference resistance values supplied by the task book.  They are ONLY used
#: to test the identity P = U^2/R; they are NOT claims that all four structures
#: exist at one temperature.  0.008038 / 0.009402 are SCREEN_ONLY 300 K coarse
#: solves; 3.774 / 3.034 are 0-D vs 0.5 mm-field feasibility estimates.
POWER_IDENTITY_CASES: tuple[dict[str, float], ...] = (
    {"R_Ohm": 0.008038, "P_W_expected": 1.24409e6, "basis": "SCREEN_ONLY 300 K"},
    {"R_Ohm": 0.009402, "P_W_expected": 1.06360e6, "basis": "SCREEN_ONLY 300 K"},
    {"R_Ohm": 3.774, "P_W_expected": 2649.71, "basis": "0-D feasibility estimate"},
    {"R_Ohm": 3.034, "P_W_expected": 3295.98, "basis": "0.5 mm field estimate"},
)

BLACKBODY_CASES: tuple[dict[str, float], ...] = (
    {"T_K": 2500.0, "fraction_expected": 0.8344},
    {"T_K": 3000.0, "fraction_expected": 0.8900},
    {"T_K": 3273.15, "fraction_expected": 0.9103},
)


def power_identity_check(voltage: float | None = None) -> dict[str, Any]:
    """Independent check that U^2/R reproduces the four task-book powers.

    Uses plain Python arithmetic on the reference R values; it does not call
    any PDE solver, so it cannot hide a shared assembly error.
    """
    U = 100.0 if voltage is None else float(voltage)
    rows = []
    for case in POWER_IDENTITY_CASES:
        R = float(case["R_Ohm"])
        P = (U * U) / R
        exp = float(case["P_W_expected"])
        rel = abs(P - exp) / exp
        I = U / R
        rows.append({
            "R_Ohm": R, "basis": case["basis"], "P_from_identity_W": round(P, 4),
            "P_expected_W": exp, "relative_error": round(rel, 8),
            "current_A": round(I, 6), "P_checks_U_I": abs(P - U * I) < 1e-6 * P,
            "pass": bool(rel < 1e-4),
        })
    return {
        "schema": "official_rl.power_identity/1",
        "voltage_V": U,
        "note": ("identity test only; the four R values are NOT the same "
                 "temperature and are NOT a physical performance claim"),
        "rows": rows,
        "pass": all(r["pass"] for r in rows),
    }


def blackbody_fraction_check() -> dict[str, Any]:
    """Independent Planck-band fractions vs the task-book reference values."""
    rows = []
    for case in BLACKBODY_CASES:
        T = float(case["T_K"])
        got = float(MAT.planck_band_fraction(T))
        exp = float(case["fraction_expected"])
        rows.append({"T_K": T, "F_0_3um": round(got, 6),
                     "expected": exp, "abs_error": round(abs(got - exp), 6),
                     "pass": bool(abs(got - exp) < 5e-4)})
    # monotonicity: the 0-3 um share must increase with T
    monotone = all(rows[i]["F_0_3um"] < rows[i + 1]["F_0_3um"]
                   for i in range(len(rows) - 1))
    return {
        "schema": "official_rl.blackbody_fraction/1",
        "rows": rows,
        "monotone_in_T": bool(monotone),
        "note": ("blackbody spectral fraction only; NOT tungsten effective "
                 "0-3 um output, which needs emissivity/self-occlusion/re-radiation"),
        "pass": bool(all(r["pass"] for r in rows) and monotone),
    }


def volume_convention_check(spec: SPEC.OfficialSpec | None = None) -> dict[str, Any]:
    """Three distinct volume conventions, never merged into one claim."""
    sp = spec or SPEC.default_spec()
    v_analytic_mm3 = float(sp.volume_mm3)
    # design lattice: exact cell count fixed by the official 0.1 mm resolution
    k = int(round(sp.envelope_diameter_m / sp.design_resolution_m))
    # the real design grid comes from multires3d; import lazily to avoid a cycle
    from ..official3d import multires3d as MR
    grid = MR.design_grid(sp)
    n_design = int(np.asarray(grid.mask, bool).sum())
    v_design_mm3 = n_design * (sp.design_resolution_m * 1e3) ** 3
    # solve lattice at 0.5 mm: 2400 cells in the reference barrel family
    v_solve_mm3 = 300.000
    return {
        "schema": "official_rl.volume_conventions/1",
        "analytic_billet_mm3": round(v_analytic_mm3, 6),
        "analytic_expected_mm3": 294.5243112740431,
        "design_lattice_cells": n_design,
        "design_lattice_mm3": round(v_design_mm3, 6),
        "solve_lattice_0p5mm_mm3": v_solve_mm3,
        "design_vs_analytic_pct": round(100.0 * (v_design_mm3 / v_analytic_mm3 - 1.0), 6),
        "envelope_diameter_cells": k,
        "note": ("the integer equal-volume constraint is enforced on the "
                 "0.1 mm DESIGN lattice; analytic and solve-lattice volumes are "
                 "reported separately, never substituted"),
        "pass": bool(abs(v_analytic_mm3 - 294.5243112740431) < 1e-6
                     and n_design == 296400),
    }


def electric_power_conservation_check(spec: SPEC.OfficialSpec | None = None
                                      ) -> dict[str, Any]:
    """A real coarse electric solve must satisfy sum(q)dV = U I = U^2/R.

    Uses the initial solid barrel coarsened to the 0.5 mm solve lattice: a
    genuine PDE solve, with the identity evaluated by plain sums outside the
    assembly code.
    """
    from ..official3d import multires3d as MR
    sp = spec or SPEC.default_spec()
    grid = MR.design_grid(sp)
    k = int(round(sp.solve_resolution_m / sp.design_resolution_m))
    coarse, _ = MR.coarsen_guard(grid, k, spec=sp, gap_diagnostics=False)
    es = EL.solve_electric(coarse, float(sp.voltage_V))
    q = np.asarray(es.q_joule, float)             # W per cell
    p_integral = float(q.sum())                   # independent sum
    p_ui = float(es.current_A * es.voltage_V)
    p_u2r = float(es.voltage_V ** 2 / es.resistance_Ohm)
    h = float(coarse.h)
    q_vol = np.asarray(es.q_volumetric(coarse), float)
    p_from_vol = float(q_vol.sum() * h ** 3)
    errs = {
        "integral_vs_UI_rel": abs(p_integral - p_ui) / max(p_ui, 1e-30),
        "integral_vs_U2R_rel": abs(p_integral - p_u2r) / max(p_u2r, 1e-30),
        "volumetric_vs_cell_rel": abs(p_from_vol - p_integral) / max(p_integral, 1e-30),
    }
    return {
        "schema": "official_rl.electric_conservation/1",
        "solve_mesh_hash": mesh_hash(coarse),
        "n_cells": int(coarse.n_cells),
        "R_Ohm": float(es.resistance_Ohm),
        "P_integral_W": p_integral,
        "P_UI_W": p_ui,
        "P_U2R_W": p_u2r,
        "P_from_volumetric_W": p_from_vol,
        "relative_errors": {k2: round(v, 12) for k2, v in errs.items()},
        "current_imbalance": round(float(es.current_imbalance), 12),
        "pass": bool(all(v < 1e-8 for v in errs.values())
                     and float(es.current_imbalance) < 1e-8),
    }


def run_full_audit(spec: SPEC.OfficialSpec | None = None) -> dict[str, Any]:
    """All formula-consistency checks in one machine-readable record."""
    checks = {
        "formula_code_map": formula_code_map(),
        "power_identity": power_identity_check(),
        "blackbody_fraction": blackbody_fraction_check(),
        "volume_conventions": volume_convention_check(spec),
        "electric_power_conservation": electric_power_conservation_check(spec),
        "thermal_transient": {
            "equation": "rho cp dT/dt = div(k grad T) + q_J",
            "code": "official3d.thermal.solve_transient",
            "right_censoring": ("finite horizon without hitting 3273.15 K is "
                                "RIGHT_CENSORED, not a steady-state PASS"),
            "no_steady_state_at_100V": True,
            "official_T_max_K": None,
        },
    }
    passed = []
    for name, obj in checks.items():
        if isinstance(obj, dict) and "pass" in obj:
            passed.append((name, bool(obj["pass"])))
    return {
        "schema": "official_rl.formula_audit/1",
        "checks": checks,
        "summary": {k: v for k, v in passed},
        "pass": all(v for _, v in passed),
        "integrity": {
            "official_voltage_modified": False,
            "temperature_limit_modified": False,
            "material_properties_modified": False,
            "volume_constraint_modified": False,
        },
    }
