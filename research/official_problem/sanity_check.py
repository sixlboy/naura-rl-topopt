"""Order-of-magnitude consistency checks on the official problem statement.

Every number produced here is an *estimate* built from the geometry and
constants printed in the official figure plus textbook tungsten properties.
Nothing here is a simulation result and nothing is used to change any physics
model in the project.  Output is a JSON block that the reports cite.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research" / "official_problem" / "index"

# ---- officially printed numbers (see official_transcription.md) -------------
D_MM = 5.0
H_MM = 15.0
VOXEL_MM = 0.1
RHO_KG_M3 = 19350.0
EMISS_BAND = 0.35          # 0-3 um band
SIGMA = 5.670374419e-8
T_LIMIT_K = 3273.15        # 3000 degC
V_DC = 100.0

# ---- literature values (NOT official; used only for a sanity check) --------
RHO_E_3000 = 8.5e-7        # Ohm m, tungsten at ~3000 K
RHO_E_2500 = 6.5e-7        # Ohm m, tungsten at ~2500 K

A_EXP = 3.9e8              # g/(cm^2 s)
B_EXP = 1.023e5            # K  (sign resolved from figure 1, see report)


def main() -> int:
    r_m = D_MM / 2 / 1000
    h_m = H_MM / 1000
    vol = math.pi * r_m**2 * h_m
    a_side = 2 * math.pi * r_m * h_m
    a_tot = a_side + 2 * math.pi * r_m**2
    a_cross = math.pi * r_m**2

    mass_g = vol * RHO_KG_M3 * 1000.0
    n_vox_bbox = (D_MM / VOXEL_MM) * (D_MM / VOXEL_MM) * (H_MM / VOXEL_MM)
    n_vox_cyl = math.pi * (r_m * 1000 / VOXEL_MM) ** 2 * (H_MM / VOXEL_MM)

    def resistance(rho_e: float) -> float:
        return rho_e * h_m / a_cross

    def power(v: float, rho_e: float) -> float:
        return v**2 / resistance(rho_e)

    def p_rad(t: float, eps: float = EMISS_BAND) -> float:
        return eps * SIGMA * t**4 * a_tot

    def t_eq(p: float, eps: float = EMISS_BAND) -> float:
        return (p / (eps * SIGMA * a_tot)) ** 0.25

    rows = {
        "geometry": {
            "diameter_mm": D_MM,
            "height_mm": H_MM,
            "aspect_ratio_h_over_d": H_MM / D_MM,
            "volume_mm3": round(vol * 1e9, 4),
            "cross_section_mm2": round(a_cross * 1e6, 4),
            "side_area_mm2": round(a_side * 1e6, 4),
            "total_area_mm2": round(a_tot * 1e6, 4),
            "mass_g_at_19350": round(mass_g, 4),
        },
        "discretisation_at_0p1mm": {
            "bbox_voxels": round(n_vox_bbox),
            "inside_cylinder_approx": round(n_vox_cyl),
            "note": "1 voxel = 0.1 mm cube; official text fixes resolution, not the scheme",
        },
        "ohmic_check": {
            "assumed_rho_e_3000K_ohm_m": RHO_E_3000,
            "resistance_ohm": round(resistance(RHO_E_3000), 8),
            "power_at_100V_W": round(power(V_DC, RHO_E_3000), 1),
            "radiated_power_at_3273K_W": round(p_rad(T_LIMIT_K), 1),
            "ratio_dissipation_over_radiation": round(power(V_DC, RHO_E_3000) / p_rad(T_LIMIT_K), 1),
            "equilibrium_T_for_100V_K": round(t_eq(power(V_DC, RHO_E_3000)), 0),
            "voltage_for_3273K_equilibrium_V": round(math.sqrt(p_rad(T_LIMIT_K) * resistance(RHO_E_3000)), 3),
            "verdict": "INCONSISTENT_BY_ORDERS_OF_MAGNITUDE",
        },
        "evaporation_check": {
            "gamma_e_at_2000K_g_cm2_s": None,
            "gamma_e_at_2500K_g_cm2_s": None,
            "gamma_e_at_3000K_g_cm2_s": None,
            "mass_loss_rate_2500K_g_s": None,
            "mass_loss_rate_3000K_g_s": None,
            "hours_to_36pct_mass_loss_2500K": None,
            "hours_to_36pct_mass_loss_3000K": None,
        },
        "assumptions": [
            "rho_e values are literature estimates, not official data",
            "emissivity taken as the printed 0-3 um band value 0.35 everywhere",
            "radiation to the enclosing sphere treated as black-body exchange, no self-shadowing",
            "evaporation taken uniform over the whole surface (real problem has local hot spots)",
        ],
    }

    gam = {t: A_EXP * math.exp(-B_EXP / t) for t in (2000.0, 2500.0, 3000.0)}
    rows["evaporation_check"]["gamma_e_at_2000K_g_cm2_s"] = f"{gam[2000.0]:.3e}"
    rows["evaporation_check"]["gamma_e_at_2500K_g_cm2_s"] = f"{gam[2500.0]:.3e}"
    rows["evaporation_check"]["gamma_e_at_3000K_g_cm2_s"] = f"{gam[3000.0]:.3e}"
    a_cm2 = a_tot * 1e4
    for t in (2500.0, 3000.0):
        mdot = gam[t] * a_cm2
        rows["evaporation_check"][f"mass_loss_rate_{int(t)}K_g_s"] = f"{mdot:.3e}"
        # 20 % linear shrinkage of a 5 mm diameter -> ~36 % volume/mass loss
        rows["evaporation_check"][f"hours_to_36pct_mass_loss_{int(t)}K"] = f"{0.36 * mass_g / mdot / 3600.0:.3e}"
    rows["evaporation_check"]["failure_definition"] = (
        "official: any characteristic scale change >= 20 %; 5 mm diameter shrinking 20 % "
        "means 0.5 mm radial recession, i.e. ~36 % volume loss"
    )

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sanity_check.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
