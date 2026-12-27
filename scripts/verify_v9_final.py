"""v9 final independent verification of the published best structure.

Full checks (all with the SAME fixed global electrode, real 100 V, tungsten):
  * steady electro-thermal-radiation: R, P_in, band1, current/energy balance
  * FULL coupled transient (rho_e(T), k(T), c_p(T) live): peak T over time,
    convergence to the steady state, temperature ceiling
  * equal volume (discrete cells) + analytic-vs-discrete volume disclosure
  * single 6-connectivity, fixed electrode preserved
  * lifetime-risk proxy: peak-temperature margin to the tungsten melting point
    (a SCREEN, not an official lifetime verdict -- no lifetime model is confirmed)

D8 envelope and 1 mm electrode contact remain PROJECT_ASSUMPTION.  This script
never claims official compliance.  Writes reports/v9_final_verification.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_v6_radiation_mechanism import solve_with_fields  # noqa: E402
from naura_topopt.official3d import high_fidelity as HF  # noqa: E402
from naura_topopt.official3d import radiation as RA  # noqa: E402
from naura_topopt.official3d import multires3d as MR  # noqa: E402
from naura_topopt.official3d import fixed_electrodes as FE  # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid  # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402
from verify_v8_fixed_electrode import evaluate_candidate  # noqa: E402

OUT = ROOT / "reports" / "v9_final_verification.json"
T_MELT_W_K = 3695.0     # tungsten melting point (literature, not official)


def main() -> int:
    spec = official_problem_spec()
    import sys as _sys
    mask_path = (Path(_sys.argv[1]) if len(_sys.argv) > 1
                 else ROOT / "runs" / "current" / "best_shape.npy")
    mask = np.load(mask_path)
    h = FE.H_DESIGN_M
    grid = VoxelGrid(np.ascontiguousarray(mask, bool), h,
                     FE.CANONICAL_ORIGIN_M,
                     {"designable": np.ones((FE.NX, FE.NY, FE.NZ), bool),
                      "envelope": np.ones((FE.NX, FE.NY, FE.NZ), bool)})
    rec = evaluate_candidate("v9_final", grid, spec)

    # analytic (continuous D5 billet) vs discrete integer-cell volume
    n_cells = int(mask.sum())
    discrete_vol = n_cells * h ** 3
    analytic_vol = np.pi * (0.5 * 5.0e-3) ** 2 * 15.0e-3
    rec["volume_disclosure"] = {
        "discrete_cell_count": n_cells,
        "discrete_volume_mm3": discrete_vol * 1e9,
        "analytic_D5_billet_volume_mm3": analytic_vol * 1e9,
        "relative_difference_pct": 100.0 * (discrete_vol - analytic_vol) / analytic_vol,
        "equal_volume_design_lattice": n_cells == 296400,
        "note": ("Official 'equal volume' is enforced as exact integer-cell "
                 "equality on the 0.1 mm design lattice; the analytic cylinder "
                 "volume differs by the discretisation residual shown here."),
    }

    # full coupled transient on the coarse solver lattice
    g = FE.install_fixed_electrode(grid)
    phs = spec.spec
    # Use the SAME K=2 solver coarsening as the trusted solve_with_fields
    # (0.2 mm solve lattice).  Deriving k from spec here gave k=5 and a
    # non-conducting coarse grid -- inconsistent with the steady evaluation.
    k = 2
    coarse, guard = MR.coarsen_guard(g, k, spec=phs, gap_diagnostics=False)
    # Use the SAME radiation discretisation as the trusted steady evaluation
    # (analyze_v6_radiation_mechanism: N_RAYS=4, FAR_FIELD=4).  Using n_rays=8
    # here made the transient and steady temperature fields incomparable.
    try:
        rad = RA.RadiationModel(coarse, n_rays=4, far_field_cells=4)
    except ValueError:
        rad = RA.RadiationModel(coarse, n_rays=4)
    t0 = time.time()
    try:
        tr = HF.solve_coupled_transient(
            coarse, spec, phs.voltage_V, rad, dt=2e-3, t_end=2.0,
            T_env=phs.T_env_K, h_c=0.0, T_init=phs.T_env_K,
            max_steps=1000, record_every=2, T_cap_K=phs.T_limit_K)
        # "peak over time" is the running max up to t_end; compare with the
        # converged STEADY T_max.  A short transient can sit below steady simply
        # because it has not converged yet -- never present that as the peak.
        t_peak = float(tr.get("temperature_peak_over_time_K"))
        t_steady_solve = float(rec["physics"]["T_max_K"])
        capped = tr.get("t_cap_s") is not None
        rec["transient"] = {
            "status": "CAPPED_AT_T_LIMIT" if capped else "OK",
            "T_max_K": float(tr.get("T_max_K")),
            "temperature_peak_over_time_K": t_peak,
            "steady_solve_T_max_K": t_steady_solve,
            "governing_peak_T_K": max(t_peak, t_steady_solve),
            "steady_reached": bool(tr.get("steady_reached", False)),
            "t_end_s": float(tr.get("t_end_s")),
            "t_cap_s": tr.get("t_cap_s"),
            "energy_imbalance_all_bands": tr.get("energy_imbalance_all_bands"),
            "n_steps": tr.get("steps") or tr.get("n_steps"),
            "wall_seconds": round(time.time() - t0, 1),
            "note": ("Fully coupled transient (rho_e/k/cp live, lagged radiation, "
                     "backward Euler dt=2ms to t=2s). h_c=0 (no electrode conduction "
                     "sink) is conservative. governing_peak_T = max(transient running "
                     "peak, converged steady T_max); a transient below steady means "
                     "not-yet-converged, not a lower peak. CAPPED_AT_T_LIMIT means "
                     "the run hit the 3273K ceiling (t_cap_s set) before converging; "
                     "the governing peak then reflects a genuine thermal-limit touch."),
        }
    except Exception as exc:  # noqa: BLE001
        rec["transient"] = {"status": f"ERROR:{type(exc).__name__}",
                            "error": str(exc)[:300],
                            "wall_seconds": round(time.time() - t0, 1)}

    # lifetime-risk proxy (screen only): use the GOVERNING peak = max of the
    # transient running peak and the converged steady T_max, so an
    # under-converged short transient can never understate the risk.
    Tpk = rec.get("transient", {}).get("governing_peak_T_K")
    if Tpk is None or not np.isfinite(Tpk):
        Tpk = rec.get("transient", {}).get("temperature_peak_over_time_K")
    if Tpk is None or not np.isfinite(Tpk):
        Tpk = rec["physics"]["T_max_K"]
    rec["lifetime_risk"] = {
        "basis": "PEAK_TEMPERATURE_SCREEN_ONLY",
        "peak_T_K": float(Tpk),
        "tungsten_melting_point_K": T_MELT_W_K,
        "margin_to_melting_K": float(T_MELT_W_K - Tpk),
        "fraction_of_melting_K": float(Tpk / T_MELT_W_K),
        "official_limit_K": 3273.15,
        "below_official_limit": bool(Tpk < 3273.15),
        "verdict": ("LOW" if Tpk < 0.75 * T_MELT_W_K else
                    "MODERATE" if Tpk < 0.9 * T_MELT_W_K else "HIGH"),
        "note": ("No lifetime model is officially confirmed.  This is a "
                 "peak-temperature screen against tungsten melting, NOT an "
                 "official lifetime or creep/evaporation verdict."),
    }

    OUT.write_text(json.dumps(rec, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps({"band1_W": rec["physics"]["P_rad_band1_W"],
                      "R_Ohm": rec["physics"]["R_Ohm"],
                      "T_max_K": rec["physics"]["T_max_K"],
                      "transient": rec["transient"].get("status"),
                      "T_peak_K": Tpk,
                      "lifetime": rec["lifetime_risk"]["verdict"]},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
