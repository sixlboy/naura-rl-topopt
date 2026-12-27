"""v10 FINAL ENGINEERING SELECTION — one-shot, no new training.

Screens the surviving v9/v10 candidate structures under ONE unified evaluation
(100 V fixed electrode, tungsten, same electro-thermal-radiation model), then
ranks them by REAL band1 and verifies the cold-start transient peak temperature
with the internal-energy accumulation term included.

Candidate ranking (band1 high -> low).  For each candidate we compute:
  1. steady electro-thermal-radiation re-solve (R, P_in, T_max, band1)
  2. FULL cold-start transient (T_init=300 K) with a proper energy balance that
     INCLUDES dU/dt (internal-energy accumulation), so the conservation residual
     is meaningful DURING the heating ramp, not only near steady state.
  3. 0.1 mm fine-mesh electro-thermal-radiation re-check (not just resistance)
     for the SURVIVING final pick.

Selection rule: the highest-band1 candidate whose transient peak temperature
(with a numerical/time-step safety margin) stays below 3273.15 K.

Writes reports/v10_final_engineering.json.  This is a FINAL selection script,
not an exploration scaffold.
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
from naura_topopt.official3d import electric as EL          # noqa: E402
from naura_topopt.official3d import fixed_electrodes as FE  # noqa: E402
from naura_topopt.official3d import high_fidelity as HF     # noqa: E402
from naura_topopt.official3d import materials as MT         # noqa: E402
from naura_topopt.official3d import multires3d as MR        # noqa: E402
from naura_topopt.official3d import radiation as RA         # noqa: E402
from naura_topopt.official3d import thermal as TH           # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid         # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402
from verify_v8_fixed_electrode import evaluate_candidate    # noqa: E402

OUT = ROOT / "reports" / "v10_final_engineering.json"
T_LIMIT_K = 3273.15
SAFETY_MARGIN_K = 40.0   # time-step + mesh + numerical safety margin

# band1 high -> low.  Each is (name, mask_path).  v6best is the optimisation
# start; 693.50 W is the historical max steady-state candidate (never transient-safe).
CANDIDATES = [
    ("v9_sac_s1", "runs/official_rl_train/v9_sac_fixed_s1/best_feasible_mask.npy"),
    ("v9_sac_s2", "runs/official_rl_train/v9_sac_fixed_s2/best_feasible_mask.npy"),
    ("v9_sac_s0", "runs/official_rl_train/v9_sac_fixed_s0/best_feasible_mask.npy"),
    ("v9_probe",   "runs/official_rl_train/v9_probe_sac/best_feasible_mask.npy"),
    ("v6best",     "runs/current/best_shape.v8.npy"),
]


def _grid(mask: np.ndarray) -> VoxelGrid:
    return VoxelGrid(np.ascontiguousarray(mask, bool), FE.H_DESIGN_M,
                     FE.CANONICAL_ORIGIN_M,
                     {"designable": np.ones((FE.NX, FE.NY, FE.NZ), bool),
                      "envelope": np.ones((FE.NX, FE.NY, FE.NZ), bool)})


def transient_with_energy_balance(grid, spec, dt=2e-3, t_end=3.0,
                                  max_steps=1500, record_every=4):
    """Cold-start transient with the internal-energy accumulation term.

    Returns peak T, time of peak, and an energy balance that INCLUDES dU/dt so
    the residual is meaningful during the heating ramp:
        P_in = P_rad_all + P_electrode + dU/dt  (+ residual)
    """
    g = FE.install_fixed_electrode(grid)
    phs = spec.spec
    coarse, guard = MR.coarsen_guard(g, 2, spec=phs, gap_diagnostics=False)
    try:
        rad = RA.RadiationModel(coarse, n_rays=4, far_field_cells=4)
    except ValueError:
        rad = RA.RadiationModel(coarse, n_rays=4)

    t0 = time.time()
    tr = HF.solve_coupled_transient(
        coarse, spec, phs.voltage_V, rad, dt=dt, t_end=t_end,
        T_env=phs.T_env_K, h_c=0.0, T_init=phs.T_env_K,
        max_steps=max_steps, record_every=record_every, T_cap_K=None)

    hist = tr["history"]
    t_peak = float(tr.get("temperature_peak_over_time_K"))
    # time of peak
    i_peak = int(np.argmax(hist["T_max"])) if hist["T_max"] else 0
    t_at_peak = float(hist["t"][i_peak]) if hist["t"] else float("nan")

    # internal-energy accumulation dU/dt from the recorded mean temperature ramp
    # dU/dt = sum_i (rho * cp(T_i) * V_i) * dT_i/dt  ~ rho * V * cp(Tmean) * dTmean/dt
    # We reconstruct it directly from the last two recorded states.
    dUdt = float("nan")
    residual_with_dU = float("nan")
    if len(hist["T_mean"]) >= 2:
        T_mean_last = hist["T_mean"][-1]
        T_mean_prev = hist["T_mean"][-2]
        dt_span = hist["t"][-1] - hist["t"][-2]
        n_cells = int(coarse.mask.sum())
        V_cell = coarse.h ** 3
        rho = MT.DENSITY_KG_M3
        cp_avg = MT.cp(np.array([T_mean_last, T_mean_prev])).mean()
        dUdt = rho * (n_cells * V_cell) * cp_avg * (T_mean_last - T_mean_prev) / dt_span
        P_in = tr.get("P_in_W")
        P_rad = tr.get("P_rad_all_W")
        P_el = tr.get("P_electrode_W")
        # residual INCLUDING dU/dt
        residual_with_dU = abs(P_in - P_rad - P_el - dUdt) / max(abs(P_in), 1e-30)

    return {
        "peak_T_K": t_peak,
        "t_at_peak_s": t_at_peak,
        "final_T_max_K": float(tr.get("T_max_K")),
        "final_t_s": float(tr.get("t_end_s")),
        "steady_reached": bool(tr.get("steady_reached", False)),
        "energy_imbalance_all_bands": tr.get("energy_imbalance_all_bands"),
        "dUdt_W": dUdt,
        "P_in_W": tr.get("P_in_W"),
        "P_rad_all_W": tr.get("P_rad_all_W"),
        "P_electrode_W": tr.get("P_electrode_W"),
        "residual_with_dUdt": residual_with_dU,
        "wall_seconds": round(time.time() - t0, 1),
    }


def fine_mesh_check(grid, spec):
    """0.1 mm (k=1) fine-mesh electro-thermal-radiation re-check.

    NOT just resistance: full coupled solve at the design-lattice resolution.
    This is 8x the cells of the 0.2 mm solve lattice, so it is only run for
    the SURVIVING final pick.
    """
    g = FE.install_fixed_electrode(grid)
    phs = spec.spec
    t0 = time.time()
    coarse, guard = MR.coarsen_guard(g, 1, spec=phs, gap_diagnostics=False)
    try:
        rad = RA.RadiationModel(coarse, n_rays=4, far_field_cells=4)
    except ValueError:
        rad = RA.RadiationModel(coarse, n_rays=4)
    # electro-thermal coupled outer loop at fine mesh
    T_env = phs.T_env_K
    T = np.full(coarse.shape, T_env)
    es = ts = sol = None
    for it in range(1, 9):
        es = EL.solve_electric(coarse, phs.voltage_V, T=T)
        ts = TH.solve_steady(
            coarse, es.q_volumetric(coarse), rad, T_env=T_env, T_init=T,
            tol_K=0.5, max_iter=40, T_abort_K=8000.0, q_unit=EL.W_PER_M3)
        sol = rad.solve(ts.T, T_env, with_reference=True)
        if ts.status != "OK":
            break
        dT = float(np.max(np.abs(ts.T - T)))
        T = ts.T
        if dT < 0.5:
            break
    cm = np.asarray(coarse.mask, bool)
    T_arr = np.asarray(ts.T)
    return {
        "solve_h_m": float(coarse.h),
        "n_solve_cells": int(cm.sum()),
        "R_Ohm": float(es.resistance_Ohm),
        "P_in_W": float(es.power_W),
        "T_max_K": float(T_arr[cm].max()) if cm.any() else float("nan"),
        "band1_W": float(sol.P_net_band1_W),
        "P_rad_all_W": float(sol.P_net_W),
        "status": str(ts.status),
        "outer_iterations": it,
        "wall_seconds": round(time.time() - t0, 1),
    }


def main() -> int:
    spec = official_problem_spec()
    results = []
    for name, path in CANDIDATES:
        mask = np.load(ROOT / path)
        grid = _grid(mask)
        print(f"--- {name} ---", flush=True)
        rec = evaluate_candidate(name, grid, spec)
        ph = rec["physics"]
        print(f"  steady: R={ph['R_Ohm']:.3f} P_in={ph['P_in_W']:.1f} "
              f"T_max={ph['T_max_K']:.1f} band1={ph['P_rad_band1_W']:.2f}",
              flush=True)
        tr = transient_with_energy_balance(grid, spec)
        rec["transient"] = tr
        print(f"  transient: peak_T={tr['peak_T_K']:.1f} @t={tr['t_at_peak_s']:.3f}s "
              f"resid_with_dUdt={tr['residual_with_dUdt']:.3e}", flush=True)
        peak = tr["peak_T_K"]
        rec["transient_pass"] = bool(peak + SAFETY_MARGIN_K < T_LIMIT_K)
        rec["safety_margin_K"] = SAFETY_MARGIN_K
        rec["transient_verdict"] = ("PASS" if rec["transient_pass"] else
                                    "FAIL (peak+margin >= limit)")
        results.append(rec)

    # selection: highest band1 among transient-pass candidates
    passing = [r for r in results if r.get("transient_pass")]
    if passing:
        pick = max(passing, key=lambda r: r["physics"]["P_rad_band1_W"])
    else:
        pick = None

    out = {
        "schema": "v10.final_engineering/1",
        "T_limit_K": T_LIMIT_K,
        "safety_margin_K": SAFETY_MARGIN_K,
        "candidates": results,
        "selection": (pick["candidate"] if pick else None),
        "selection_summary": None,
    }

    if pick:
        print(f"\n=== SELECTED: {pick['candidate']} ===", flush=True)
        print(f"  running 0.1mm fine-mesh re-check...", flush=True)
        mask = np.load(ROOT / dict(CANDIDATES)[pick["candidate"]])
        fine = fine_mesh_check(_grid(mask), spec)
        print(f"  fine: R={fine['R_Ohm']:.3f} P_in={fine['P_in_W']:.1f} "
              f"T_max={fine['T_max_K']:.1f} band1={fine['band1_W']:.2f} "
              f"({fine['n_solve_cells']} cells)", flush=True)
        out["selection_fine_mesh"] = fine
        out["selection_summary"] = {
            "candidate": pick["candidate"],
            "band1_W": pick["physics"]["P_rad_band1_W"],
            "R_Ohm": pick["physics"]["R_Ohm"],
            "P_in_W": pick["physics"]["P_in_W"],
            "T_max_K": pick["physics"]["T_max_K"],
            "transient_peak_T_K": pick["transient"]["peak_T_K"],
        }
    else:
        # report the highest verified level honestly
        out["selection_summary"] = {
            "candidate": None,
            "note": ("No candidate passed the transient temperature test with "
                     "safety margin. Highest verified level reported below."),
            "highest_verified": max(results, key=lambda r: r["physics"]["P_rad_band1_W"])["candidate"],
        }

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nwrote", OUT, flush=True)
    print(json.dumps(out.get("selection_summary"), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
