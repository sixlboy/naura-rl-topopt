"""L2 high-fidelity validation for the final pick (v9_sac_s2), task part 5 + 8.3.

Reuses the v10 steady electro-thermal-radiation solve on the 0.2 mm solve lattice
and ADDs the task-part-5 extensions on the converged temperature field:

* temperature uniformity (CV_T, P95/P99, hotspot fraction)
* thermal-stress von Mises proxy
* creep risk (Norton-Arrhenius, relative)
* evaporation risk (local recession + integrated mass loss)

Every extended quantity is tagged RELATIVE / NOT_VERIFIED as required: no
absolute life / stress / creep figure is fabricated.

Reads the converged steady state from a fresh solve (0.2 mm lattice, n_rays=4),
so the numbers are reproducible and traceable to the real structure.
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

from naura_topopt.official3d import electric as EL           # noqa: E402
from naura_topopt.official3d import fixed_electrodes as FE   # noqa: E402
from naura_topopt.official3d import materials as MT          # noqa: E402
from naura_topopt.official3d import mechanics3d as M3        # noqa: E402
from naura_topopt.official3d import multires3d as MR         # noqa: E402
from naura_topopt.official3d import radiation as RA          # noqa: E402
from naura_topopt.official3d import thermal as TH            # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid          # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402

MASK = ROOT / "runs" / "official_rl_train" / "v9_sac_fixed_s2" / "best_feasible_mask.npy"
OUT = ROOT / "reports" / "final_multiphysics.json"


def solve_steady(grid, spec):
    """0.2 mm coupled electro-thermal-radiation steady solve (as in v10)."""
    g = FE.install_fixed_electrode(grid)
    phs = spec.spec
    coarse, guard = MR.coarsen_guard(g, 2, spec=phs, gap_diagnostics=False)
    try:
        rad = RA.RadiationModel(coarse, n_rays=4, far_field_cells=4)
    except ValueError:
        rad = RA.RadiationModel(coarse, n_rays=4)
    T_env = phs.T_env_K
    T = np.full(coarse.shape, T_env)
    for it in range(1, 9):
        es = EL.solve_electric(coarse, phs.voltage_V, T=T)
        ts = TH.solve_steady(coarse, es.q_volumetric(coarse), rad, T_env=T_env,
                             T_init=T, tol_K=0.5, max_iter=40, T_abort_K=8000.0,
                             q_unit=EL.W_PER_M3)
        if ts.status != "OK":
            break
        dT = float(np.max(np.abs(ts.T - T)))
        T = ts.T
        if dT < 0.5:
            break
    return coarse, rad, es, ts, it


def main() -> int:
    mask = np.load(MASK)
    grid = VoxelGrid(np.ascontiguousarray(mask, bool), FE.H_DESIGN_M,
                     FE.CANONICAL_ORIGIN_M,
                     {"designable": np.ones((FE.NX, FE.NY, FE.NZ), bool),
                      "envelope": np.ones((FE.NX, FE.NY, FE.NZ), bool)})
    spec = official_problem_spec()
    t0 = time.perf_counter()
    coarse, rad, es, ts, it = solve_steady(grid, spec)
    T3 = np.asarray(ts.T)
    mask_c = np.asarray(coarse.mask, bool)

    out = {
        "schema": "v11.final_multiphysics/1",
        "candidate": "v9_sac_s2",
        "solve": {
            "h_m": float(coarse.h),
            "n_cells": int(mask_c.sum()),
            "R_Ohm": float(es.resistance_Ohm),
            "P_in_W": float(es.power_W),
            "T_max_K": float(T3[mask_c].max()),
            "band1_W": float(rad.solve(ts.T, spec.spec.T_env_K, with_reference=True).P_net_band1_W),
            "outer_iterations": it,
            "status": str(ts.status),
        },
    }

    # --- part 5 extensions on the converged temperature field ---
    out["temperature_uniformity"] = M3.temperature_uniformity(T3, mask_c)
    out["thermal_stress"] = M3.thermal_stress_von_mises(T3, coarse)
    out["creep_risk"] = M3.creep_risk(T3, coarse)
    out["evaporation_risk"] = M3.evaporation_risk(coarse, T3)

    out["wall_seconds"] = round(time.perf_counter() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
