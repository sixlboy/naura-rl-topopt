"""v10 decisive transient test — run past 3273 K (no cap) to see whether the
hotspot OVERSHOOTS and settles back to the 3135 K steady state (real thermal
diffusion delay) or keeps climbing (energy-ledger bug). Runs to a fixed time."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from naura_topopt.official3d import high_fidelity as HF  # noqa: E402
from naura_topopt.official3d import radiation as RA  # noqa: E402
from naura_topopt.official3d import multires3d as MR  # noqa: E402
from naura_topopt.official3d import fixed_electrodes as FE  # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid  # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402

OUT = ROOT / "reports" / "v10_transient_overshoot.json"


def main() -> int:
    spec = official_problem_spec()
    phs = spec.spec
    mask = np.load(ROOT / "runs" / "current" / "best_shape.npy").astype(bool)
    grid = VoxelGrid(mask, FE.H_DESIGN_M, FE.CANONICAL_ORIGIN_M, {})
    g = FE.install_fixed_electrode(grid)
    coarse, guard = MR.coarsen_guard(g, 2, spec=phs, gap_diagnostics=False)
    rad = RA.RadiationModel(coarse, n_rays=4, far_field_cells=4)

    t0 = time.time()
    tr = HF.solve_coupled_transient(
        coarse, spec, phs.voltage_V, rad, dt=2e-3, t_end=1.0,
        T_env=phs.T_env_K, h_c=0.0, T_init=phs.T_env_K,
        max_steps=500, record_every=5, T_cap_K=None)
    hist = tr["history"]
    out = {
        "schema": "v10.transient_overshoot/1",
        "steps": tr["steps"],
        "t_end_s": tr.get("t_end_s"),
        "final_T_max_K": float(tr.get("T_max_K")),
        "T_peak_over_time_K": float(tr.get("temperature_peak_over_time_K")),
        "steady_reached": tr.get("steady_reached"),
        "energy_imbalance_all_bands": tr.get("energy_imbalance_all_bands"),
        "wall_seconds": round(time.time() - t0, 1),
        "rows": [
            {"t_s": float(hist["t"][i]), "T_max_K": float(hist["T_max"][i]),
             "T_mean_K": float(hist["T_mean"][i]),
             "R_Ohm": float(hist["R_Ohm"][i]), "P_in_W": float(hist["P_in"][i]),
             "P_rad_all_W": float(hist["P_rad_all"][i])}
            for i in range(len(hist["t"]))
        ],
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("steps", tr["steps"], "wall", round(time.time() - t0, 1),
          "final_T_max", round(tr.get("T_max_K"), 1),
          "peak", round(tr.get("temperature_peak_over_time_K"), 1),
          "steady", tr.get("steady_reached"),
          "imbalance", round(tr.get("energy_imbalance_all_bands"), 4))
    print("t(s)      T_max(K)   T_mean(K)   P_in(W)   P_rad_all(W)")
    n = len(hist["t"])
    for i in range(0, n, max(1, n // 30)):
        print(f"{hist['t'][i]:.4f}  {hist['T_max'][i]:8.1f}  {hist['T_mean'][i]:8.1f} "
              f"{hist['P_in'][i]:9.1f}  {hist['P_rad_all'][i]:9.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
