"""v10 transient diagnosis — trace the v9-best transient trajectory up to the
3273 K cap to determine whether the cap is a real local-hotspot overshoot or a
numerical artifact, and to close the transient energy ledger."""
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

OUT = ROOT / "reports" / "v10_transient_trace.json"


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
        coarse, spec, phs.voltage_V, rad, dt=2e-3, t_end=0.4,
        T_env=phs.T_env_K, h_c=0.0, T_init=phs.T_env_K,
        max_steps=200, record_every=2, T_cap_K=phs.T_limit_K)
    hist = tr["history"]
    n = len(hist["t"])
    rows = []
    for i in range(n):
        rows.append({
            "t_s": float(hist["t"][i]),
            "T_max_K": float(hist["T_max"][i]),
            "T_mean_K": float(hist["T_mean"][i]),
            "R_Ohm": float(hist["R_Ohm"][i]),
            "P_in_W": float(hist["P_in"][i]),
            "P_rad_band1_W": float(hist["P_rad_band1"][i]),
            "P_rad_all_W": float(hist["P_rad_all"][i]),
            "P_electrode_W": float(hist["P_electrode"][i]),
        })
    out = {
        "schema": "v10.transient_trace/1",
        "steps": tr["steps"],
        "t_cap_s": tr.get("t_cap_s"),
        "t_end_s": tr.get("t_end_s"),
        "steady_reached": tr.get("steady_reached"),
        "final_T_max_K": float(tr.get("T_max_K")),
        "final_energy_imbalance_all_bands": tr.get("energy_imbalance_all_bands"),
        "wall_seconds": round(time.time() - t0, 1),
        "rows": rows,
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    # print a compact trace
    print("steps", tr["steps"], "t_cap_s", tr.get("t_cap_s"),
          "wall", round(time.time() - t0, 1))
    print("t(s)      T_max(K)   T_mean(K)  R(ohm)    P_in(W)   P_rad_all(W)")
    for i in range(0, n, max(1, n // 20)):
        r = rows[i]
        print(f"{r['t_s']:.4f}  {r['T_max_K']:8.1f}  {r['T_mean_K']:8.1f} "
              f"{r['R_Ohm']:8.3f}  {r['P_in_W']:9.1f}  {r['P_rad_all_W']:9.1f}")
    print("final T_max", round(tr.get("T_max_K"), 1),
          "imbalance", round(tr.get("energy_imbalance_all_bands"), 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
