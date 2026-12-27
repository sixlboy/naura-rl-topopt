"""v10 electrode-conduction sensitivity — does a physically-plausible electrode
thermal sink (h_c > 0) materially change the steady T_max and thus the transient
overshoot margin?  The official problem states 'contact geometry unknown', so
this is a bounded sensitivity scan, not a claimed contact model."""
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

OUT = ROOT / "reports" / "v10_electrode_hc_sensitivity.json"


def main() -> int:
    spec = official_problem_spec()
    phs = spec.spec
    mask = np.load(ROOT / "runs" / "current" / "best_shape.npy").astype(bool)
    grid = VoxelGrid(mask, FE.H_DESIGN_M, FE.CANONICAL_ORIGIN_M, {})
    g = FE.install_fixed_electrode(grid)
    coarse, guard = MR.coarsen_guard(g, 2, spec=phs, gap_diagnostics=False)
    rad = RA.RadiationModel(coarse, n_rays=4, far_field_cells=4)

    # electrode contact area (both faces)
    au = FE.audit_electrode(g)
    A_contact = 2.0 * au.pad_area_per_face_mm2 * 1e-6  # m^2 (both faces)

    rows = {}
    for h_c in (0.0, 1e3, 1e4, 1e5):
        t0 = time.time()
        from naura_topopt.official3d import electric as EL
        T = np.full(coarse.shape, phs.T_env_K)
        T_electrode = phs.T_env_K  # electrode held at ambient (conservative sink)
        for it in range(8):
            es = EL.solve_electric(coarse, phs.voltage_V, T=T)
            q = es.q_volumetric(coarse)
            res = HF.solve_steady_with_electrode(
                coarse, q, rad, T_env=phs.T_env_K, h_c=h_c,
                T_electrode=T_electrode, T_init=None, tol_K=0.5, max_iter=40)
            if "T" not in res or not res.get("converged", False):
                # aborted (over-temp / diverged) — keep last T, record status
                T_max = float(res.get("T_max_K", float("nan")))
                rows[h_c] = {
                    "h_c_W_m2K": h_c, "A_contact_m2": A_contact,
                    "status": res.get("status", "UNKNOWN"),
                    "T_max_K": T_max, "R_Ohm": float(es.resistance_Ohm),
                    "P_in_W": float(es.power_W),
                    "band1_W": None, "P_electrode_sink_W": None,
                    "wall_seconds": round(time.time() - t0, 1),
                }
                break
            dT = float(np.max(np.abs(res["T"] - T)))
            T = res["T"]
            if dT < 0.5:
                break
        else:
            sol = rad.solve(T, phs.T_env_K, with_reference=True)
            rows[h_c] = {
                "h_c_W_m2K": h_c,
                "A_contact_m2": A_contact,
                "T_max_K": float(res["T_max_K"]),
                "R_Ohm": float(es.resistance_Ohm),
                "P_in_W": float(es.power_W),
                "band1_W": float(sol.P_net_band1_W),
                "P_electrode_sink_W": float(res.get("q_electrode_W", 0.0)),
                "energy_imbalance": float(res.get("energy_imbalance", float("nan"))),
                "wall_seconds": round(time.time() - t0, 1),
            }
            continue

    out = {
        "schema": "v10.electrode_hc_sensitivity/1",
        "note": ("Official contact geometry is UNKNOWN; this is a bounded "
                 "sensitivity scan (h_c = 0 to 1e5 W/m2K, electrode held at "
                 "ambient) to bound how much the steady T_max / transient "
                 "overshoot margin depends on electrode conduction."),
        "contact_area_m2": A_contact,
        "rows": rows,
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for h_c, r in rows.items():
        print(f"h_c={r['h_c_W_m2K']:.0e}: T_max={r['T_max_K']:.1f}K "
              f"R={r['R_Ohm']:.3f} P_in={r['P_in_W']:.1f}W "
              f"band1={r['band1_W']:.1f}W sink={r['P_electrode_sink_W']:.1f}W")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
