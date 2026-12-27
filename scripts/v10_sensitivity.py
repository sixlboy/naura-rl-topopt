"""v10 sensitivity — radiation n_rays and mesh (K_COARSEN) sensitivity for the
v9-best structure. Reuses one steady solve, then varies the radiation ray count
and solver coarsening to bound the numerical precision of band1 / R / T_max."""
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
from naura_topopt.official3d import fixed_electrodes as FE  # noqa: E402
from naura_topopt.official3d import multires3d as MR  # noqa: E402
from naura_topopt.official3d import radiation as RA  # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid  # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402

OUT = ROOT / "reports" / "v10_sensitivity.json"


def main() -> int:
    spec = official_problem_spec()
    phs = spec.spec
    mask = np.load(ROOT / "runs" / "current" / "best_shape.npy").astype(bool)
    grid = VoxelGrid(mask, FE.H_DESIGN_M, FE.CANONICAL_ORIGIN_M, {})
    g = FE.install_fixed_electrode(grid)

    t0 = time.time()
    r = solve_with_fields(g, spec)
    coarse = r["coarse"]
    T_steady = r["ts"].T
    base = {
        "R_Ohm": float(r["es"].resistance_Ohm),
        "P_in_W": float(r["es"].power_W),
        "T_max_K": float(r["ts"].T_max_K),
        "band1_W": float(r["sol"].P_net_band1_W),
        "band1_all_W": float(r["sol"].P_net_W),
    }
    T_env = phs.T_env_K

    ray_rows = {}
    for nr in (2, 4, 8):
        try:
            rad = RA.RadiationModel(coarse, n_rays=nr, far_field_cells=4)
        except Exception:
            rad = RA.RadiationModel(coarse, n_rays=nr)
        sol = rad.solve(T_steady, T_env, with_reference=True)
        ray_rows[nr] = {
            "band1_W": float(sol.P_net_band1_W),
            "all_W": float(sol.P_net_W),
        }

    # mesh sensitivity: coarse k=2 (0.2 mm) is the trusted lattice.  k=1
    # (0.1 mm solve) is 8x cells — attempt electrical R only if feasible.
    mesh_rows = {"k2_0p2mm": base}
    try:
        coarse1, guard1 = MR.coarsen_guard(g, 1, spec=phs, gap_diagnostics=False)
        from naura_topopt.official3d import electric as EL
        es1 = EL.solve_electric(coarse1, phs.voltage_V, T=np.full(coarse1.shape, 3135.0))
        mesh_rows["k1_0p1mm"] = {
            "R_Ohm": float(es1.resistance_Ohm),
            "P_in_W": float(es1.power_W),
            "note": "electrical-only (no full thermal at k=1)",
        }
    except Exception as exc:  # noqa: BLE001
        mesh_rows["k1_0p1mm"] = {"error": str(exc)[:200]}

    out = {
        "schema": "v10.sensitivity/1",
        "base_k2_0p2mm_n_rays4": base,
        "radiation_n_rays": ray_rows,
        "mesh": mesh_rows,
        "wall_seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
