"""v5 probe: do topology-safe equal-volume moves survive a REAL 100 V solve?

Runs a small number of accepted actions from the verified S1 start and
re-checks each resulting mask with the genuine coupled electro-thermal PDE,
the same radiation fallback and the same feasibility gates as v4.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official3d import coupled, multires3d as MR  # noqa: E402
from naura_topopt.official3d import design_eval as DE          # noqa: E402
from naura_topopt.official3d import feasible_library as FL     # noqa: E402
from naura_topopt.official3d.radiation import RadiationModel   # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402
from naura_topopt.official_rl.actions import HierarchicalActionSpace  # noqa: E402
from naura_topopt.official_rl.contracts import mesh_hash        # noqa: E402

OUT = ROOT / os.environ.get(
    "V5_PROBE_OUT", "reports/v5_topology_probe.json")
SPEC = official_problem_spec()
N_ACTIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 4


def clean(o):
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def check(grid, tag: str) -> dict:
    t0 = time.perf_counter()
    coarse, guard = MR.coarsen_guard(
        grid, 2, spec=SPEC.spec, gap_diagnostics=False)
    grid_c = coarse
    try:
        rad = RadiationModel(grid_c, n_rays=4, far_field_cells=4)
    except ValueError as exc:
        if "dense radiosity limit" not in str(exc):
            raise
        rad = RadiationModel(grid_c, n_rays=4, far_field_cells=4)
    op = coupled.solve_operating_point(
        grid_c, SPEC.spec, voltage=100.0, rad=rad, n_rays=4,
        n_outer=10, tol_K=0.5, label=f"V5_PROBE_{tag}")
    status = str(op.status)
    T = float(op.T_max_K) if status == "OK" and np.isfinite(op.T_max_K) else None
    vol_ok = int(grid.mask.sum()) == int(DE.official_cell_count(SPEC.spec))
    conn_ok = int(grid_c.component_sizes().size) == 1
    guard_ok = bool(guard.get("rankable_by_coarse_resistance", False))
    feasible = bool(status == "OK" and T is not None
                    and T < SPEC.spec.T_limit_K and vol_ok and conn_ok
                    and guard_ok)
    return {
        "tag": tag, "status": status, "feasible": feasible,
        "T_max_K": T, "safety_margin_K": (
            float(SPEC.spec.T_limit_K - T) if T is not None else None),
        "R_Ohm": (float(op.resistance_Ohm)
                  if np.isfinite(op.resistance_Ohm) else None),
        "P_W": float(op.power_W) if np.isfinite(op.power_W) else None,
        "P_rad_band1_W": (float(op.P_rad_band1_W)
                          if status == "OK"
                          and np.isfinite(op.P_rad_band1_W) else None),
        "energy_imbalance": (float(op.energy_imbalance)
                             if status == "OK" else None),
        "checks": {"volume": vol_ok, "connectivity": conn_ok,
                   "coarse_guard": guard_ok},
        "seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    lib = FL.FeasibleLibrary(ROOT / "data" / "feasible_library")
    g0 = lib.load_grid("s1_series_box")
    space = HierarchicalActionSpace(SPEC, design_grid=g0, seed=11,
                                    action_mode="topology_safe")
    rows = []
    t0 = time.perf_counter()
    print("checking S1 baseline ...", flush=True)
    base = check(g0, "s1_baseline")
    rows.append({"action": None, "physics": base})
    print(f"  feasible={base['feasible']} T={base['T_max_K']} "
          f"b1={base['P_rad_band1_W']}", flush=True)

    accepted, tried = 0, 0
    while accepted < N_ACTIONS and tried < N_ACTIONS * 12:
        tried += 1
        a = space.sample()
        a[3] = 0.9          # force a design-lattice-significant swap
        ng, rec = space.act(g0, a, step=tried)
        if ng is None:
            continue
        accepted += 1
        tag = f"safe_{accepted:02d}"
        print(f"checking {tag} ({rec.action_params.get('style')}) ...",
              flush=True)
        ph = check(ng, tag)
        rows.append({"action": clean(rec.to_dict()), "physics": ph})
        print(f"  feasible={ph['feasible']} T={ph['T_max_K']} "
              f"b1={ph['P_rad_band1_W']}", flush=True)

    payload = {
        "schema": "official_rl.v5_topology_probe/1",
        "start": "s1_series_box",
        "n_actions_checked": accepted,
        "n_proposals_tried": tried,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "physics_basis": "REAL_100V_COUPLED; n_rays=4 far_field=4 h=0.2mm",
        "rows": rows,
    }
    OUT.write_text(json.dumps(clean(payload), ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
