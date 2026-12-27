"""v8 — unified real-physics evaluation under ONE global fixed electrode.

Re-solves S1, v6-best and branch_stubs with the canonical 1 mm end-face disc
installed identically (see fixed_electrodes.py), using the real 100 V coupled
electro-thermal solve and the trusted 0-3 um band1 net power.  Checks volume,
connectivity, temperature ceiling, current conservation and energy balance.

D8 remains a PROJECT_ASSUMPTION and is never presented as an official domain.

Writes reports/v8_fixed_electrode.json (result metadata consumed by the report).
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
from naura_topopt.official3d import fixed_electrodes as FE  # noqa: E402
from naura_topopt.official3d.feasible_library import FeasibleLibrary  # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid  # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402


def _solvable(grid: VoxelGrid) -> bool:
    return grid.is_single_component()


def evaluate_candidate(name: str, grid: VoxelGrid, spec) -> dict:
    g = FE.install_fixed_electrode(grid)
    au = FE.audit_electrode(g)
    m = np.asarray(g.mask, bool)
    t0 = time.time()
    r = solve_with_fields(g, spec)
    es, ts, sol = r["es"], r["ts"], r["sol"]
    coarse = r["coarse"]
    cm = np.asarray(coarse.mask, bool)
    T = np.asarray(ts.T)
    T_max = float(T[cm].max()) if cm.any() else float("nan")
    T_limit_K = float(spec.spec.T_limit_K) if hasattr(spec.spec, "T_limit_K") else 3273.15
    n_cells_official = 296400
    rec = {
        "candidate": name,
        "basis": "REAL_100V_COUPLED_ELECTRO_THERMAL_RADIATION",
        "electrode": {
            "source": "GLOBAL_ELECTRODE_PAD_1MM",
            "pad_hash": au.pad_hash,
            "radius_m": FE.ELECTRODE_RADIUS_M,
            "pad_cells_per_face": au.pad_cells_per_face,
            "pad_area_per_face_mm2": au.pad_area_per_face_mm2,
            "dirichlet_cells_A": au.dirichlet_cells_A,
            "dirichlet_cells_B": au.dirichlet_cells_B,
            "contact_cells_A": au.contact_cells_A,
            "contact_cells_B": au.contact_cells_B,
            "contact_fraction_A": au.contact_fraction_A,
            "contact_fraction_B": au.contact_fraction_B,
            "contact_centroid_A_mm": list(au.centroid_xy_A_mm),
            "fixed_preserved": au.fixed_preserved,
            "coordinate_frame": au.coordinate_frame,
        },
        "geometry": {
            "n_cells": int(m.sum()),
            "official_integer_cells": n_cells_official,
            "volume_equal": bool(int(m.sum()) == n_cells_official),
            "single_component": bool(_solvable(g)),
            "n_components_6conn": int(g.label_components()[1]),
            "envelope": "D8_BOX_PROJECT_ASSUMPTION",
        },
        "physics": {
            "status": str(ts.status),
            "R_Ohm": float(es.resistance_Ohm),
            "I_A": float(es.current_A),
            "i_in_A": float(es.i_in_A),
            "i_out_A": float(es.i_out_A),
            "current_imbalance": float(es.current_imbalance),
            "power_imbalance": float(es.power_imbalance),
            "P_in_W": float(es.power_W),
            "T_max_K": T_max,
            "T_limit_K": T_limit_K,
            "temperature_ok": bool(T_max < T_limit_K),
            "P_rad_band1_W": float(sol.P_net_band1_W),
            "n_solve_cells": int(cm.sum()),
            "solve_h_m": float(coarse.h),
        },
        "wall_seconds": round(time.time() - t0, 2),
    }
    return rec


def main() -> int:
    spec = official_problem_spec()
    lib = FeasibleLibrary(ROOT / "data" / "feasible_library")
    v6 = np.load(ROOT / "runs" / "current" / "best_shape.npy")
    s1 = lib.load_grid("s1_series_box")
    candidates = {
        "s1_series_box": s1,
        "v6_best": VoxelGrid(np.ascontiguousarray(v6, bool), s1.h, s1.origin,
                             dict(s1.meta)),
        "branch_stubs": lib.load_grid("branch_stubs"),
    }
    recs = {}
    for name, g in candidates.items():
        rec = evaluate_candidate(name, g, spec)
        recs[name] = rec
        p = rec["physics"]
        print(name, p["status"], "R", round(p["R_Ohm"], 4), "I", round(p["I_A"], 4),
              "T_max", round(p["T_max_K"], 1), "band1", round(p["P_rad_band1_W"], 3),
              "imb", f"{p['current_imbalance']:.1e}", flush=True)

    def gain(a: str, b: str):
        pa = recs[a]["physics"]["P_rad_band1_W"]
        pb = recs[b]["physics"]["P_rad_band1_W"]
        return 100.0 * (pb / pa - 1.0) if pa else None

    out = {
        "schema": "v8.fixed_electrode/1",
        "electrode_definition": {
            "source": "src/naura_topopt/official3d/fixed_electrodes.py",
            "pad": "GLOBAL_ELECTRODE_PAD_1MM",
            "pad_hash": FE.pad_hash(),
            "axis_xy_mm": [0.0, 0.0],
            "radius_m": FE.ELECTRODE_RADIUS_M,
            "faces": ["z=0 (A)", "z=15mm (B)"],
            "status": {
                "axis": FE.AXIS_STATUS,
                "contact_area": FE.CONTACT_AREA_STATUS,
                "D8_envelope": FE.D8_ENVELOPE_STATUS,
            },
            "note": ("One global pad installed identically on every candidate; "
                     "never recomputed from a structure centroid. No contact "
                     "fix claim -- this is the chosen fixed boundary model."),
        },
        "candidates": recs,
        "gains_vs_s1_pct": {
            "v6_best": gain("s1_series_box", "v6_best"),
            "branch_stubs": gain("s1_series_box", "branch_stubs"),
        },
    }
    p = ROOT / "reports" / "v8_fixed_electrode.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
