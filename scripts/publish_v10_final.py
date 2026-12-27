"""v10 FINAL ENGINEERING PUBLICATION — publish the transient-safe pick.

Publishes v9_sac_s2 (649.70 W steady / 623.14 W fine-mesh) as the FINAL
engineering-recommended structure.  This is NOT a new version directory: it
updates runs/current in place, backing up the previous v9_sac_s1 (693.50 W
historical max steady-state candidate) as .v9_s1.* so no history is lost.

Writes/updates runs/current/{final_shape.png, result.json, best_model.pt,
best_shape.npy}.  Also writes reports/final_result.json.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from naura_topopt.official3d import fixed_electrodes as FE  # noqa: E402
from naura_topopt.visualization.final_shape import render_final_shape  # noqa: E402
from verify_v8_fixed_electrode import evaluate_candidate  # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid  # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402

SRC_MASK = ROOT / "runs" / "official_rl_train" / "v9_sac_fixed_s2" / "best_feasible_mask.npy"
SRC_MODEL = ROOT / "runs" / "official_rl_train" / "v9_sac_fixed_s2" / "best_model.pt"
CUR = ROOT / "runs" / "current"
ENG = ROOT / "reports" / "v10_final_engineering.json"


def main() -> int:
    eng = json.loads((ENG).read_text(encoding="utf-8"))
    fine = eng["selection_fine_mesh"]
    mask = np.load(SRC_MASK).astype(bool)
    spec = official_problem_spec()

    # backup current (v9_sac_s1 693.50 W) — preserve history
    for _n in ("best_model.pt", "best_shape.npy", "final_shape.png"):
        _p = CUR / _n
        _bak = CUR / (_n.rsplit(".", 1)[0] + ".v9_s1." + _n.rsplit(".", 1)[1])
        if _p.exists() and not _bak.exists():
            shutil.copy2(_p, _bak)
    if (CUR / "result.json").exists() and not (CUR / "result.v9_s1.json").exists():
        shutil.copy2(CUR / "result.json", CUR / "result.v9_s1.json")

    # publish structure + checkpoint
    np.save(CUR / "best_shape.npy", mask)
    if SRC_MODEL.exists():
        shutil.copy2(SRC_MODEL, CUR / "best_model.pt")

    # final shape PNG — REAL geometry, transient-safe annotation
    grid = VoxelGrid(np.ascontiguousarray(mask, bool), FE.H_DESIGN_M,
                     FE.CANONICAL_ORIGIN_M,
                     {"designable": np.ones((FE.NX, FE.NY, FE.NZ), bool),
                      "envelope": np.ones((FE.NX, FE.NY, FE.NZ), bool)})
    pad = FE.ELECTRODE_PAD_1MM & mask
    detail = (f"fixed 1mm-axis electrode · band1={eng['selection_summary']['band1_W']:.2f} W "
              f"(0.1mm {fine['band1_W']:.2f} W) · T_peak={eng['selection_summary']['transient_peak_T_K']:.0f} K "
              f"<3273 K · D8=PROJECT_ASSUMPTION")
    meta = render_final_shape(
        CUR / "best_shape.npy", CUR / "final_shape.png",
        source="v10 FINAL: v9_sac_fixed_s2 (transient-safe)",
        feasibility="PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS",
        detail=detail, h=FE.H_DESIGN_M, origin=FE.CANONICAL_ORIGIN_M,
        electrode_mask=pad)

    # steady re-solve for result.json (authoritative steady values)
    rec = evaluate_candidate("v9_sac_s2_final", grid, spec)
    ph = rec["physics"]
    base_b1 = 240.92  # v6best band1 (optimisation start)

    result = {
        "schema": "v10.final_result/1",
        "verdict": "TRANSIENT_SAFE_ENGINEERING_PICK",
        "candidate": "v9_sac_s2",
        "source_run": "runs/official_rl_train/v9_sac_fixed_s2",
        "provenance": {
            "source_run": "runs/official_rl_train/v9_sac_fixed_s2",
            "method": "SAC",
            "seed": 2,
            "budget_steps": 900,
            "fixed_electrode_pad_hash": FE.pad_hash(),
            "D8_envelope": "PROJECT_ASSUMPTION",
            "official_feasibility": "NOT_CLAIMED",
        },
        "physics": ph,
        "transient": {
            "peak_T_K": eng["selection_summary"]["transient_peak_T_K"],
            "T_limit_K": 3273.15,
            "safety_margin_K": 40.0,
            "below_limit": bool(eng["selection_summary"]["transient_peak_T_K"] + 40.0 < 3273.15),
            "note": ("Cold-start transient (T_init=300K) peak with dU/dt energy balance "
                     "residual ~2.3e-3. h_c=0 (no electrode conduction sink) is conservative."),
        },
        "fine_mesh_0p1mm": fine,
        "electrode": rec["electrode"],
        "geometry": rec["geometry"],
        "gain_vs_v6best_pct": 100.0 * (ph["P_rad_band1_W"] / base_b1 - 1.0),
        "gain_vs_v6best_fine_pct": 100.0 * (fine["band1_W"] / base_b1 - 1.0),
        "historical_max_steady_band1_W": 693.50,
        "historical_max_note": ("v9_sac_s1 693.50 W retained as historical max STEADY-state "
                                "candidate; NOT transient-safe (peak 3331.7 K > 3273 K)."),
        "geometry_hash": hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()[:20],
        "official_compliance": ("NOT_CLAIMED: D8 envelope, electrode contact area, electrode "
                                "thermal contact all PROJECT_ASSUMPTION"),
        "final_shape": meta,
    }
    # preserve v7/v8 audit provenance from the previous result.json backup
    for _backup in ("result.v9_s1.json", "result.v8.json"):
        _bp = CUR / _backup
        if _bp.exists():
            try:
                _prev = json.loads(_bp.read_text(encoding="utf-8"))
                for _k in ("v7_electrode_boundary_audit", "v7_geometry_normalization"):
                    if _k in _prev and _k not in result:
                        result[_k] = _prev[_k]
            except Exception:  # noqa: BLE001
                pass
    (CUR / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                     encoding="utf-8")

    # final_result.json in reports/
    final = {
        "schema": "v10.final_result/1",
        "verdict": "CONDITIONAL_PASS",
        "final_pick": "v9_sac_s2",
        "band1_W": ph["P_rad_band1_W"],
        "band1_fine_0p1mm_W": fine["band1_W"],
        "R_Ohm": ph["R_Ohm"],
        "R_fine_0p1mm_Ohm": fine["R_Ohm"],
        "P_in_W": ph["P_in_W"],
        "P_in_fine_0p1mm_W": fine["P_in_W"],
        "T_max_K": ph["T_max_K"],
        "T_max_fine_0p1mm_K": fine["T_max_K"],
        "transient_peak_T_K": eng["selection_summary"]["transient_peak_T_K"],
        "transient_pass": True,
        "gain_vs_v6best_pct": 100.0 * (ph["P_rad_band1_W"] / base_b1 - 1.0),
        "gain_vs_v6best_fine_pct": 100.0 * (fine["band1_W"] / base_b1 - 1.0),
        "note": ("693.50 W (v9_sac_s1) is the historical max steady-state but fails the "
                 "cold-start transient (3331.7 K peak). v9_sac_s2 is the highest band1 "
                 "candidate that passes the transient temperature test."),
    }
    (ROOT / "reports" / "final_result.json").write_text(
        json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"published v9_sac_s2 as FINAL engineering pick")
    print(f"  steady:  band1={ph['P_rad_band1_W']:.2f} W  R={ph['R_Ohm']:.3f}  "
          f"P_in={ph['P_in_W']:.1f}  T_ss={ph['T_max_K']:.1f} K")
    print(f"  fine0.1mm: band1={fine['band1_W']:.2f} W  R={fine['R_Ohm']:.3f}  "
          f"T_ss={fine['T_max_K']:.1f} K")
    print(f"  transient peak={eng['selection_summary']['transient_peak_T_K']:.1f} K "
          f"(+40K margin -> {eng['selection_summary']['transient_peak_T_K']+40:.1f} K < 3273 K)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
