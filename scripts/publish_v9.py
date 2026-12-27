"""v9 — publish the single best fixed-electrode result to runs/current.

Takes the global-best run from reports/v9_optimization.json, INDEPENDENTLY
re-solves its real tungsten mask under the GLOBAL fixed electrode (no number
is copied from a different boundary model), and writes only the four required
deliverables:

  runs/current/final_shape.png   real 3-D shape, fixed electrodes marked
  runs/current/result.json       final physical metrics + provenance
  runs/current/best_model.pt     the best checkpoint (copied, never overwritten in place)
  reports/latest_report.md       updated by build_v6_report.py afterwards

Historical best (v6) is preserved under runs/official_rl_train/... — this
script only refreshes runs/current.  D8 stays a PROJECT_ASSUMPTION.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from naura_topopt.official3d import fixed_electrodes as FE  # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid  # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402
from naura_topopt.visualization.final_shape import render_final_shape  # noqa: E402
from verify_v8_fixed_electrode import evaluate_candidate  # noqa: E402


def _find_mask(run_dir: Path) -> Path | None:
    for name in ("best_feasible_mask.npy", "best_screen_mask.npy"):
        p = run_dir / name
        if p.exists():
            return p
    return None


def _find_checkpoint(run_dir: Path) -> Path | None:
    ck = run_dir / "checkpoints"
    cands = []
    if ck.exists():
        cands += sorted(ck.glob("*.pt"))
    cands += sorted(run_dir.glob("*.pt"))
    # prefer an explicit best, then the highest step, then final
    for p in cands:
        if "best" in p.stem:
            return p
    steps = [p for p in cands if p.stem.startswith("step_")]
    if steps:
        return steps[-1]
    for p in cands:
        if p.stem == "final":
            return p
    return cands[-1] if cands else None


def main() -> int:
    ana = json.loads((ROOT / "reports" / "v9_optimization.json").read_text(encoding="utf-8"))
    best = ana.get("global_best") or {}
    run_name = best.get("run")
    if not run_name:
        print("no global best; nothing to publish")
        return 1
    # run_training writes artefacts to runs/official_rl_train/<run_id>;
    # only the per-run summary JSON lives under experiments_dir/v8_optimization.
    run_dir = ROOT / "runs" / "official_rl_train" / run_name
    if not run_dir.exists():
        alt = ROOT / "runs" / "official_rl_train" / "v9_optimization" / run_name
        if alt.exists():
            run_dir = alt
    if not run_dir.exists():
        print(f"run directory not found for {run_name}")
        return 1
    mask_path = _find_mask(run_dir)
    if mask_path is None:
        print(f"no mask in {run_dir}")
        return 1
    mask = np.ascontiguousarray(np.load(mask_path), bool)
    if mask.shape != (FE.NX, FE.NY, FE.NZ):
        print(f"unexpected mask shape {mask.shape}")
        return 1
    spec = official_problem_spec()
    s1_origin = (-4.0e-3, -4.0e-3, 0.0)
    grid = VoxelGrid(mask, FE.H_DESIGN_M, s1_origin, {})
    final = evaluate_candidate(f"v9_best:{run_name}", grid, spec)
    phys = final["physics"]
    print("independent re-solve:", run_name, phys["status"],
          "band1", round(phys["P_rad_band1_W"], 3),
          "T_max", round(phys["T_max_K"], 1), "R", round(phys["R_Ohm"], 4))
    if phys["status"] != "OK" or not phys["temperature_ok"] or not phys["current_imbalance"] < 1e-6:
        print("best candidate failed independent physics verification; aborting publish")
        return 2

    cur = ROOT / "runs" / "current"
    cur.mkdir(parents=True, exist_ok=True)
    # backup existing result under a versioned name inside current (no overwrite of history)
    old_res = cur / "result.json"
    if old_res.exists() and not (cur / "result.v8.json").exists():
        shutil.copy2(old_res, cur / "result.v8.json")
    for _name in ("best_model.pt", "best_shape.npy", "final_shape.png"):
        _p = cur / _name
        _bak = cur / (_name.rsplit(".", 1)[0] + ".v8." + _name.rsplit(".", 1)[1])
        if _p.exists() and not _bak.exists():
            shutil.copy2(_p, _bak)

    # ---- mask + checkpoint ------------------------------------------------
    np.save(cur / "best_shape.npy", mask)
    ck = _find_checkpoint(run_dir)
    if ck is not None:
        shutil.copy2(ck, cur / "best_model.pt")
        final["checkpoint"] = {"source": str(ck.relative_to(ROOT)),
                               "copied_to": "runs/current/best_model.pt"}

    # ---- final shape PNG (real geometry + fixed electrode marking) --------
    pad = FE.ELECTRODE_PAD_1MM & mask
    detail = (f"fixed 1mm-axis electrode · band1={phys['P_rad_band1_W']:.2f} W · "
              f"T_max={phys['T_max_K']:.0f} K · D8=PROJECT_ASSUMPTION")
    meta = render_final_shape(
        cur / "best_shape.npy", cur / "final_shape.png",
        source=f"v9 fixed-electrode SAC ({run_name})",
        feasibility="PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS",
        detail=detail, h=FE.H_DESIGN_M, origin=s1_origin,
        electrode_mask=pad)
    final["final_shape"] = meta

    # ---- result.json ------------------------------------------------------
    base_b1 = (json.loads((ROOT / "reports" / "v8_fixed_electrode.json").read_text(
        encoding="utf-8"))["candidates"]["v6_best"]["physics"]["P_rad_band1_W"])
    final["provenance"] = {
        "source_run": str(run_dir.relative_to(ROOT)),
        "mask_source": str(mask_path.relative_to(ROOT)),
        "method": best.get("method"),
        "seed": best.get("seed"),
        "budget_steps": (ana.get("budget_steps") or 900),
        "fixed_electrode_pad_hash": FE.pad_hash(),
        "D8_envelope": "PROJECT_ASSUMPTION",
        "official_feasibility": "NOT_CLAIMED (envelope/contact area/thermal contact unverified)",
    }
    final["gain_vs_v6best_pct"] = 100.0 * (phys["P_rad_band1_W"] / base_b1 - 1.0)
    final["v9_summary"] = ana.get("summary")
    # Preserve v7 audit provenance from the previous result.json backup; do not
    # silently drop historical evidence when refreshing runs/current.
    prev = cur / "result.v8.json"
    if prev.exists():
        try:
            _p = json.loads(prev.read_text(encoding="utf-8"))
            for _k in ("v7_electrode_boundary_audit", "v7_geometry_normalization"):
                if _k in _p and _k not in final:
                    final[_k] = _p[_k]
        except Exception:  # noqa: BLE001
            pass
    import hashlib
    final["geometry_hash"] = hashlib.sha256(
        np.ascontiguousarray(mask).tobytes()).hexdigest()[:20]
    final["design_geometry_hash"] = final["geometry_hash"]
    # Honest discovery claim: does the published best actually DIFFER from the
    # frozen v6-best mask?  If not, SAC re-discovered it rather than finding a
    # better structure.
    v7mask = cur / "best_shape.v8.npy"
    if v7mask.exists():
        m7 = np.load(v7mask)
        same = m7.shape == mask.shape and bool(np.array_equal(m7, mask))
        final["same_geometry_as_v6best"] = same
        # Honest magnitude: a few hundred swapped cells is a LOCAL bottleneck
        # refinement, NOT a genuinely different 3-D topology.  Quantify it so
        # the report cannot overclaim a "new structure".
        diff = {"identical": same, "xor_cells": None, "xor_pct_of_lattice": None,
                "added_cells": None, "removed_cells": None}
        if m7.shape == mask.shape:
            a = np.ascontiguousarray(m7, bool)
            b = np.ascontiguousarray(mask, bool)
            xor = int(np.logical_xor(a, b).sum())
            diff.update({
                "xor_cells": xor,
                "xor_pct_of_lattice": round(100.0 * xor / a.size, 4),
                "xor_pct_of_material": round(100.0 * xor / max(int(a.sum()), 1), 4),
                "added_cells": int(np.sum(~a & b)),
                "removed_cells": int(np.sum(a & ~b)),
            })
        final["v6best_voxel_diff"] = diff
        if same:
            claim = "RE_DISCOVERY_OF_V6BEST"
        elif (diff["xor_pct_of_material"] is not None
              and diff["xor_pct_of_material"] < 5.0):
            claim = "LOCAL_REFINEMENT_OF_V6BEST"
        else:
            claim = "NEW_STRUCTURE"
        final["discovery_claim"] = claim
    # best_feasible mirrors the publication shape so downstream reports read it
    final["best_feasible"] = {
        "structure": "v9_best_real_3d_mask",
        "basis": final["basis"],
        "status": phys["status"],
        "voltage_V": 100.0,
        "R_Ohm": phys["R_Ohm"],
        "P_in_W": phys["P_in_W"],
        "T_max_K": phys["T_max_K"],
        "T_limit_K": phys["T_limit_K"],
        "P_rad_band1_W": phys["P_rad_band1_W"],
        "energy_imbalance": phys["power_imbalance"],
        "geometry_hash": final["geometry_hash"],
        "design_geometry_hash": final["design_geometry_hash"],
        "ranking_basis": "VERIFIED_BAND1_NET_POWER_FIXED_ELECTRODE",
        "official_claim_status": "NOT_CLAIMED_UNDER_UNVERIFIED_ASSUMPTIONS",
    }
    old_res.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print("published runs/current: final_shape.png, result.json, best_model.pt, best_shape.npy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
