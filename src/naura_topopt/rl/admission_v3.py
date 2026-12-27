"""Phase-7 task 7: RL admission gate for model v3.

Nothing here trains anything.  The module reads the phase-7 evidence files and
returns PASS / FAIL / UNVERIFIED for the five frozen admission criteria C1-C5,
plus the three structural checks the task book adds:

* can the SAC action space even represent a good design?
* does the training reward come from the FINAL BINARY solid?
* is the training environment the same physical problem as the evaluation?

The criteria themselves are NOT re-defined after seeing the numbers; where a
threshold was calibrated for the v2 scale (hundreds of kelvin) the frozen value
is reported as-is and a scale-normalised value is reported next to it, clearly
marked as a separate, non-binding observation.

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import RunConfig
from ..constants import DEMO
from ..runtime import get_logger, write_json

ADMISSION_VERSION = "phase7_v3_admission_v1"

# frozen in phase 6, re-used verbatim so the goalposts cannot move
CRITERIA = {
    "C1": {"name": "layout headroom far above evaluation noise",
           "rule": "layout_gain_K > 5 x numerical_uncertainty_K",
           "frozen": True},
    "C2": {"name": "optimal structure is not a simple rule-generated layout",
           "rule": "J_best_rule - J_best_optimiser > 5 K",
           "frozen": True},
    "C3": {"name": "objective has non-zero gradient on most design nodes",
           "rule": "median|dJ/drho| / max|dJ/drho| > 1e-3",
           "frozen": True},
    "C4": {"name": "the optimal layout depends on the load case",
           "rule": ">= 2 cases with materially different optimal layouts",
           "frozen": True},
    "C5": {"name": "one evaluation is expensive enough to amortise a policy",
           "rule": "PDE time > 1 s AND PDE budget > 1e3",
           "frozen": True},
}


def _load(p: Path) -> dict[str, Any] | None:
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def _pde_time(cfg: RunConfig, n: int = 3) -> dict[str, float]:
    import time as _t
    from ..physics.model_v3 import make_case
    case = make_case(cfg, cfg.p7.verify_cells)
    nodes = case.geom.n_nodes
    zero = 0.0 * case.to_lattice(case.geom.design.astype(float))
    case.solve(zero)                       # warm-up
    t0 = _t.perf_counter()
    for _ in range(n):
        case.solve(zero)
    dt = (_t.perf_counter() - t0) / n
    return {"seconds_per_solve": dt, "grid_nodes": int(nodes),
            "grid": f"{case.geom.nx}x{case.geom.ny}"}


def run_v3_admission(cfg: RunConfig, outdir: str | Path,
                     mesh: dict[str, Any] | None = None,
                     layout: dict[str, Any] | None = None,
                     cond: dict[str, Any] | None = None,
                     bench: dict[str, Any] | None = None) -> dict[str, Any]:
    log = get_logger()
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    mesh = mesh or _load(out / "v3_mesh.json") or _load(out.parent / "mesh" / "v3_mesh.json")
    layout = (layout or _load(out / "v3_layout.json")
              or _load(out.parent / "layout" / "v3_layout.json"))
    cond = (cond or _load(out / "v3_conditions.json")
            or _load(out.parent / "conditions" / "v3_conditions.json"))
    bench = (bench or _load(out / "v3_benchmark.json")
             or _load(out.parent / "bench" / "v3_benchmark.json"))

    missing = [n for n, v in (("mesh", mesh), ("layout", layout),
                              ("conditions", cond), ("bench", bench)) if v is None]
    if missing:
        raise FileNotFoundError(
            f"admission needs the phase-7 evidence files; missing: {missing}. Run "
            f"v3-mesh / v3-bench / v3-layout / v3-conditions into one --output.")

    results: dict[str, dict[str, Any]] = {}

    # ---- C1 ------------------------------------------------------------
    gain = float(layout["layout_gain_K"])
    unc = float(layout["numerical_uncertainty_K"])
    ratio = gain / unc if unc else float("inf")
    results["C1"] = {"status": "PASS" if ratio > 5.0 else "FAIL",
                     "value": {"layout_gain_K": gain,
                               "uncertainty_K": unc,
                               "ratio": ratio},
                     "threshold": 5.0,
                     "evidence": "v3_layout.json / pair_uncertainty"}

    # ---- C2 ------------------------------------------------------------
    bh = float(bench["best_heuristic"]["objective_K"])
    bo = float(bench["best_optimiser"]["objective_K"])
    d2 = bh - bo
    results["C2"] = {"status": "PASS" if d2 > 5.0 else "FAIL",
                     "value": {"best_rule_K": bh, "best_optimiser_K": bo,
                               "difference_K": d2,
                               "difference_relative": d2 / bh if bh else None},
                     "threshold_K": 5.0,
                     "scale_note": ("the 5 K threshold was frozen on the v2 scale "
                                    "(J ~ 300 K); on v3 (J ~ 7-12 K) 5 K is almost "
                                    "the whole objective, so the relative value is "
                                    "reported alongside and is NOT used to pass C2"),
                     "evidence": "v3_benchmark.json"}

    # ---- C3 ------------------------------------------------------------
    sp = cond.get("sensitivity_profile", {}).get("reference", {})
    mx = float(sp.get("max_abs_sensitivity") or 0.0)
    med = float(sp.get("median_abs_sensitivity") or 0.0)
    c3 = (med / mx) if mx else 0.0
    results["C3"] = {"status": "PASS" if c3 > 1e-3 else "FAIL",
                     "value": {"median_abs_sensitivity": med,
                               "max_abs_sensitivity": mx,
                               "ratio": c3,
                               "frac_below_1pct_of_max":
                                   sp.get("frac_below_1pct_of_max")},
                     "threshold": 1e-3,
                     "evidence": "v3_conditions.json / sensitivity_profile"}

    # ---- C4 ------------------------------------------------------------
    stat = bool(cond.get("statistically_distinct"))
    prac = bool(cond.get("practically_distinct"))
    results["C4"] = {"status": "PASS" if (stat and prac) else "FAIL",
                     "value": {"max_cross_case_penalty_K": cond.get("max_penalty_K"),
                               "relative_penalty": cond.get("relative_max_penalty"),
                               "statistically_distinct": stat,
                               "practically_distinct": prac,
                               "max_hamming_fraction": cond.get("max_hamming_fraction")},
                     "rule": "cross-case penalty must be > 2 sigma AND > 2 % of J",
                     "evidence": "v3_conditions.json"}

    # ---- C5 ------------------------------------------------------------
    pt = _pde_time(cfg)
    budget = float(cfg.p7.simp_iter + cfg.p7.beso_iter * cfg.p7.per_iter)
    c5 = (pt["seconds_per_solve"] > 1.0) and (budget > 1e3)
    results["C5"] = {"status": "PASS" if c5 else "FAIL",
                     "value": {**pt, "typical_pde_budget": budget},
                     "threshold": {"seconds": 1.0, "budget": 1e3},
                     "evidence": "measured on the evaluation grid"}

    # ---- structural checks (not part of C1-C5) -------------------------
    cmae = [r for r in bench["rows"] if r["class"] == "low-dim"]
    act = {}
    if cmae:
        best_cma = min(cmae, key=lambda r: r["objective_K"])
        act = {"cma_es_best_K": best_cma["objective_K"],
               "best_overall_K": bo,
               "gap_to_best_K": float(best_cma["objective_K"] - bo),
               "dimension": int(cfg.rl.n_basis),
               "verdict": ("PASS - the 24-D RBF action space reaches the best known "
                           "design, so representational power is NOT the bottleneck"
                           if abs(best_cma["objective_K"] - bo) < 0.5 else
                           "FAIL - the action space appears to exclude the best design")}

    reward_src = {"env_class": ("SolidTopOptEnv" if cfg.rl.use_solid_env
                                else "TopOptEnv"),
                  "reward_from_final_binary": bool(cfg.rl.use_solid_env),
                  "status": "PASS" if cfg.rl.use_solid_env else "FAIL",
                  "note": ("SolidTopOptEnv binarises, repairs connectivity and solves "
                           "the PDE on the 0/1 field before computing the reward. "
                           "TopOptEnv rewards the grey continuous field and would be "
                           "an automatic FAIL.")}

    from ..physics.model_v3 import MODEL_VERSION
    train_geom = "build_geometry(cfg.geometry) -> v1 demo_2d"
    consistency = {"training_geometry": train_geom,
                   "evaluation_geometry": "demo_2d_v3_dual_die",
                   "evaluation_model": MODEL_VERSION,
                   "status": "FAIL",
                   "note": ("solver_from_config() still builds the v1 geometry, and "
                            "the v3 case is not wired into any env; training and "
                            "evaluation are therefore different physical problems. "
                            "Wiring v3 into the env is a prerequisite for C1-C4 to "
                            "even be measurable during training.")}

    passed = [k for k, v in results.items() if v["status"] == "PASS"]
    failed = [k for k, v in results.items() if v["status"] == "FAIL"]
    overall = ("PASS" if len(passed) == 5 else
               "FAIL" if len(passed) == 0 else "PARTIAL")

    report = {
        "provenance": DEMO,
        "admission_version": ADMISSION_VERSION,
        "criteria_definitions": CRITERIA,
        "criteria_results": results,
        "n_pass": len(passed), "n_fail": len(failed),
        "passed": passed, "failed": failed,
        "overall": overall,
        "sac_authorised": bool(len(passed) == 5),
        "action_space": act,
        "reward_source": reward_src,
        "train_eval_consistency": consistency,
        "what_would_change_the_verdict": [
            "C1: a physical change that makes layout matter more (more independent "
            "heat sources, lower k_ratio between solid and void, a thicker/longer "
            "conductive path) — NOT a threshold relaxation",
            "C3: a design domain that is thermally active everywhere; today ~80 % of "
            "design nodes have |dJ/drho| below 1 % of the maximum, so the discrete "
            "sensitivity is numerically flat and any policy has almost nothing to "
            "learn from",
            "C4: load cases whose optimal layouts genuinely differ; the current "
            "4x power-ratio sweep changes the optimum by 0.06 K (0.8 %)",
            "C5: a 3-D or COMSOL-backed evaluation; the 2-D FV solve is ~10 ms",
        ],
        "note": ("No training was started. This file is a gate, not a launch. "
                 "DEMO / NOT OFFICIAL."),
    }
    write_json(out / "v3_admission.json", report)
    log.info(f"[v3-admission] {overall}: pass={passed} fail={failed} "
             f"-> SAC authorised: {report['sac_authorised']}")
    return report
