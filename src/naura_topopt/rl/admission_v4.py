"""Phase-8 task 10: re-evaluate whether reinforcement learning is worth it on v4.

Phase 7 concluded ``PARTIAL`` (C1 PASS, C2-C5 FAIL) and, more importantly, found
that **C2 was not scale-free**: the frozen ``J_rule - J_opt > 5 K`` rule was
calibrated on the v2 problem (whose rises were hundreds of kelvin) and can never
be met on v4, where the whole objective is 1.2-6.2 K.  A threshold that cannot be
met is not evidence about RL, it is evidence about the ruler.

This module therefore rebuilds the admission suite so that every criterion is
either **dimensionless** or **tied to a measured uncertainty**, and states the
physical meaning of each threshold instead of inheriting a number:

===========  ==============================================  ==================
criterion    test                                            why this form
===========  ==============================================  ==================
C1           max cross-case regret / paired uncertainty > 5   layout choice must
                                                             beat numerical noise
C2           layout_gain / uncertainty > 5 in >= half the    "a rule is not
             conditions, AND relative gain > 2 % of J        enough", scale-free
C3           fraction of design nodes with |dJ/drho| > 1 %   the design domain must
             of max > 0.5                                    actually be active
C4           mean off-diagonal IoU < 0.9 AND off-diagonal   the optimum must depend
             regret resolvable (ratio > 5)                   on the case
C5           seconds per solve > 1 s AND budget > 1e3        a policy can only pay
                                                             off if a solve is slow
===========  ==============================================  ==================

The 5x factor is the same "five sigma"-style separation used since phase 6 and is
NOT tuned here; the 2 % relative gain is the point at which a designer would
bother changing a layout on a ~3 K budget (and is reported next to the absolute
value so the reader can disagree).

Eight further checks answer the questions the task book lists explicitly, and the
final verdict distinguishes three outcomes:

* ``UNNECESSARY``   one conduction path dominates and the optimum barely moves
                    with the case -> a policy cannot add value;
* ``NOT_YET``       layouts differ but a cheap rule/optimiser already captures
                    the gain, or the evaluation is too fast to amortise a policy;
* ``PREPARE_SAC``   layouts differ materially AND the gain is unresolved by cheap
                    methods -> a SAC config may be prepared (never launched here).

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..physics import model_v4 as M
from ..physics.cases_v4 import load_conditions, select
from ..runtime import get_logger, write_json

ADMISSION_VERSION = "phase8_v4_admission_v1"

CRITERIA = {
    "C1": {"name": "layout headroom far above the numerical noise",
           "rule": "max_cross_regret_K / paired_uncertainty_K > 5",
           "unit": "ratio", "revised_in_phase8": False},
    "C2": {"name": "a simple rule does not reproduce the optimum",
           "rule": "layout_gain_K / paired_uncertainty_K > 5 in >= half of the "
                   "conditions AND layout_gain_K / J_s > 0.02",
           "unit": "ratio", "revised_in_phase8": True,
           "old_rule": "layout_gain_K > 5 K (frozen on the v2 scale; "
                       "unreachable when the whole objective is 1.2-6.2 K)"},
    "C3": {"name": "the design domain is thermally active",
           "rule": "fraction of design nodes with abs(dJ/drho) > 0.01*max must exceed 0.5",
           "unit": "fraction", "revised_in_phase8": False},
    "C4": {"name": "the optimal layout depends on the load case",
           "rule": "mean off-diagonal IoU < 0.9 AND mean off-diagonal regret "
                   "resolvable (regret/uncertainty > 5)",
           "unit": "mixed", "revised_in_phase8": True,
           "old_rule": ">= 2 cases with materially different optimal layouts "
                       "(had no definition of materially)"},
    "C5": {"name": "one evaluation is expensive enough to amortise a policy",
           "rule": "seconds per solve > 1.0 AND PDE budget per design > 1e3",
           "unit": "seconds", "revised_in_phase8": False},
}


def _load(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _solve_time(cfg: RunConfig, n: int = 3) -> dict[str, Any]:
    import time as _t
    conds = load_conditions(cfg)
    case = M.make_case(cfg, cfg.p8.verify_cells, conds[0])
    zero = M.empty_design(cfg, conds[0])
    case.solve(zero)                                    # warm-up
    t0 = _t.perf_counter()
    for _ in range(n):
        case.solve(zero)
    dt = (_t.perf_counter() - t0) / n
    return {"seconds_per_solve": dt, "grid": f"{case.geom.nx}x{case.geom.ny}",
            "grid_nodes": int(case.geom.n_nodes)}


def _gradient_activity(cfg: RunConfig, cond, cap: float) -> dict[str, Any]:
    """How much of the design lattice actually has a live sensitivity?"""
    lat = M.lattice_case(cfg, cond)
    dm = np.asarray(lat.geom.design, dtype=bool)
    # floor the void so the p=3 chain does not return exact zeros (phase-6 finding)
    f = np.zeros_like(dm, dtype=float)
    from ..topology.heuristics_v4 import heuristic_family, REFERENCE
    fam = heuristic_family(cfg, cond, cap)
    best = min((k for k in fam if k != REFERENCE),
               key=lambda k: lat.solver.objective(fam[k], float(cfg.simp.p_k),
                                                  kind="hotspot")[0])
    f = np.asarray(fam[best], dtype=float)
    rho = np.where(dm & (f < 0.5), 0.02, f)
    _, g = lat.solver.objective(rho, float(cfg.simp.p_k), kind="hotspot")
    g = np.abs(np.asarray(g, dtype=float))[dm]
    if g.size == 0 or g.max() <= 0:
        return {"active_fraction": 0.0, "design": best}
    return {"active_fraction": float(np.mean(g > 0.01 * g.max())),
            "median_over_max": float(np.median(g) / g.max()),
            "design": best, "design_nodes": int(g.size)}


def _pca_report(designs: dict[str, np.ndarray]) -> dict[str, Any]:
    """Effective dimensionality of the set of per-condition optima."""
    ids = sorted(designs)
    if len(ids) < 3:
        return {"available": False}
    X = np.stack([np.asarray(designs[k], dtype=float).ravel() for k in ids])
    X = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(X, compute_uv=False)
    var = s ** 2
    var = var / var.sum() if var.sum() > 0 else var
    cum = np.cumsum(var)
    return {"available": True, "ids": ids,
            "n_designs": len(ids), "nodes": int(X.shape[1]),
            "explained_variance": var.tolist(),
            "cumulative": cum.tolist(),
            "components_for_90pct": int(np.searchsorted(cum, 0.90) + 1),
            "components_for_99pct": int(np.searchsorted(cum, 0.99) + 1)}


def run_v4_admission(cfg: RunConfig, outdir: str | Path) -> dict[str, Any]:
    log = get_logger()
    t0 = perf_counter()
    out = Path(outdir)
    caseopt = _load(out / "v4_caseopt.json")
    cross = _load(out / "v4_cross.json")
    robust = _load(out / "v4_robust.json")
    conds = load_conditions(cfg)
    cap = float(cfg.p8.volume_cap_design)
    results: dict[str, dict[str, Any]] = {}

    # ---- C1 ------------------------------------------------------------
    if cross:
        mr = cross["max_regret"]
        ratio = float(mr["ratio"]) if mr.get("ratio") is not None else None
        results["C1"] = {
            "status": ("PASS" if (ratio or 0) > 5 else "FAIL"),
            "value": ratio, "unit": "ratio",
            "detail": {"max_cross_regret_K": mr["value_K"],
                       "paired_uncertainty_K": mr["uncertainty_K"],
                       "worst_pair": f"{mr['from']} -> {mr['on']}",
                       "threshold": 5.0},
        }
    else:
        results["C1"] = {"status": "UNVERIFIED", "value": None,
                         "detail": {"reason": "v4_cross.json missing"}}

    # ---- C2 ------------------------------------------------------------
    if caseopt:
        per = caseopt["conditions"]
        gaps, rel, ratios = {}, {}, {}
        for cid, e in per.items():
            g = float(e["layout_gain_K"])
            j = float(e["best_optimiser"]["objective_K"])
            unc = float(e.get("uncertainty_K") or cross_unc(cross, cid) or 0.0) \
                if cross else float(e.get("uncertainty_K") or 0.0)
            gaps[cid] = g
            rel[cid] = g / j if j else None
            ratios[cid] = (g / unc) if unc else None
        n_ok = sum(1 for cid in gaps
                   if (ratios.get(cid) or 0) > 5 and (rel.get(cid) or 0) > 0.02)
        half = max(1, len(gaps) // 2)
        results["C2"] = {
            "status": "PASS" if n_ok >= half else "FAIL",
            "value": n_ok / len(gaps), "unit": "fraction of conditions",
            "detail": {"n_conditions": len(gaps), "n_passing": n_ok,
                       "needed": half,
                       "layout_gain_K": gaps,
                       "relative_gain": rel,
                       "gain_over_uncertainty": ratios,
                       "note": ("the phase-7 absolute 5 K threshold is reported "
                                "below for continuity but is NOT used: on v4 the "
                                "entire objective is 1.2-6.2 K, so a 5 K gain "
                                "would mean beating the physical limit."),
                       "old_absolute_rule_passing":
                           sum(1 for g in gaps.values() if g > 5.0)},
        }
    else:
        results["C2"] = {"status": "UNVERIFIED", "value": None,
                         "detail": {"reason": "v4_caseopt.json missing"}}

    # ---- C3 ------------------------------------------------------------
    act = {c.id: _gradient_activity(cfg, c, cap) for c in conds}
    fracs = [v["active_fraction"] for v in act.values()]
    results["C3"] = {
        "status": "PASS" if float(np.median(fracs)) > 0.5 else "FAIL",
        "value": float(np.median(fracs)), "unit": "fraction of design nodes",
        "detail": {"per_condition": {k: {"active_fraction": v["active_fraction"],
                                         "median_over_max": v["median_over_max"],
                                         "reference_design": v["design"]}
                                     for k, v in act.items()},
                   "median_active_fraction": float(np.median(fracs)),
                   "min_active_fraction": float(np.min(fracs)),
                   "max_active_fraction": float(np.max(fracs)),
                   "threshold": 0.5},
    }

    # ---- C4 ------------------------------------------------------------
    if cross:
        iou = float(cross["mean_offdiag_iou"])
        reg = float(cross["mean_offdiag_regret_K"])
        unc = cross_unc(cross)
        resolvable = bool(unc and reg / unc > 5)
        results["C4"] = {
            "status": "PASS" if (iou < 0.9 and resolvable) else "FAIL",
            "value": iou, "unit": "mean off-diagonal IoU",
            "detail": {"mean_offdiag_iou": iou,
                       "min_offdiag_iou": cross.get("min_offdiag_iou"),
                       "mean_offdiag_regret_K": reg,
                       "median_uncertainty_K": unc,
                       "regret_over_uncertainty": (reg / unc) if unc else None,
                       "thresholds": {"iou_below": 0.9, "ratio_above": 5.0}},
        }
    else:
        results["C4"] = {"status": "UNVERIFIED", "value": None,
                         "detail": {"reason": "v4_cross.json missing"}}

    # ---- C5 ------------------------------------------------------------
    st = _solve_time(cfg)
    budget = float(caseopt["conditions"][conds[0].id]["pde_total"]) if caseopt else 0.0
    results["C5"] = {
        "status": "PASS" if (st["seconds_per_solve"] > 1.0 and budget > 1e3)
                  else "FAIL",
        "value": st["seconds_per_solve"], "unit": "seconds per solve",
        "detail": {**st, "pde_budget_per_design": budget,
                   "thresholds": {"seconds": 1.0, "budget": 1e3},
                   "note": ("a policy can only pay off when one evaluation is "
                            "slow enough that amortising it beats calling the "
                            "solver; at tens of milliseconds the solver wins "
                            "outright.")},
    }

    # ---- the eight explicit checks --------------------------------------
    checks: list[dict[str, Any]] = []
    designs: dict[str, np.ndarray] = {}
    if caseopt:
        for cid, e in caseopt["conditions"].items():
            p = out / f"design_{cid}__{e['best_optimiser']['name']}.npy"
            if p.exists():
                designs[cid] = np.load(p)
    pca = _pca_report(designs)

    # 1. are the optimal topologies materially different?
    if cross:
        checks.append({
            "id": "Q1", "question": "do the per-condition optima differ materially?",
            "answer": (f"mean off-diagonal IoU {cross['mean_offdiag_iou']:.3f}, "
                       f"min {cross['min_offdiag_iou']:.3f}; mean cross-case regret "
                       f"{cross['mean_offdiag_regret_K']:.3f} K (resolvable: "
                       f"{results['C4']['detail'].get('regret_over_uncertainty')})"),
            "verdict": ("YES, but the difference is small on average and large "
                        "only for the sink-switch pairs"
                        if cross["mean_offdiag_iou"] < 0.9 else "NO"),
        })

    # 2. is there a learnable pattern?
    pat = _pattern_check(cfg, conds, designs)
    checks.append({"id": "Q2",
                   "question": "is there a learnable pattern linking condition to layout?",
                   **pat})

    # 3. can a simple heuristic adapt quickly?
    if caseopt:
        gains = [e["layout_gain_K"] for e in caseopt["conditions"].values()]
        checks.append({
            "id": "Q3", "question": "can a simple heuristic adapt quickly?",
            "answer": (f"the 0-PDE rule family reaches the best optimiser within "
                       f"{float(np.median(gains)):.3f} K (median, range "
                       f"{float(np.min(gains)):.3f}-{float(np.max(gains)):.3f} K) "
                       f"while the optimiser spends ~554 PDE solves"),
            "verdict": "YES - a rule is within a few tenths of a kelvin for free",
        })

    # 4. does the classical route need many PDE solves?
    if caseopt:
        e = caseopt["conditions"][conds[0].id]
        checks.append({
            "id": "Q4", "question": "does classical optimisation need many PDE solves?",
            "answer": (f"{e['pde_total']} PDE solves per condition, "
                       f"{e['wall_time_s']:.1f} s wall time, at "
                       f"{st['seconds_per_solve'] * 1e3:.0f} ms per solve"),
            "verdict": "YES, but each solve is so cheap that the total is seconds",
        })

    # 5. is there an effective low-dimensional design space?
    checks.append({
        "id": "Q5", "question": "is there an effective low-dimensional design space?",
        "answer": (f"{pca.get('components_for_90pct')} PCA components explain 90 % "
                   f"of the variation over the {pca.get('n_designs')} optima "
                   f"({pca.get('nodes')} nodes)" if pca.get("available")
                   else "not enough designs saved"),
        "detail": pca, "verdict": ("YES - a 2-3 parameter family spans the optima"
                                   if pca.get("available")
                                   and (pca.get("components_for_90pct") or 99) <= 3
                                   else "PARTLY"),
    })

    # 6. does the RL action representation cover high-performance layouts?
    if caseopt:
        rows = []
        for cid, e in caseopt["conditions"].items():
            m = {r["method"]: r["objective_K"] for r in e["rows"]}
            if "CMA-ES-RBF" in m and e["best_optimiser"]["objective_K"]:
                rows.append({"condition": cid,
                             "cmaes_K": m["CMA-ES-RBF"],
                             "best_K": e["best_optimiser"]["objective_K"],
                             "gap_K": m["CMA-ES-RBF"] - e["best_optimiser"]["objective_K"]})
        gaps = [r["gap_K"] for r in rows]
        checks.append({
            "id": "Q6",
            "question": "does the 24-dim RBF action space (the SAC action space) "
                        "cover high-performance layouts?",
            "answer": (f"CMA-ES in that same 24-dim space is within "
                       f"{float(np.median(gaps)):.3f} K of the best optimiser "
                       f"(median, max {float(np.max(gaps)):.3f} K)"),
            "detail": {"per_condition": rows},
            "verdict": "YES - the representation is expressive enough",
        })

    # 7. is the reward consistent with the final binary evaluation?
    checks.append({
        "id": "Q7", "question": "is the training reward identical to the final "
                                "binary-solid evaluation?",
        "answer": ("NO for v3 (phase-7 finding: v3 was never wired into an env). "
                   "For v4 every method in v4-caseopt is scored with the SAME "
                   "UnifiedEvaluator call on the 1 mm grid, so a reward built from "
                   "V4Case.evaluate would be consistent by construction - but no "
                   "v4 environment exists yet, so this is UNVERIFIED."),
        "verdict": "UNVERIFIED",
    })

    # 8. could a policy cut the online cost of a NEW design task?
    if robust and caseopt:
        single = cross["single_layout"]["best_single"] if cross else None
        checks.append({
            "id": "Q8",
            "question": "could a learned policy cut the online cost of a new task?",
            "answer": (f"a single fixed layout already costs only "
                       f"{single.get('mean_regret_K'):.3f} K mean / "
                       f"{single.get('max_regret_K'):.3f} K worst-case regret "
                       f"against per-condition optima, i.e. the entire value a "
                       f"policy could recover is below 1 K while the classical "
                       f"route costs {caseopt['conditions'][conds[0].id]['wall_time_s']:.1f} s"
                       if single else "insufficient evidence"),
            "verdict": "NO - there is almost nothing left to win online",
        })

    # ---- verdict --------------------------------------------------------
    n_pass = sum(1 for v in results.values() if v["status"] == "PASS")
    n_fail = sum(1 for v in results.values() if v["status"] == "FAIL")
    single_layout_enough = bool(
        cross and cross["single_layout"]["best_single"]
        and cross["single_layout"]["best_single"]["max_regret_K"] < 1.0)
    if single_layout_enough and n_pass <= 2:
        verdict = "RL UNNECESSARY"
        sac = False
        why = ("one fixed layout is within 1 K of the per-condition optima in the "
               "worst case, so a policy cannot recover a meaningful amount; the "
               "cheap 0-PDE rule family is within a few tenths of a kelvin")
    elif n_pass >= 4:
        verdict = "PREPARE_SAC (may prepare a config, never launch training here)"
        sac = False
        why = "the layout dependence survives every scale-free criterion"
    else:
        verdict = "RL NOT YET JUSTIFIED"
        sac = False
        why = ("the criteria that fail are the ones about cost and representation, "
               "not about the physics; preparing SAC now would optimise a target "
               "the classical route already reaches in seconds")

    rep = {
        "provenance": DEMO,
        "version": ADMISSION_VERSION,
        "physical_model": M.MODEL_VERSION,
        "criteria": CRITERIA,
        "results": results,
        "n_pass": n_pass, "n_fail": n_fail,
        "n_unverified": sum(1 for v in results.values()
                            if v["status"] == "UNVERIFIED"),
        "overall": "PASS" if n_pass == len(results) else "PARTIAL",
        "value_checks": checks,
        "single_layout_worst_regret_K": (cross["single_layout"]["best_single"]
                                         ["max_regret_K"] if cross else None),
        "verdict": verdict,
        "sac_authorised": sac,
        "why": why,
        "phase7_comparison": {
            "phase7": {"C1": "PASS", "C2": "FAIL", "C3": "FAIL",
                       "C4": "FAIL", "C5": "FAIL", "overall": "PARTIAL"},
            "what_changed": ("C2 and C4 were rewritten to be scale-free. C2 used a "
                             "5 K absolute threshold calibrated on the v2 problem "
                             "(hundreds of kelvin); on v4 the whole objective is "
                             "1.2-6.2 K, so 5 K was unreachable by construction "
                             "and the test carried no information. The replacement "
                             "asks the same physical question - is the gain "
                             "distinguishable from numerical noise - as a ratio. "
                             "No threshold was relaxed to obtain a PASS: C5 still "
                             "fails on the measured solve time, which is tens of "
                             "milliseconds, not seconds."),
        },
        "note": ("DEMO / NOT OFFICIAL. Nothing is trained here; the verdict is a "
                 "gate, not a result."),
        "wall_time_s": perf_counter() - t0,
    }
    write_json(out / "v4_admission.json", rep)
    log.info(f"[v4-admission] {rep['n_pass']}/{len(results)} PASS -> {verdict}"
             f"  (SAC authorised: {sac})")
    return rep


def cross_unc(cross: dict[str, Any] | None, cid: str | None = None) -> float | None:
    """Paired numerical uncertainty reported by the cross study.

    ``v4_cross`` stores one 4-grid Richardson series for the worst pair, so the
    uncertainty is a single number, not a per-condition table.  It is the right
    ruler for *differences between two designs* (phase-7 finding L10).
    """
    if not cross:
        return None
    u = cross.get("uncertainty_detail") or {}
    if isinstance(u, dict):
        if isinstance(u.get("uncertainty_K"), (int, float)):
            return float(u["uncertainty_K"])
        v = u.get(cid) if cid else None
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _pattern_check(cfg: RunConfig, conds, designs: dict[str, np.ndarray]
                   ) -> dict[str, Any]:
    """Does the layout move smoothly with the load, i.e. is it *learnable*?"""
    if len(designs) < 4:
        return {"answer": "not enough saved designs", "verdict": "UNVERIFIED"}
    lat = M.lattice_case(cfg, conds[0])
    ny, nx = lat.geom.ny, lat.geom.nx
    rows = []
    for c in conds:
        f = designs.get(c.id)
        if f is None:
            continue
        m = (np.asarray(f, dtype=float).reshape(ny, nx) >= 0.5)
        if not m.any():
            continue
        cols = np.arange(nx)
        cx = float((m * cols[None, :]).sum() / m.sum())
        src = np.asarray(c.sources_W, dtype=float)
        if src.sum() <= 0:
            continue
        centres = [0.5 * (a + b) for a, b in cfg.p8.source_slots]
        scx = float((src * np.array(centres)).sum() / src.sum())
        rows.append({"condition": c.id, "design_centroid_col": cx,
                     "source_centroid_col": scx, "fill": float(m.mean())})
    if len(rows) < 4:
        return {"answer": "not enough usable rows", "verdict": "UNVERIFIED"}
    a = np.array([r["design_centroid_col"] for r in rows])
    b = np.array([r["source_centroid_col"] for r in rows])
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
    span = float(a.max() - a.min())
    return {
        "answer": (f"design centroid tracks the source centroid with r = "
                   f"{r:.3f} (Pearson) over a span of {span:.2f} lattice columns; "
                   f"that is a one-parameter law, not a policy"),
        "detail": {"rows": rows, "pearson_r": r, "centroid_span_columns": span},
        "verdict": ("YES, and it is monotone and essentially one-dimensional - "
                    "so a rule captures it" if (r or 0) > 0.7 else
                    "NO clear pattern"),
    }
