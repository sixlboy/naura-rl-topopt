"""Phase-7 task 7 diagnostics: does the optimal layout depend on the load case?

Two questions are answered with real solves, not opinion:

1. **Layout stability.**  For every condition in the power sweep, find the best
   design that classical optimisation produces.  Then build the cross-evaluation
   matrix ``M[a][b] = J(design from case a, evaluated in case b)``.  If
   ``M[a][b] - M[b][b]`` is inside the numerical uncertainty, one layout serves
   all cases and a per-case policy has nothing to learn.

2. **Is the sensitivity landscape flat?**  A BESO-style search can only work if
   the discrete sensitivity actually discriminates nodes.  The fraction of
   design nodes whose sensitivity is below a few percent of the maximum is
   reported; a large near-zero mass means "many nodes do not matter", which caps
   the achievable layout gain regardless of the optimiser.

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..physics.model_v3 import lattice_case, make_case
from ..runtime import get_logger, write_json
from .bench_v3 import _cap_full, _fit
from .heuristics_v3 import design_size, fill, heuristic_family

COND_VERSION = "phase7_v3_conditions_v1"


def _select_design(cfg: RunConfig, ratio: float, scale: float,
                   light: bool = True) -> dict[str, Any]:
    """Pick this condition's best layout with the classical tools only."""
    case_s = make_case(cfg, cfg.p7.working_cells, ratio, scale)
    case_e = make_case(cfg, cfg.p7.verify_cells, ratio, scale)
    cap = float(cfg.p7.volume_cap_design)
    fam = {k: v for k, v in heuristic_family(cfg, cap).items()
           if not k.startswith("H11")}
    heur_J = {k: float(case_e.objective(f)) for k, f in fam.items()}
    best_h = min(heur_J, key=lambda k: heur_J[k])
    n_simp = 20 if light else int(cfg.p7.simp_iter)

    designs: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {}
    for k, f in fam.items():
        designs[k] = f
        scores[k] = heur_J[k]

    # classical optimiser on this condition
    try:
        from .optimizer import SimpMmaOptimizer
        lat = lattice_case(cfg, ratio, scale)
        r = SimpMmaOptimizer(lat.geom, lat.solver, cfg).run(n_iter=n_simp)
        f_simp = _fit(cfg, _binarize_v3(cfg, r.final_density), cap, "cap")
        designs["SIMP-MMA"] = f_simp
        scores["SIMP-MMA"] = float(case_e.objective(f_simp))
    except Exception as exc:                              # noqa: BLE001
        get_logger().warning(f"[v3-cond] SIMP failed at r={ratio} s={scale}: {exc}")

    # discrete refinement from the best rule
    try:
        from .beso import BidirectionalDiscreteSearch
        cap_full = _cap_full(cfg, case_s, cap)
        cfg_cap = cfg.model_copy(update={"simp": cfg.simp.model_copy(
            update={"volume_fraction": cap_full})})
        r_b = BidirectionalDiscreteSearch(cfg_cap, lat.geom, lat.solver,
                                    safe_removal=True).run(
            fam[best_h], n_iter=12 if light else int(cfg.p7.beso_iter),
            exchanges_per_iter=int(cfg.p7.per_iter))
        designs["BESO"] = r_b.best_density
        scores["BESO"] = float(case_e.objective(r_b.best_density))
    except Exception as exc:                              # noqa: BLE001
        get_logger().warning(f"[v3-cond] BESO failed at r={ratio} s={scale}: {exc}")

    best = min(scores, key=lambda k: scores[k])
    return {"designs": designs, "scores": scores, "best": best,
            "best_heuristic": best_h, "J_best": scores[best]}


def _binarize_v3(cfg: RunConfig, rho: np.ndarray) -> np.ndarray:
    from .bench_v3 import _binarize
    return _binarize(cfg, rho)


def _hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.sum((np.asarray(a) >= 0.5) != (np.asarray(b) >= 0.5)))


def sensitivity_profile(cfg: RunConfig, f: np.ndarray, ratio: float = 1.0,
                        scale: float = 1.0) -> dict[str, Any]:
    """Discrete sensitivity of ``J`` w.r.t. the design nodes, plus flatness stats."""
    from .beso import BidirectionalDiscreteSearch
    lat = lattice_case(cfg, ratio, scale)
    cap = float(cfg.p7.volume_cap_design)
    cap_full = _cap_full(cfg, make_case(cfg, cfg.p7.working_cells, ratio, scale), cap)
    cfg_cap = cfg.model_copy(update={"simp": cfg.simp.model_copy(
        update={"volume_fraction": cap_full})})
    beso = BidirectionalDiscreteSearch(cfg_cap, lat.geom, lat.solver,
                                       safe_removal=True)
    b = np.asarray(f, dtype=float).copy()
    b[lat.geom.fixed_solid] = 1.0
    b[lat.geom.fixed_void] = 0.0
    s = np.asarray(beso._sensitivity(b), dtype=float)
    free = lat.geom.free_design_idx
    sv = np.abs(s[free])
    mx = float(sv.max()) if sv.size else 0.0
    rel = sv / mx if mx else sv
    return {
        "n_free": int(free.size),
        "max_abs_sensitivity": mx,
        "median_abs_sensitivity": float(np.median(sv)) if sv.size else 0.0,
        "frac_below_1pct_of_max": float(np.mean(rel < 0.01)) if sv.size else 0.0,
        "frac_below_5pct_of_max": float(np.mean(rel < 0.05)) if sv.size else 0.0,
        "frac_below_10pct_of_max": float(np.mean(rel < 0.10)) if sv.size else 0.0,
        "frac_solid_nodes_negative_gain": float(np.mean(s[free][b[free] >= 0.5] > 0)
                                                if np.sum(b[free] >= 0.5) else 0.0),
    }


def run_v3_conditions(cfg: RunConfig, outdir: str | Path,
                      ratios: Iterable[float] | None = None,
                      scales: Iterable[float] | None = None,
                      light: bool = True) -> dict[str, Any]:
    log = get_logger()
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    ratios = list(ratios if ratios is not None else cfg.p7.power_ratio_sweep)
    scales = list(scales if scales is not None else (1.0,))
    cap = float(cfg.p7.volume_cap_design)

    cases: list[dict[str, Any]] = []
    for s_ in scales:
        for r_ in ratios:
            log.info(f"[v3-cond] r={r_:.2f} scale={s_:.2f}")
            sel = _select_design(cfg, r_, s_, light=light)
            cases.append({"power_ratio": float(r_), "power_scale": float(s_),
                          "best": sel["best"], "J_best": sel["J_best"],
                          "best_heuristic": sel["best_heuristic"],
                          "design": sel["designs"][sel["best"]],
                          "J_by_method": {k: float(v) for k, v in sel["scores"].items()}})

    # ---- cross-evaluation matrix ----------------------------------------
    ids = [f"r{c['power_ratio']:.2f}_s{c['power_scale']:.2f}" for c in cases]
    M = np.full((len(cases), len(cases)), np.nan)
    for a, ca in enumerate(cases):
        for b, cb in enumerate(cases):
            case_b = make_case(cfg, cfg.p7.verify_cells,
                               cb["power_ratio"], cb["power_scale"])
            M[a, b] = float(case_b.objective(ca["design"]))
    n = len(cases)
    penalty = M - np.diag(M)[None, :]
    eye = np.eye(n, dtype=bool)
    off = penalty[~eye]

    ham = [[_hamming(cases[a]["design"], cases[b]["design"])
            for b in range(n)] for a in range(n)]
    same_layout = all(v == 0 for v in ham[0])

    # uncertainty of the *penalty*: same physical grid family, worst pair
    unc = None
    worst_pair = None
    try:
        from .layout_v3 import pair_uncertainty
        pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
        worst_pair = max(pairs, key=lambda ab: abs(penalty[ab]))
        unc = pair_uncertainty(cfg, cases[worst_pair[0]]["design"],
                               cases[worst_pair[1]]["design"])["uncertainty_K"]
    except Exception as exc:                              # noqa: BLE001
        log.warning(f"[v3-cond] uncertainty estimate failed: {exc}")

    max_pen = float(np.nanmax(off)) if off.size else 0.0
    J_ref = float(np.mean([c["J_best"] for c in cases])) if cases else 0.0
    rel_pen = (max_pen / J_ref) if J_ref else None
    statistically_distinct = (unc is not None and max_pen > 2.0 * unc)
    # statistical resolution is not the same thing as engineering relevance:
    # 0.06 K on a 9 K objective is 0.7 % and does not justify a per-case policy
    practically_distinct = (rel_pen is not None and rel_pen > 0.02)
    need_distinct = bool(statistically_distinct and practically_distinct)
    max_ham = int(np.max(ham)) if ham else 0

    # ---- sensitivity flatness on the reference design --------------------
    sens_a = sensitivity_profile(cfg, cases[0]["design"])
    sens_b = sensitivity_profile(cfg, cases[-1]["design"])

    report = {
        "provenance": DEMO,
        "conditions_version": COND_VERSION,
        "physical_model": "heat_fv_v3_dual_die",
        "grid": {"evaluation_cells": int(cfg.p7.verify_cells)},
        "volume_cap_design": cap,
        "sweep": {"power_ratio": ratios, "power_scale": scales,
                  "power_total_W": [c["power_ratio"] * c["power_scale"] for c in cases]},
        "cases": [{k: v for k, v in c.items() if k != "design"} for c in cases],
        "cross_evaluation_K": {"ids": ids, "matrix": M.tolist(),
                               "penalty_vs_own_case_K": penalty.tolist()},
        "max_penalty_K": max_pen,
        "mean_penalty_K": float(np.nanmean(off)) if off.size else 0.0,
        "relative_max_penalty": rel_pen,
        "statistically_distinct": bool(statistically_distinct),
        "practically_distinct": bool(practically_distinct),
        "max_hamming_nodes": max_ham,
        "max_hamming_fraction": float(max_ham / design_size(cfg)),
        "uncertainty_K": unc,
        "worst_pair": None if worst_pair is None else
        {"a": ids[worst_pair[0]], "b": ids[worst_pair[1]]},
        "geometry_change_hamming": {"ids": ids, "matrix": ham},
        "same_layout_all_cases": bool(same_layout),
        "distinct_layout_needed": bool(need_distinct),
        "distinct_layout_criterion": ("max cross-case penalty > 2x numerical "
                                      "uncertainty AND > 2 % of the objective"),
        "sensitivity_profile": {"reference": sens_a, "other_end": sens_b},
        "note": ("Cross penalties are measured with the same solver and grid, so a "
                 "penalty inside the uncertainty means one layout serves every "
                 "case. DEMO / NOT OFFICIAL."),
    }
    write_json(out / "v3_conditions.json", report)
    log.info(f"[v3-cond] max cross-case penalty {report['max_penalty_K']:.3f} K "
             f"(unc {unc}) -> distinct layout needed: {need_distinct}")
    return report
