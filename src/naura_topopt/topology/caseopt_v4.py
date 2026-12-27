"""Phase-8 task 6: per-condition topology optimisation with six method classes.

For every operating condition the same six classes are run on the SAME lattice,
with the SAME volume budget and the SAME evaluator:

    heuristic     the best of 8 rule-based layouts (0 PDE, phase-8 heuristics_v4)
    continuous    SIMP-MMA
    continuous    Robust-SIMP (three projection thresholds)
    discrete      BESO from the best heuristic
    discrete      MultiStart-BESO
    low-dim       CMA-ES on the 24-D RBF field that SAC would control
    control       volume-matched random 0/1

Nothing reports its own objective: every design is re-solved on the 1 mm
verification grid through ``UnifiedEvaluator`` and the table is built from those
numbers only.  The optimisers search on the 4 mm design lattice (where the
design lives); the bar they must beat — the best rule — is chosen on the 1 mm
grid, so a rule is never flattered by a coarse grid.

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

import time
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..physics import model_v4 as M
from ..physics.cases_v4 import Condition, load_conditions
from ..runtime import get_logger, write_json
from . import heuristics_v4 as H
from .baseline import volume_matched_field

CASEOPT_VERSION = "phase8_v4_caseopt_v1"
METHOD_CLASSES = {
    "best-heuristic": "heuristic",
    "SIMP-MMA": "continuous",
    "Robust-SIMP": "continuous",
    "BESO": "discrete",
    "MultiStart-BESO": "discrete",
    "CMA-ES-RBF": "low-dim",
    "VolMatched-Random": "control",
    "H8-full-solid": "reference",
    "H0-no-spreader": "reference",
}


# ---------------------------------------------------------------------------
def binarize(cfg: RunConfig, cond: Condition, rho: np.ndarray,
             target_fill: float | None = None) -> np.ndarray:
    from .binary_study import binarize as _b, volume_preserving_threshold
    lat = M.lattice_case(cfg, cond)
    th = volume_preserving_threshold(np.asarray(rho, dtype=float), lat.geom,
                                    target=target_fill)
    return _b(rho, lat.geom, th)


def cap_full(cfg: RunConfig, case: Any, cap: float) -> float:
    g = case.geom
    return float((g.fixed_solid.sum() + cap * g.design.sum()) / g.n_nodes)


def cma_es_lattice(cfg: RunConfig, cond: Condition, scorer: Any,
                   max_evals: int, seed: int = 0
                   ) -> tuple[np.ndarray, float, int]:
    """CMA-ES on the 24-D RBF material field — the SAC action space, no training."""
    from ..rl.basis import RBFField
    lat = M.lattice_case(cfg, cond)
    basis = RBFField(lat.geom, cfg.rl.n_basis, kind=cfg.rl.basis_kind)
    rng = np.random.default_rng(int(seed))
    d = int(cfg.rl.n_basis)
    mean = np.zeros(d)
    sigma = 0.8
    pop = max(4, 4 + int(3 * np.log(d)))
    best_J, best_z = float("inf"), mean.copy()
    evals = 0
    while evals < max_evals:
        scored = []
        for _ in range(pop):
            z = mean + sigma * rng.normal(size=d)
            f = binarize(cfg, cond, basis.field(z, cfg.p8.volume_cap_design))
            scored.append((float(scorer.objective(f)), z))
            evals += 1
        scored.sort(key=lambda t: t[0])
        if scored[0][0] < best_J:
            best_J, best_z = scored[0][0], scored[0][1].copy()
        w = np.array([np.log(pop / 2 + 0.5) - np.log(i + 1)
                      for i in range(pop // 2)])
        w = w / w.sum()
        mean = 0.6 * mean + 0.4 * np.sum(
            [wi * z for wi, (_, z) in zip(w, scored[:pop // 2])], axis=0)
        sigma = max(0.15, sigma * 0.88)
    f = binarize(cfg, cond, basis.field(best_z, cfg.p8.volume_cap_design))
    return f, float(best_J), evals


# ---------------------------------------------------------------------------
def run_one_condition(cfg: RunConfig, cond: Condition,
                      cap: float | None = None,
                      volume_mode: str = "cap",
                      seed: int | None = None) -> dict[str, Any]:
    """Run all six method classes for ONE condition; return the design table."""
    log = get_logger()
    cap = float(cfg.p8.volume_cap_design if cap is None else cap)
    seed = int(cfg.p8.seed if seed is None else seed)
    t_cond = perf_counter()

    lat = M.lattice_case(cfg, cond)                       # 4 mm design solver
    search = M.make_case(cfg, cfg.p8.working_cells, cond)  # 2 mm search scorer
    evalu = M.make_case(cfg, cfg.p8.verify_cells, cond)    # 1 mm final table

    designs: dict[str, np.ndarray] = {}
    pde: dict[str, int] = {}
    meta: dict[str, Any] = {}

    # ---- 1. heuristic family (0 PDE) -----------------------------------
    fam = H.heuristic_family(cfg, cond, cap)
    rules = {k: v for k, v in fam.items() if k != H.REFERENCE}
    designs["H8-full-solid"] = fam[H.REFERENCE]
    designs["H0-no-spreader"] = fam["H0-original"]
    pde["H8-full-solid"] = 0
    pde["H0-no-spreader"] = 0
    rule_eval = {k: float(evalu.objective(f)) for k, f in rules.items()}
    best_rule = min(rule_eval, key=rule_eval.get)
    best_rule_search = min(rules, key=lambda k: float(lat.objective(rules[k])))
    designs["best-heuristic"] = H.fit(cfg, cond, rules[best_rule], cap,
                                      volume_mode)
    pde["best-heuristic"] = 0
    meta["heuristic"] = {
        "selected": best_rule,
        "objective_on_eval_grid_K": rule_eval[best_rule],
        "search_grid_selected": best_rule_search,
        "search_grid_objective_K": float(lat.objective(rules[best_rule_search])),
        "all_rules_on_eval_grid_K": rule_eval,
        "rule_fill": {k: H.fill(cfg, cond, v) for k, v in rules.items()},
        "rank_changed_between_grids": best_rule != best_rule_search,
    }

    # ---- 2. SIMP-MMA ----------------------------------------------------
    from .optimizer import SimpMmaOptimizer
    r_simp = SimpMmaOptimizer(lat.geom, lat.solver, cfg).run(
        n_iter=int(cfg.p8.simp_iter))
    b_simp = H.fit(cfg, cond, binarize(cfg, cond, r_simp.final_density), cap,
                   volume_mode)
    designs["SIMP-MMA"] = b_simp
    pde["SIMP-MMA"] = len(r_simp.history)
    meta["SIMP-MMA"] = {
        "iters": len(r_simp.history),
        "continuous_objective_K": float(r_simp.best_objective),
        "binary_objective_K": float(lat.objective(b_simp)),
    }

    # ---- 3. Robust SIMP -------------------------------------------------
    try:
        from .robust import RobustSimpOptimizer
        r_rob = RobustSimpOptimizer(cfg, lat.geom, lat.solver).run(
            n_iter=int(cfg.p8.simp_iter))
        f_rob = (r_rob.final_binary if r_rob.final_binary is not None
                 else binarize(cfg, cond, r_rob.best_x))
        designs["Robust-SIMP"] = H.fit(cfg, cond, f_rob, cap, volume_mode)
        pde["Robust-SIMP"] = len(r_rob.history)
        meta["Robust-SIMP"] = {"thresholds": r_rob.thresholds,
                               "iters": len(r_rob.history)}
    except Exception as exc:                                  # noqa: BLE001
        log.warning(f"[v4-caseopt:{cond.id}] robust SIMP failed: {exc}")
        meta["Robust-SIMP"] = {"error": f"{type(exc).__name__}: {exc}"}

    # ---- 4/5. BESO and multi-start BESO ---------------------------------
    from .beso import BidirectionalDiscreteSearch
    cfg_cap = cfg.model_copy(update={"simp": cfg.simp.model_copy(
        update={"volume_fraction": cap_full(cfg, lat, cap)})})
    start = H.fit(cfg, cond, rules[best_rule_search], cap, volume_mode)
    t_b = perf_counter()
    r_beso = BidirectionalDiscreteSearch(cfg_cap, lat.geom, lat.solver,
                                         safe_removal=True).run(
        start, n_iter=int(cfg.p8.beso_iter),
        exchanges_per_iter=int(cfg.p8.per_iter))
    designs["BESO"] = H.fit(cfg, cond, r_beso.best_density, cap, volume_mode)
    pde["BESO"] = r_beso.pde_calls
    meta["BESO"] = {"start": best_rule_search,
                    "initial_K": float(lat.objective(start)),
                    "best_K": float(lat.objective(r_beso.best_density)),
                    "exchanges": sum(h.get("exchanges", 0)
                                     for h in r_beso.history),
                    "wall_time_s": perf_counter() - t_b}

    starts = {f"heuristic[{best_rule_search}]": start,
              "SIMP-binary": designs["SIMP-MMA"]}
    n_ms = max(int(cfg.p8.multistart_starts), 1)
    starts = dict(list(starts.items())[:n_ms])
    ms_rows: dict[str, Any] = {}
    best_ms, best_ms_J = start, float(lat.objective(start))
    best_ms_name = f"heuristic[{best_rule_search}]"
    for nm, f0 in starts.items():
        r = BidirectionalDiscreteSearch(cfg_cap, lat.geom, lat.solver,
                                        safe_removal=True).run(
            f0, n_iter=int(cfg.p8.beso_iter),
            exchanges_per_iter=int(cfg.p8.per_iter))
        J = float(lat.objective(r.best_density))
        ms_rows[nm] = {"initial_K": float(lat.objective(f0)), "best_K": J,
                       "pde_calls": r.pde_calls}
        if J < best_ms_J:
            best_ms, best_ms_J, best_ms_name = r.best_density, J, nm
    designs["MultiStart-BESO"] = H.fit(cfg, cond, best_ms, cap, volume_mode)
    pde["MultiStart-BESO"] = sum(v["pde_calls"] for v in ms_rows.values())
    meta["MultiStart-BESO"] = {"starts": ms_rows, "best_start": best_ms_name}

    # ---- 6. CMA-ES on the SAC action space ------------------------------
    t_c = perf_counter()
    f_cma, J_cma, n_cma = cma_es_lattice(cfg, cond, lat,
                                         int(cfg.p8.cmaes_evals), seed)
    designs["CMA-ES-RBF"] = H.fit(cfg, cond, f_cma, cap, volume_mode)
    pde["CMA-ES-RBF"] = n_cma
    meta["CMA-ES-RBF"] = {"evals": n_cma, "best_during_search_K": J_cma,
                          "n_basis": int(cfg.rl.n_basis),
                          "wall_time_s": perf_counter() - t_c,
                          "note": "same 24-D RBF field SAC would control; "
                                  "no training"}

    # ---- 7. volume-matched random control -------------------------------
    ref_v = float(np.mean(designs["MultiStart-BESO"]))
    seeds = [seed + k for k in range(3)]
    cands = [volume_matched_field(lat.geom, ref_v, seed=s) for s in seeds]
    sc = [float(lat.objective(c)) for c in cands]
    designs["VolMatched-Random"] = H.fit(
        cfg, cond, cands[int(np.argmin(sc))], cap, volume_mode)
    pde["VolMatched-Random"] = len(cands)
    meta["VolMatched-Random"] = {"seeds": seeds, "scores_K": sc}

    # ---- final table on the verification grid --------------------------
    rows: list[dict[str, Any]] = []
    for name, f in designs.items():
        e = evalu.evaluate(f, state="binary", with_balance=True)
        rows.append({
            "condition": cond.id, "condition_family": cond.family,
            "method": name, "class": METHOD_CLASSES.get(name, "other"),
            "objective_K": e["objective_K"],
            "hotspot_rise_K": e["hotspot_rise_K"],
            "mean_K": e["temperature_mean_K"],
            "std_K": e["temperature_std_K"],
            "range_K": e["temperature_range_K"],
            "R_th_max_K_W": e["thermal_resistance_max_K_W"],
            "R_th_mean_K_W": e["thermal_resistance_mean_K_W"],
            "design_fill": e["design_fill"],
            "full_vf": e["full_vf"],
            "stress_MPa": e["stress_MPa"],
            "displacement_um": e["displacement_um"],
            "thermal": e["thermal"], "mechanical": e["mechanical"],
            "manufacturing": e["manufacturing"], "feasible": e["feasible"],
            "energy_balance_rel_error": e["energy_balance_rel_error"],
            "heat_out_left_W": e["heat_out_left_W"],
            "heat_out_right_W": e["heat_out_right_W"],
            "pde_calls": pde.get(name, 0),
        })
    ref_J = next(r["objective_K"] for r in rows
                 if r["method"] == "H0-no-spreader")

    optimiser_names = ("SIMP-MMA", "Robust-SIMP", "BESO", "MultiStart-BESO",
                       "CMA-ES-RBF")
    opt_rows = [r for r in rows if r["method"] in optimiser_names]
    best_opt = min(opt_rows, key=lambda r: r["objective_K"])
    best_rule_J = float(rule_eval[best_rule])
    spread = float(max(r["objective_K"] for r in opt_rows)
                   - min(r["objective_K"] for r in opt_rows))
    for r in rows:
        r["gain_vs_best_rule_K"] = best_rule_J - r["objective_K"]
        r["gain_vs_no_spreader_K"] = ((ref_J - r["objective_K"])
                                      if ref_J is not None else None)

    log.info(f"[v4-caseopt:{cond.id}] best rule {best_rule}={best_rule_J:.3f} K | "
             f"best optimiser {best_opt['method']}={best_opt['objective_K']:.3f} K "
             f"| gain={best_rule_J - best_opt['objective_K']:.3f} K "
             f"| spread={spread:.3f} K")
    return {
        "condition": cond.as_dict(),
        "condition_hash": None,
        "cap_design": cap, "volume_mode": volume_mode, "seed": seed,
        "design_nodes": int(H.design_size(cfg, cond)),
        "budget_nodes": cap * H.design_size(cfg, cond),
        "rows": rows,
        "designs": {k: v for k, v in designs.items()},
        "best_rule": {"name": best_rule, "objective_K": best_rule_J},
        "best_optimiser": {"name": best_opt["method"],
                           "objective_K": best_opt["objective_K"],
                           "design_fill": best_opt["design_fill"],
                           "pde_calls": best_opt["pde_calls"]},
        "layout_gain_K": float(best_rule_J - best_opt["objective_K"]),
        "optimiser_spread_K": spread,
        "method_meta": meta,
        "pde_total": int(sum(pde.values())),
        "wall_time_s": perf_counter() - t_cond,
    }


# ---------------------------------------------------------------------------
def run_caseopt(cfg: RunConfig, outdir: str | Path,
                split: str | None = None,
                ids: list[str] | None = None,
                cap: float | None = None,
                volume_mode: str = "cap") -> dict[str, Any]:
    from ..physics.cases_v4 import condition_hash, select
    log = get_logger()
    t0 = perf_counter()
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    conds = select(cfg, split=split, ids=ids)
    log.info(f"[v4-caseopt] {len(conds)} conditions, cap={cap or cfg.p8.volume_cap_design}, "
             f"volume_mode={volume_mode}")
    results: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for k, cond in enumerate(conds, 1):
        log.info(f"[v4-caseopt] ({k}/{len(conds)}) {cond.id}  "
                 f"P={cond.total_power_W:.3f} W  sinks={cond.sink_state}")
        r = run_one_condition(cfg, cond, cap=cap, volume_mode=volume_mode)
        r["condition_hash"] = condition_hash(cfg, cond)
        results[cond.id] = {kk: vv for kk, vv in r.items() if kk != "designs"}
        rows.extend(r["rows"])
        for name, f in r["designs"].items():
            np.save(out / f"design_{cond.id}__{name}.npy", np.asarray(f))
    rep = {
        "provenance": DEMO,
        "version": CASEOPT_VERSION,
        "physical_model": M.MODEL_VERSION,
        "split": split or "all", "volume_mode": volume_mode,
        "cap_design": float(cap or cfg.p8.volume_cap_design),
        "grid": {"search_cells": cfg.p8.working_cells,
                 "evaluation_cells": cfg.p8.verify_cells,
                 "lattice_cells": list(cfg.p8.lattice_cells)},
        "objective": cfg.p8.objective,
        "objective_definition": "max(T_working_surface) - T_coolant, "
                                "working surface = die-attach face of the "
                                "ENERGISED dies only",
        "budget": {"simp_iter": cfg.p8.simp_iter, "beso_iter": cfg.p8.beso_iter,
                   "per_iter": cfg.p8.per_iter, "cmaes_evals": cfg.p8.cmaes_evals,
                   "seed": cfg.p8.seed},
        "conditions": results,
        "rows": rows,
        "wall_time_s": perf_counter() - t0,
        "note": ("every row is a real re-solve of the same lattice design on the "
                 "1 mm grid through UnifiedEvaluator; rules are geometric and "
                 "evaluated, never searched. DEMO / NOT OFFICIAL."),
    }
    write_json(out / "v4_caseopt.json", rep)
    return rep
