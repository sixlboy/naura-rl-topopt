"""Phase-7 task 5/6: strong baselines and layout-gain decomposition on model v3.

One physical chain
------------------
Every method below produces a **lattice design** (31 x 21 nodes on the 4 mm
lattice) and is then re-evaluated by ``UnifiedEvaluator`` on the same working
grid at the same ``p_eval``.  No method is allowed to report its own objective.
The only solver is ``HeatSolver`` (model v3), so there is no second physical
calculation chain to drift out of sync.

Method classes
--------------
reference     Original (design domain void), Full-Solid (violates the cap)
heuristic     rule-based layouts built by ``topology/heuristics_v3.py``
                (straight trace, N traces/fins, slab, stepped slab, branch)
continuous    SIMP-MMA, Robust-SIMP (three projection thresholds)
discrete      BESO from the best heuristic, multi-start BESO
low-dim       CMA-ES on the same 24-D RBF basis that SAC would control
control       volume-matched random 0/1

The comparison is deliberately hostile to the optimisers: the heuristic family
is the *best of 10 documented rules*, chosen after evaluation, so a complex
method must beat the good hand-made answer, not a random field.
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
from ..physics.model_v3 import (MODEL_VERSION, V3Case, design_fill_lattice,
                                lattice_case, make_case, empty_design,
                                volume_cap_full)
from ..runtime import get_logger, write_json
from .heuristics_v3 import (design_mask_grid, design_size, fill,
                            heuristic_family, trim)
from .baseline import volume_matched_field

BENCH_VERSION = "phase7_v3_bench_v1"


# ---------------------------------------------------------------------------
def _cap_full(cfg: RunConfig, case: V3Case, cap: float) -> float:
    return float((case.geom.fixed_solid.sum()
                  + cap * case.geom.design.sum()) / case.geom.n_nodes)


def match_volume(cfg: RunConfig, f: np.ndarray, cap: float) -> np.ndarray:
    """Force the design-domain fill to exactly ``cap`` (class-A experiment)."""
    lat = lattice_case(cfg)
    out = np.asarray(f, dtype=float).copy()
    dm = lat.geom.design
    n = int(dm.sum())
    target = cap * n
    cur = float(out[dm].sum())
    if abs(cur - target) < 1e-9:
        return out
    if cur > target:                      # remove: farthest from sink first
        return trim(cfg, out, cap)
    # add: nearest-to-die void nodes first (deterministic rule)
    ii, jj = np.meshgrid(np.arange(lat.geom.nx), np.arange(lat.geom.ny),
                         indexing="xy")
    p = cfg.p7
    src_i = np.concatenate([np.arange(p.source1_i[0], p.source1_i[1] + 1),
                            np.arange(p.source2_i[0], p.source2_i[1] + 1)])
    d_src = np.min(np.abs(ii.ravel()[:, None] - src_i[None, :]), axis=1)
    cand = np.flatnonzero(dm & (out < 0.5))
    order = cand[np.argsort(d_src[cand])]
    n_add = int(round(target - cur))
    out[order[:n_add]] = 1.0
    return out


def _fit(cfg: RunConfig, f: np.ndarray, cap: float, mode: str) -> np.ndarray:
    """Enforce the experiment class.

    ``cap``   -> class B: at most ``cap`` (the layout may use less material).
    ``fixed`` -> class A: exactly ``cap`` for EVERY method, so a comparison is
                 purely about layout, never about how much material was used.
    """
    if mode == "fixed":
        return match_volume(cfg, f, cap)
    return trim(cfg, f, cap) if fill(cfg, f) > cap else np.asarray(f, dtype=float)


def _binarize(cfg: RunConfig, rho: np.ndarray, target_fill: float | None = None
              ) -> np.ndarray:
    from .binary_study import binarize, volume_preserving_threshold
    lat = lattice_case(cfg)
    th = volume_preserving_threshold(np.asarray(rho, dtype=float), lat.geom,
                                     target=target_fill)
    b = binarize(rho, lat.geom, th)
    return b


def _rbf_basis(cfg: RunConfig):
    from ..rl.basis import RBFField
    lat = lattice_case(cfg)
    return lat, RBFField(lat.geom, cfg.rl.n_basis, kind=cfg.rl.basis_kind)


def cma_es_lattice(cfg: RunConfig, case: V3Case, max_evals: int,
                   seed: int = 0) -> tuple[np.ndarray, float, int]:
    """CMA-ES on the 24-D RBF material field (the SAC action space).

    Identical parameterisation to ``rl/basis.py`` so this is a fair upper bound
    on what a policy with that action space could reach, *without* any training.
    Returns (best lattice design, best J, pde calls).
    """
    lat, basis = _rbf_basis(cfg)
    rng = np.random.default_rng(int(seed))
    d = int(cfg.rl.n_basis)
    mean = np.zeros(d)
    sigma = 0.8
    pop = max(4, 4 + int(3 * np.log(d)))
    best_J, best_z = float("inf"), mean.copy()
    evals = 0
    lam = 0
    while evals < max_evals:
        xs = [mean + sigma * rng.normal(size=d) for _ in range(pop)]
        scored = []
        for z in xs:
            field = basis.field(z, cfg.p7.volume_cap_design)
            f = _binarize(cfg, field)
            J = case.objective(f)
            scored.append((J, z))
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
        lam += 1
    return _binarize(cfg, basis.field(best_z, cfg.p7.volume_cap_design)), float(best_J), evals


# ---------------------------------------------------------------------------
def run_v3_benchmark(cfg: RunConfig, outdir: str | Path,
                     cap: float | None = None,
                     power_ratio: float = 1.0,
                     power_scale: float = 1.0,
                     refine: bool = True,
                     volume_mode: str = "cap") -> dict[str, Any]:
    log = get_logger()
    t0 = perf_counter()
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    cap = float(cfg.p7.volume_cap_design if cap is None else cap)
    lat = lattice_case(cfg, power_ratio, power_scale)
    # The optimisers/search see the 2 mm grid; the final table is re-solved on
    # the 1 mm grid.  All designs live on the 4 mm lattice, so every grid is an
    # exact refinement of the same physical geometry.
    case = make_case(cfg, cfg.p7.working_cells, power_ratio, power_scale)
    case_eval = make_case(cfg, cfg.p7.verify_cells, power_ratio, power_scale)
    budget = cap * design_size(cfg)
    log.info(f"[v3-bench] cap={cap:.3f} ({budget:.0f} design nodes) grid="
             f"{case.geom.nx}x{case.geom.ny} objective={cfg.simp.objective}")

    designs: dict[str, np.ndarray] = {}
    kind: dict[str, str] = {}
    meta: dict[str, dict[str, Any]] = {}
    pde: dict[str, int] = {}

    # ---- heuristics (built first: they define the bar to beat) ----------
    fam = heuristic_family(cfg, cap)
    for name, f in fam.items():
        # in class A every rule-generated layout is padded/trimmed to the exact
        # budget as well, otherwise "heuristic wins because it saved material"
        # would be mistaken for "heuristic has a better shape"
        designs[name] = (f if name.startswith("H11")
                         else _fit(cfg, f, cap, volume_mode))
        kind[name] = "reference" if name.startswith("H11") else "heuristic"
        pde[name] = 0
    heur = {k: v for k, v in fam.items() if not k.startswith("H11")}
    # Two different "best heuristic" notions, both reported:
    #  * search-grid best: what an optimiser knows while it is searching (used to
    #    warm-start BESO),
    #  * evaluation-grid best: the honest bar for layout_gain.  Heuristics are
    #    rule-generated (0 PDE), so re-scoring them on the final grid is free and
    #    is the only fair way to compare them with the optimisers' final designs.
    best_h_search_name = min(heur, key=lambda k: case.objective(heur[k]))
    best_h_search = heur[best_h_search_name]
    J_best_h_search = float(case.objective(best_h_search))
    heur_eval = {k: float(case_eval.objective(f)) for k, f in heur.items()}
    best_h_name = min(heur_eval, key=lambda k: heur_eval[k])
    best_h = heur[best_h_name]
    J_best_h = float(heur_eval[best_h_name])
    rank_search = sorted(heur, key=lambda k: case.objective(heur[k]))
    rank_eval = sorted(heur, key=lambda k: heur_eval[k])
    log.info(f"[v3-bench] best heuristic search-grid={best_h_search_name} "
             f"({J_best_h_search:.3f} K) eval-grid={best_h_name} ({J_best_h:.3f} K)")

    # ---- SIMP-MMA ------------------------------------------------------
    from .optimizer import SimpMmaOptimizer
    simp = SimpMmaOptimizer(lat.geom, lat.solver, cfg)
    r_simp = simp.run(n_iter=int(cfg.p7.simp_iter))
    b_simp = _binarize(cfg, r_simp.final_density)
    designs["SIMP-MMA"] = _fit(cfg, b_simp, cap, volume_mode)
    kind["SIMP-MMA"] = "continuous"
    pde["SIMP-MMA"] = len(r_simp.history)
    meta["SIMP-MMA"] = {"iters": len(r_simp.history),
                        "continuous_objective_K": float(r_simp.best_objective),
                        "binary_objective_K": float(case.objective(b_simp)),
                        "binary_structure_loss_K":
                            float(case.objective(b_simp) - r_simp.best_objective)}

    # ---- Robust SIMP (three projection thresholds) ---------------------
    try:
        from .robust import RobustSimpOptimizer
        rob = RobustSimpOptimizer(cfg, lat.geom, lat.solver)
        r_rob = rob.run(n_iter=int(cfg.p7.simp_iter))
        f_rob = (r_rob.final_binary if r_rob.final_binary is not None
                 else _binarize(cfg, r_rob.best_x))
        designs["Robust-SIMP"] = _fit(cfg, f_rob, cap, volume_mode)
        kind["Robust-SIMP"] = "continuous"
        pde["Robust-SIMP"] = len(r_rob.history)
        meta["Robust-SIMP"] = {"thresholds": r_rob.thresholds,
                              "iters": len(r_rob.history)}
    except Exception as exc:                          # noqa: BLE001
        log.warning(f"[v3-bench] robust SIMP failed: {exc}")
        meta["Robust-SIMP"] = {"error": str(exc)}

    # ---- BESO from the best heuristic ---------------------------------
    from .beso import BidirectionalDiscreteSearch
    cap_full = _cap_full(cfg, case, cap)
    cfg_cap = cfg.model_copy(update={"simp": cfg.simp.model_copy(
        update={"volume_fraction": cap_full})})
    t_b = time.perf_counter()
    r_beso = BidirectionalDiscreteSearch(cfg_cap, lat.geom, lat.solver,
                                    safe_removal=True).run(
        best_h_search, n_iter=int(cfg.p7.beso_iter),
        exchanges_per_iter=int(cfg.p7.per_iter))
    designs["BESO"] = r_beso.best_density
    kind["BESO"] = "discrete"
    pde["BESO"] = r_beso.pde_calls
    meta["BESO"] = {"start": best_h_search_name,
                    "initial_K": float(case.objective(best_h_search)),
                    "best_K": float(case.objective(r_beso.best_density)),
                    "exchanges": sum(h.get("exchanges", 0) for h in r_beso.history),
                    "wall_time_s": time.perf_counter() - t_b}

    # ---- multi-start BESO --------------------------------------------
    starts = {best_h_search_name: best_h_search,
              "SIMP-binary": designs.get("SIMP-MMA", best_h),
              "Random": volume_matched_field(lat.geom, float(np.mean(best_h)),
                                             seed=int(cfg.p7.seed))}
    ms_rows: dict[str, dict[str, Any]] = {}
    best_ms = best_h_search
    best_ms_J = float(case.objective(best_h_search))
    best_ms_name = best_h_search_name
    for nm, f0 in starts.items():
        f0 = _fit(cfg, f0, cap, volume_mode)
        r = BidirectionalDiscreteSearch(cfg_cap, lat.geom, lat.solver,
                                    safe_removal=True).run(
            f0, n_iter=int(cfg.p7.beso_iter), exchanges_per_iter=int(cfg.p7.per_iter))
        J = float(case.objective(r.best_density))
        ms_rows[nm] = {"initial_K": float(case.objective(f0)), "best_K": J,
                       "pde_calls": r.pde_calls,
                       "design_fill": fill(cfg, r.best_density)}
        pde["BESO"] = pde.get("BESO", 0) + r.pde_calls
        if J < best_ms_J:
            best_ms, best_ms_J, best_ms_name = r.best_density, J, nm
    designs["MultiStart-BESO"] = best_ms
    kind["MultiStart-BESO"] = "discrete"
    pde["MultiStart-BESO"] = sum(v["pde_calls"] for v in ms_rows.values())
    meta["MultiStart-BESO"] = {"starts": ms_rows, "best_start": best_ms_name}

    # ---- CMA-ES on the SAC action space ------------------------------
    t_c = time.perf_counter()
    f_cma, J_cma, n_cma = cma_es_lattice(cfg, lat, int(cfg.p7.cmaes_evals),
                                         int(cfg.p7.seed))
    designs["CMA-ES-RBF"] = f_cma
    kind["CMA-ES-RBF"] = "low-dim"
    pde["CMA-ES-RBF"] = n_cma
    meta["CMA-ES-RBF"] = {"evals": n_cma, "best_during_search_K": J_cma,
                          "n_basis": int(cfg.rl.n_basis),
                          "wall_time_s": time.perf_counter() - t_c,
                          "note": "same 24-D RBF field SAC would control; "
                                  "no training"}

    # ---- volume-matched random control -------------------------------
    ref_v = float(np.mean(designs["MultiStart-BESO"]))
    seeds = [int(cfg.p7.seed) + k for k in range(3)]
    cands = [volume_matched_field(lat.geom, ref_v, seed=s) for s in seeds]
    sc = [float(case.objective(c)) for c in cands]
    designs["VolMatched-Random"] = cands[int(np.argmin(sc))]
    kind["VolMatched-Random"] = "control"
    pde["VolMatched-Random"] = len(cands)
    meta["VolMatched-Random"] = {"seeds": seeds, "scores_K": sc}

    # ---- unified evaluation at the working grid ---------------------
    rows: list[dict[str, Any]] = []
    for name, f in designs.items():
        e = case_eval.evaluate(f, state="binary", with_balance=True)
        rows.append({"method": name, "class": kind[name],
                     "objective_K": e["objective_K"],
                     "hotspot_rise_K": e["hotspot_rise_K"],
                     "mean_K": e["temperature_mean_K"],
                     "std_K": e["temperature_std_K"],
                     "R_th_max_K_W": e["thermal_resistance_max_K_W"],
                     "R_th_mean_K_W": e["thermal_resistance_mean_K_W"],
                     "design_fill": e["design_fill"],
                     "full_vf": e["full_vf"],
                     "stress_MPa": e["stress_MPa"],
                     "displacement_um": e["displacement_um"],
                     "thermal": e["thermal"], "mechanical": e["mechanical"],
                     "manufacturing": e["manufacturing"],
                     "feasible": e["feasible"],
                     "energy_balance_rel_error": e["energy_balance_rel_error"],
                     "pde_calls": pde.get(name, 0)})
    ref = next(r for r in rows if r["method"] == "H0-original")
    # all gains are computed from the SAME evaluation grid (never mixing the
    # 2 mm search value with the 1 mm table)
    J_best_h_eval = rows_by_method(rows, best_h_name)
    for r in rows:
        r["gain_vs_original_K"] = ref["objective_K"] - r["objective_K"]
        r["gain_vs_best_heuristic_K"] = J_best_h_eval - r["objective_K"]
    scored = [r for r in rows if r["class"] in ("continuous", "discrete", "low-dim")]
    best_opt = min(scored, key=lambda r: r["objective_K"])
    layout_gain = float(J_best_h_eval - best_opt["objective_K"])
    opt_spread = float(max(r["objective_K"] for r in scored)
                       - min(r["objective_K"] for r in scored))

    # ---- grid refinement of every finalist --------------------------
    refinement: dict[str, Any] = {}
    if refine:
        rel: dict[int, dict[str, Any]] = {}
        for cells in (30, 60, 240):
            c2 = make_case(cfg, cells, power_ratio, power_scale)
            rel[cells] = {}
            for name, f in designs.items():
                met = c2.metrics(f)
                rel[cells][name] = {"objective_K": met["hotspot_rise_K"],
                                    "balance": met["balance"]}
        refinement = {
            "grids": {c: {"nx": c + 1,
                          "ny": cfg.p7.lattice_cells[1] * (c // cfg.p7.lattice_cells[0]) + 1}
                      for c in rel},
            "per_method": {str(c): v for c, v in rel.items()},
            "drift_K_0p5mm_minus_1mm": {n: rel[240][n]["objective_K"]
                                        - rows_by_method(rows, n) for n in designs},
            "drift_K_2mm_minus_1mm": {n: rel[60][n]["objective_K"]
                                      - rows_by_method(rows, n) for n in designs},
            "drift_K_4mm_minus_1mm": {n: rel[30][n]["objective_K"]
                                      - rows_by_method(rows, n) for n in designs},
        }

    report = {
        "provenance": DEMO,
        "bench_version": BENCH_VERSION,
        "physical_model": MODEL_VERSION,
        "condition": {"power_ratio_die2_over_die1": power_ratio,
                      "power_scale": power_scale,
                      "power_total_W": lat.geom.meta.get("power_total_W"),
                      "die_flux_W_cm2": lat.geom.meta.get("die_flux_W_cm2")},
        "grid": {"search": {"cells": cfg.p7.working_cells,
                            "nx": case.geom.nx, "ny": case.geom.ny},
                 "evaluation": {"cells": cfg.p7.verify_cells,
                                "nx": case_eval.geom.nx, "ny": case_eval.geom.ny},
                 "lattice": {"cells": cfg.p7.lattice_cells,
                             "nx": lat.geom.nx, "ny": lat.geom.ny}},
        "objective": cfg.simp.objective,
        "objective_definition": ("max(T_working_surface) - T_cold, working "
                                 "surface = die-attach interface of both dies"),
        "volume": {"cap_design": cap, "budget_nodes": budget,
                   "design_nodes": int(lat.geom.design.sum()),
                   "cap_full_field": cap_full, "mode": volume_mode},
        "budget": {"simp_iter": int(cfg.p7.simp_iter),
                   "beso_iter": int(cfg.p7.beso_iter),
                   "per_iter": int(cfg.p7.per_iter),
                   "cmaes_evals": int(cfg.p7.cmaes_evals),
                   "seed": int(cfg.p7.seed)},
        "best_heuristic": {"name": best_h_name, "objective_K": J_best_h_eval,
                           "design_fill": fill(cfg, best_h),
                           "selection_grid": "evaluation",
                           "search_grid_best": {
                               "name": best_h_search_name,
                               "objective_K_search_grid": J_best_h_search,
                               "objective_K_evaluation_grid": heur_eval[best_h_search_name]},
                           "heuristic_reordering": {
                               "search_grid_ranking": rank_search,
                               "evaluation_grid_ranking": rank_eval,
                               "rank_changed":
                                   sum(1 for a, b in zip(rank_search, rank_eval) if a != b),
                               "note": ("a rule-generated layout that wins on the coarse "
                                        "grid does not necessarily win on the fine grid; "
                                        "the bar is taken on the evaluation grid so the "
                                        "comparison cannot be flattered by grid choice")},
                           "evaluated_on_eval_grid_K": heur_eval},
        "best_optimiser": {"name": best_opt["method"],
                           "objective_K": best_opt["objective_K"],
                           "design_fill": best_opt["design_fill"],
                           "pde_calls": best_opt["pde_calls"]},
        "layout_gain_K": layout_gain,
        "optimiser_spread_K": opt_spread,
        "rows": rows,
        "method_meta": meta,
        "grid_refinement": refinement,
        "wall_time_s": perf_counter() - t0,
        "note": ("Every row is a real re-solve of the same lattice design on the "
                 "same grid through UnifiedEvaluator; heuristics are rule-based "
                 "and evaluated, never searched. DEMO / NOT OFFICIAL."),
    }
    write_json(out / "v3_benchmark.json", report)
    for name, f in designs.items():
        np.save(out / f"design_{name}.npy", np.asarray(f))
    log.info("[v3-bench] " + ", ".join(f"{r['method']}={r['objective_K']:.2f}K"
                                       for r in sorted(rows, key=lambda r: r["objective_K"])))
    return report


def rows_by_method(rows: list[dict[str, Any]], name: str) -> float:
    for r in rows:
        if r["method"] == name:
            return float(r["objective_K"])
    return float("nan")


# ---------------------------------------------------------------------------
def run_v3_volume_sweep(cfg: RunConfig, outdir: str | Path,
                        caps: tuple[float, ...] | None = None
                        ) -> dict[str, Any]:
    """Material-volume vs performance at the *best* layout found so far.

    Answers "how much of the gain is just more material" (phase-7 task 6).
    """
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    caps = tuple(caps or cfg.p7.volume_caps)
    lat = lattice_case(cfg)
    case = make_case(cfg, cfg.p7.working_cells)
    rows = []
    for c in caps:
        fam = {k: v for k, v in heuristic_family(cfg, c).items()
               if not k.startswith("H11")}
        nm = min(fam, key=lambda k: case.objective(fam[k]))
        f = fam[nm]
        e = case.evaluate(f, with_balance=False)
        rows.append({"cap_design": float(c), "best_heuristic": nm,
                     "objective_K": e["objective_K"],
                     "R_th_max_K_W": e["thermal_resistance_max_K_W"],
                     "design_fill": e["design_fill"],
                     "full_vf": e["full_vf"]})
    # full-solid reference
    f_full = lat.geom.fixed_solid.copy().astype(float)
    f_full[lat.geom.design] = 1.0
    e_full = case.evaluate(f_full)
    f_empty = empty_design(cfg)
    e_empty = case.evaluate(f_empty)
    rep = {"provenance": DEMO, "rows": rows,
           "full_solid": {"objective_K": e_full["objective_K"],
                          "full_vf": e_full["full_vf"]},
           "empty": {"objective_K": e_empty["objective_K"],
                     "full_vf": e_empty["full_vf"]}}
    write_json(out / "v3_volume_sweep.json", rep)
    return rep
