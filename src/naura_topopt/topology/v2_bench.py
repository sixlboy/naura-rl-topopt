"""Phase-6 task 5: re-run every method on the corrected model v2.

All methods share

* the SAME geometry and grid (61x43 by default),
* the SAME objective (``simp.objective`` = ``mean`` = mean chip-face
  temperature, i.e. excess temperature / thermal resistance),
* the SAME volume cap (design-domain fill <= ``simp.volume_fraction``),
* the SAME unified evaluator (real PDE re-solve, fixed p_eval) and
* the SAME discrete budget (``n_iter`` x ``per_iter`` moves).

Methods
-------
Original          fixed regions solid, design domain EMPTY ("no spreader")
Uniform (grey)    uniform design fill at the cap, evaluated CONTINUOUSLY
                  (a density-based reference, NOT a manufacturable solid)
VolMatched-Random reproducible random 0/1 layout at the best design's volume
Fins-4            heuristic: four straight 1-cell fins chip -> cold plate
SIMP-MMA          density optimisation + volume-preserving hard cut
BESO(from SIMP)   paired exchange started from the SIMP binary (shows the
                  binary-structure loss: a grey optimiser result is NOT solid)
BESO(from Fins)   paired exchange started from a connected fin layout
MultiStart        uniform-budget discrete search from four different starts

The table carries initial->best deltas per start, so the improvement is
attributed to the START or to the SEARCH, never conflated.

Finally every final design is re-evaluated on a 2x finer grid (61x43 ->
121x85, exact node nesting) to check that the ranking survives refinement.
DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry
from ..geometry.demo_2d_v2 import build_geometry_v2
from ..physics.evaluation import UnifiedEvaluator
from ..physics.heat import HeatSolver
from ..physics.mechanics import ThermoElasticSolver
from ..physics.metrics import objective_from_metrics
from ..runtime import get_logger, write_json
from .baseline import volume_matched_field
from .beso import BidirectionalDiscreteSearch
from .binary_study import binarize, volume_preserving_threshold
from .solid_search import SolidSearch, original_candidate, random_feasible_candidate

BENCH_VERSION = "phase6_v2_bench_v2"


# ---------------------------------------------------------------------------
def make_case(cfg: RunConfig, nx: int | None = None, ny: int | None = None
              ) -> tuple[DemoGeometry, HeatSolver]:
    gcfg = cfg.geometry.model_copy(update={"nx": nx or cfg.geometry.nx,
                                           "ny": ny or cfg.geometry.ny})
    geom = build_geometry_v2(gcfg, cfg.phase6.source_rect, cfg.phase6.design_x,
                             cfg.phase6.cold_band)
    solver = HeatSolver(geom, cfg.physics)
    return geom, solver


def full_volume_cap(cfg: RunConfig, geom: DemoGeometry) -> float:
    """Convert the design-domain cap into the full-field volume the evaluator uses."""
    n = geom.n_nodes
    return float((geom.fixed_solid.sum()
                  + float(cfg.simp.volume_fraction) * geom.design.sum()) / n)


def uniform_candidate(cfg: RunConfig, geom: DemoGeometry) -> np.ndarray:
    f = np.zeros(geom.n_nodes, dtype=float)
    f[geom.fixed_solid] = 1.0
    f[geom.design] = float(cfg.simp.volume_fraction)
    return f


def fin_candidate(geom: DemoGeometry, n_fins: int = 4, half_width: int = 0
                  ) -> np.ndarray:
    """Heuristic: n vertical fins from the chip face to the cold plate."""
    f = np.zeros(geom.n_nodes, dtype=float)
    f[geom.fixed_solid] = 1.0
    ix = np.arange(geom.n_nodes) % geom.nx
    x0, x1 = geom.source_rect[0], geom.source_rect[1]
    for x in np.linspace(x0, x1, n_fins):
        j = int(round(x / ((geom.xs[-1] - geom.xs[0]) / (geom.nx - 1))))
        f[geom.design & (np.abs(ix - j) <= half_width)] = 1.0
    return f


def fit_fins(geom: DemoGeometry, cap_design: float, n_max: int = 4
             ) -> np.ndarray:
    """Largest fin family that fits inside the design-domain cap."""
    for n in range(n_max, 0, -1):
        f = fin_candidate(geom, n_fins=n, half_width=0)
        if design_volume(geom, f) <= cap_design + 1e-9:
            return f
    return trim_to_cap(geom, fin_candidate(geom, 1, 0), cap_design + 0.0)


def design_volume(geom: DemoGeometry, f: np.ndarray) -> float:
    return float(np.mean(np.asarray(f)[geom.design]))


def trim_to_cap(geom: DemoGeometry, f: np.ndarray, cap_full: float,
                seed: int = 0) -> np.ndarray:
    """Remove design material until the FULL-FIELD mean is inside the cap.

    Only used to make a starting point admissible (a hard-thresholded SIMP field
    can overshoot the cap by one node because of rounding).  The removal order is
    deterministic and is recorded in the report.
    """
    out = np.asarray(f, dtype=float).copy()
    solid = geom.design & (out >= 0.5)
    if float(np.mean(out)) <= cap_full + 1e-12:
        return out
    n_remove = int(np.ceil((float(np.mean(out)) - cap_full) * geom.n_nodes - 1e-9))
    cand = np.flatnonzero(solid)
    rng = np.random.default_rng(int(seed))
    pick = rng.choice(cand, size=min(n_remove, cand.size), replace=False)
    out[pick] = 0.0
    return out


def _metrics_of(solver: HeatSolver, f: np.ndarray, kind: str) -> float:
    return objective_from_metrics(solver.metrics(solver.solve(f, 3.0)), kind)


def upsample_binary(geom_coarse: DemoGeometry, geom_fine: DemoGeometry,
                    f: np.ndarray) -> np.ndarray:
    """Exact node-nested upsampling of a binary field (nearest lattice node)."""
    if (geom_fine.nx - 1) % (geom_coarse.nx - 1) or \
            (geom_fine.ny - 1) % (geom_coarse.ny - 1):
        raise ValueError("fine grid must be an integer refinement of the coarse grid")
    sx = (geom_fine.nx - 1) // (geom_coarse.nx - 1)
    sy = (geom_fine.ny - 1) // (geom_coarse.ny - 1)
    ix = np.arange(geom_fine.n_nodes) % geom_fine.nx
    iy = np.arange(geom_fine.n_nodes) // geom_fine.nx
    ci = np.minimum(ix // sx, geom_coarse.nx - 1)
    cj = np.minimum(iy // sy, geom_coarse.ny - 1)
    out = np.asarray(f).reshape(geom_coarse.ny, geom_coarse.nx)[cj, ci].astype(float)
    out[geom_fine.fixed_solid] = 1.0
    out[geom_fine.fixed_void] = 0.0
    return out


# ---------------------------------------------------------------------------
def run_v2_benchmark(cfg: RunConfig, outdir: str | Path,
                     grid: tuple[int, int] | None = None,
                     refine: bool = True) -> dict[str, Any]:
    log = get_logger()
    t0 = perf_counter()
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    nx, ny = grid or (cfg.geometry.nx, cfg.geometry.ny)
    geom, solver = make_case(cfg, nx, ny)
    cap_full = full_volume_cap(cfg, geom)
    mech = ThermoElasticSolver(geom, cfg.physics)
    ev = UnifiedEvaluator(cfg, geom, solver, mech=mech,
                          backend_name="fast_fv_python")
    ev.volume_max = cap_full
    ev.model_version = "heat_fv_v2_area_weighted+thermoelastic_cst_v1"

    designs: dict[str, np.ndarray] = {}
    states: dict[str, str] = {}
    meta: dict[str, dict[str, Any]] = {}
    pde: dict[str, int] = {}

    # 1. Original: no spreader at all --------------------------------------
    designs["Original"] = original_candidate(cfg, geom)
    states["Original"] = "binary"
    meta["Original"] = {"role": "reference: design domain empty"}

    # 2. Uniform grey fill at the cap (NOT manufacturable) -----------------
    designs["Uniform-Grey"] = uniform_candidate(cfg, geom)
    states["Uniform-Grey"] = "continuous"
    meta["Uniform-Grey"] = {"role": "same material, spread evenly, no topology "
                                    "(continuous density, not a solid)"}

    # 3. Fins heuristic ----------------------------------------------------
    fins = fit_fins(geom, float(cfg.simp.volume_fraction), n_max=4)
    designs["Fins-4"] = fins
    states["Fins-4"] = "binary"
    meta["Fins-4"] = {"role": "heuristic reference: 4 straight fins",
                      "design_fill": design_volume(geom, fins)}

    # 4. SIMP-MMA ----------------------------------------------------------
    from .optimizer import SimpMmaOptimizer
    opt = SimpMmaOptimizer(geom, solver, cfg)
    res = opt.run(n_iter=int(cfg.phase6.simp_iter))
    th = volume_preserving_threshold(res.final_density, geom)
    b_simp = binarize(res.final_density, geom, th)
    b_simp_trim = trim_to_cap(geom, b_simp, cap_full, seed=int(cfg.phase6.seed))
    designs["SIMP-MMA"] = b_simp_trim
    states["SIMP-MMA"] = "binary"
    pde["SIMP-MMA"] = len(res.history) * 3
    meta["SIMP-MMA"] = {"role": "density optimisation + volume-preserving cut",
                        "iters": len(res.history),
                        "continuous_objective_K": res.best_objective,
                        "binary_structure_loss": "grey result -> hard cut -> "
                                                 "fragmented solid"}

    # 5. BESO from the SIMP binary (documented collapse) -------------------
    beso_s = BidirectionalDiscreteSearch(cfg, geom, solver).run(
        b_simp_trim, n_iter=int(cfg.phase6.n_iter),
        exchanges_per_iter=int(cfg.phase6.per_iter))
    designs["BESO-from-SIMP"] = beso_s.best_density
    states["BESO-from-SIMP"] = "binary"
    pde["BESO-from-SIMP"] = beso_s.pde_calls
    meta["BESO-from-SIMP"] = {"role": "paired exchange from the SIMP binary",
                              "iters": len(beso_s.history),
                              "exchanges": sum(h.get("exchanges", 0)
                                               for h in beso_s.history)}

    # 6. BESO from a connected fin layout (fair algorithmic test) ---------
    fins2 = fit_fins(geom, max(1.0 / geom.design.sum(),
                               float(cfg.simp.volume_fraction) / 2.0), n_max=2)
    beso_f = BidirectionalDiscreteSearch(cfg, geom, solver).run(
        fins2, n_iter=int(cfg.phase6.n_iter),
        exchanges_per_iter=int(cfg.phase6.per_iter))
    designs["BESO-from-Fins"] = beso_f.best_density
    states["BESO-from-Fins"] = "binary"
    pde["BESO-from-Fins"] = beso_f.pde_calls
    meta["BESO-from-Fins"] = {"role": "paired exchange from a connected fin layout",
                              "iters": len(beso_f.history),
                              "exchanges": sum(h.get("exchanges", 0)
                                               for h in beso_f.history)}

    # 7. Multi-start (SolidSearch compares the FULL-FIELD mean to its cap) -
    cfg_solid = cfg.model_copy(update={"simp": cfg.simp.model_copy(
        update={"volume_fraction": cap_full})})
    starts = {
        "Original": original_candidate(cfg, geom),
        "SIMP-binary": b_simp_trim,
        "Random": random_feasible_candidate(
            cfg_solid, geom, seed=int(cfg.phase6.seed),
            fill_fraction=float(cfg.simp.volume_fraction)),
        "Fins-4": fins,
    }
    starts = {k: trim_to_cap(geom, v, cap_full, seed=int(cfg.phase6.seed))
              for k, v in starts.items()}
    for k, v in starts.items():
        if float(np.mean(v)) > cap_full + 1e-9:
            raise ValueError(f"start {k} exceeds the full-field cap {cap_full:.4f} "
                             f"(mean {float(np.mean(v)):.4f})")
    searcher = SolidSearch(cfg_solid, geom, solver)
    results = {k: searcher.run_from(k, v, n_iter=int(cfg.phase6.n_iter),
                                    per_iter=int(cfg.phase6.per_iter),
                                    volume_mode="cap")
               for k, v in starts.items()}
    pde["MultiStart"] = sum(r.pde_calls for r in results.values())
    feasible_starts = {k: r for k, r in results.items()
                       if float(np.mean(r.best_density)) <= cap_full + 1e-9}
    best_start = min(feasible_starts,
                     key=lambda k: _metrics_of(solver, feasible_starts[k].best_density,
                                               cfg.simp.objective))
    designs["MultiStart"] = feasible_starts[best_start].best_density
    states["MultiStart"] = "binary"
    meta["MultiStart"] = {
        "role": "uniform budget, best of 4 starts",
        "starts": {k: {"initial_K": v.initial_objective_K,
                       "best_K": v.best_objective_K,
                       "design_fill": design_volume(geom, v.best_density),
                       "iterations": v.iterations,
                       "pde_calls": v.pde_calls} for k, v in results.items()},
        "best_start": best_start,
    }

    # 8. Volume-matched random at the best design's volume -----------------
    ref_vf = float(np.mean(designs["MultiStart"]))
    rand = [volume_matched_field(geom, ref_vf, seed=s)
            for s in range(int(cfg.phase6.volume_matched_seeds))]
    scores = [_metrics_of(solver, r, cfg.simp.objective) for r in rand]
    designs["VolMatched-Random"] = rand[int(np.argmin(scores))]
    states["VolMatched-Random"] = "binary"
    pde["VolMatched-Random"] = len(rand)
    meta["VolMatched-Random"] = {
        "role": "random 0/1 at the best design volume",
        "seeds": len(rand), "seed_scores_K": [float(s) for s in scores]}

    # ---- unified evaluation of every final design ------------------------
    rows = []
    for name, f in designs.items():
        f = np.asarray(f, dtype=float)
        if states[name] == "continuous":
            e = ev.evaluate_continuous(f, design_id=name)
        else:
            e = ev.evaluate_binary(f, design_id=name)
        rows.append({
            "method": name,
            "state": states[name],
            "objective_K": float(e.thermal_objective),
            "chip_mean_K": e.temperature_mean,
            "excess_K": (e.temperature_mean - cfg.physics.dirichlet_T
                         if e.temperature_mean is not None else None),
            "std_K": e.temperature_std,
            "max_K": e.temperature_max_K,
            "design_fill": design_volume(geom, f),
            "full_vf": e.volume_fraction,
            "stress_MPa": (e.max_von_mises_stress / 1e6
                           if e.max_von_mises_stress is not None else None),
            "thermal": e.thermal_valid,
            "mechanical": e.mechanical_valid,
            "manufacturing": e.manufacturing_valid,
            "feasible": e.final_feasible,
            "pde_calls": pde.get(name, 0),
            "role": meta.get(name, {}).get("role"),
        })

    ref = next(r for r in rows if r["method"] == "Original")
    for r in rows:
        r["improvement_vs_original_K"] = (ref["objective_K"] - r["objective_K"])
        r["improvement_pct"] = (100.0 * r["improvement_vs_original_K"]
                                / ref["objective_K"] if ref["objective_K"] else None)

    scored = [r for r in rows if r["state"] == "binary"
              and r["method"] not in {"Original"}]
    best = min(scored, key=lambda r: r["objective_K"])

    # ---- grid refinement check ------------------------------------------
    refinement: list[dict[str, Any]] = []
    order_coarse = order_fine = best_by_fine = None
    shift: dict[str, float] = {}
    if refine:
        g2, s2 = make_case(cfg, 2 * nx - 1, 2 * ny - 1)
        ev2 = UnifiedEvaluator(cfg, g2, s2, mech=None)
        ev2.volume_max = full_volume_cap(cfg, g2)
        for name, f in designs.items():
            # A continuous (grey) density field cannot be compared on the fine
            # grid: nearest-node upsampling + the p=3.0 re-solve would threshold
            # it to 0/1 and silently turn it into an empty design.  Report NaN
            # and keep it out of the fine-grid ranking instead of a fake number.
            if states.get(name) == "continuous":
                refinement.append({
                    "method": name,
                    "objective_K_2x": None,
                    "design_fill_2x": None,
                    "full_vf_2x": None,
                    "note": "grey field: not comparable on the refined binary grid",
                })
                continue
            ff = upsample_binary(geom, g2, np.asarray(f, dtype=float))
            e = ev2.evaluate_binary(ff, design_id=f"{name}@2x")
            refinement.append({
                "method": name,
                "objective_K_2x": float(e.thermal_objective),
                "design_fill_2x": float(np.mean(ff[g2.design])),
                "full_vf_2x": e.volume_fraction,
            })
        rmap = {r["method"]: r["objective_K_2x"] for r in refinement
                if r["objective_K_2x"] is not None}
        shift = {r["method"]: float(r["objective_K"] - rmap[r["method"]])
                 for r in rows if r["method"] in rmap}
        order_coarse = [r["method"] for r in sorted(rows, key=lambda r: r["objective_K"])]
        order_fine = sorted(rmap, key=lambda k: rmap[k])
        best_by_fine = order_fine[0]

    report = {
        "provenance": DEMO,
        "bench_version": BENCH_VERSION,
        "physical_model": ("heat_fv_v2_area_weighted + thermoelastic_cst_v1 "
                           "(no convection, top cold plate, area-weighted 0.137 W)"),
        "grid": {"nx": nx, "ny": ny, "nodes": geom.n_nodes},
        "objective": cfg.simp.objective,
        "objective_definition": ("mean temperature of the chip top face; "
                                 "excess = mean - 300 K = R_th * Q"),
        "volume_cap_design": float(cfg.simp.volume_fraction),
        "volume_cap_full_field": cap_full,
        "budget": {"n_iter": cfg.phase6.n_iter, "per_iter": cfg.phase6.per_iter,
                   "simp_iter": cfg.phase6.simp_iter, "seed": cfg.phase6.seed},
        "rows": rows,
        "best_binary_method": best["method"],
        "best_binary_objective_K": best["objective_K"],
        "best_design_fill": best["design_fill"],
        "grid_refinement": {
            "fine_grid": {"nx": 2 * nx - 1, "ny": 2 * ny - 1} if refine else None,
            "rows": refinement,
            "ranking_coarse": order_coarse,
            "ranking_fine": order_fine,
            "best_by_fine_grid": best_by_fine,
            "delta_K_fine_minus_coarse": shift,
        },
        "wall_time_s": perf_counter() - t0,
        "note": ("Every binary row is a real re-solve through UnifiedEvaluator "
                 "at p_eval=%s; the grey row is labelled 'continuous'. "
                 "DEMO / NOT OFFICIAL." % float(cfg.simp.p_k)),
    }
    write_json(out / "v2_benchmark.json", report)
    for name, f in designs.items():
        np.save(out / f"design_{name}.npy", np.asarray(f))
    log.info("[v2-bench] " + ", ".join(f"{r['method']}={r['objective_K']:.2f}K"
                                       for r in rows))
    return report
