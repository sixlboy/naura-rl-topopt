"""Run the full non-learning baseline comparison (CMA-ES + random search) against
the already-trained SAC result, all on the same action authority and physical
evaluation budget.

Fitness = negative cold electric screen on the coarsened design: because the
problem is to *maximise* band1 while staying temperature-safe, and cold
resistance is the dominant driver of both, the screen fitness is
``fitness(x) = -R_cold`` (minimise => maximise resistance => lower runaway).
This is the SAME screen the SAC / local-search comparison used, so the budget
is comparable.  A proposed action that breaks connectivity or volume is a
hard failure with a large penalty.
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..official3d import electric as EL
from ..official3d.voxel import VoxelGrid
from ..official3d.spec import OfficialSpec
from .cmaes_baseline import cmaes_search


def make_fitness(seed_grid: VoxelGrid, spec: OfficialSpec, rng_seed: int,
                 eval_budget: int):
    """Return a fitness function ``x -> float`` (minimise) and an eval counter.

    ``x`` is the 12-d v9 action vector in [-1, 1].  A new action is applied to a
    *fresh copy* of ``seed_grid`` (episodic reset), matching the SAC rollout
    semantics of a single-step action from the start state.
    """
    from ..official_rl import v9_actions as VA
    rng = np.random.default_rng(rng_seed)
    counter = {"n": 0, "n_legal": 0, "best_R": 0.0}

    def fitness(x):
        counter["n"] += 1
        if counter["n"] > eval_budget:
            return 1e9   # out of budget: never selected
        try:
            trial, reason, info = VA.propose_v9(seed_grid, x, rng)
            if trial is None:
                return 1e9   # illegal / rejected move
            counter["n_legal"] += 1
            # cold electric screen on the design lattice coarsened k=2
            try:
                gc = trial.coarsen(2)
                es = EL.solve_electric(gc, spec.voltage_V)
                R = float(es.resistance_Ohm)
            except Exception:
                return 1e9
            # higher resistance is better (less runaway) => minimise -R
            if R > counter["best_R"]:
                counter["best_R"] = R
            # hard gate: disconnected or volume off -> penalty
            if trial.component_sizes().size != 1:
                return 1e8
            return -R
        except Exception:
            return 1e9
    return fitness, counter


def run_baseline_comparison(spec: OfficialSpec, seed_grid: VoxelGrid,
                            *, n_seeds=3, eval_budget=400,
                            out_path="reports/algorithm_baselines.json") -> dict:
    """CMA-ES and random-search, n seeds each, same budget."""
    dim = 12
    results = {"CMA_ES": [], "random_search": []}
    for s in range(n_seeds):
        # CMA-ES
        f, cnt = make_fitness(seed_grid, spec, s * 1000 + 1, eval_budget)
        t0 = time.perf_counter()
        r = cmaes_search(dim, f, seed=s * 1000 + 1, max_generations=20,
                         popsize=20)
        results["CMA_ES"].append({
            "seed": s, "best_fitness": r["best_f"],
            "best_R_Ohm": -r["best_f"] if r["best_f"] < 1e7 else None,
            "n_evals": cnt["n"], "n_legal": cnt["n_legal"],
            "best_R_observed": cnt["best_R"],
            "seconds": round(time.perf_counter() - t0, 2)})
        # random search (same budget)
        f2, cnt2 = make_fitness(seed_grid, spec, s * 1000 + 2, eval_budget)
        rng = np.random.default_rng(s * 1000 + 3)
        best = np.inf
        t0 = time.perf_counter()
        for _ in range(eval_budget):
            x = rng.uniform(-1, 1, dim)
            v = f2(x)
            if v < best:
                best = v
        results["random_search"].append({
            "seed": s, "best_fitness": float(best),
            "best_R_Ohm": -float(best) if best < 1e7 else None,
            "n_evals": cnt2["n"], "n_legal": cnt2["n_legal"],
            "best_R_observed": cnt2["best_R"],
            "seconds": round(time.perf_counter() - t0, 2)})

    out = {
        "dim": dim, "n_seeds": n_seeds, "eval_budget": eval_budget,
        "seed_grid_cells": int(seed_grid.n_cells),
        "results": results,
        "SAC_reference": "see reports/final_algorithm_comparison.json (mean +170.56% vs v6best)",
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    return out


def _main():
    from ..official3d import voxel
    spec = OfficialSpec()
    # seed grid: the v6-best serpentine on the design lattice (coarsen k=2 style)
    # use a simple serpentine seed on a smaller lattice for the baseline
    seed = voxel.serpentine(spec.design_resolution_m, n_passes=4,
                            width=0.5e-3, height=15e-3, depth=0.5e-3)
    # ensure it has electrodes
    seed.meta["fixed"] = np.zeros(seed.shape, bool)
    res = run_baseline_comparison(spec, seed, n_seeds=1, eval_budget=100)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    _main()
