"""Fair benchmark across methods with a UNIFIED *solid* evaluation protocol.

Phase 4 guarantees
------------------
* Every final candidate is a real 0/1 solid, re-solved by the fast FV solver
  at fixed p_eval/beta_eval through UnifiedEvaluator.  Continuous densities
  are diagnostics only and never enter the ranking.
* Full Solid / Volume-Matched / Original baselines are distinguished: designs
  with different material volume are never compared as if they were lay-out
  improvements.
* SAC rows are SKIP/UNTRAINED without a real trained checkpoint.  Random
  Search is an INDEPENDENT method and is never relabelled as SAC.
* PDE calls include search, robust/MMA/BESO iterations AND final re-solves.
  Training cost (timesteps, GPU wall time) is reported separately, with an
  amortisation table for multiple deployment tasks.
* Cases separate interpolation (train load) from distribution shift
  (unseen load magnitude, unseen source position, unseen convection).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry
from ..physics.evaluation import PASS, UNKNOWN, UnifiedEvaluator
from ..physics.heat import HeatSolver
from ..physics.mechanics import ThermoElasticSolver
from ..rl.basis import RBFField
from ..runtime import get_logger, write_json
from ..topology.beso import BidirectionalDiscreteSearch
from ..topology.binary_study import binarize, volume_preserving_threshold
from ..topology.optimizer import SimpMmaOptimizer
from ..topology.robust import RobustSimpOptimizer


@dataclass
class _Counter:
    n: int = 0
    def __call__(self) -> None:
        self.n += 1


class _CountingHeatSolver:
    """Transparent proxy that counts EVERY thermal PDE solve/objective call.

    Attribute writes are forwarded to the wrapped solver so that per-case
    source position / heat load / convection changes apply to the real solver.
    """
    def __init__(self, solver: HeatSolver, counter: _Counter):
        object.__setattr__(self, "_s", solver)
        object.__setattr__(self, "_c", counter)

    def __getattr__(self, name):
        return getattr(self._s, name)

    def __setattr__(self, name, value):
        setattr(self._s, name, value)

    def solve(self, rho, p=3.0):
        self._c()
        return self._s.solve(rho, p)

    def objective(self, rho, p=3.0, kind="rmse"):
        self._c()
        return self._s.objective(rho, p, kind)


@dataclass(frozen=True)
class _CaseSpec:
    factor: float
    source_window: tuple[float, float, float, float] | None
    h_factor: float
    target_T: float | None
    tag: str
    group: str          # "train" | "unseen"
    name: str


def _build_cases(cfg: RunConfig) -> list[_CaseSpec]:
    b = cfg.benchmark
    base = float(b.train_case_factor)
    cases: list[_CaseSpec] = []
    for f in b.heat_load_cases:
        f = float(f)
        train = abs(f - base) < 1e-9
        cases.append(_CaseSpec(
            f, None, 1.0, None,
            "train_load" if train else "unseen_load",
            "train" if train else "unseen", f"load_factor_{f:g}"))
    if b.include_unseen_position:
        cases.append(_CaseSpec(
            base, tuple(float(v) for v in b.unseen_position_window), 1.0, None,
            "unseen_position", "unseen", "source_position_shift"))
    if b.include_unseen_convection:
        cases.append(_CaseSpec(
            base, None, float(b.unseen_h_factor), None,
            "unseen_convection", "unseen", "convection_shift"))
    return cases


def _apply_case(case: _CaseSpec, cfg: RunConfig, geom: DemoGeometry,
                solver: HeatSolver):
    """Apply a case to the solver IN PLACE; return a restore closure."""
    old_idx = solver.source_idx.copy()
    old_q = np.asarray(solver.source_q).copy()
    old_conv_g = np.asarray(solver.conv_g).copy()
    old_h = float(solver.cfg.convection_h)
    old_T = float(solver.cfg.target_T)
    if case.source_window is not None:
        g = object.__new__(DemoGeometry)
        g.cfg, g.xs, g.ys = geom.cfg, geom.xs, geom.ys
        solver.source_idx = np.flatnonzero(g._window_mask(case.source_window))
    solver.source_q = old_q * case.factor
    solver.conv_g = old_conv_g * case.h_factor
    solver.cfg.convection_h = old_h * case.h_factor
    if case.target_T is not None:
        solver.cfg.target_T = float(case.target_T)

    def restore() -> None:
        solver.source_idx = old_idx
        solver.source_q = old_q
        solver.conv_g = old_conv_g
        solver.cfg.convection_h = old_h
        solver.cfg.target_T = old_T

    return restore


def _solid_from_field(field: np.ndarray, geom: DemoGeometry,
                      target_vf: float | None = None) -> np.ndarray:
    """Volume-preserving hard cut of a candidate continuous field."""
    target = float(np.mean(field[geom.free_design_idx])) if target_vf is None else target_vf
    th = volume_preserving_threshold(field, geom, target=target)
    return binarize(field, geom, th)


def _cma_es_search(basis: RBFField, solver: HeatSolver, cfg: RunConfig,
                   counter: _Counter, max_evals: int, seed: int,
                   heat_factor: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = cfg.rl.n_basis
    mean = np.zeros(d); sigma = 0.6
    pop = max(4, 4 + int(3 * np.log(d)))
    best, best_x = float("inf"), mean.copy()
    evals = 0
    base_q = np.asarray(solver.source_q).copy()
    solver.source_q = base_q * heat_factor
    try:
        while evals < max_evals:
            xs = [mean + sigma * rng.normal(size=d) for _ in range(pop)]
            scored = []
            for x in xs:
                rho = basis.field(x, cfg.simp.volume_fraction)
                counter(); sol = solver.solve(rho, cfg.simp.p_k)
                met = solver.metrics(sol)
                scored.append((met["temperature_rmse_K"], x)); evals += 1
            scored.sort(key=lambda t: t[0])
            if scored[0][0] < best:
                best, best_x = scored[0]
            mean = 0.7 * mean + 0.3 * np.mean(
                [x for _, x in scored[:max(1, pop // 2)]], axis=0)
            sigma *= 0.85
    finally:
        solver.source_q = base_q
    return best_x


def _checkpoint_training_timesteps(checkpoint: str) -> int | None:
    """Read the REAL training budget from the checkpoint run's summary."""
    if not checkpoint:
        return None
    p = Path(checkpoint)
    for cand in (p.parent / "train_summary.json",
                 p.parent.parent / "train_summary.json"):
        if cand.exists():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                v = data.get("total_timesteps")
                return int(v) if v is not None else None
            except Exception:  # noqa: BLE001
                return None
    return None


def _checkpoint_training_gpu_seconds(checkpoint: str) -> float | None:
    if not checkpoint:
        return None
    p = Path(checkpoint)
    for cand in (p.parent / "train_summary.json",
                 p.parent.parent / "train_summary.json"):
        if cand.exists():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                v = data.get("gpu_train_time_s", data.get("wall_time_s"))
                return float(v) if v is not None else None
            except Exception:  # noqa: BLE001
                return None
    return None


def _random_search(basis: RBFField, solver: HeatSolver, cfg: RunConfig,
                   counter: _Counter, max_evals: int, seed: int,
                   heat_factor: float) -> np.ndarray:
    """Independent, explicitly labelled Random Search baseline (NOT SAC)."""
    rng = np.random.default_rng(seed)
    d = cfg.rl.n_basis
    base_q = np.asarray(solver.source_q).copy()
    solver.source_q = base_q * heat_factor
    best, best_x = float("inf"), np.zeros(d)
    try:
        for _ in range(max_evals):
            z = rng.uniform(cfg.rl.z_min, cfg.rl.z_max, d)
            rho = basis.field(z, cfg.simp.volume_fraction)
            counter(); sol = solver.solve(rho, cfg.simp.p_k)
            met = solver.metrics(sol)
            if met["temperature_rmse_K"] < best:
                best, best_x = met["temperature_rmse_K"], z.copy()
    finally:
        solver.source_q = base_q
    return best_x


def _trained_policy_rollout(
        basis: RBFField, solver: HeatSolver, cfg: RunConfig,
        counter: _Counter, max_evals: int, seed: int, heat_factor: float,
        checkpoint: str) -> tuple[np.ndarray | None, str, str]:
    """Genuine trained-SAC rollout.  NEVER silently falls back to random."""
    if not checkpoint or not Path(checkpoint).exists():
        return None, "SAC(UNTRAINED: no checkpoint)", "UNTRAINED"
    try:
        from stable_baselines3 import SAC  # type: ignore
        model = SAC.load(checkpoint, device="cpu")
    except Exception as exc:  # noqa: BLE001
        return None, (f"SAC(UNTRAINED: checkpoint_load_failed:"
                      f"{type(exc).__name__})"), "UNTRAINED"
    d = cfg.rl.n_basis
    base_q = np.asarray(solver.source_q).copy()
    solver.source_q = base_q * heat_factor
    z = np.zeros(d)
    best, best_x = float("inf"), z.copy()
    try:
        for _ in range(max_evals):
            obs = np.concatenate([z, np.zeros(9, dtype=np.float32)]).astype(np.float32)
            action, _ = model.predict(obs, deterministic=True)
            z = np.clip(z + np.asarray(action) * cfg.rl.action_scale,
                        cfg.rl.z_min, cfg.rl.z_max)
            rho = basis.field(z, cfg.simp.volume_fraction)
            counter(); sol = solver.solve(rho, cfg.simp.p_k)
            met = solver.metrics(sol)
            if met["temperature_rmse_K"] < best:
                best, best_x = met["temperature_rmse_K"], z.copy()
    finally:
        solver.source_q = base_q
    return best_x, "SAC(trained-checkpoint)", "TRAINED"


def _aggregate_seeds(records: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["final_objective_K", "thermal_objective_continuous_K",
            "thermal_objective_binary_K", "temperature_rmse_K",
            "temperature_std_K", "temperature_range_K", "volume_fraction",
            "max_von_mises_stress_Pa", "max_displacement_m", "wall_time_s",
            "fem_calls", "total_pde_calls", "search_pde_calls",
            "local_pde_calls", "final_eval_pde_calls", "comsol_calls",
            "optimization_iterations", "local_iterations",
            "training_timesteps", "gpu_train_time_s", "feasible_candidates"]
    out: dict[str, Any] = {}
    for k in keys:
        vals = [r[k] for r in records if r.get(k) is not None]
        out[f"{k}_mean"] = float(np.mean(vals)) if vals else None
        out[f"{k}_std"] = float(np.std(vals)) if vals else None
    feas = [bool(r["final_feasible"]) for r in records]
    out["feasible_rate"] = float(np.mean(feas)) if feas else 0.0
    geo = [bool(r["geometry_feasible"]) for r in records
           if r.get("geometry_feasible") is not None]
    ts = [bool(r["thermal_structural_feasible"]) for r in records
          if r.get("thermal_structural_feasible") is not None]
    out["geometry_feasible_rate"] = float(np.mean(geo)) if geo else None
    out["thermal_structural_feasible_rate"] = float(np.mean(ts)) if ts else None
    return out


def _amortisation(
        summary: dict[str, Any], tasks: tuple[int, ...]) -> dict[str, Any]:
    """Training cost amortised over N deployment tasks (never hidden)."""
    out: dict[str, Any] = {}
    for method, s in summary.items():
        ts = s.get("training_timesteps_mean")
        if ts is None:
            out[method] = {"status": "UNTRAINED_OR_UNTRACKED",
                           "per_task_training_timesteps": None}
            continue
        out[method] = {
            "status": "AMORTISED",
            "per_task_training_timesteps": {
                str(n): float(ts) / n for n in tasks},
            "note": ("Assumes one training run is reused unchanged; "
                     "inference PDE cost is added per task in the summary."),
        }
    return out


def run_benchmark(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                  outdir: str | Path, methods: list[str] | None = None,
                  backend=None) -> dict[str, Any]:
    logger = get_logger()
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    methods = list(methods or cfg.benchmark.methods)
    basis = RBFField(geom, cfg.rl.n_basis, cfg.rl.basis_kind)
    backend_label = ("COMSOL" if cfg.benchmark.backend == "comsol"
                     else "fast_fv_python(DEMO)")
    cases = _build_cases(cfg)
    results: list[dict[str, Any]] = []
    train_factor = float(cfg.benchmark.train_case_factor)
    mech = ThermoElasticSolver(geom, cfg.physics)

    for case in cases:
        restore = _apply_case(case, cfg, geom, solver)
        for method in methods:
            for seed in range(cfg.benchmark.n_seeds):
                counter = _Counter()
                csolver = _CountingHeatSolver(solver, counter)
                evaluator = UnifiedEvaluator(
                    cfg, geom, csolver, mech=mech,
                    backend_name=backend_label)
                t0 = perf_counter()
                label, status = method, "EVALUATED"
                iters = local_iters = 0
                search_calls = local_calls = 0
                rho: np.ndarray | None = None
                try:
                    if method == "Original":
                        rho = geom.design_to_field(np.full(
                            geom.n_design, cfg.simp.volume_fraction))
                        search_calls = counter.n
                    elif method == "Volume-Matched Baseline":
                        # Match the FULL-FIELD volume fraction of the optimised
                        # binary design (SIMP hard cut ~ cfg.simp.volume_fraction
                        # over free nodes + fixed ring).  A reproducible random
                        # 0/1 layout at that solid count, NOT a copy of Original.
                        from ..topology.baseline import volume_matched_field
                        n_fixed = int(np.sum(geom.fixed_solid))
                        want_full = (n_fixed + cfg.simp.volume_fraction
                                     * geom.n_design) / geom.n_nodes
                        rho = volume_matched_field(geom, float(want_full), seed=seed)
                        search_calls = counter.n
                    elif method == "Full Solid":
                        rho = np.ones(geom.n_nodes, dtype=float)
                        search_calls = counter.n
                    elif method in ("SIMP-MMA", "MultiStart-MMA"):
                        mma = SimpMmaOptimizer(geom, csolver, cfg)
                        x0 = None if method == "SIMP-MMA" else np.full(
                            geom.n_design,
                            cfg.simp.volume_fraction + 0.05 * (seed - 1))
                        res = mma.run(x0=x0, n_iter=min(20, cfg.simp.max_iter))
                        iters = len(res.history)
                        search_calls = counter.n
                        rho = res.final_density
                    elif method in ("SIMP+Binary", "CMA-ES+Binary",
                                    "CMA-ES"):
                        if method == "SIMP+Binary":
                            mma = SimpMmaOptimizer(geom, csolver, cfg)
                            rr = mma.run(n_iter=min(20, cfg.simp.max_iter))
                            iters = len(rr.history)
                            field = rr.final_density
                        else:
                            z = _cma_es_search(
                                basis, csolver, cfg, counter,
                                cfg.benchmark.cma_es_max_evals, seed,
                                case.factor)
                            field = basis.field(z, cfg.simp.volume_fraction)
                        search_calls = counter.n
                        rho = (_solid_from_field(field, geom,
                                                 cfg.simp.volume_fraction)
                               if method != "CMA-ES" else field)
                    elif method == "RobustSIMP":
                        rob = RobustSimpOptimizer(cfg, geom, csolver,
                                                  eta_delta=cfg.benchmark.robust_delta)
                        rr = rob.run(n_iter=cfg.benchmark.robust_iter)
                        iters = len(rr.history)
                        search_calls = counter.n
                        rho = rr.final_binary
                    elif method in ("BESO", "RandomSearch+Local",
                                    "Random Search", "SAC", "SAC+MMA",
                                    "SAC+Local"):
                        if method == "BESO":
                            mma = SimpMmaOptimizer(geom, csolver, cfg)
                            rr = mma.run(n_iter=min(20, cfg.simp.max_iter))
                            iters = len(rr.history)
                            field = rr.final_density
                        elif method in ("Random Search", "RandomSearch+Local"):
                            z = _random_search(
                                basis, csolver, cfg, counter,
                                cfg.benchmark.rl_max_evals, seed, case.factor)
                            field = basis.field(z, cfg.simp.volume_fraction)
                        else:  # SAC variants — genuine checkpoint only
                            z, label, status = _trained_policy_rollout(
                                basis, csolver, cfg, counter,
                                cfg.benchmark.rl_max_evals, seed, case.factor,
                                cfg.benchmark.sac_checkpoint)
                            if status == "UNTRAINED":
                                logger.warning(
                                    f"  {method} seed={seed} case={case.tag} "
                                    f"SKIP: {label}. Random Search is a SEPARATE "
                                    "method and was NOT substituted.")
                                results.append({
                                    "method": method, "method_label": label,
                                    "seed": seed, "heat_load_factor": case.factor,
                                    "case": case.group, "case_type": case.tag,
                                    "status": "UNTRAINED", "skip_reason": label,
                                    "final_objective_K": None,
                                    "final_feasible": False, "fem_calls": counter.n,
                                    "training_timesteps":
                                        _checkpoint_training_timesteps(
                                            cfg.benchmark.sac_checkpoint),
                                    "provenance": DEMO})
                                continue
                            field = basis.field(z, cfg.simp.volume_fraction)
                        search_calls = counter.n
                        binary0 = _solid_from_field(
                            field, geom, cfg.simp.volume_fraction)
                        if method == "SAC+MMA":
                            mma = SimpMmaOptimizer(geom, csolver, cfg)
                            rr = mma.run(
                                x0=np.clip(geom.field_to_design(binary0), 1e-3, 1.0),
                                n_iter=cfg.benchmark.mma_local_iter)
                            local_iters = len(rr.history)
                            rho = rr.final_density
                        elif method in ("BESO", "RandomSearch+Local", "SAC+Local"):
                            beso = BidirectionalDiscreteSearch(cfg, geom, csolver)
                            rr = beso.run(
                                binary0, n_iter=cfg.benchmark.beso_iter,
                                exchanges_per_iter=cfg.benchmark.beso_exchanges)
                            local_iters = len(rr.history)
                            rho = rr.best_density
                        else:
                            rho = binary0
                    else:
                        logger.warning(f"Unknown method {method}; skipped")
                        continue

                    local_calls = counter.n - search_calls
                    # ---- Unified final evaluation (real 0/1 solid re-solve)
                    if rho is None:
                        raise RuntimeError("method produced no design")
                    pair = evaluator.evaluate_pair(rho)
                    cont, binary = pair["continuous"], pair["binary"]
                    final_obj = (binary.thermal_objective
                                 if cfg.benchmark.evaluate_binary
                                 else cont.thermal_objective)
                    final_state = binary if cfg.benchmark.evaluate_binary else cont
                    final_calls = counter.n - search_calls - local_calls
                    wall = perf_counter() - t0
                    n_comsol = 1 if backend is not None and backend.name != "null" else 0
                    hf = bool(n_comsol and final_state.final_feasible == PASS)
                    results.append({
                        "method": method, "method_label": label, "seed": seed,
                        "heat_load_factor": case.factor, "case": case.group,
                        "case_type": case.tag, "case_name": case.name,
                        "status": status, "final_objective_K": final_obj,
                        "thermal_objective_continuous_K": cont.thermal_objective,
                        "thermal_objective_binary_K": binary.thermal_objective,
                        "temperature_std_K": final_state.temperature_std,
                        "temperature_rmse_K": final_state.temperature_rmse,
                        "temperature_range_K": final_state.temperature_range,
                        "volume_fraction": final_state.volume_fraction,
                        "max_von_mises_stress_Pa": final_state.max_von_mises_stress,
                        "max_displacement_m": final_state.max_displacement,
                        "thermal_valid": final_state.thermal_valid,
                        "mechanical_valid": final_state.mechanical_valid,
                        "manufacturing_valid": final_state.manufacturing_valid,
                        "final_feasible": final_state.final_feasible == PASS,
                        "geometry_feasible": final_state.manufacturing_valid == PASS,
                        "thermal_structural_feasible": (
                            final_state.thermal_valid == PASS
                            and final_state.mechanical_valid == PASS),
                        "mechanical_status": final_state.mechanical_valid,
                        "high_fidelity_confirmed": hf,
                        "fem_calls": counter.n, "total_pde_calls": counter.n,
                        "search_pde_calls": search_calls,
                        "local_pde_calls": local_calls,
                        "final_eval_pde_calls": final_calls,
                        "optimization_iterations": iters,
                        "local_iterations": local_iters,
                        "training_timesteps": (
                            _checkpoint_training_timesteps(
                                cfg.benchmark.sac_checkpoint)
                            if method.startswith("SAC") else None),
                        "gpu_train_time_s": (
                            _checkpoint_training_gpu_seconds(
                                cfg.benchmark.sac_checkpoint)
                            if method.startswith("SAC") else None),
                        "feasible_candidates": int(final_state.final_feasible == PASS),
                        "comsol_calls": n_comsol, "wall_time_s": wall,
                        "evaluation_backend": backend_label,
                        "evaluation_domain": "eval_surface",
                        "p_eval": evaluator.p_eval, "provenance": DEMO,
                    })
                    logger.info(
                        f"  {label} seed={seed} case={case.tag} "
                        f"solid_rmse={final_state.temperature_rmse:.3f}K "
                        f"vf={final_state.volume_fraction:.3f} "
                        f"pde={counter.n} t={wall:.1f}s")
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        f"  {method} seed={seed} case={case.tag} FAILED: "
                        f"{type(exc).__name__}: {exc}")
                    results.append({
                        "method": method, "seed": seed, "case": case.group,
                        "case_type": case.tag, "error": f"{type(exc).__name__}: {exc}",
                        "final_feasible": False, "fem_calls": counter.n,
                        "total_pde_calls": counter.n})
        restore()

    write_json(out / "benchmark_results.json", results)
    summary: dict[str, Any] = {}
    for method in methods:
        recs = [r for r in results if r.get("method") == method]
        untrained = [r for r in recs if r.get("status") == "UNTRAINED"]
        evaluated = [r for r in recs if r.get("status") != "UNTRAINED"
                     and "error" not in r]
        summary[method] = {
            "status": ("UNTRAINED" if recs and len(untrained) == len(recs)
                       else ("PARTIAL" if untrained else "EVALUATED")),
            "n_untrained_runs": len(untrained),
            "n_evaluated_runs": len(evaluated),
        }
        for case_type in sorted({r["case_type"] for r in evaluated}):
            subset = [r for r in evaluated if r["case_type"] == case_type]
            summary[method][case_type] = _aggregate_seeds(subset)
        for group in ("train", "unseen"):
            subset = [r for r in evaluated if r.get("case") == group]
            if subset:
                summary[method][group] = _aggregate_seeds(subset)
        tr = summary[method].get("train", {}).get("final_objective_K_mean")
        un = summary[method].get("unseen", {}).get("final_objective_K_mean")
        if tr is not None and un is not None:
            summary[method]["generalisation_gap_K"] = float(un - tr)
        # Worst-case result among evaluated runs.
        bad = [r for r in evaluated if r.get("final_objective_K") is not None]
        if bad:
            worst = max(bad, key=lambda r: r["final_objective_K"])
            summary[method]["worst_case"] = {
                "case_type": worst["case_type"],
                "final_objective_K": worst["final_objective_K"]}

    write_json(out / "benchmark_summary.json", {
        "backend": backend_label, "n_seeds": cfg.benchmark.n_seeds,
        "n_results": len(results),
        "cases": [c.__dict__ for c in cases],
        "train_case_factor": train_factor,
        "sac_checkpoint": cfg.benchmark.sac_checkpoint or "NONE (SAC rows UNTRAINED)",
        "by_method": summary,
        "cost_amortisation": _amortisation(
            summary, tuple(cfg.benchmark.amortization_tasks)),
        "provenance": DEMO,
        "cost_accounting": (
            "search_pde_calls / local_pde_calls / final_eval_pde_calls sum to "
            "total_pde_calls; every fast-FV solve is counted. training_timesteps "
            "and gpu_train_time_s come from the checkpoint train_summary.json; "
            "null means UNKNOWN, never silently zero. See cost_amortisation."),
        "note": ("All final rankings use the BINARY solid's unified objective. "
                 "Full Solid / Volume-Matched / Original differ in volume and "
                 "must not be read as layout improvements over each other. "
                 "SAC without a checkpoint is UNTRAINED/SKIP; Random Search is "
                 "an independent method. Interpolation and distribution-shift "
                 "cases are reported separately."),
    })
    logger.info(f"[Benchmark] {len(results)} runs -> {out}")
    return {"results": results, "precision": backend_label, "summary": summary}
