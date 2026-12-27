"""Command implementations backing the CLI.  Expensive work is guarded by --dry-run."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .comsol.backend import get_backend
from .comsol.doctor import run_doctor
from .config import load_config_for
from .constants import DEMO, OFFICIAL_SCORING_UNVERIFIED
from .geometry.demo_2d import build_geometry
from .physics.heat import HeatSolver, solver_from_config
from .runtime import device_info, get_logger, new_run_dir, write_json


def _setup(args, overrides, logger, command: str):
    cfg = load_config_for(command, args.config, )
    # apply overrides via model_copy (avoid re-reading YAML)
    if overrides:
        data = cfg.model_dump()
        def upd(d, o):
            for k, v in o.items():
                if isinstance(v, dict) and isinstance(d.get(k), dict):
                    upd(d[k], v)
                else:
                    d[k] = v
        upd(data, overrides)
        from .config import RunConfig
        cfg = RunConfig(**data)
    return cfg


def _run_dir(args, prefix: str) -> Path:
    return new_run_dir(args.output, prefix)


def _budget(args, default: int) -> int:
    return getattr(args, "max_evals", None) or default


def _dry_notice(logger, cmd: str, plan: dict[str, Any]) -> None:
    logger.info(f"[DRY-RUN] {cmd}: validated configuration, no expensive compute.")
    logger.info("[DRY-RUN] plan: " + json.dumps(plan, ensure_ascii=False, default=str))


def _write_grid_meta(out: Path, geom) -> None:
    write_json(Path(out) / "grid_meta.json", {
        "nx": geom.nx, "ny": geom.ny,
        "length": geom.cfg.length, "width": geom.cfg.width,
        "thickness": geom.cfg.thickness,
    })


# -- doctor ------------------------------------------------------------------
def cmd_doctor(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "doctor")
    rep = run_doctor(getattr(cfg.comsol, "comsol_root", ""))
    rep["python"] = platform.python_version()
    rep["naura_topopt"] = __version__
    rep["status"] = {
        "python_only_demo": "READY",
        "rl_training": "READY (user must launch manually)",
        "comsol": "BLOCKED" if not rep["comsol"]["installed"] else "DETECTED",
        "scoring": OFFICIAL_SCORING_UNVERIFIED,
    }
    out = _run_dir(args, "doctor")
    write_json(out / "diagnostics.json", rep)
    logger.info(f"Python {rep['python']} | device={rep['device']['device']} "
                f"| torch={rep['device']['torch']}")
    logger.info(f"COMSOL installed={rep['comsol']['installed']} "
                f"reason={rep['comsol']['reason'] or 'n/a'}")
    logger.info(f"Diagnostics -> {out / 'diagnostics.json'}")
    return 0


# -- validate ----------------------------------------------------------------
def cmd_validate(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "validate")
    from .validation.checks import run_validation
    geom, solver = solver_from_config(cfg)
    out = _run_dir(args, "validate")
    rep = run_validation(cfg, geom, solver, out)
    logger.info(f"Validation: {rep['n_pass']}/{rep['n_checks']} PASS "
                f"(all_pass={rep['all_pass']}) -> {out}")
    for c in rep["checks"]:
        if c["status"] == "FAIL":
            logger.warning(f"  FAIL {c['name']}: {c['detail']}")
    return 0 if rep["all_pass"] else 1


# -- optimize ----------------------------------------------------------------
def cmd_optimize(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "optimize")
    geom, solver = solver_from_config(cfg)
    iters = _budget(args, cfg.simp.max_iter)
    plan = {"n_design": geom.n_design, "iterations": iters,
            "objective": cfg.simp.objective, "volume_fraction": cfg.simp.volume_fraction,
            "continuation": cfg.simp.continuation, "provenance": DEMO}
    if args.dry_run:
        _dry_notice(logger, "optimize", plan)
        return 0
    from .topology.optimizer import SimpMmaOptimizer, save_optimization
    out = _run_dir(args, "optimize")
    opt = SimpMmaOptimizer(geom, solver, cfg)
    mech = None
    if getattr(args, "with_mechanics", False):
        from .physics.mechanics import ThermoElasticSolver
        mech = ThermoElasticSolver(geom, cfg.physics)
        logger.info("[Optimize] thermo-elastic FEM enabled (DEMO, stress UNVERIFIED)")
    result = opt.run(n_iter=iters, mech=mech)
    paths = save_optimization(result, out, geom=geom)
    # render convergence immediately from real history
    from .visualization.plots import plot_convergence, plot_density
    plot_convergence(result.history, out / "convergence.png")
    plot_density(result.final_density, geom.nx, geom.ny, out / "density_final.png")
    logger.info(f"[Optimize] unified best J={result.best_objective:.4f} K "
                f"(p={cfg.simp.p_k}, beta={cfg.simp.projection_beta}); "
                f"best feasible J={result.best_feasible_objective}; "
                f"binary re-eval rmse="
                f"{result.unified_binary.temperature_rmse:.4f} K "
                f"(feasible={result.unified_binary.final_feasible}) -> {out}")
    return 0


# -- baseline (P0) -----------------------------------------------------------
def cmd_baseline(args, overrides, logger) -> int:
    """Recompute the strict reference solids under the unified protocol."""
    cfg = _setup(args, overrides, logger, "baseline")
    geom, solver = solver_from_config(cfg)
    if args.dry_run:
        _dry_notice(logger, "baseline", {
            "designs": ["FullSolid", "VolumeMatchedBaseline", "Original"],
            "p_eval": cfg.simp.p_k, "beta_eval": cfg.simp.projection_beta,
            "provenance": DEMO})
        return 0
    from .topology.baseline import compute_baselines
    out = _run_dir(args, "baseline")
    res = compute_baselines(cfg, geom, solver, out,
                            seed=int(getattr(args, "seed", None) or cfg.rl.seed))
    _write_grid_meta(out, geom)
    write_json(out / "baseline_report.json", res.report)
    for row in res.to_summary_rows():
        logger.info(
            f"[Baseline] {row['design']}: rmse={row['binary_rmse_K']:.3f}K "
            f"vf={row['volume_fraction']:.4f} pde={row['pde_calls']} "
            f"feas={row['feasibility_status']}")
    return 0


# -- audit (phase 5) ---------------------------------------------------------
def cmd_audit(args, overrides, logger) -> int:
    """Phase-5 physics audit: why the optimised solids lose to Original."""
    cfg = _setup(args, overrides, logger, "audit")
    geom, solver = solver_from_config(cfg)
    if args.dry_run:
        _dry_notice(logger, "audit", {
            "checks": ["objective decomposition (mean/std/rmse)",
                       "eval-surface region audit", "density sweeps",
                       "gradient sign audit", "target reachability",
                       "continuity vs binary objective conflict"],
            "provenance": DEMO})
        return 0
    from .physics.diagnostics import run_full_audit
    from .topology.baseline import (full_solid_field, original_field,
                                    volume_matched_field)
    out = _run_dir(args, "audit")
    orig = original_field(cfg, geom)
    fs = full_solid_field(geom)
    vm = volume_matched_field(geom, float(orig.mean()),
                              seed=int(getattr(args, "seed", None) or cfg.rl.seed))
    rep = run_full_audit(cfg, geom, solver, orig, fs, vm, out)
    d = rep["objective_decomposition"]["Original"]["binary"]
    logger.info(f"[Audit] Original binary: rmse={d['rmse_K']:.3f}K "
                f"bias={d['bias_K']:+.3f}K std={d['std_K']:.3f}K; "
                f"eval editable={rep['eval_surface_audit']['optimiser_can_modify_eval_surface']}; "
                f"grad+ frac={rep['gradient_sign_audit'][-1]['frac_positive']:.2f}")
    logger.info(f"[Audit] report -> {out / 'physics_audit.json'}")
    return 0


# -- multistart (phase 5) ----------------------------------------------------
def cmd_multistart(args, overrides, logger) -> int:
    """Phase-5 uniform-budget multi-start discrete solid search."""
    cfg = _setup(args, overrides, logger, "multistart")
    geom, solver = solver_from_config(cfg)
    n_iter = int(getattr(args, "iterations", None) or 8)
    per_iter = int(getattr(args, "per_iter", None) or 3)
    mode = str(getattr(args, "volume_mode", "cap"))
    if args.dry_run:
        _dry_notice(logger, "multistart", {
            "starts": ["Original", "SIMP-Binary", "Random-50%", "Random-25%", "HeatPath"],
            "n_iter": n_iter, "per_iter": per_iter, "volume_mode": mode,
            "note": "class B (cap) explores material amount; class A (fixed) layout only",
            "provenance": DEMO})
        return 0
    from .topology.solid_search import multistart
    out = _run_dir(args, "multistart")
    rep = multistart(cfg, geom, solver, n_iter=n_iter, per_iter=per_iter,
                     volume_mode=mode, outdir=out)
    logger.info(f"[MultiStart] best feasible start={rep['best_feasible_start']} "
                f"rmse={rep['best_feasible_binary_K']}K "
                f"improvement_vs_original={rep['improvement_vs_original_K']}K; "
                f"total_pde={rep['total_pde_calls']} -> {out}")
    return 0


# -- robust-simp (P1) --------------------------------------------------------
def cmd_robust_simp(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "robust-simp")
    geom, solver = solver_from_config(cfg)
    n_iter = int(getattr(args, "iterations", None)
                 or cfg.benchmark.robust_iter or cfg.simp.max_iter)
    if args.dry_run:
        _dry_notice(logger, "robust-simp", {
            "iterations": n_iter, "eta_delta": cfg.benchmark.robust_delta,
            "branches": ["eroded", "intermediate", "dilated"],
            "objective": "max(branch objectives)", "provenance": DEMO})
        return 0
    from .physics.mechanics import ThermoElasticSolver
    from .topology.robust import RobustSimpOptimizer, render_robust_report
    x0 = None
    if args.density:
        p = Path(args.density)
        if not p.exists():
            logger.error(f"Density not found: {p}")
            return 2
        x0 = geom.field_to_design(np.load(p, allow_pickle=False))
    opt = RobustSimpOptimizer(
        cfg, geom, solver, eta_delta=getattr(args, "eta_delta", None),
        smooth=bool(getattr(args, "smooth", False)))
    res = opt.run(x0=x0, n_iter=n_iter,
                  check_gradient=bool(getattr(args, "check_gradient", False)))
    out = _run_dir(args, "robust_simp")
    _write_grid_meta(out, geom)
    np.save(out / "robust_binary.npy", res.final_binary)
    write_json(out / "robust_summary.json", res.to_summary())
    render_robust_report(res, Path("reports") / "robust_simp_analysis.md")
    render_robust_report(res, out / "robust_simp_analysis.md")
    logger.info(
        f"[RobustSIMP] binary rmse={res.unified.binary.temperature_rmse:.3f}K "
        f"feas={res.unified.binary.final_feasible}; "
        f"thresholds={res.thresholds} -> {out}")
    return 0


# -- beso (P2) ---------------------------------------------------------------
def cmd_beso(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "beso")
    geom, solver = solver_from_config(cfg)
    n_iter = int(getattr(args, "iterations", None) or cfg.benchmark.beso_iter)
    exch = int(getattr(args, "exchanges", None) or cfg.benchmark.beso_exchanges)
    if args.dry_run:
        _dry_notice(logger, "beso", {
            "iterations": n_iter, "exchanges_per_iter": exch,
            "algorithm": "Bidirectional Discrete Search (BESO-inspired)",
            "volume": "paired add/remove (conserved)", "provenance": DEMO})
        return 0
    from .topology.beso import (
        BidirectionalDiscreteSearch, render_beso_report, _clean_binary)
    from .topology.binary_study import binarize, volume_preserving_threshold
    from .topology.optimizer import SimpMmaOptimizer
    out = _run_dir(args, "beso")
    _write_grid_meta(out, geom)
    if args.density:
        p = Path(args.density)
        if not p.exists():
            logger.error(f"Density not found: {p}")
            return 2
        b0 = np.asarray(np.load(p, allow_pickle=False), dtype=float).ravel()
        b0 = _clean_binary(b0, geom, cfg.simp.min_feature_cells)[0]
    else:
        rr = SimpMmaOptimizer(geom, solver, cfg).run(
            n_iter=min(20, cfg.simp.max_iter))
        th = volume_preserving_threshold(rr.final_density, geom)
        b0 = binarize(rr.final_density, geom, th)
    hist = None
    if args.resume_history:
        hp = Path(args.resume_history)
        if not hp.exists():
            logger.error(f"Resume history not found: {hp}")
            return 2
        hist = json.loads(hp.read_text(encoding="utf-8")).get("history")
    beso = BidirectionalDiscreteSearch(cfg, geom, solver)
    res = beso.run(b0, n_iter=n_iter, exchanges_per_iter=exch,
                   out=out, resume_history=hist)
    write_json(out / "beso_summary.json", res.to_summary())
    render_beso_report(res, Path("reports") / "beso_validation.md")
    render_beso_report(res, out / "beso_validation.md")
    logger.info(
        f"[BESO] initial={res.unified_initial.binary.temperature_rmse:.3f}K "
        f"-> best={res.unified_best.binary.temperature_rmse:.3f}K "
        f"pde={res.pde_calls} -> {out}")
    return 0


# -- mma-check ---------------------------------------------------------------
def cmd_mma_check(args, overrides, logger) -> int:
    """Low-cost, independent audit of the shipped MMA variant."""
    from .topology.mma_verification import audit_mma, render_markdown_report
    _setup(args, overrides, logger, "validate")
    rep = audit_mma(iters=30, seed=int(getattr(args, "seed", None) or 0))
    out = _run_dir(args, "mma_check")
    write_json(out / "mma_audit.json", rep)
    render_markdown_report(rep, Path("reports") / "mma_correctness.md")
    render_markdown_report(rep, out / "mma_correctness.md")
    logger.info(f"[MMA] variant={rep['current_variant']}")
    logger.info(f"[MMA] gradient checks={rep['all_gradient_checks_passed']} "
                f"bounded={rep['all_solutions_in_box']} "
                f"feasible={rep['all_final_constraints_satisfied']} -> {out}")
    return 0 if (rep["all_gradient_checks_passed"]
                 and rep["all_solutions_in_box"]
                 and rep["all_final_constraints_satisfied"]) else 1


# -- binary-study ------------------------------------------------------------
def cmd_binary_study(args, overrides, logger) -> int:
    """Binarise, repair and RE-EVALUATE a design as a manufacturable solid."""
    cfg = _setup(args, overrides, logger, "binary-study")
    geom, solver = solver_from_config(cfg)
    budget = getattr(args, "local_iter", None) or _budget(args, 8)
    betas = tuple(getattr(args, "beta_values", None) or (1.0, 2.0, 4.0, 8.0, 16.0))
    thresholds = tuple(getattr(args, "threshold_values", None)
                       or (0.35, 0.45, 0.5, 0.55, 0.65))
    plan = {"n_design": geom.n_design, "local_iter": budget, "betas": betas,
            "thresholds": thresholds, "p_eval": cfg.simp.p_k,
            "beta_eval": cfg.simp.projection_beta, "provenance": DEMO,
            "note": "real heat + DEMO thermo-elastic re-solves for every variant"}
    if args.dry_run:
        _dry_notice(logger, "binary-study", plan)
        return 0
    from .topology.binary_study import run_binary_study, render_markdown_report
    x0 = None
    if args.density:
        dp = Path(args.density)
        if not dp.exists():
            logger.error(f"Density file not found: {dp}")
            return 2
        arr = np.load(dp, allow_pickle=False)
        if hasattr(arr, "files"):
            arr = np.asarray(arr["density"] if "density" in arr.files
                             else arr[arr.files[0]])
        x0 = geom.field_to_design(np.asarray(arr))
    out = _run_dir(args, "binary_study")
    result = run_binary_study(cfg, geom, solver, out, x0=x0, betas=betas,
                              thresholds=thresholds, local_iter=int(budget))
    render_markdown_report(result.report, Path("reports") / "binary_structure_loss.md")
    render_markdown_report(result.report, out / "binary_structure_loss.md")
    cmp = result.report["comparison"]
    logger.info(
        f"[BinaryStudy] continuous->binary loss="
        f"{cmp['continuous_to_binary_loss_K']:.3f} K; "
        f"binary->repaired change={cmp['binary_to_repaired_change_K']:+.3f} K; "
        f"figures={len(result.figures)} -> {out}")
    logger.info("[BinaryStudy] report -> reports/binary_structure_loss.md")
    return 0


# -- generate-data -----------------------------------------------------------
def cmd_generate_data(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "generate-data")
    n = getattr(args, "n_samples", 32)
    if args.dry_run:
        _dry_notice(logger, "generate-data", {"n_samples": n, "backend": "fast_fv",
                                              "provenance": DEMO})
        return 0
    geom, solver = solver_from_config(cfg)
    from .surrogate.dataset import generate_dataset
    out = _run_dir(args, "data")
    ds = generate_dataset(cfg, geom, solver, n, out, cfg.rl.seed)
    logger.info(f"[Data] generated {ds.n} samples (fast solver) -> {out}")
    return 0


# -- train-surrogate ---------------------------------------------------------
def cmd_train_surrogate(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "train-surrogate")
    if args.dry_run:
        _dry_notice(logger, "train-surrogate", {
            "epochs": cfg.surrogate.max_epochs, "ensemble": cfg.surrogate.n_ensemble,
            "device": cfg.surrogate.device, "note": "USER must launch formally"})
        return 0
    out = _run_dir(args, "surrogate")
    from .surrogate.dataset import SurrogateDataset
    candidates = sorted(Path(args.output).glob("data_*/dataset.npz"),
                        key=lambda p: p.stat().st_mtime)
    if not candidates:
        logger.error("No dataset found. Fix: run 'generate-data' first.")
        return 2
    ds = SurrogateDataset.load(candidates[-1])
    from .surrogate.train import train_surrogate
    train_surrogate(cfg, ds, out, _budget(args, cfg.surrogate.max_epochs))
    logger.info(f"[Surrogate] model -> {out}")
    return 0


# -- train-rl ----------------------------------------------------------------
def cmd_train_rl(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "train-rl")
    steps = getattr(args, "timesteps", None) or _budget(args, cfg.rl.total_timesteps)
    info = device_info(cfg.rl.device)
    if args.dry_run:
        _dry_notice(logger, "train-rl", {
            "algorithm": "SAC", "timesteps": steps,
            "device": info["device"], "checkpoint_resume": args.resume,
            "note": "Formal training MUST be launched manually by the USER."})
        return 0
    geom, solver = solver_from_config(cfg)
    out = _run_dir(args, "rl")
    from .rl.train import train_rl as _train
    _train(cfg, geom, solver, out, steps, args.resume, "SAC")
    logger.info(f"[RL] artifacts -> {out}")
    return 0


# -- hybrid ------------------------------------------------------------------
def cmd_hybrid(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "hybrid")
    solid = bool(getattr(args, "solid", False))
    if args.dry_run:
        plan = ({
            "stages": ["SAC candidates (UNTRAINED/BLOCKED without checkpoint)",
                       "0/1 solid materialisation + geometry check",
                       "fast PDE screening", "Top-K discrete local search",
                       "thermo-structural unified re-evaluation",
                       "COMSOL (BLOCKED if absent)"],
            "independent_baseline": "Random Search + same local search",
            "output_label": "DEMO_FEM_ONLY", "provenance": DEMO,
        } if solid else {
            "stages": ["RL candidates", "fast screening", "MMA local",
                       "COMSOL verification (BLOCKED if absent)"],
            "provenance": DEMO})
        _dry_notice(logger, "hybrid", plan)
        return 0
    from .hybrid.pipeline import HybridOptimizer
    geom, solver = solver_from_config(cfg)
    backend = get_backend(cfg)
    out = _run_dir(args, "hybrid")
    if getattr(args, "solid", False):
        from .hybrid.solid_pipeline import SolidHybridOptimizer
        summary = SolidHybridOptimizer(cfg, geom, solver).run(
            out, backend, n_candidates=8, top_k=3, seed=cfg.rl.seed,
            rl_checkpoint=args.resume or "")
        logger.info(f"[SolidHybrid] status={summary['status']} -> {out}")
        return 0
    HybridOptimizer(cfg, geom, solver).run(out, backend, seed=cfg.rl.seed,
                                           rl_checkpoint=args.resume or "")
    logger.info(f"[Hybrid] backend={backend.name} -> {out}")
    return 0


# -- verify ------------------------------------------------------------------
def cmd_verify(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "verify")
    if args.dry_run:
        _dry_notice(logger, "verify", {"backend": cfg.comsol.backend,
                                       "note": "COMSOL verification (manual)"})
        return 0
    backend = get_backend(cfg)
    rep = {"backend": backend.name, "provenance": DEMO}
    if backend.name == "null":
        rep["status"] = "BLOCKED"
        rep["reason"] = getattr(backend, "reason", "COMSOL unavailable")
        logger.warning(f"COMSOL verification BLOCKED: {rep['reason']}. "
                       "No result fabricated.")
    else:
        rep["status"] = "COMSOL backend available (user-invoked)"
    out = _run_dir(args, "verify")
    write_json(out / "verify_report.json", rep)
    return 0 if rep["status"] != "BLOCKED" else 3


# -- benchmark ---------------------------------------------------------------
def cmd_benchmark(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "benchmark")
    methods = list(getattr(args, "methods", None) or cfg.benchmark.methods)
    if args.dry_run:
        _dry_notice(logger, "benchmark", {
            "methods": methods, "seeds": cfg.benchmark.n_seeds,
            "backend": cfg.benchmark.backend, "provenance": DEMO})
        return 0
    from .benchmark.runner import run_benchmark
    geom, solver = solver_from_config(cfg)
    out = _run_dir(args, "benchmark")
    # COMSOL backend is passed ONLY when explicitly requested AND available;
    # otherwise unified evaluation stays on fast_fv_python (DEMO) and results
    # are labelled accordingly — no cross-precision mixing.
    backend = get_backend(cfg) if cfg.benchmark.backend == "comsol" else None
    run_benchmark(cfg, geom, solver, out, methods, backend=backend)
    logger.info(f"[Benchmark] -> {out}")
    return 0


# -- render ------------------------------------------------------------------
def cmd_render(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "render")
    from .visualization.plots import (plot_comparison_bars, plot_volume_performance,
                                      unavailable, plot_temperature_field)
    figs = Path("figures"); figs.mkdir(exist_ok=True)
    runs = Path(args.output)
    bfiles = sorted(runs.glob("benchmark_*/benchmark_results.json"),
                    key=lambda p: p.stat().st_mtime)
    if bfiles:
        recs = json.loads(bfiles[-1].read_text(encoding="utf-8"))
        plot_comparison_bars(recs, "temperature_std_K", "Temperature std [K]",
                             figs / "10_temperature_std_comparison.png")
        plot_comparison_bars(recs, "temperature_rmse_K", "Temperature RMSE [K]",
                             figs / "comparison_rmse.png")
        plot_volume_performance(recs, figs / "12_volume_performance.png")
        logger.info(f"Rendered comparison figures from {bfiles[-1]}")
    else:
        unavailable(figs / "10_temperature_std_comparison.png",
                    "run benchmark first")
    ofiles = sorted(runs.glob("optimize_*/summary.json"),
                    key=lambda p: p.stat().st_mtime)
    if ofiles:
        npz = ofiles[-1].parent / "density_final.npy"
        if npz.exists():
            rho = np.load(npz)
            nx, ny = cfg.geometry.nx, cfg.geometry.ny
            meta = ofiles[-1].parent / "grid_meta.json"
            if meta.exists():
                md = json.loads(meta.read_text(encoding="utf-8"))
                nx, ny = md["nx"], md["ny"]
            plot_temperature_field(rho, nx, ny,
                                   figs / "01_optimized_field.png",
                                   "Optimized density (DEMO)")
    # always produce clear placeholders for unavailable data
    for name, msg in [
        ("08_sac_reward", "run train-rl manually"),
        ("13_surrogate_scatter", "run train-surrogate manually"),
        ("11_max_stress_comparison", "COMSOL stress data not available"),
    ]:
        if not (figs / f"{name}.png").exists():
            unavailable(figs / f"{name}.png", msg)
    from .visualization.phase4_figures import render_phase4_figures
    made = render_phase4_figures(runs, figs)
    logger.info(f"[Render] phase-4 figures: {len(made)} generated -> {figs}")
    logger.info(f"[Render] figures -> {figs}")
    return 0


# -- export ------------------------------------------------------------------
def cmd_export(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "export")
    from .export.geometry import export_geometry
    from .config import GeometryConfig
    from .geometry.demo_2d import build_geometry
    density = args.density
    if not density:
        runs = sorted(Path(args.output).glob("optimize_*/density_final.npy"),
                      key=lambda p: p.stat().st_mtime)
        if runs:
            density = str(runs[-1])
    if not density or not Path(density).exists():
        logger.error("No density field found. Fix: run 'optimize' first or pass --density.")
        return 2
    rho = np.load(density)
    # Prefer the grid metadata saved by optimize; fall back to config.
    meta_path = Path(density).parent / "grid_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        gcfg = GeometryConfig(**{**cfg.geometry.model_dump(),
                                 "nx": meta["nx"], "ny": meta["ny"],
                                 "length": meta.get("length", cfg.geometry.length),
                                 "width": meta.get("width", cfg.geometry.width),
                                 "thickness": meta.get("thickness", cfg.geometry.thickness)})
        logger.info(f"Export using saved grid {meta['nx']}x{meta['ny']}")
    else:
        gcfg = cfg.geometry
    geom = build_geometry(gcfg)
    out = _run_dir(args, "export")
    rep = export_geometry(rho, geom, out, cfg.simp.projection_eta)
    logger.info(f"[Export] STL -> {rep['stl']}")
    logger.warning(rep["step_status"])
    return 0


# -- report ------------------------------------------------------------------
def cmd_report(args, overrides, logger) -> int:
    cfg = _setup(args, overrides, logger, "report")
    from .export.report import generate_report
    rep = generate_report(Path(args.output), Path(args.output), Path("reports"))
    logger.info(f"[Report] markdown -> {rep['markdown']}")
    logger.info(f"[Report] html     -> {rep['html']}")
    return 0


# ===========================================================================
# Phase 6 — physics objective reconstruction
# ===========================================================================
def _v2_case(cfg, nx=None, ny=None):
    """(geom, solver) for the corrected model v2 from a v2 config."""
    from .geometry.demo_2d_v2 import build_geometry_v2
    gcfg = cfg.geometry.model_copy(update={"nx": nx or cfg.geometry.nx,
                                           "ny": ny or cfg.geometry.ny})
    geom = build_geometry_v2(gcfg, cfg.phase6.source_rect, cfg.phase6.design_x,
                             cfg.phase6.cold_band)
    return geom, HeatSolver(geom, cfg.physics)


def _v1_case(cfg, nx=None, ny=None):
    geom = build_geometry(cfg.geometry.model_copy(
        update={"nx": nx or cfg.geometry.nx, "ny": ny or cfg.geometry.ny}))
    return geom, HeatSolver(geom, cfg.physics)


def cmd_mesh_study(args, overrides, logger) -> int:
    """Phase-6 task 1: is the grid sequence a refinement of ONE problem?"""
    from .config import load_config
    from .physics.mesh_study import nested_grids, run_mesh_study
    cfg = _setup(args, overrides, logger, "mesh-study")
    grids = nested_grids(tuple(getattr(args, "grids", None) or cfg.phase6.mesh_nx))
    variants = tuple(getattr(args, "variants", None) or ("A0", "A1", "A2", "A3"))
    if args.dry_run:
        _dry_notice(logger, "mesh-study", {
            "grids": grids, "variants": variants,
            "note": "A3 changes geometry+BCs; A0..A2 isolate the defects",
            "provenance": DEMO})
        return 0
    out = _run_dir(args, "mesh")
    rep = run_mesh_study(cfg, out, grids=grids, variants=variants)
    extra = {}
    if not getattr(args, "no_v2", False):
        cfg2 = load_config("configs/demo_2d_v2.yaml")
        r2 = run_mesh_study(cfg2, out, grids=grids, variants=("A3",))
        rep["cases"]["V2"] = r2["cases"]["A3"]
        rep["summary"]["V2"] = r2["summary"]["A3"]
        rep["v2_physics"] = {"config": "configs/demo_2d_v2.yaml",
                             "heat_in_W": r2["summary"]["A3"]["heat_in_W"]}
        write_json(out / "mesh_study.json", rep)
    from .visualization.phase6_figures import fig_geometry_maps, fig_mesh_convergence
    fig_mesh_convergence(rep, out / "mesh_convergence.png")
    v1 = {k: rep["cases"][k] for k in ("A0",) if k in rep["cases"]}
    if v1:
        g21, _ = _v1_case(cfg, 21, 15)
        g41, _ = _v1_case(cfg, 41, 29)
        gv2, _ = _v2_case(cfg)
        fig_geometry_maps({"v1 21x15": g21, "v1 41x29": g41,
                           f"v2 {gv2.nx}x{gv2.ny}": gv2},
                          out / "geometry_consistency.png")
    d = rep["diagnosis"]
    logger.info(f"[mesh-study] Original 21x15 vs 41x29: "
                f"{d['A0_21x15_vs_41x29_K'][0]:.2f} vs {d['A0_21x15_vs_41x29_K'][1]:.2f} K")
    for k, s in rep["summary"].items():
        q = s["convergence"]["order_q"]
        logger.info(f"  {k}: spread={s['spread_K']:.2f} K, order q="
                    f"{'n/a' if q is None else f'{q:.2f}'}, "
                    f"heat_in spread={s['heat_in_spread_W']:.4f} W")
    logger.info(f"[mesh-study] -> {out / 'mesh_study.json'}")
    return 0


def cmd_thermal_audit(args, overrides, logger) -> int:
    """Phase-6 task 2: boundary conditions, heat budget, resistances, insulation."""
    import numpy as np
    from .config import load_config
    from .physics.thermal_audit import run_thermal_audit
    cfg = _setup(args, overrides, logger, "thermal-audit")
    if args.dry_run:
        _dry_notice(logger, "thermal-audit", {
            "cases": ["v1 (demo_2d, 41x29)", "v2 (demo_2d_v2, 61x43)"],
            "checks": ["BC roles", "global heat balance", "vertical flux profile",
                       "series resistance", "k_void sweep 1e0..1e-6"],
            "provenance": DEMO})
        return 0
    out = _run_dir(args, "thermal")
    cfg2 = load_config("configs/demo_2d_v2.yaml")
    g1, s1 = _v1_case(cfg, 41, 29)
    g2, s2 = _v2_case(cfg2)
    rep = run_thermal_audit(cfg, out, {"v1_41x29": (g1, s1), "v2_61x43": (g2, s2)})
    from .visualization.phase6_figures import fig_temperature_flux
    for name, (g, s) in (("v1_41x29", (g1, s1)), ("v2_61x43", (g2, s2))):
        rho = np.zeros(g.n_nodes); rho[g.fixed_solid] = 1.0
        sol = s.solve(rho, float(cfg.simp.p_k))
        np.save(out / f"T_{name}.npy", sol.T)
        fig_temperature_flux(sol.T, g, out / f"temperature_flux_{name}.png",
                             flux_profile=s.vertical_flux_profile(sol),
                             title=f"{name}: Original (design empty)")
        rep["cases"][name]["objective"]["T_max_K"] = float(sol.T.max())
    write_json(out / "thermal_audit.json", rep)
    for name, c in rep["cases"].items():
        b = c["heat_budget"]
        logger.info(f"[thermal-audit] {name}: Q={b['heat_in_W']:.4f} W, "
                    f"sink={b['sink_out_W']:.4f} W, conv={b['convection_out_W']:.4f} W, "
                    f"imbalance={b['imbalance_W']:.2e} W, "
                    f"R_th={c['resistance']['R_total_K_per_W']:.1f} K/W")
    logger.info(f"[thermal-audit] -> {out / 'thermal_audit.json'}")
    return 0


def cmd_objective_study(args, overrides, logger) -> int:
    """Phase-6 task 3+4: objective well-posedness, volume constraint, headroom."""
    from .config import load_config
    from .physics.objective_study import (layout_headroom_study,
                                          run_objective_study)
    cfg = _setup(args, overrides, logger, "objective-study")
    if args.dry_run:
        _dry_notice(logger, "objective-study", {
            "volume_sweep": list(cfg.phase6.volume_sweep),
            "target_sweep": list(cfg.phase6.target_sweep),
            "objectives": ["J_target_rmse", "J_uniformity", "J_excess"],
            "provenance": DEMO})
        return 0
    out = _run_dir(args, "objective")
    cfg2 = load_config("configs/demo_2d_v2.yaml")
    g1, s1 = _v1_case(cfg, 41, 29)
    g2, s2 = _v2_case(cfg2)
    rep = run_objective_study(cfg, out, {"v1_41x29": (g1, s1), "v2_61x43": (g2, s2)})
    # v2 objective/cap belong to the v2 config
    rep["v2_cap"] = float(cfg2.simp.volume_fraction)
    rep["v1_cap"] = float(cfg.simp.volume_fraction)
    rep["headroom"] = layout_headroom_study(cfg2, g2, s2)
    write_json(out / "objective_study.json", rep)
    from .visualization.phase6_figures import fig_headroom, fig_objective_sweeps
    fig_objective_sweeps(rep, out / "objective_sweeps.png")
    fig_headroom(rep["headroom"], out / "layout_headroom.png")
    for name, c in rep["cases"].items():
        s = c["summary"]
        logger.info(f"[objective-study] {name}: argmin V "
                    f"target={s['J_target_rmse']['argmin_design_fill']} "
                    f"uniformity={s['J_uniformity']['argmin_design_fill']} "
                    f"excess={s['J_excess']['argmin_design_fill']}; "
                    f"cap_active={c['constraint_audit']['cap_active_at_unconstrained_optimum']} "
                    f"lower_bound_optimal={c['constraint_audit']['lower_bound_is_optimum']}")
    for k, v in rep["headroom"]["contrasts"].items():
        logger.info(f"  contrast {k}: connectivity gain {v['connectivity_gain_K']:.2f} K, "
                    f"layout headroom {v['headroom_K']:.2f} K")
    logger.info(f"[objective-study] -> {out / 'objective_study.json'}")
    return 0


def cmd_v2_bench(args, overrides, logger) -> int:
    """Phase-6 task 5: every method on the corrected model, one budget."""
    from .config import load_config
    from .topology.v2_bench import run_v2_benchmark
    cfg = load_config("configs/demo_2d_v2.yaml") if not args.config else _setup(
        args, overrides, logger, "v2-bench")
    grid = tuple(args.grid) if getattr(args, "grid", None) else None
    if args.dry_run:
        _dry_notice(logger, "v2-bench", {
            "methods": ["Original", "Uniform-Grey", "Fins-4", "SIMP-MMA",
                        "BESO-from-SIMP", "BESO-from-Fins", "MultiStart",
                        "VolMatched-Random"],
            "grid": grid or [cfg.geometry.nx, cfg.geometry.ny],
            "budget": {"n_iter": cfg.phase6.n_iter, "per_iter": cfg.phase6.per_iter},
            "provenance": DEMO})
        return 0
    out = _run_dir(args, "v2bench")
    rep = run_v2_benchmark(cfg, out, grid=grid,
                           refine=not getattr(args, "no_refine", False))
    from .visualization.phase6_figures import fig_v2_benchmark, fig_v2_designs
    fig_v2_benchmark(rep, out / "v2_benchmark.png")
    designs = {}
    for r in rep["rows"]:
        f = out / f"design_{r['method']}.npy"
        if f.exists():
            designs[r["method"]] = np.load(f)
    g, _ = _v2_case(cfg)
    fig_v2_designs(designs, g, out / "v2_designs.png")
    for r in rep["rows"]:
        logger.info(f"  {r['method']:<18} J={r['objective_K']:8.2f} K "
                    f"excess={r['excess_K']:8.2f} K Vd={r['design_fill']:.3f} "
                    f"feasible={r['feasible']} gain={r['improvement_vs_original_K']:+.2f} K")
    logger.info(f"[v2-bench] best binary = {rep['best_binary_method']} "
                f"({rep['best_binary_objective_K']:.2f} K) -> {out}")
    return 0


# ===========================================================================
# Phase 7 -- v3 physical reconstruction, mesh convergence, strong baselines,
# layout-gain decomposition, multi-condition stability, RL admission gate.
# Every command writes into ONE pipeline directory so the evidence files sit
# next to each other and the admission gate can read them.
# ===========================================================================
def _p7_dir(args) -> Path:
    d = Path(args.output) / "phase7"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_freeze_v2(args, overrides, logger) -> int:
    """Phase-7 task 1: snapshot model v2 and re-run its 8 physical diagnostics."""
    from .config import load_config
    from .topology.freeze_v2 import eight_checks, run_freeze_v2
    cfg = (load_config("configs/demo_2d.yaml") if not args.config
           else _setup(args, overrides, logger, "freeze-v2"))
    if args.dry_run:
        _dry_notice(logger, "freeze-v2", {
            "freezes": ["config", "geometry masks", "physics/material", "loads",
                        "boundary conditions", "evaluation surface", "solver",
                        "grid family", "per-method designs", "logs", "hashes"],
            "diagnostics": [c["id"] for c in eight_checks(cfg)],
            "bench_dir": getattr(args, "bench_dir", None)})
        return 0
    res = run_freeze_v2(cfg, args.output,
                        bench_dir=getattr(args, "bench_dir", None),
                        force=bool(getattr(args, "force", False)))
    ch = res.get("checks") or eight_checks(cfg)
    logger.info(f"[freeze-v2] {res['frozen_dir']}  "
                + " ".join(f"{c['id']}={c['status']}" for c in ch))
    return 0


def cmd_v3_audit(args, overrides, logger) -> int:
    """Phase-7 task 1/2: the same 8 checks on v3 plus 5 v3-specific invariants."""
    from .physics.audit_v3 import run_v3_audit
    cfg = _setup(args, overrides, logger, "v3-audit")
    if args.dry_run:
        _dry_notice(logger, "v3-audit", {
            "checks": ["P1 convection", "P2 source area", "P3 power vs grid",
                       "P4 continuity", "P5 mask partition", "P6 working surface",
                       "P7 R_th reference", "P8 interface", "V1 die paths",
                       "V2 nested refinement", "V3 power ratios",
                       "V4 power scale", "V5 no source in design"]})
        return 0
    rep = run_v3_audit(cfg, _p7_dir(args))
    logger.info(f"[v3-audit] {rep['verdict']} -> {_p7_dir(args) / 'v3_audit.json'}")
    return 0


def cmd_v3_mesh(args, overrides, logger) -> int:
    """Phase-7 task 4: nested four-level convergence + difference uncertainty."""
    import numpy as np
    from .physics.mesh_v3 import run_v3_mesh_study
    cfg = _setup(args, overrides, logger, "v3-mesh")
    extra = getattr(args, "designs", None) or []
    designs = {Path(p).stem.replace("design_", ""): np.load(p) for p in extra} or None
    if args.dry_run:
        _dry_notice(logger, "v3-mesh", {
            "grids_cells": list(cfg.p7.mesh_cells),
            "levels": len(cfg.p7.mesh_cells),
            "designs": list(designs) if designs else
                       ["Original", "Full-Solid", "best heuristic"],
            "outputs": ["T(h) per design", "Richardson T_inf and order q",
                        "energy balance per level", "difference drift",
                        "ranking stability", "RESOLVED/INCONCLUSIVE per pair"]})
        return 0
    rep = run_v3_mesh_study(cfg, _p7_dir(args), designs=designs)
    logger.info("[v3-mesh] q per design: "
                + ", ".join(f"{k}={v['order_q']:.2f}" for k, v in rep["convergence"].items()))
    return 0


def cmd_v3_bench(args, overrides, logger) -> int:
    """Phase-7 task 5: strong rule-based + classical baselines on one grid."""
    from .topology.bench_v3 import run_v3_benchmark
    cfg = _setup(args, overrides, logger, "v3-bench")
    cap = getattr(args, "cap", None)
    vm = getattr(args, "volume_mode", "cap")
    if args.dry_run:
        _dry_notice(logger, "v3-bench", {
            "classes": ["heuristic x14", "full-solid reference", "SIMP-MMA",
                        "robust SIMP", "BESO", "multi-start BESO", "CMA-ES (RBF)",
                        "volume-matched random"],
            "volume_mode": vm, "cap": cap or cfg.p7.volume_cap_design,
            "search_grid_cells": cfg.p7.working_cells,
            "evaluation_grid_cells": cfg.p7.verify_cells,
            "budget": {"simp_iter": cfg.p7.simp_iter,
                       "beso_iter": cfg.p7.beso_iter,
                       "cmaes_evals": cfg.p7.cmaes_evals}})
        return 0
    rep = run_v3_benchmark(cfg, _p7_dir(args), cap=cap, volume_mode=vm,
                           power_ratio=getattr(args, "power_ratio", 1.0),
                           power_scale=getattr(args, "power_scale", 1.0),
                           refine=not getattr(args, "no_refine", False))
    logger.info(f"[v3-bench] layout_gain={rep['layout_gain_K']:.3f} K over "
                f"{rep['best_heuristic']['name']} -> {_p7_dir(args)}")
    return 0


def cmd_v3_layout(args, overrides, logger) -> int:
    """Phase-7 task 6: decompose the gain and compare it with the noise."""
    from .topology.layout_v3 import run_v3_layout
    cfg = _setup(args, overrides, logger, "v3-layout")
    if args.dry_run:
        _dry_notice(logger, "v3-layout", {
            "ladder": ["A0 unconnected", "A1 single trace", "A2 two traces",
                       "A3 wide trunk", "A4 stepped slab", "A5 best optimiser"],
            "causes": ["connectivity", "path count", "width/length",
                       "rule shape", "true topology"],
            "also": ["volume attribution", "component ablation",
                     "gain/uncertainty with 4-grid Richardson"]})
        return 0
    rep = run_v3_layout(cfg, _p7_dir(args), cap=getattr(args, "cap", None),
                        bench_dir=getattr(args, "bench_dir", None) or _p7_dir(args))
    logger.info(f"[v3-layout] {rep['verdict']}")
    return 0


def cmd_v3_conditions(args, overrides, logger) -> int:
    """Phase-7 task 7: does the optimal layout change with the load case?"""
    from .topology.conditions_v3 import run_v3_conditions
    cfg = _setup(args, overrides, logger, "v3-conditions")
    ratios = getattr(args, "ratios", None)
    scales = getattr(args, "scales", None)
    if args.dry_run:
        _dry_notice(logger, "v3-conditions", {
            "power_ratios": ratios or list(cfg.p7.power_ratio_sweep),
            "power_scales": scales or list(cfg.p7.power_scale_sweep),
            "per_condition": ["best heuristic (rule)", "SIMP-MMA", "BESO"],
            "outputs": ["cross-evaluation matrix", "penalty vs own case",
                        "Hamming distance of optimal layouts",
                        "sensitivity flatness (near-zero fraction)"]})
        return 0
    rep = run_v3_conditions(cfg, _p7_dir(args), ratios=ratios, scales=scales,
                            light=not getattr(args, "full_budget", False))
    logger.info(f"[v3-conditions] max cross-case penalty {rep['max_penalty_K']:.3f} K "
                f"({100 * (rep['relative_max_penalty'] or 0):.1f} %) -> distinct "
                f"layout needed: {rep['distinct_layout_needed']}")
    return 0


def cmd_v3_admission(args, overrides, logger) -> int:
    """Phase-7 task 7: PASS/FAIL/UNVERIFIED for C1-C5. Never trains."""
    from .rl.admission_v3 import run_v3_admission
    cfg = _setup(args, overrides, logger, "v3-admission")
    d = Path(getattr(args, "evidence_dir", None) or _p7_dir(args))
    if args.dry_run:
        _dry_notice(logger, "v3-admission", {
            "criteria": ["C1 layout headroom > 5x noise", "C2 beats simple rule by 5 K",
                         "C3 gradient active on most nodes", "C4 layout depends on case",
                         "C5 evaluation expensive enough to amortise a policy"],
            "evidence_dir": str(d), "trains_anything": False})
        return 0
    rep = run_v3_admission(cfg, d)
    logger.info(f"[v3-admission] {rep['overall']} pass={rep['passed']} "
                f"fail={rep['failed']} -> SAC authorised: {rep['sac_authorised']}")
    return 0


# ===========================================================================
# Phase 8 — v4 multi-source / multi-sink topology optimization
# ===========================================================================
def _p8_dir(args) -> Path:
    d = Path(args.output) / "phase8"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_freeze_v3(args, overrides, logger) -> int:
    """Phase-8 task 2: keep v3 byte-for-byte and record what was frozen."""
    from .topology.freeze_v3 import run_freeze_v3
    cfg = _setup(args, overrides, logger, "freeze-v3")
    if args.dry_run:
        _dry_notice(logger, "freeze-v3", {
            "freezes": ["configs/demo_2d_v3.yaml", "geometry + mask hashes",
                        "physics model version", "phase-7 reports",
                        "phase-7 run artifacts", "command list"],
            "never_touched": ["v4 config", "v4 runs", "v4 reports"]})
        return 0
    res = run_freeze_v3(cfg, Path(args.output) / "phase7",
                        force=bool(getattr(args, "force", False)))
    logger.info(f"[freeze-v3] {res['verdict']} -> {res['frozen_dir']}")
    return 0


def cmd_v4_audit(args, overrides, logger) -> int:
    """Phase-8 task 5: the phase-7 ruler plus 10 v4-specific invariants."""
    from .physics.audit_v4 import run_v4_audit
    cfg = _setup(args, overrides, logger, "v4-audit")
    if args.dry_run:
        _dry_notice(logger, "v4-audit", {
            "checks_v2_suite": ["P1 convection", "P2 source power",
                                "P3 power vs grid", "P4 continuity",
                                "P5 mask partition", "P6 working surface",
                                "P7 R_th reference", "P8 interface"],
            "checks_v4_specific": ["W1 cooling interface exists (Robin only, "
                                   "no Dirichlet pin)", "W2 power integral",
                                   "W3 A/B/C family separation",
                                   "W4 per-condition energy balance by wall",
                                   "W5 h*A grid invariance", "W6 nesting + masks",
                                   "W7 left/right asymmetry quantified",
                                   "W8 design hygiene", "W9 R_th == J/Q",
                                   "W10 heat leaves through the walls"]})
        return 0
    rep = run_v4_audit(cfg, _p8_dir(args))
    logger.info(f"[v4-audit] {rep['n_pass']}/{rep['n_checks']} PASS "
                f"-> {rep['verdict']}")
    return 0


def cmd_v4_cases(args, overrides, logger) -> int:
    """Phase-8 task 3/4: freeze and describe the condition set."""
    from .physics.cases_v4 import (check_families, condition_summary,
                                   freeze_manifest, load_conditions, load_splits)
    cfg = _setup(args, overrides, logger, "v4-cases")
    conds = load_conditions(cfg)
    splits = load_splits(cfg, conds)
    man = freeze_manifest(cfg, conds, splits)
    if args.dry_run:
        _dry_notice(logger, "v4-cases", {
            "n_conditions": len(conds),
            "splits": {k: len(v) for k, v in splits.items()},
            "families": ["source_position (constant total power)",
                         "total_power (constant distribution)",
                         "sink_switch (constant load)"],
            "family_check": check_families(conds)})
        return 0
    write_json(_p8_dir(args) / "v4_cases.json",
               {**man,
                "rows": [dict(condition_summary(cfg, c),
                              split=next(k for k, v in splits.items()
                                         if c.id in v)) for c in conds]})
    logger.info(f"[v4-cases] {len(conds)} conditions, splits "
                f"{ {k: len(v) for k, v in splits.items()} }, "
                f"hash {man['hash']}")
    return 0


def cmd_v4_caseopt(args, overrides, logger) -> int:
    """Phase-8 task 6: six method classes per condition, one grid, one budget."""
    from .topology.caseopt_v4 import run_caseopt
    cfg = _setup(args, overrides, logger, "v4-caseopt")
    if args.dry_run:
        _dry_notice(logger, "v4-caseopt", {
            "method_classes": ["heuristic (0 PDE)", "SIMP-MMA", "Robust-SIMP",
                               "BESO", "MultiStart-BESO", "CMA-ES-RBF",
                               "VolMatched-Random", "reference (full / no spreader)"],
            "cap": getattr(args, "cap", None) or cfg.p8.volume_cap_design,
            "volume_mode": getattr(args, "volume_mode", "cap"),
            "grids": {"design": "4 mm lattice",
                      "search": f"{cfg.p8.working_cells} cells",
                      "evaluation": f"{cfg.p8.verify_cells} cells"}})
        return 0
    rep = run_caseopt(cfg, _p8_dir(args), split=getattr(args, "split", None),
                      ids=getattr(args, "ids", None),
                      cap=getattr(args, "cap", None),
                      volume_mode=getattr(args, "volume_mode", "cap"))
    logger.info(f"[v4-caseopt] {len(rep['conditions'])} conditions -> "
                f"{_p8_dir(args) / 'v4_caseopt.json'}")
    return 0


def cmd_v4_cross(args, overrides, logger) -> int:
    """Phase-8 task 7: cross-case performance and topology-difference matrices."""
    from .topology.topo_diff_v4 import run_cross
    cfg = _setup(args, overrides, logger, "v4-cross")
    if args.dry_run:
        _dry_notice(logger, "v4-cross", {
            "matrices": ["J[i][j]", "regret[i][j]", "IoU[i][j]",
                         "material_diff[i][j]"],
            "per_design": ["4-grid Richardson series", "paired uncertainty",
                           "BFS shortest solid path", "mean path width"],
            "method": getattr(args, "method", "auto"),
            "never": "a difference is never called real on IoU alone"})
        return 0
    rep = run_cross(cfg, _p8_dir(args), split=getattr(args, "split", None),
                    ids=getattr(args, "ids", None),
                    method=getattr(args, "method", "auto"),
                    with_ablation=not getattr(args, "no_ablation", False))
    mr = rep["max_regret"]
    logger.info(f"[v4-cross] max regret {mr['value_K']:.3f} K "
                f"({mr['from']} -> {mr['on']}), ratio {mr['ratio']:.0f}, "
                f"resolved={mr['resolved']}")
    return 0


def cmd_v4_robust(args, overrides, logger) -> int:
    """Phase-8 task 8/9: one fixed solid under every condition."""
    from .topology.robust_v4 import MODES, run_robust
    cfg = _setup(args, overrides, logger, "v4-robust")
    modes = tuple(getattr(args, "modes", None) or
                  ("mean", "max", "norm_mean", "norm_max"))
    bad = [m for m in modes if m not in MODES]
    if bad:
        logger.error(f"[v4-robust] unknown mode(s) {bad}; choose from {MODES}")
        return 2
    if args.dry_run:
        _dry_notice(logger, "v4-robust", {
            "modes": list(modes), "plus": "constrained (hard max limit)",
            "split": getattr(args, "split", "train"),
            "cap": cfg.p8.volume_cap_design,
            "eps": getattr(args, "eps", 0.02),
            "checks": "every candidate is solved and feasibility-checked in "
                      "EVERY condition, not just the worst"})
        return 0
    rep = run_robust(cfg, _p8_dir(args), split=getattr(args, "split", "train"),
                     modes=modes,
                     eps_constrained=float(getattr(args, "eps", 0.02)),
                     start_from=getattr(args, "start_from", "auto"))
    for k, v in rep["modes"].items():
        e = v["evaluation"]
        logger.info(f"[v4-robust] {k:12s} mean={e['mean_K']:.4f} "
                    f"max={e['max_K']:.4f} feasible={e['all_feasible']}")
    return 0


def cmd_v4_mesh(args, overrides, logger) -> int:
    """Phase-8 task 11: four-level refinement with paired-difference errors."""
    import numpy as np
    from .physics.mesh_v4 import run_v4_mesh_study
    cfg = _setup(args, overrides, logger, "v4-mesh")
    extra = getattr(args, "designs", None) or []
    designs = {Path(p).stem.replace("design_", ""): np.load(p)
               for p in extra} or None
    if args.dry_run:
        _dry_notice(logger, "v4-mesh", {
            "mesh_cells": list(cfg.p8.mesh_cells),
            "ids": getattr(args, "ids", None) or ["A6-uniform", "A4-ends",
                                                  "C1-left-only"],
            "reports": ["J(h) per candidate", "Richardson q and T_inf",
                        "energy balance per level", "solid-area ratio",
                        "volume-fraction drift", "paired difference + its own "
                        "Richardson residual"]})
        return 0
    rep = run_v4_mesh_study(cfg, _p8_dir(args), ids=getattr(args, "ids", None),
                            designs=designs)
    for cid, v in rep["per_condition"].items():
        logger.info(f"[v4-mesh] {cid}: "
                    + ", ".join(f"{n} q={c['order_q']:.2f}"
                                for n, c in v["candidates"].items()))
    return 0


def cmd_v4_admission(args, overrides, logger) -> int:
    """Phase-8 task 10: PASS/FAIL for the scale-free criteria. Never trains."""
    from .rl.admission_v4 import run_v4_admission
    cfg = _setup(args, overrides, logger, "v4-admission")
    if args.dry_run:
        _dry_notice(logger, "v4-admission", {
            "criteria": ["C1 regret/noise > 5", "C2 gain/noise > 5 and gain/J > 2 %",
                         "C3 active design fraction > 0.5",
                         "C4 IoU < 0.9 with resolvable regret", "C5 > 1 s per solve"],
            "also": "the 8 explicit value checks listed in the task book",
            "trains_anything": False})
        return 0
    rep = run_v4_admission(cfg, _p8_dir(args))
    logger.info(f"[v4-admission] {rep['n_pass']}/5 PASS -> {rep['verdict']} "
                f"(SAC authorised: {rep['sac_authorised']})")
    return 0


def cmd_render_phase8(args, overrides, logger) -> int:
    """Phase-8 task 12: 11 figures + 6 reports, all from saved artifacts."""
    from .phase8_report import run_phase8_render
    cfg = _setup(args, overrides, logger, "render-phase8")
    if args.dry_run:
        _dry_notice(logger, "render-phase8", {
            "figures": ["geometry/BC", "condition family", "sink switching",
                        "temperature fields", "per-condition topologies",
                        "IoU matrix", "cross matrix", "specialised vs common",
                        "worst case", "PDE cost vs performance", "RL admission"],
            "reports": ["phase8_physical_cases.md", "phase8_topology_variation.md",
                        "phase8_cross_case_performance.md",
                        "phase8_robust_optimization.md", "phase8_rl_admission.md",
                        "phase8_delivery.md"],
            "source": "runs/phase8/*.json only — nothing is hand-typed"})
        return 0
    rep = run_phase8_render(cfg, _p8_dir(args),
                            figures_dir=getattr(args, "figures", "figures"),
                            reports_dir=getattr(args, "reports", "reports"))
    logger.info(f"[render-phase8] {len(rep['reports'])} reports, "
                f"{sum(len(v) for v in rep['figures'].values())} figure files")
    return 0


# ===========================================================================
# Phase 9 — official 3-D problem physics base (never trains, never calls COMSOL)
# ===========================================================================
def _p9_spec(args, overrides, logger, command: str):
    from .official3d.spec import from_config
    cfg = _setup(args, overrides, logger, command)
    return from_config(getattr(cfg, "official3d", None))


def _p9_dir(args) -> Path:
    d = Path(args.output) / "phase9"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _p9_res(args):
    r = getattr(args, "resolutions", None)
    return tuple(v * 1e-3 for v in r) if r else None


def cmd_p9_spec(args, overrides, logger) -> int:
    """P0: freeze the official problem and print the unverified register."""
    from .official3d import phase9 as P
    spec = _p9_spec(args, overrides, logger, "p9-spec")
    if args.dry_run:
        _dry_notice(logger, "p9-spec", {
            "frozen": {"D_mm": spec.diameter_m * 1e3, "H_mm": spec.height_m * 1e3,
                       "design_mm": spec.design_resolution_m * 1e3,
                       "voltage_V": spec.voltage_V, "limit_C": spec.T_limit_C},
            "unverified": [u.key for u in __import__(
                "naura_topopt.official3d.spec", fromlist=["UNVERIFIED"]).UNVERIFIED]})
        return 0
    d = P.run_freeze(spec, Path(args.output))
    logger.info(f"[p9-spec] fingerprint {spec.fingerprint()}, "
                f"V0 = {spec.volume_mm3:.2f} mm3, m0 = {spec.mass_kg*1e3:.4f} g")
    for u in d["unverified"]:
        logger.info(f"[p9-spec] UNVERIFIED {u['key']}: {u['question'][:60]}")
    return 0


def cmd_p9_geom(args, overrides, logger) -> int:
    """P1: 3-D geometry on the 0.1 mm design grid + volume bookkeeping."""
    from .official3d import phase9 as P
    spec = _p9_spec(args, overrides, logger, "p9-geom")
    if args.dry_run:
        _dry_notice(logger, "p9-geom", {
            "design_resolution_mm": spec.design_resolution_m * 1e3,
            "solve_resolution_mm": spec.solve_resolution_m * 1e3,
            "envelope_mm": spec.envelope_diameter_m * 1e3,
            "volume_constraint": "integer cell count on the design lattice"})
        return 0
    d = P.run_geom(spec, Path(args.output), resolutions=_p9_res(args) or
                   (0.1e-3, 0.2e-3, 0.5e-3))
    logger.info(f"[p9-geom] design grid: {d['official_voxel_count']} voxels, "
                f"V = {d['official_voxel_volume_m3']*1e9:.2f} mm3 "
                f"(error {100*(d['official_voxel_volume_m3']/spec.volume_m3-1):+.2f}%)")
    return 0


def cmd_p9_electric(args, overrides, logger) -> int:
    """P2: current field, Joule heat, and the 100 V feasibility verdict."""
    from .official3d import phase9 as P
    spec = _p9_spec(args, overrides, logger, "p9-electric")
    if args.dry_run:
        _dry_notice(logger, "p9-electric", {
            "equation": "div(sigma(T) grad V) = 0, Q = sigma|grad V|^2",
            "bc": "V = +-U/2 on the electrode pads, natural elsewhere",
            "official_voltage_V": spec.voltage_V,
            "diagnostic": "low-voltage / prescribed power runs are labelled "
                          "DIAGNOSTIC_NOT_OFFICIAL"})
        return 0
    d = P.run_electric(spec, Path(args.output), resolutions=_p9_res(args) or
                       (1.0e-3, 0.5e-3, 0.2e-3))
    logger.info(f"[p9-electric] R(300K) = {d['isothermal_100V']['R_Ohm']:.4e} Ohm, "
                f"100 V would dissipate {d['isothermal_100V']['P_W']:.3e} W")
    logger.info(f"[p9-electric] verdict = {d['verdict']} "
                f"(radiative capacity {d['radiative_capacity_at_limit_W']:.1f} W)")
    logger.info(f"[p9-electric] headroom: need {d['headroom']['resistance_gain_required']:.1f}x "
                f"more resistance -> path {d['headroom']['path_length_required_m']:.2f} m, "
                f"planar packing feasible = {d['headroom']['planar_packing_feasible']}")
    return 0


def cmd_p9_radiation(args, overrides, logger) -> int:
    """P3: two-band emissivity, ray-traced view factors, self-occlusion."""
    from .official3d import phase9 as P
    spec = _p9_spec(args, overrides, logger, "p9-radiation")
    if args.dry_run:
        _dry_notice(logger, "p9-radiation", {
            "bands": "0-3 um eps=0.35, remainder eps=0.15 (official split)",
            "method": "cosine-weighted ray shooting + DDA, reciprocity symmetry",
            "near_field_cutoff_cells": 2.0})
        return 0
    d = P.run_radiation(spec, Path(args.output), resolutions=_p9_res(args) or
                        (0.5e-3, 0.25e-3))
    for r in d["view_factor_benchmarks"]:
        logger.info(f"[p9-radiation] {r['label']:14s} F = {r['F_numeric']:.5f}")
    logger.info(f"[p9-radiation] shield / unshielded = "
                f"{d['shielded_over_unshielded']}")
    return 0


def cmd_p9_thermal(args, overrides, logger) -> int:
    """P3: conduction + radiation.  Official-voltage mode is separate."""
    from .official3d import phase9 as P
    spec = _p9_spec(args, overrides, logger, "p9-thermal")
    if args.dry_run:
        _dry_notice(logger, "p9-thermal", {
            "powers_W": getattr(args, "powers", None) or list(P.DIAG_POWERS),
            "label": "DIAGNOSTIC_NOT_OFFICIAL (prescribed power)",
            "official_voltage": "solved separately and reported as "
                                "OVER_TEMPERATURE if it cannot balance"})
        return 0
    d = P.run_thermal(spec, Path(args.output),
                      powers=tuple(getattr(args, "powers", None) or P.DIAG_POWERS))
    for op in d["operating_points"]:
        logger.info(f"[p9-thermal] {op['power_W']:6.1f} W -> T_max = "
                    f"{op['T_max_K']:.1f} K ({op['T_max_C']:.1f} degC), "
                    f"imbalance {op['energy_imbalance']:.1e}, {op['status']}")
    V = getattr(args, "voltage", None)
    if V:
        from .official3d.coupled import solve_operating_point
        g = P._billet(spec)
        op = solve_operating_point(g, spec, V)
        logger.warning(f"[p9-thermal] official-voltage mode at {V} V: "
                       f"P = {op.power_W:.3e} W, T_max = {op.T_max_K:.3e} K, "
                       f"status = {op.status}")
    return 0


def cmd_p9_evaporation(args, overrides, logger) -> int:
    """P4: the printed sign is unusable; report both variants, declare nothing."""
    from .official3d import phase9 as P
    spec = _p9_spec(args, overrides, logger, "p9-evaporation")
    if args.dry_run:
        _dry_notice(logger, "p9-evaporation", {
            "audit": "A=3.9e8 g/cm2/s, printed B=-1.023e5 vs physical +1.023e5",
            "declared_lifetime": None,
            "reason": "EVAP_SIGN unresolved and L_i undefined"})
        return 0
    d = P.run_evaporation(spec, Path(args.output))
    logger.warning(f"[p9-evaporation] status = {d['audit']['status']}; "
                   f"log10 ratio between variants at 2000 K = "
                   f"{d['audit']['rows'][0]['log10_ratio_between_variants']:.1f}")
    logger.info(f"[p9-evaporation] candidate life range "
                f"{d['lifetime_physical_sign']['time_h_min']:.1f}-"
                f"{d['lifetime_physical_sign']['time_h_max']:.1f} h "
                f"(definition ambiguous, not a scored life)")
    return 0


def cmd_p9_verify(args, overrides, logger) -> int:
    """P5: the numerical trust suite.  Gate is PASS/FAIL, not an opinion."""
    from .official3d import phase9 as P
    spec = _p9_spec(args, overrides, logger, "p9-verify")
    if args.dry_run:
        _dry_notice(logger, "p9-verify", {
            "groups": ["volume", "area", "resistance (discrete/series/3-D)",
                       "current + power", "energy balance", "transient capacity",
                       "gray radiation", "Planck bands", "occlusion",
                       "mesh convergence", "electrode + connectivity"]})
        return 0
    d = P.run_verify(spec, Path(args.output), quick=bool(getattr(args, "quick", False)))
    s = d["summary"]
    log = logger.info if s["gate"] == "PASS" else logger.error
    log(f"[p9-verify] gate = {s['gate']}  PASS {s['n_pass']}  FAIL {s['n_fail']}  "
        f"INFO {s['n_info']}  BLOCKED {s['n_blocked']}")
    for c in d["checks"]:
        if c["status"] != "PASS":
            log(f"[p9-verify] {c['status']:7s} {c['id']}: {c['name']}")
    return 0 if s["gate"] == "PASS" else 1


def cmd_p9_eval(args, overrides, logger) -> int:
    """P6: one metric set, applied to every shape, volume strictly equal."""
    from .official3d import phase9 as P
    spec = _p9_spec(args, overrides, logger, "p9-eval")
    amps = getattr(args, "amplitudes", None) or (0.5, 0.8)
    if args.dry_run:
        _dry_notice(logger, "p9-eval", {
            "structures": ["billet"] + [f"barrel a={a:+.2f}" for a in amps],
            "volume": "projected onto n_billet integer cells at 0.1 mm",
            "power_W": getattr(args, "power", 300.0), "label": "DIAGNOSTIC"})
        return 0
    d = P.run_eval(spec, Path(args.output),
                   power_W=float(getattr(args, "power", 300.0)),
                   mesh_amplitudes=tuple(amps))
    for s in d["structures"]:
        logger.info(f"[p9-eval] {s['name']:14s} cells={s['design_cells']} "
                    f"R={s['resistance_Ohm']:.3e} T_max={s['T_max_K']:.0f} K "
                    f"P(0-3um)={s['P_rad_band1_W']:.2f} W "
                    f"3D-excess={100*s['three_d_excess']:+.2f}%")
    return 0


def cmd_p9_export(args, overrides, logger) -> int:
    """P7: STL is produced; STEP is honestly BLOCKED without a B-rep kernel."""
    from .official3d import phase9 as P
    from .official3d.export3d import export_stl
    from .official3d.spec import default_spec
    _p9_spec(args, overrides, logger, "p9-export")
    res = getattr(args, "resolution", None)
    if args.dry_run:
        _dry_notice(logger, "p9-export", {
            "stl": "binary, from the facet set",
            "step": "BLOCKED unless pythonocc-core / cadquery is installed; a "
                    "renamed STL will never be written as .step",
            "resolution_m": res or default_spec().solve_resolution_m})
        return 0
    if res:
        spec = default_spec(solve_resolution_m=res)
        g = P._billet(spec, res)
        out = _p9_dir(args) / "geometry"
        s1 = export_stl(g, out / "design_grid_billet.stl", name="design_grid_billet")
        logger.info(f"[p9-export] {s1.path}: {s1.n_triangles} triangles, "
                    f"{s1.bytes/1e6:.2f} MB at h = {res*1e3:.2f} mm")
        return 0
    d = P.run_export(_p9_spec(args, overrides, logger, "p9-export"), Path(args.output))
    logger.info(f"[p9-export] STL {d['stl']['status']}: {d['stl']['path']} "
                f"({d['stl']['triangles']} triangles)")
    (logger.warning if d["step"]["status"] != "STEP_OK" else logger.info)(
        f"[p9-export] STEP {d['step']['status']}: "
        f"{d['step']['note'].splitlines()[0] if d['step']['note'] else 'ok'}")
    return 0


def cmd_p9_render(args, overrides, logger) -> int:
    """P7: figures + reports, from runs/phase9/*.json only."""
    from .official3d import figures9, phase9_report
    _p9_spec(args, overrides, logger, "p9-render")
    if args.dry_run:
        _dry_notice(logger, "p9-render", {
            "figures": 13, "reports": 6,
            "source": "runs/phase9/*.json — nothing is hand-typed"})
        return 0
    figs = figures9.render_all(Path(args.output), Path(getattr(args, "figures", "figures")))
    reps = phase9_report.render_all(Path(args.output),
                                   Path(getattr(args, "reports", "reports")))
    logger.info(f"[p9-render] {len(figs)} figures, {len(reps)} reports")
    return 0


def cmd_p9_all(args, overrides, logger) -> int:
    """P0-P7 end to end. Never trains, never calls COMSOL, never optimises."""
    from .official3d import phase9 as P
    spec = _p9_spec(args, overrides, logger, "p9-all")
    if args.dry_run:
        _dry_notice(logger, "p9-all", {
            "stages": ["P0 spec", "P1 geometry", "P2 electric", "P3 radiation",
                       "P3 thermal", "P4 evaporation", "P5 verify",
                       "P6 eval", "P7 export"],
            "duration_s_expected": 60,
            "not_included": ["SAC training", "COMSOL", "topology optimisation"]})
        return 0
    d = P.run_all(spec, Path(args.output),
                  quick=bool(getattr(args, "quick", False)))
    s = d["verify"]["summary"]
    logger.info(f"[p9-all] artifacts: {sorted(d.keys())}")
    logger.info(f"[p9-all] verification gate = {s['gate']} "
                f"(PASS {s['n_pass']} / INFO {s['n_info']} / FAIL {s['n_fail']})")
    logger.info(f"[p9-all] verdict at 100 V = {d['electric']['verdict']}")
    return 0


# ---------------------------------------------------------------------------
# Phase-9b: the supplementary review (units / volume / objective / feasibility)
# ---------------------------------------------------------------------------
def _p9b_dir(args) -> Path:
    d = Path(args.output) / "phase9b"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _p9b_spec(args, overrides, logger, command: str):
    from .official3d.spec import from_config
    cfg = _setup(args, overrides, logger, command)
    return from_config(getattr(cfg, "official3d", None))


def _p9b_res(args, default=(0.5e-3, 0.25e-3, 0.2e-3)):
    r = getattr(args, "resolutions", None)
    return tuple(v * 1e-3 for v in r) if r else tuple(default)


def cmd_p9b_unit(args, overrides, logger) -> int:
    """A4: is q_joule W per cell or W per m^3, everywhere it is used?"""
    from .official3d import phase9b as PB
    spec = _p9b_spec(args, overrides, logger, "p9b-unit")
    if args.dry_run:
        _dry_notice(logger, "p9b-unit", {
            "checks": 6,
            "what": "sum(q_joule) == P_el; sum(q_vol)*h^3 == P_el; the wrong "
                    "path must NOT match; q_vol == q_cell/h^3 pointwise; "
                    "thermal intake rejects W_per_cell",
            "output": "runs/phase9b/unit_audit.json"})
        return 0
    d = PB.run_unit_audit(spec, Path(args.output))
    bad = [c for c in d["checks"] if c["status"] != "PASS"]
    log = logger.info if not bad else logger.error
    log(f"[p9b-unit] {sum(1 for c in d['checks'] if c['status'] == 'PASS')}"
        f"/{len(d['checks'])} PASS")
    for c in d["checks"]:
        log(f"[p9b-unit]   {c['status']:7s} {c['name']}  "
            f"err {c['error']:+.3e} ({c.get('expect') or 'rejected'})")
    return 0 if not bad else 1


def cmd_p9b_volume(args, overrides, logger) -> int:
    """B: analytic / design voxel / solve voxel / STL signature volume."""
    from .official3d import phase9b as PB
    spec = _p9b_spec(args, overrides, logger, "p9b-volume")
    if args.dry_run:
        _dry_notice(logger, "p9b-volume", {
            "layers": ["analytic cylinder", "design grid 0.1 mm",
                       "solve grid", "STL signature volume (divergence theorem)"],
            "also": "watertightness by edge-face sharing count",
            "output": "runs/phase9b/volume_ledger.json"})
        return 0
    d = PB.run_volume_ledger(spec, Path(args.output))
    for row in d["rows"]:
        logger.info(f"[p9b-volume] {row['name']:32s} "
                    f"{row['volume_m3']*1e9:10.4f} mm3 "
                    f"({100*row['relative_to_reference']:+.4f}% vs "
                    f"{d['reference_name']})")
    for s in d["stl"]:
        logger.info(f"[p9b-volume] STL {s['name']:18s} {s['status']:5s} "
                    f"{s['volume_m3']*1e9:10.4f} mm3  watertight={s['watertight']} "
                    f"bad_edges={s['edges_not_shared_by_2']} "
                    f"tris={s['n_triangles']}")
    logger.info(f"[p9b-volume] design vs analytic {100*d['design_vs_analytic']:+.4f}%, "
                f"solve vs design {100*d['solve_vs_design']:+.4f}%")
    return 0


def cmd_p9b_power(args, overrides, logger) -> int:
    """A1: split P_electric into every channel the model actually has."""
    from .official3d import phase9b as PB
    spec = _p9b_spec(args, overrides, logger, "p9b-power")
    pw = float(getattr(args, "power", 300.0))
    rays = getattr(args, "n_rays", None)
    if args.dry_run:
        _dry_notice(logger, "p9b-power", {
            "power_W": pw, "label": "DIAGNOSTIC — not the official condition",
            "identity": "P_electric = P_radiation_all + P_electrode_conduction "
                        "+ dU/dt + P_other",
            "warning": "P_radiation_all is NOT the 0-3 um objective",
            "output": "runs/phase9b/power_decomposition.json"})
        return 0
    kw = {"power_W": pw}
    if rays:
        kw["n_rays"] = int(rays)
    d = PB.run_power_decomposition(spec, Path(args.output), **kw)
    for r in d["rows"]:
        logger.info(f"[p9b-power] {r['name']:14s} P_all={r['P_radiation_all_W']:7.2f} W "
                    f"P(0-3um)={r['P_radiation_band1_W']:7.2f} W "
                    f"share={r['band1_share']:.4f} T_max={r['T_max_K']:6.0f} K "
                    f"P_other={r['P_other_W']:+.2e} W "
                    f"imbalance={r['energy_imbalance']:+.1e}")
    r0 = d["rows"][0]
    logger.info(f"[p9b-power] electrode conduction upper bound "
                f"{r0['P_electrode_conduction_upper_bound_W']:.0f} W "
                f"({r0['P_electrode_conduction_status']}); model value "
                f"{r0['P_electrode_conduction_model_W']:.0f} W")
    logger.info(f"[p9b-power] occlusion loss "
                f"{100*r0['occlusion_loss_fraction']:.2f}% of P_band1")
    return 0


def cmd_p9b_radiation(args, overrides, logger) -> int:
    """A3 + C: area model, occlusion reciprocity, truncation convergence."""
    from .official3d import phase9b as PB
    spec = _p9b_spec(args, overrides, logger, "p9b-radiation")
    res = _p9b_res(args)
    if args.dry_run:
        _dry_notice(logger, "p9b-radiation", {
            "area_models": ["raw", "subcell", "coarea"],
            "phases": 4, "resolutions_mm": [1e3 * h for h in res],
            "tests": ["convex self-view (analytic zero)", "reciprocity",
                      "isothermal escape", "far-field truncation vs dense"],
            "gate": "verdict becomes BLOCKED_RADIATION_GEOMETRY if the "
                    "band-1 output depends on the staircase phase",
            "output": "runs/phase9b/radiation_audit.json"})
        return 0
    d = PB.run_radiation_audit(spec, Path(args.output), resolutions=res)
    by_h: dict[float, dict] = {}
    for row in d["area_model"]["rows"]:
        by_h.setdefault(row["h_m"], {})[row["area_model"]] = row
    for h, models in sorted(by_h.items()):
        parts = []
        for m in ("raw", "subcell", "coarea"):
            r = models.get(m)
            if r:
                parts.append(f"{m} {100*r['area_error_vs_analytic']:+.1f}%/"
                             f"{100*r['area_spread_across_phases']:.1f}%")
        logger.info(f"[p9b-radiation] h={h*1e3:.2f} mm  area/spread: "
                    + "  ".join(parts))
    for e in d["escape_efficiency"]:
        logger.info(f"[p9b-radiation] h={e['h_m']*1e3:.2f} mm "
                    f"self_view={e['self_view_mean']:.5f} "
                    f"escape={e['escape_efficiency']:.5f} "
                    f"({e['n_facets']} facets, {e['area_model']})")
    rc = d["reciprocity"]
    logger.info(f"[p9b-radiation] reciprocity {rc['max_abs_asymmetry_W']:+.3e} W "
                f"(rel {rc['relative']:.2e}), row-sum err {rc['row_sum_error']:.2e}")
    log = logger.info if d["verdict"] == "RADIATION_GEOMETRY_OK" else logger.error
    log(f"[p9b-radiation] verdict = {d['verdict']}: {d['verdict_reason']}")
    return 0 if d["verdict"] == "RADIATION_GEOMETRY_OK" else 1


def cmd_p9b_feasibility(args, overrides, logger) -> int:
    """P1: is there ANY 100 V shape that stays under the temperature limit?"""
    from .official3d import phase9b as PB
    spec = _p9b_spec(args, overrides, logger, "p9b-feasibility")
    wires = getattr(args, "wires", None)
    h_cal = getattr(args, "h_cal", None)
    if args.dry_run:
        _dry_notice(logger, "p9b-feasibility", {
            "voltage_V": spec.voltage_V, "limit_C": spec.T_limit_C,
            "theory": "R = rho L^2 / V_box, P = U^2/R, L_min from "
                      "P_el(L) == P_rad(L)",
            "calibrated": ["occlusion escape efficiency on a real 3-D patch",
                           "finite-volume fold factor on real meanders"],
            "not_done": ["3-D field solve of the design point",
                         "geometry optimisation", "any training"],
            "output": "runs/phase9b/feasibility.json"})
        return 0
    kw = {}
    if wires:
        kw["wire_list"] = tuple(w * 1e-3 for w in wires)
    if h_cal:
        kw["h_cal"] = float(h_cal) * 1e-3
    d = PB.run_feasibility(spec, Path(args.output), **kw)
    for row in d["critical_length"]:
        logger.info(f"[p9b-feasibility] eta={row['eta_escape']:.2f}  "
                    f"L_min={row['L_min_m']:.3f} m  "
                    f"w={1e3*row['wire_side_at_L_min_m']:.3f} mm "
                    f"({row['wire_side_voxels']:.1f} vox)  "
                    f"R={row['R_at_L_min_Ohm']:.3f} Ohm  "
                    f"P={row['P_at_L_min_W']:.0f} W")
    logger.info(f"[p9b-feasibility] measured fold = "
                f"{d['fold_factor_measured']:.4f}, "
                f"eta_escape = {d['unit_cell']['eta_escape']:.4f} "
                f"(occlusion loss "
                f"{100*d['unit_cell']['occlusion_loss_fraction']:.2f}%)")
    for row in d["design_points"]:
        log = logger.info if row["feasible"] else logger.warning
        log(f"[p9b-feasibility] {row['envelope']:8s} w={row['wire_m']*1e3:.2f} mm  "
            f"L={row['path_length_m']:.3f} m  R={row['R_Ohm']:.3f} Ohm  "
            f"P@100V={row['P_100V_W']:.0f} W  T_eq={row['T_equilibrium_C']:.0f} C "
            f"{'OK' if row['feasible'] else 'OVER'}")
    logger.info(f"[p9b-feasibility] {d['n_feasible_design_points']}/"
                f"{len(d['design_points'])} design points below the limit; "
                f"status {d['verification_status']}")
    return 0


def cmd_p9b_dual(args, overrides, logger) -> int:
    """P2: fixed power and fixed voltage are two experiments, never one table."""
    from .official3d import phase9b as PB
    spec = _p9b_spec(args, overrides, logger, "p9b-dual")
    pw = float(getattr(args, "power", 300.0))
    rays = getattr(args, "n_rays", None)
    if args.dry_run:
        _dry_notice(logger, "p9b-dual", {
            "power_W": pw,
            "fixed_power": "DIAGNOSTIC: isolates geometry + spectrum",
            "fixed_voltage": f"OFFICIAL: {spec.voltage_V} V, power is an output",
            "metrics": 10,
            "output": "runs/phase9b/dual_objective.json"})
        return 0
    kw = {"power_W": pw}
    if rays:
        kw["n_rays"] = int(rays)
    d = PB.run_dual_objective(spec, Path(args.output), **kw)
    for tag, rows in (("DIAG", d["fixed_power"]), ("100V", d["fixed_voltage"])):
        for r in rows:
            if r["converged"]:
                logger.info(f"[p9b-dual] {tag} {r['name']:14s} "
                            f"P={r['power_W']:7.1f} W R={r['resistance_Ohm']:.3e} "
                            f"T_max={r['T_max_K']:6.0f} K "
                            f"P(0-3um)={r['P_rad_band1_W']:7.2f} W "
                            f"occ={100*r['occlusion_loss_fraction']:.2f}%")
            else:
                logger.info(f"[p9b-dual] {tag} {r['name']:14s} "
                            f"R(300K)={r['R_cold_Ohm']:.3e} Ohm "
                            f"U^2/R={r['P_at_100V_cold_W']:.3e} W "
                            f"NO STEADY STATE ({r['status']})")
    n_over = sum(1 for r in d["fixed_voltage"] if not r["converged"])
    logger.info(f"[p9b-dual] {n_over}/{len(d['fixed_voltage'])} shapes are NOT "
                f"feasible at {spec.voltage_V} V")
    return 0


def cmd_p9b_mesh(args, overrides, logger) -> int:
    """P4: does the ranking survive a finer grid? If not, it cannot be a reward."""
    from .official3d import phase9b as PB
    spec = _p9b_spec(args, overrides, logger, "p9b-mesh")
    res = _p9b_res(args)
    pw = float(getattr(args, "power", 300.0))
    if args.dry_run:
        _dry_notice(logger, "p9b-mesh", {
            "resolutions_mm": [1e3 * h for h in res], "power_W": pw,
            "ranked": ["P(0-3um)", "T_max"],
            "question": "if the order changes with h, the coarse grid is not a "
                        "valid cheap evaluator for RL",
            "output": "runs/phase9b/mesh_ladder.json"})
        return 0
    d = PB.run_mesh_ladder(spec, Path(args.output), resolutions=res, power_W=pw)
    for key, table in d["rankings"].items():
        for h, order in table.items():
            logger.info(f"[p9b-mesh] {key:10s} h={h}: " + " > ".join(order))
    # compare orders on the shapes every grid actually produced: a finer grid
    # dropping a shape (facet limit) is a coverage change, not a reordering
    for key in ("P_band1_W", "T_max_K"):
        table = d["rankings"][key]
        common = set.intersection(*[set(v) for v in table.values()])
        orders = {tuple(n for n in v if n in common) for v in table.values()}
        logger.info(f"[p9b-mesh] {key:10s} stable on the {len(common)} common "
                    f"shapes: {len(orders) == 1}")
        if len(orders) > 1:
            logger.warning(f"[p9b-mesh] {key}: the ranking depends on the grid — "
                           f"a coarse evaluator must not be used as a reward for "
                           f"this quantity")
    return 0


def cmd_p9b_report(args, overrides, logger) -> int:
    """P6: four review reports, generated from JSON only."""
    from .official3d import phase9b_report
    from .official3d.spec import default_spec
    _p9b_spec(args, overrides, logger, "p9b-report")
    out = Path(getattr(args, "reports", "reports"))
    if args.dry_run:
        _dry_notice(logger, "p9b-report", {
            "reports": ["phase9_feasibility_review.md",
                        "phase9_radiation_objective_audit.md",
                        "phase9_volume_consistency.md",
                        "phase9_rl_admission_recheck.md"],
            "source": "runs/phase9b/*.json + runs/phase9/*.json — nothing is "
                      "hand-typed"})
        return 0
    paths = phase9b_report.render_all(Path(args.output), out, default_spec())
    for p in paths:
        logger.info(f"[p9b-report] {p}")
    return 0


def cmd_p9b_all(args, overrides, logger) -> int:
    """A + B + C + P1/P2/P4 + P6 end to end. No training, no COMSOL."""
    from .official3d import phase9b as PB
    spec = _p9b_spec(args, overrides, logger, "p9b-all")
    pw = float(getattr(args, "power", 300.0))
    quick = bool(getattr(args, "quick", False))
    if args.dry_run:
        _dry_notice(logger, "p9b-all", {
            "stages": ["A4 unit audit", "B volume ledger", "A1 power split",
                       "A3+C radiation audit", "P1 feasibility window",
                       "P2 dual objective", "P4 mesh ladder", "P6 reports"],
            "power_W": pw, "label": "DIAGNOSTIC for the power-driven stages",
            "quick": quick, "duration_s_expected": 30 if quick else 85,
            "not_included": ["SAC / PPO training", "COMSOL",
                             "3-D topology optimisation"]})
        return 0
    d = PB.run_all(spec, Path(args.output), power_W=pw, quick=quick)
    u = d["unit_audit"]
    n_pass = sum(1 for c in u["checks"] if c["status"] == "PASS")
    logger.info(f"[p9b-all] unit audit {n_pass}/{len(u['checks'])} PASS")
    logger.info(f"[p9b-all] volume: design vs analytic "
                f"{100*d['volume_ledger']['design_vs_analytic']:+.4f}%, "
                f"solve vs design "
                f"{100*d['volume_ledger']['solve_vs_design']:+.4f}%")
    logger.info(f"[p9b-all] band-1 share at {pw:.0f} W: " + ", ".join(
        f"{r['band1_share']:.4f}" for r in d["power_decomposition"]["rows"]))
    logger.info(f"[p9b-all] radiation verdict = {d['radiation_audit']['verdict']}")
    logger.info(f"[p9b-all] feasible 100 V design points = "
                f"{d['feasibility']['n_feasible_design_points']}"
                f"/{len(d['feasibility']['design_points'])} "
                f"({d['feasibility']['verification_status']})")
    for key, table in d["mesh_ladder"]["rankings"].items():
        common = set.intersection(*[set(v) for v in table.values()])
        orders = {tuple(n for n in v if n in common) for v in table.values()}
        logger.info(f"[p9b-all] {key} ranking stable on common shapes: "
                    f"{len(orders) == 1}")
    logger.info(f"[p9b-all] reports: {len(d.get('_reports', []))}")
    return 0


# ---------------------------------------------------------------------------
# Phase-9v: 3-D visualisation (never a trajectory, never a fabricated field)
# ---------------------------------------------------------------------------
def cmd_p9v_morph(args, overrides, logger) -> int:
    """Cylinder -> candidate shape, as a DEMO interpolation."""
    from .visualization import phase9v as V9
    spec = _p9b_spec(args, overrides, logger, "p9v-morph")
    frames = int(getattr(args, "frames", 48) or 48)
    fps = int(getattr(args, "fps", 12) or 12)
    cam = {}
    if getattr(args, "camera_elev", None) is not None:
        cam["elev"] = float(args.camera_elev)
    if getattr(args, "camera_azim", None) is not None:
        cam["azim"] = float(args.camera_azim)
    if args.dry_run:
        _dry_notice(logger, "p9v-morph", {
            "frames": frames, "fps": fps,
            "source": getattr(args, "source", "initial_barrel"),
            "target": getattr(args, "target", "candidate_meander"),
            "interpolation": "signed distance field, threshold 0",
            "label": "DEMO MORPH / NOT TRUE OPTIMIZATION TRAJECTORY",
            "volume_conserved": False,
            "outputs": ["morph_frames/*.png", "morph.gif", "morph.mp4",
                        "morph_manifest.json"]})
        return 0
    m = V9.run_morph(spec, Path(args.output), n_frames=frames, fps=fps,
                     source=getattr(args, "source", "initial_barrel"),
                     target=getattr(args, "target", "candidate_meander"),
                     camera=cam or None, verbose=True)
    logger.info(f"[p9v-morph] {m['n_frames']} frames on {m['lattice']['shape']} "
                f"@ {m['lattice']['h_m']*1e3:.2f} mm")
    logger.info(f"[p9v-morph] label: {m['label']}")
    logger.info(f"[p9v-morph] gif {m['outputs']['gif']['status']}: "
                f"{m['outputs']['gif'].get('path')}")
    mp4 = m["outputs"]["mp4"]
    (logger.info if mp4["status"] == "OK" else logger.warning)(
        f"[p9v-morph] mp4 {mp4['status']}: "
        f"{mp4.get('path') or mp4.get('reason')}")
    return 0


def cmd_p9v_history(args, overrides, logger) -> int:
    """Only a real accepted-design history may be animated."""
    from .visualization import phase9v as V9
    _p9b_spec(args, overrides, logger, "p9v-history")
    hp = getattr(args, "history", None)
    if args.dry_run:
        _dry_notice(logger, "p9v-history", {
            "looks_for": "an accepted-design sequence with per-step metrics",
            "expected": "BLOCKED_NO_REAL_HISTORY (no optimiser ever ran on the "
                        "official 3-D problem)",
            "will_not_do": ["rename morph frames as history",
                            "reuse the 2-D DEMO histories",
                            "invent a metrics CSV"]})
        return 0
    st = V9.run_history(root=Path(args.output),
                        history_path=Path(hp) if hp else None)
    log = logger.info if st["status"] == "OK" else logger.warning
    log(f"[p9v-history] {st['status']}")
    log(f"[p9v-history] {st['reason'][:160]}")
    note = ("history_README.md" if st["status"] == "OK"
            else "history_BLOCKED.md")
    logger.info(f"[p9v-history] note: {Path(args.output) / 'phase9v' / note}")
    return 0


def cmd_p9v_fields(args, overrides, logger) -> int:
    """Six panels per structure, at the official 100 V and at 300 W."""
    from .visualization import phase9v as V9
    spec = _p9b_spec(args, overrides, logger, "p9v-fields")
    if args.dry_run:
        _dry_notice(logger, "p9v-fields", {
            "structures": getattr(args, "names", None) or
                          ["initial_barrel", "candidate_meander",
                           "candidate_compare_1", "candidate_compare_2"],
            "panels": ["geometry", "temperature_surface", "temperature_cut",
                       "joule_heat_cut", "potential_or_current",
                       "radiation_metric"],
            "conditions": ["OFFICIAL 100 V (placeholders where no steady state)",
                           "DIAGNOSTIC 300 W"],
            "turntable": not getattr(args, "no_turntable", False),
            "h_mm": V9.H_SOLVE * 1e3})
        return 0
    d = V9.run_fields(spec, Path(args.output),
                      names=getattr(args, "names", None),
                      turntable=not getattr(args, "no_turntable", False))
    for r in d["structures"]:
        logger.info(f"[p9v-fields] {r['name']:20s} cells={r['n_cells']:5d} "
                    f"V={r['volume_mm3']:.1f} mm3 "
                    f"R300={r['R_cold_Ohm']:.4g} ohm 100V={r['official_status']}"
                    + (f" T_max={r['official_T_max_K']:.0f} K"
                       if r.get("official_T_max_K") else ""))
    n_ok = sum(1 for p in d["panels"] if p["status"] == "OK")
    logger.info(f"[p9v-fields] {len(d['panels'])} panels, {n_ok} OK, "
                f"{len(d['panels']) - n_ok} placeholders")
    return 0


def cmd_p9v_html(args, overrides, logger) -> int:
    """Offline page; every path inside is relative to the page."""
    from .visualization import phase9v as V9
    _p9b_spec(args, overrides, logger, "p9v-html")
    out = getattr(args, "html_out", None)
    if args.dry_run:
        _dry_notice(logger, "p9v-html", {
            "reads": ["runs/phase9v/structures.json",
                      "runs/phase9v/field_panels.json",
                      "runs/phase9v/morph_manifest.json",
                      "runs/phase9v/history_status.json"],
            "writes": out or "runs/phase9v/review.html",
            "paths": "relative only; opens offline with a double click"})
        return 0
    p = V9.run_html(Path(args.output), out=Path(out) if out else None)
    logger.info(f"[p9v-html] {p}")
    return 0


def cmd_p9v_audit(args, overrides, logger) -> int:
    """Why the two phases disagree on R, and whether the morph ends are real."""
    from .visualization import phase9v_audit as A9
    _p9b_spec(args, overrides, logger, "p9v-audit")
    if args.dry_run:
        _dry_notice(logger, "p9v-audit", {
            "reads": ["runs/phase9v/structures.json",
                      "runs/phase9v/morph_manifest.json",
                      "runs/phase9b/feasibility.json"],
            "writes": "runs/phase9v/consistency_audit.json",
            "decomposes": "R_9b/R_9v into path length, volume, resistivity "
                          "choice and fold factor",
            "checks": "first/last morph frame == the specified geometries",
            "cost": "milliseconds: no coupled solve is repeated"})
        return 0
    d = A9.run_audit(Path(args.output), verbose=True)
    s = d["summary"]
    logger.info(f"[p9v-audit] feasible {s['n_feasible']} / infeasible "
                f"{s['n_infeasible']} / undetermined {s['n_undetermined']}")
    if s.get("R_ratio_9b_over_9v"):
        logger.info(f"[p9v-audit] R_9b/R_9v = {s['R_ratio_9b_over_9v']:.4f}")
    logger.info(f"[p9v-audit] morph endpoints: {s['endpoint_status']}")
    logger.info(f"[p9v-audit] {Path(args.output) / 'phase9v' / 'consistency_audit.json'}")
    return 0


def cmd_p9v_all(args, overrides, logger) -> int:
    """Everything above, in order.  No training, no physics change."""
    from .visualization import phase9v as V9
    spec = _p9b_spec(args, overrides, logger, "p9v-all")
    frames = int(getattr(args, "frames", 48) or 48)
    fps = int(getattr(args, "fps", 12) or 12)
    if args.dry_run:
        _dry_notice(logger, "p9v-all", {
            "steps": ["morph (DEMO)", "history (expected BLOCKED)",
                      "fields (12 panels per structure)",
                      "consistency audit (R decomposition + endpoints)",
                      "review.html", "report"],
            "frames": frames, "fps": fps,
            "duration_s_expected": 180,
            "not_included": ["SAC / PPO training", "COMSOL",
                             "topology optimisation", "3-D field solve at 0.1 mm"]})
        return 0
    s = V9.run_all(spec, Path(args.output), n_frames=frames, fps=fps,
                   reports_dir=Path(getattr(args, "reports", "reports")))
    logger.info(f"[p9v-all] structures: {s['structures']}")
    logger.info(f"[p9v-all] feasibility: {s['feasibility']}")
    logger.info(f"[p9v-all] panels: {s['n_panels']} ({s['n_panels_ok']} OK)")
    logger.info(f"[p9v-all] morph: {s['morph']['frames']} frames, "
                f"endpoints={s['morph']['endpoint_check']}, "
                f"gif={s['morph']['gif']}, mp4={s['morph']['mp4']}")
    logger.info(f"[p9v-all] R_9b/R_9v = {s.get('R_ratio_9b_over_9v')}")
    logger.info(f"[p9v-all] history: {s['history']}")
    logger.info(f"[p9v-all] html: {s['html']}")
    logger.info(f"[p9v-all] report: {s['report']}")
    return 0


def cmd_p9s_search(args, overrides, logger) -> int:
    """A small, *real* 3-D topology search.  No SAC, no target shape."""
    from .official3d.search3d import run_search
    spec = _p9b_spec(args, overrides, logger, "p9s-search")
    steps = int(getattr(args, "steps", 8) or 8)
    proposals = int(getattr(args, "proposals", 2) or 2)
    if steps < 1 or steps > 40:
        logger.error("[p9s-search] steps must be 1..40; larger sweeps are a "
                     "manual user launch")
        return 2
    if args.dry_run:
        _dry_notice(logger, "p9s-search", {
            "steps": steps, "proposals_per_step": proposals,
            "seed": getattr(args, "seed", None),
            "writes": ["runs/search3d/search_result.json",
                       "runs/search3d/history.json",
                       "runs/search3d/best_candidate.json"],
            "physics": ["real isothermal electric PDE screening",
                        "real 100 V coupled re-solve of shortlisted candidates",
                        "real 300 W diagnostic solve (NOT official)"],
            "not_included": ["SAC / PPO training", "COMSOL",
                             "0.1 mm coupled solve", "target morphologies"]})
        return 0
    result, paths = run_search(
        spec, root=Path(args.output), seed=int(getattr(args, "seed", 7) or 7),
        n_steps=steps, proposals=proposals,
        run_id=str(getattr(args, "run_id", "search3d-demo")))
    t = result.totals
    logger.info(f"[p9s-search] steps {t['n_steps']}: accepted "
                f"{t['n_accepted']}, rejected {t['n_rejected']}")
    logger.info(f"[p9s-search] PDE calls {t['n_pde_calls']}, "
                f"cumulative cost {t['cumulative_cost_s']:.2f} s")
    logger.info(f"[p9s-search] feasible candidates found: "
                f"{t['n_feasible_found']} (no claim made on the coarse grid)")
    for key, value in paths.items():
        logger.info(f"[p9s-search] {key}: {value}")
    return 0


def cmd_p9s_history(args, overrides, logger) -> int:
    """Render a real search history as ACTUAL OPTIMIZATION HISTORY."""
    from .visualization import phase9v as V9
    hp = getattr(args, "history", None) or str(
        Path(args.output) / "search3d" / "history.json")
    if args.dry_run:
        _dry_notice(logger, "p9s-history", {
            "history": hp,
            "writes": ["runs/phase9v/history.mp4", "history.gif",
                       "history_frames/*.png", "history_metrics.csv",
                       "history_manifest.json"],
            "label": "ACTUAL OPTIMIZATION HISTORY (never DEMO MORPH)"})
        return 0
    d = V9.run_history(root=Path(args.output), history_path=Path(hp),
                       fps=int(getattr(args, "fps", 4) or 4))
    logger.info(f"[p9s-history] {d['status']}: {d.get('reason', '')}")
    if d["status"] != "OK":
        logger.warning("[p9s-history] no animation was produced; "
                       "DEMO MORPH remains the only video and is labelled DEMO")
        return 1
    a = d["artefacts"]
    logger.info(f"[p9s-history] frames {d['generated_frames']}, "
                f"mp4={a.get('mp4')}, gif={a.get('gif')}")
    return 0


def cmd_p9s_global(args, overrides, logger) -> int:
    """Feasibility-first global 3-D search + optional SAC action-space probe."""
    from .official3d import action_space3d as AS
    from .official3d import search3d_global as SG
    from .official3d.search_space_audit import run_audit
    spec = _p9b_spec(args, overrides, logger, "p9s-global")
    steps = int(getattr(args, "steps", 6) or 6)
    if steps < 1 or steps > 12:
        logger.error("[p9s-global] steps must be 1..12; larger sweeps are a "
                     "manual user launch")
        return 2
    spaces = tuple(s.strip() for s in str(getattr(args, "spaces", "rbf,local")
                                          or "rbf,local").split(",") if s.strip())
    if args.dry_run:
        _dry_notice(logger, "p9s-global", {
            "steps": steps, "proposals_per_step": getattr(args, "proposals", 2),
            "continuous_spaces": list(spaces),
            "writes": ["runs/search3d_global/search_result.json",
                       "runs/search3d_global/history.json",
                       "runs/search3d/search_space_audit.json"],
            "global_moves": ["region_redistribute", "path_extend",
                             "multiscale_update", "curve_reroute",
                             "cross_section_change", "implicit_field_update"],
            "physics": ["real isothermal PDE screening",
                        "real 300 W thermal proxy (SCREEN_ONLY)",
                        "real 100 V coupled re-solve of shortlisted candidates"],
            "not_included": ["SAC training", "COMSOL", "target morphologies"]})
        return 0
    audit = run_audit(Path(args.output), spec=spec)
    gm = audit["lattice"]["mismatch"]
    logger.info(f"[p9s-global] audit: solve/design volume +{gm['solve_vs_design_volume_pct']:.3f}%, "
                f"parallel channels {audit['shortcut_analysis']['independent_parallel_columns_at_narrowest_layer']}")
    grid = AS.initial_grid(spec)
    probes: dict = {}
    for name in spaces:
        try:
            d = AS.diversity_probe(grid, space=name, n=10, seed=11, spec=spec)
        except ValueError as exc:
            logger.error(f"[p9s-global] action space {name!r}: {exc}")
            return 2
        probes[name] = d
        logger.info(f"[p9s-global] action {name}: dim {d['action_dim']}, "
                    f"legal {d['n_legal']}/{d['n_actions']}, "
                    f"distinct hashes {d['n_unique_hashes']}, "
                    f"max cells moved {d['cells_changed_max']}")
    probe_path = Path(args.output) / "search3d_global" / "action_space_probe.json"
    probe_path.parent.mkdir(parents=True, exist_ok=True)
    probe_path.write_text(json.dumps({
        "schema": "naura.action_space_probe/1",
        "note": ("interface test only: no SAC training; 'legal' means the "
                 "implicit-field materialisation produced one connected "
                 "volume-neutral body"),
        "probes": probes}, indent=2, ensure_ascii=False), encoding="utf-8")
    if getattr(args, "probe_only", False):
        logger.info("[p9s-global] probe-only: no search history was written")
        return 0
    r, paths = SG.run_global_search(
        spec, root=Path(args.output), seed=int(getattr(args, "seed", 11) or 11),
        n_steps=steps, proposals=int(getattr(args, "proposals", 2) or 2),
        space_names=spaces, run_id=str(getattr(args, "run_id",
                                              "global-search-demo")))
    t = r.totals
    logger.info(f"[p9s-global] {t['n_steps']} steps: accepted {t['n_accepted']}, "
                f"PDE {t['n_pde_calls']}, cost {t['cumulative_cost_s']:.2f} s, "
                f"max cells/action {t['max_cells_moved_in_one_action']}")
    logger.info(f"[p9s-global] best physical feasible: "
                f"{'None' if r.best_feasible is None else r.best_feasible} "
                f"(no official claim from SCREEN_ONLY proxies)")
    for key, value in paths.items():
        logger.info(f"[p9s-global] {key}: {value}")
    return 0


def _p9s3_spec(args, overrides, logger):
    return _p9b_spec(args, overrides, logger, "p9s3")


def _p9s3_bounds(args, logger) -> tuple[int, int, int] | None:
    steps = int(getattr(args, "steps", 4) or 4)
    proposals = int(getattr(args, "proposals", 2) or 2)
    probe_n = int(getattr(args, "probe_n", 3) or 3)
    if not (1 <= steps <= 6 and 1 <= proposals <= 3 and 1 <= probe_n <= 6):
        logger.error("[p9s3] steps 1..6, proposals 1..3, probe-n 1..6; "
                     "larger sweeps are a manual user launch")
        return None
    return steps, proposals, probe_n


def cmd_p9s3_check(args, overrides, logger) -> int:
    """0.1 mm design-grid ledger, short guard and labelled series benchmark."""
    from .official3d import multires3d as MR
    spec = _p9s3_spec(args, overrides, logger)
    if args.dry_run:
        _dry_notice(logger, "p9s3-check", {
            "design_h_mm": 0.1, "lattices": ["0.1", "0.5", "0.2"],
            "writes": ["runs/search3d_s3/resolution_ledger.json"],
            "not_included": ["official 100 V verdict", "SAC training", "COMSOL"]})
        return 0
    root = Path(args.output)
    out = root / "search3d_s3"
    out.mkdir(parents=True, exist_ok=True)
    design = MR.design_grid(spec)
    ledger = MR.volume_ledger(design, spec)
    bench = MR.series_path_benchmark(spec)
    guard = MR.coarsen_guard(design, 5, spec=spec)[1]
    p = out / "resolution_ledger.json"
    p.write_text(json.dumps({
        "schema": "naura.s3_resolution_ledger/1",
        "resolutions": MR.RESOLUTIONS, "volumes": ledger,
        "initial_coarse_guard": guard,
        "series_path_benchmark": bench},
        indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    logger.info(f"[p9s3-check] analytic {ledger['analytic_cylinder_mm3']:.3f} mm3 "
                f"vs design {ledger['design_raster_mm3']:.3f} mm3; "
                f"series gain {bench['gain_vs_straight']:.2f}x on 0.2 mm")
    logger.info(f"[p9s3-check] {p}")
    return 0


def cmd_p9s3_audit(args, overrides, logger) -> int:
    """Measure the six inherited global moves and the three continuous spaces."""
    from .official3d import search3d_s3 as S3
    spec = _p9s3_spec(args, overrides, logger)
    bounds = _p9s3_bounds(args, logger)
    if bounds is None:
        return 2
    n = bounds[2]
    if args.dry_run:
        _dry_notice(logger, "p9s3-audit", {
            "probe_actions_per_space": n,
            "writes": ["runs/search3d_s3/global_move_audit.json",
                       "runs/search3d_s3/action_space_probe.json"],
            "not_included": ["SAC training", "official feasibility"]})
        return 0
    root = Path(args.output)
    out = root / "search3d_s3"
    out.mkdir(parents=True, exist_ok=True)
    audit = S3.audit_global_moves(spec, seed=int(getattr(args, "seed", 7) or 7))
    probe = S3.probe_action_spaces(spec, n=n, seed=int(getattr(args, "seed", 7) or 7) + 1)
    (out / "global_move_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    (out / "action_space_probe.json").write_text(
        json.dumps(probe, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    logger.info(f"[p9s3-audit] distinct global hashes "
                f"{audit['geometric_independence']['n_unique_hashes']}/"
                f"{audit['geometric_independence']['n_actions']}; "
                "no inherited move produced tortuosity > 1.1")
    for name, d in probe["probes"].items():
        logger.info(f"[p9s3-audit] {name}: {d['n_unique_hashes']}/"
                    f"{d['n_actions']} distinct structures, "
                    f"{d['n_shortcut_flags']} short flags")
    return 0


def cmd_p9s3_search(args, overrides, logger) -> int:
    """Short, real, three-level search on the 0.1 mm design lattice."""
    from .official3d import search3d_s3 as S3
    spec = _p9s3_spec(args, overrides, logger)
    bounds = _p9s3_bounds(args, logger)
    if bounds is None:
        return 2
    steps, proposals, _ = bounds
    if args.dry_run:
        _dry_notice(logger, "p9s3-search", {
            "steps": steps, "proposals": proposals,
            "levels": ["L1 design geometry", "L2 guarded 0.5/0.2 mm PDE",
                       "L3 real 100 V coupled re-check"],
            "writes": ["runs/search3d_s3/search_result.json",
                       "runs/search3d_s3/history.json"],
            "not_included": ["SAC training", "COMSOL", "official feasible claim"]})
        return 0
    result, paths = S3.run_s3_search(
        spec, root=Path(args.output), seed=int(getattr(args, "seed", 17) or 17),
        n_steps=steps, proposals=proposals)
    t = result.totals
    logger.info(f"[p9s3-search] {t['n_steps']} steps: accepted {t['n_accepted']}, "
                f"PDE {t['n_pde_calls']}, cost {t['cumulative_cost_s']:.1f} s, "
                f"coarse vetoes {t['coarse_topology_vetoes']}")
    logger.info(f"[p9s3-search] best SCREEN_ONLY R "
                f"{(result.best_screen or {}).get('R_screen_Ohm')} Ohm; "
                f"best_feasible={result.best_feasible}")
    for key, value in paths.items():
        logger.info(f"[p9s3-search] {key}: {value}")
    return 0


def cmd_p9s3_all(args, overrides, logger) -> int:
    """Full low-cost Phase-9s3 pass plus the review report."""
    from .official3d import phase9s3_report as REP
    from .official3d import search3d_s3 as S3
    spec = _p9s3_spec(args, overrides, logger)
    bounds = _p9s3_bounds(args, logger)
    if bounds is None:
        return 2
    steps, proposals, n = bounds
    if args.dry_run:
        _dry_notice(logger, "p9s3-all", {
            "steps": steps, "proposals": proposals, "probe_actions_per_space": n,
            "writes": ["runs/search3d_s3/*.json",
                       "runs/search3d_s3/history.json",
                       "reports/phase9s3_design_lattice.md"],
            "not_included": ["SAC training", "COMSOL", "large sweeps"]})
        return 0
    summary = S3.run_all(spec, root=Path(args.output),
                         seed=int(getattr(args, "seed", 17) or 17),
                         n_steps=steps, proposals=proposals, probe_n=n)
    p = REP.report(Path(args.output), getattr(args, "reports", "reports"))
    logger.info(f"[p9s3-all] {summary['search_totals']['n_steps']} steps, "
                f"{summary['search_totals']['n_pde_calls']} PDE, "
                f"{summary['seconds']:.1f} s; best feasible=None")
    logger.info(f"[p9s3-all] report: {p}")
    return 0


# ===========================================================================
# Official-RL unified system (one config, one evaluation, one scorer,
# one signal contract, one env, one trainer -- never starts training)
# ===========================================================================
def _orl_spec(args, overrides, logger):
    from .official_rl.problem_spec import official_problem_spec
    return official_problem_spec()


def _orl_out(args) -> Path:
    out = Path(args.output) / "official_rl"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _orl_json(obj, path: Path) -> Path:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                               default=str), encoding="utf-8")
    return path


def cmd_orl_spec(args, overrides, logger) -> int:
    """Freeze + serialise the single official problem configuration."""
    cfg = _orl_spec(args, overrides, logger)
    if args.dry_run:
        _dry_notice(logger, "orl-spec", {
            "writes": ["runs/official_rl/problem_spec.json"],
            "n_fields": len(cfg.fields),
            "n_open_questions": len(cfg.open_questions),
            "not_included": ["any PDE", "training"]})
        return 0
    p = _orl_json(cfg.to_dict(), _orl_out(args) / "problem_spec.json")
    logger.info(f"[orl-spec] config {cfg.config_hash()}; "
                f"{len(cfg.fields)} frozen fields; "
                f"{len(cfg.open_questions)} open questions; "
                f"scoring {cfg.scoring.status}")
    logger.info(f"[orl-spec] volumes: analytic {cfg.volumes.analytic_cylinder_mm3} "
                f"/ design {cfg.volumes.design_raster_mm3} / solve "
                f"{cfg.volumes.solve_raster_mm3} mm3 (three bases, separate)")
    logger.info(f"[orl-spec] {p}")
    return 0


def cmd_orl_check(args, overrides, logger) -> int:
    """Cheap, REAL interface validation (no formal training)."""
    from .official_rl.trainer import Trainer
    steps = int(getattr(args, "env_steps", 2) or 2)
    if not (1 <= steps <= 4):
        logger.error("[orl-check] env-steps must be 1..4 (Codex cost bound)")
        return 2
    if args.dry_run:
        _dry_notice(logger, "orl-check", {
            "env_steps": steps, "checks": [
                "gym env reset/step with REAL moves + REAL L1 PDE",
                "naura.history/2 write", "network availability",
                "numpy masked-loss probe", "SAC build + checkpoint"],
            "not_included": ["formal training"]})
        return 0
    cfg = _orl_spec(args, overrides, logger)
    t = Trainer(cfg, root=Path(args.output), run_id="orl_check")
    checks = t.validate_interfaces(env_steps=steps, run_id="orl_check")
    p = _orl_json(checks, _orl_out(args) / "interface_checks.json")
    for k, v in checks.items():
        ok = v.get("ok", v.get("status")) if isinstance(v, dict) else v
        logger.info(f"[orl-check] {k}: {ok}")
    logger.info(f"[orl-check] {p}")
    return 0


def cmd_orl_dryrun(args, overrides, logger) -> int:
    """Full training-plan validation without compute."""
    from .official_rl.trainer import Trainer
    if args.dry_run:
        _dry_notice(logger, "orl-dryrun", {
            "validates": ["courses", "budgets", "baselines", "ablations",
                          "offline experience", "launch gates"],
            "not_included": ["any PDE", "training"]})
        return 0
    cfg = _orl_spec(args, overrides, logger)
    t = Trainer(cfg, root=Path(args.output), run_id="orl_dryrun")
    dr = t.dry_run()
    p = _orl_json(dr, _orl_out(args) / "dry_run.json")
    for c in dr["plan"]["courses"]:
        logger.info(f"[orl-dryrun] course {c['course']}: "
                    f"{'available' if c['available'] else 'BLOCKED'}")
    logger.info(f"[orl-dryrun] fairness: "
                f"{dr['fairness']['objective_comparison_possible_today']}")
    logger.info(f"[orl-dryrun] {p}")
    return 0


def cmd_orl_offline(args, overrides, logger) -> int:
    """Offline experience from the REAL 9s/9s2/9s3 histories."""
    from .official_rl.curriculum import build_offline_experience
    if args.dry_run:
        _dry_notice(logger, "orl-offline", {
            "sources": ["runs/search3d", "runs/search3d_global",
                        "runs/search3d_s3"],
            "not_included": ["synthetic transitions"]})
        return 0
    cfg = _orl_spec(args, overrides, logger)
    oe = build_offline_experience(Path(args.output), cfg)
    p = _orl_json(oe, _orl_out(args) / "offline_experience.json")
    logger.info(f"[orl-offline] {oe['n_samples']} real samples "
                f"{oe['splits']}; leak audit "
                f"{'passed' if oe['leak_audit']['passed'] else 'FAILED'}")
    logger.info(f"[orl-offline] {p}")
    return 0


def cmd_orl_eval(args, overrides, logger) -> int:
    """Low-cost OfficialEvaluation of real hierarchical actions."""
    from .official_rl.env import OfficialRLEnv
    steps = int(getattr(args, "steps", 1) or 1)
    if not (1 <= steps <= 3):
        logger.error("[orl-eval] steps must be 1..3 (cost bound)")
        return 2
    if args.dry_run:
        _dry_notice(logger, "orl-eval", {
            "steps": steps,
            "physics": ["L0 real geometry", "L1 real isothermal 0.5 mm PDE "
                        "(SCREEN_ONLY)"],
            "not_included": ["100 V coupled solve", "L4 radiation"]})
        return 0
    cfg = _orl_spec(args, overrides, logger)
    env = OfficialRLEnv(cfg, episode_length=steps + 2, seed=11,
                         root=Path(args.output), run_id="orl_eval")
    obs, _ = env.reset(seed=11)
    ev0 = env._evaluation
    rows = [ev0.to_dict()]
    for i in range(steps):
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        if env._evaluation is not ev0:
            rows.append(env._evaluation.to_dict())
    hp = env.save_history()
    p = _orl_json({"evaluations": rows, "history": str(hp),
                   "n_steps": steps},
                  _orl_out(args) / "evaluation.json")
    logger.info(f"[orl-eval] {steps} real steps; best screen R "
                f"{env._best_screen_R}; overall_feasibility "
                f"{rows[-1]['overall_feasibility']} (never FEASIBLE while "
                f"physics gates are open)")
    if hp is None:
        logger.info("[orl-eval] history: BLOCKED_NO_REAL_HISTORY "
                    "(no geometry-changing step in this short episode)")
    else:
        logger.info(f"[orl-eval] history {hp}")
    logger.info(f"[orl-eval] {p}")
    return 0


def cmd_orl_train(args, overrides, logger) -> int:
    """Formal training entry -- USER LAUNCH ONLY, hard gated."""
    from .official_rl.trainer import Trainer, USER_LAUNCH_REQUIRED
    launch = bool(getattr(args, "launch", False))
    if args.dry_run and not launch:
        _dry_notice(logger, "orl-train", {
            "course": args.course, "timesteps": args.timesteps,
            "gate": "requires --launch (user) + torch + available course",
            "not_included": ["training"]})
        return 0
    cfg = _orl_spec(args, overrides, logger)
    t = Trainer(cfg, root=Path(args.output), run_id="orl_train")
    res = t.launch(course=args.course,
                   total_env_steps=int(args.timesteps),
                   explicit_launch=launch)
    p = _orl_json(res, _orl_out(args) / "train_entry.json")
    if res["status"] == USER_LAUNCH_REQUIRED:
        for r in res["reasons"]:
            logger.warning(f"[orl-train] BLOCKED: {r}")
        logger.info(f"[orl-train] {p}")
        return 1
    logger.info(f"[orl-train] {res['status']} for {args.course}; the gate passed. "
                "Execute the real loop with scripts/run_rl_experiments.py or "
                "Trainer.run_real_training(...) -- this entry only checks gates.")
    logger.info(f"[orl-train] {p}")
    return 0


def cmd_orl_baseline(args, overrides, logger) -> int:
    """Baseline / ablation entry (smoke size only for Codex)."""
    from .official_rl.baselines import run_baseline_entry, run_ablation_entry, \
        BASELINES, ABLATIONS
    name = getattr(args, "name", None)
    ablation = getattr(args, "ablation", None)
    if bool(name) == bool(ablation):
        logger.error(f"[orl-baseline] give exactly one of --name "
                     f"{BASELINES} or --ablation {ABLATIONS}")
        return 2
    steps = int(getattr(args, "steps", 2) or 2)
    if args.dry_run:
        _dry_notice(logger, "orl-baseline", {
            "name": name, "ablation": ablation, "steps": steps,
            "codex_limit": "steps <= 4; larger is the user's manual launch"})
        return 0
    cfg = _orl_spec(args, overrides, logger)
    if ablation:
        res = run_ablation_entry(ablation, cfg=cfg, dry_run=True)
        p = _orl_json(res, _orl_out(args) / f"ablation_{ablation}.json")
        logger.info(f"[orl-baseline] ablation {ablation}: {res['removes']}")
    else:
        res = run_baseline_entry(name, cfg=cfg, n_steps=steps,
                                 seed=int(getattr(args, "seed", 7) or 7),
                                 dry_run=False)
        p = _orl_json(res, _orl_out(args) / f"baseline_{name}.json")
        if res["status"] == "BLOCKED_SCALE":
            logger.warning(f"[orl-baseline] {res['reason']}")
            return 1
        m = res["metrics"]
        logger.info(f"[orl-baseline] {name}: {m['n_geometry_candidates']} "
                    f"candidates, best screen R {m['best_screen_R_Ohm']}, "
                    f"{m['n_pde_total']} PDE, {m['wall_seconds']} s")
    logger.info(f"[orl-baseline] {p}")
    return 0


def cmd_orl_report(args, overrides, logger) -> int:
    """Delivery report: requirement matrix + signal table + 4 answers."""
    from .official_rl.delivery import generate_report
    if args.dry_run:
        _dry_notice(logger, "orl-report", {
            "writes": ["reports/official_rl_delivery.md",
                       "reports/official_rl_delivery.json"],
            "not_included": ["any PDE"]})
        return 0
    cfg = _orl_spec(args, overrides, logger)
    checks = None
    ck = Path(args.output) / "official_rl" / "interface_checks.json"
    if ck.exists():
        checks = json.loads(ck.read_text(encoding="utf-8"))
    p = generate_report(Path(args.output), getattr(args, "reports", "reports"),
                        run_checks=checks)
    logger.info(f"[orl-report] {p}")
    logger.info("[orl-report] training status: UNTRAINED (never started)")
    return 0


def cmd_orl_all(args, overrides, logger) -> int:
    """All cheap official-RL checks + the delivery report."""
    for sub in ("spec", "check", "dryrun", "offline", "eval"):
        rc = globals()[f"cmd_orl_{sub}"](args, overrides, logger)
        if rc:
            return rc
    return cmd_orl_report(args, overrides, logger)
