"""Binary-solid topology quality study (DEMO / NOT OFFICIAL).

This module turns a continuous SIMP/MMA design into a MANUFACTURABLE solid and
measures the real performance loss.  It never presents the continuous-density
objective as a final engineering benefit.

What it does
------------
1. Quantifies intermediate-density material and its spatial distribution.
2. Sweeps Heaviside projection beta, binarisation threshold and continuation
   strategies under the SAME design-domain volume fraction and physics.
3. Repairs the binarised solid (majority-vote + volume-preserving exchange +
   connectivity heal) and performs a short MMA re-optimisation.
4. Re-solves heat conduction AND thermo-elastic stress for every design with
   :class:`~naura_topopt.physics.evaluation.UnifiedEvaluator`.
5. Compares Original / Continuous / Binary / Repaired side by side.

Every number is produced by a real PDE solve.  All results are tagged DEMO.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import RunConfig, SimpConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry
from ..physics.evaluation import CandidateEvaluation, UnifiedEvaluator
from ..physics.heat import HeatSolver
from ..physics.metrics import objective_from_metrics
from ..physics.mechanics import ThermoElasticSolver
from ..runtime import write_json
from .optimizer import SimpMmaOptimizer


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _metrics(ev: CandidateEvaluation) -> dict[str, Any]:
    return {
        "temperature_rmse_K": ev.temperature_rmse,
        "temperature_std_K": ev.temperature_std,
        "temperature_mean_K": ev.temperature_mean,
        "temperature_range_K": ev.temperature_range,
        "max_von_mises_stress_Pa": ev.max_von_mises_stress,
        "max_displacement_m": ev.max_displacement,
        "volume_fraction": ev.volume_fraction,
        "thermal_valid": ev.thermal_valid,
        "mechanical_valid": ev.mechanical_valid,
        "manufacturing_valid": ev.manufacturing_valid,
        "final_feasible": ev.final_feasible,
        "notes": list(ev.notes),
    }


def volume_preserving_threshold(rho: np.ndarray, geom: DemoGeometry,
                                target: float | None = None) -> float:
    """Threshold that keeps the SAME solid fraction inside the design domain.

    A fixed eta=0.5 cut silently changes the material budget (historically
    0.185 -> 0.166 of the full field), which makes continuous-vs-binary
    comparisons unfair.  This bisection enforces equality on the free design
    nodes, which are the only material-controllable nodes.
    """
    vals = np.asarray(rho, dtype=float).ravel()[geom.free_design_idx]
    if vals.size == 0:
        return 0.5
    goal = float(np.mean(vals) if target is None else target)
    goal = float(np.clip(goal, 0.0, 1.0))
    lo, hi = float(vals.min()), float(vals.max())
    for _ in range(80):
        th = 0.5 * (lo + hi)
        frac = float(np.mean(vals >= th))
        if frac > goal:
            lo = th           # need a HIGHER cut to remove solid
        else:
            hi = th
    return float(0.5 * (lo + hi))


def binarize(rho: np.ndarray, geom: DemoGeometry, threshold: float) -> np.ndarray:
    """Hard 0/1 field with the geometry's fixed solid/void masks re-applied."""
    b = np.where(np.asarray(rho, dtype=float).ravel() >= threshold, 1.0, 0.0)
    b[geom.fixed_solid] = 1.0
    b[geom.fixed_void] = 0.0
    return b


# ---------------------------------------------------------------------------
# 1. intermediate-density diagnostics
# ---------------------------------------------------------------------------
def intermediate_density_report(rho: np.ndarray, geom: DemoGeometry,
                                low: float = 0.1, high: float = 0.9,
                                core_low: float = 0.2,
                                core_high: float = 0.8) -> dict[str, Any]:
    """Fraction and spatial layout of grey (partially solid) design nodes."""
    vals = np.asarray(rho, dtype=float).ravel()
    d = vals[geom.free_design_idx]
    broad = (d > low) & (d < high)
    core = (d >= core_low) & (d <= core_high)

    # full-grid map with non-design cells as False, for row/column profiles
    full = np.zeros(geom.n_nodes, dtype=bool)
    full[geom.free_design_idx] = core
    grid = full.reshape(geom.ny, geom.nx)

    # distance-to-heat-source stratification (source centroid)
    sx, sy = geom.xy(np.flatnonzero(geom.source))
    cx, cy = float(sx.mean()), float(sy.mean())
    px, py = geom.xy(geom.free_design_idx)
    dist = np.hypot(px - cx, py - cy)
    bands = [(0.0, 0.03, "near"), (0.03, 0.06, "mid"), (0.06, 1e9, "far")]
    by_dist: dict[str, Any] = {}
    for a, b, name in bands:
        m = (dist >= a) & (dist < b)
        by_dist[name] = {
            "n_nodes": int(m.sum()),
            "core_fraction": float(np.mean(core[m])) if m.any() else None,
        }

    hist, edges = np.histogram(d, bins=10, range=(0.0, 1.0))
    return {
        "definition": {
            "broad_band": [low, high], "core_band": [core_low, core_high],
            "scope": "free design nodes only",
        },
        "n_design_nodes": int(d.size),
        "intermediate_fraction_broad": float(np.mean(broad)),
        "intermediate_fraction_core": float(np.mean(core)),
        "n_intermediate_core": int(core.sum()),
        "density_histogram": {
            "counts": hist.tolist(),
            "bin_edges": edges.tolist(),
        },
        "row_profile_core_fraction": np.mean(grid, axis=1).tolist(),
        "column_profile_core_fraction": np.mean(grid, axis=0).tolist(),
        "distance_to_source": by_dist,
        "provenance": DEMO,
    }


# ---------------------------------------------------------------------------
# 2. projection / threshold / continuation comparisons
# ---------------------------------------------------------------------------
def projection_sensitivity(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                           mech: ThermoElasticSolver, evaluator: UnifiedEvaluator,
                           x0: np.ndarray, betas: tuple[float, ...],
                           local_iter: int) -> list[dict[str, Any]]:
    """Same design vector, different projection sharpness -> real binary re-solve.

    Each row re-runs a short MMA at the given beta (penalty fixed at p_k), then
    binarises at the volume-preserving cut and re-solves heat + stress.
    """
    rows: list[dict[str, Any]] = []
    for beta in betas:
        tuned = cfg.model_copy(deep=True)
        tuned.simp.continuation = False
        tuned.simp.projection_beta = float(beta)
        tuned.simp.max_iter = int(local_iter)
        opt = SimpMmaOptimizer(geom, solver, tuned)
        res = opt.run(x0=x0, n_iter=int(local_iter))
        phys, _ = opt.physical(res.best_x, float(beta))
        th = volume_preserving_threshold(phys, geom)
        binary = binarize(phys, geom, th)
        ev = evaluator.evaluate_binary(binary)
        diag = intermediate_density_report(phys, geom)
        rows.append({
            "beta": float(beta),
            "threshold": th,
            "design_domain_solid_fraction": float(np.mean(binary[geom.free_design_idx])),
            "intermediate_fraction_core": diag["intermediate_fraction_core"],
            "unified_objective_K": res.best_objective,
            "binary": _metrics(ev),
        })
    return rows


def threshold_sensitivity(cfg: RunConfig, geom: DemoGeometry,
                          evaluator: UnifiedEvaluator, phys: np.ndarray,
                          thresholds: tuple[float, ...]) -> list[dict[str, Any]]:
    """Fixed projection, several binarisation cuts (incl. volume-preserving)."""
    vpt = volume_preserving_threshold(phys, geom)
    rows: list[dict[str, Any]] = []
    for th in tuple(thresholds) + (vpt,):
        th = float(th)
        binary = binarize(phys, geom, th)
        ev = evaluator.evaluate_binary(binary)
        rows.append({
            "threshold": th,
            "volume_preserving": bool(abs(th - vpt) < 1e-9),
            "design_domain_solid_fraction": float(np.mean(binary[geom.free_design_idx])),
            "binary": _metrics(ev),
        })
    # de-duplicate if a user-supplied threshold equals the preserving cut
    seen: set[float] = set()
    uniq = []
    for r in rows:
        key = round(r["threshold"], 9)
        if key not in seen:
            seen.add(key); uniq.append(r)
    return uniq


def continuation_sensitivity(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                             evaluator: UnifiedEvaluator, x0: np.ndarray,
                             local_iter: int) -> list[dict[str, Any]]:
    """Compare penalty/beta continuation schedules at the same iteration budget."""
    strategies: list[dict[str, Any]] = [
        {"name": "fixed_p3_beta4", "continuation": False,
         "p": (3.0,), "beta": (4.0,)},
        {"name": "cascade_p123_beta124", "continuation": True,
         "p": (1.0, 2.0, 3.0), "beta": (1.0, 2.0, 4.0)},
        {"name": "cascade_p1.5_2.5_3_beta2_4_8", "continuation": True,
         "p": (1.5, 2.5, 3.0), "beta": (2.0, 4.0, 8.0)},
        {"name": "delayed_projection_p123_beta1_1_8", "continuation": True,
         "p": (1.0, 2.0, 3.0), "beta": (1.0, 1.0, 8.0)},
    ]
    rows: list[dict[str, Any]] = []
    for strat in strategies:
        tuned = cfg.model_copy(deep=True)
        tuned.simp.continuation = bool(strat["continuation"])
        tuned.simp.penalty_steps = tuple(strat["p"])
        tuned.simp.beta_steps = tuple(strat["beta"])
        tuned.simp.projection_beta = float(strat["beta"][-1])
        tuned.simp.max_iter = int(local_iter)
        opt = SimpMmaOptimizer(geom, solver, tuned)
        res = opt.run(x0=x0, n_iter=int(local_iter))
        final_beta = float(strat["beta"][-1])
        phys, _ = opt.physical(res.best_x, final_beta)
        th = volume_preserving_threshold(phys, geom)
        binary = binarize(phys, geom, th)
        ev = evaluator.evaluate_binary(binary)
        diag = intermediate_density_report(phys, geom)
        rows.append({
            "strategy": strat["name"], "p_steps": list(strat["p"]),
            "beta_steps": list(strat["beta"]),
            "unified_objective_K": res.best_objective,
            "binary": _metrics(ev),
            "intermediate_fraction_core": diag["intermediate_fraction_core"],
            "design_domain_solid_fraction": float(np.mean(binary[geom.free_design_idx])),
        })
    return rows


# ---------------------------------------------------------------------------
# 3. local repair of the binarised solid
# ---------------------------------------------------------------------------
def repair_binary(phys: np.ndarray, geom: DemoGeometry, solver: HeatSolver,
                  cfg: RunConfig, evaluator: UnifiedEvaluator,
                  target_vf: float, local_iter: int,
                  vote_rounds: int = 2) -> dict[str, Any]:
    """Volume-preserving majority vote + connectivity heal + short MMA restart.

    The vote touches ONLY nodes that were grey in the continuous design; every
    accepted flip is paired with an opposite flip so the material budget is
    unchanged.  Isolated islands are removed and their volume is put back on
    the main component boundary.  Finally a very short MMA restart sharpens the
    repaired solid and the volume-preserving cut is re-applied.
    """
    from scipy import ndimage

    th = volume_preserving_threshold(phys, geom, target=target_vf)
    base = binarize(phys, geom, th)
    design = np.zeros(geom.n_nodes, dtype=bool)
    design[geom.free_design_idx] = True
    rho2 = np.asarray(phys, dtype=float).ravel().reshape(geom.ny, geom.nx)

    work = base.reshape(geom.ny, geom.nx).copy()
    grey = design.reshape(geom.ny, geom.nx) & (rho2 >= 0.15) & (rho2 <= 0.85)
    flips_for: list[int] = []
    flips_back: list[int] = []
    for _ in range(max(0, vote_rounds)):
        nb = ndimage.uniform_filter(work.astype(float), size=3, mode="nearest")
        cand = np.flatnonzero(grey.ravel())
        if cand.size == 0:
            break
        vote = nb.ravel()[cand] >= 0.5
        want = vote.astype(float)
        before = work.ravel()[cand].copy()
        # pair flips so the count of solid design nodes is EXACTLY preserved
        to_one = cand[(want > before) & (before < 0.5)]
        to_zero = cand[(want < before) & (before > 0.5)]
        k = min(to_one.size, to_zero.size)
        if k == 0:
            break
        work.ravel()[to_one[:k]] = 1.0
        work.ravel()[to_zero[:k]] = 0.0
        flips_for.append(int(k))

    # connectivity heal: keep largest 8-connected island, relocate removed
    # material to its boundary inside the design domain.
    lab, n = ndimage.label(work >= 0.5, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    main_id = int(np.argmax(sizes)) if n > 0 else 0
    main = lab == main_id
    small = (lab > 0) & (lab != main_id) & design.reshape(geom.ny, geom.nx)
    removed = int(small.sum())
    work[small] = 0.0
    if removed > 0 and main_id > 0:
        boundary = (ndimage.binary_dilation(main, structure=np.ones((3, 3)))
                    & ~main & design.reshape(geom.ny, geom.nx)
                    & (work < 0.5))
        spots = np.flatnonzero(boundary.ravel())
        if spots.size < removed:
            extra = np.flatnonzero((~main & design.reshape(geom.ny, geom.nx)
                                    & (work < 0.5)).ravel())
            spots = np.unique(np.concatenate([spots, extra]))
        pick = spots[np.argsort(rho2.ravel()[spots])[::-1][:removed]]
        work.ravel()[pick] = 1.0

    repaired = work.ravel()
    repaired[geom.fixed_solid] = 1.0
    repaired[geom.fixed_void] = 0.0
    before_heal = int(np.sum(base[geom.free_design_idx]))
    after_heal = int(np.sum(repaired[geom.free_design_idx]))

    # short MMA restart (fixed physical parameters), then restore volume
    tuned = cfg.model_copy(deep=True)
    tuned.simp.continuation = False
    tuned.simp.penalty_steps = (float(cfg.simp.p_k),)
    tuned.simp.beta_steps = (float(max(cfg.simp.projection_beta, 6.0)),)
    tuned.simp.projection_beta = float(max(cfg.simp.projection_beta, 6.0))
    tuned.simp.max_iter = int(local_iter)
    opt = SimpMmaOptimizer(geom, solver, tuned)
    res = opt.run(x0=np.clip(geom.field_to_design(repaired), 1e-3, 1.0),
                  n_iter=int(local_iter))
    phys2, _ = opt.physical(res.best_x, tuned.simp.projection_beta)
    th2 = volume_preserving_threshold(phys2, geom, target=target_vf)
    final = binarize(phys2, geom, th2)
    # ---- binary-domain local polish -------------------------------------
    # Continuous MMA re-optimisation alone tends to recreate grey bridges
    # which vanish at the next cut.  Here we accept ONLY volume-neutral
    # paired swaps (one solid -> void, one void -> solid) that lower the
    # REAL thermal objective, restricted to nearby cells (local repair).
    def _obj(b: np.ndarray) -> float:
        sol = solver.solve(b, float(cfg.simp.p_k))
        met = solver.metrics(sol)
        return objective_from_metrics(met, cfg.simp.objective)

    best_val = _obj(final)
    idx = geom.free_design_idx
    px, py = geom.xy(idx)
    spacing = max(float(np.mean(np.diff(geom.xs))),
                  float(np.mean(np.diff(geom.ys))))
    solid_pos = np.flatnonzero(final[idx] >= 0.5)
    void_pos = np.flatnonzero(final[idx] < 0.5)
    rng = np.random.default_rng(int(cfg.rl.seed))
    accepted = 0
    trials = int(max(24, local_iter * 6))
    for _ in range(trials):
        if solid_pos.size == 0 or void_pos.size == 0:
            break
        ia = int(rng.integers(solid_pos.size))
        ib = int(rng.integers(void_pos.size))
        s0, v0 = int(solid_pos[ia]), int(void_pos[ib])
        if np.hypot(px[s0] - px[v0], py[s0] - py[v0]) > 4.0 * spacing:
            continue
        a_cell, b_cell = int(idx[s0]), int(idx[v0])
        final[a_cell] = 0.0; final[b_cell] = 1.0
        val = _obj(final)
        if val < best_val - 1e-9:
            best_val = val
            solid_pos[ia], void_pos[ib] = v0, s0
            accepted += 1
        else:
            final[a_cell] = 1.0; final[b_cell] = 0.0
    ev = evaluator.evaluate_binary(final)
    diag = intermediate_density_report(phys2, geom)
    base_ev = evaluator.evaluate_binary(base)
    return {
        "threshold_before": th,
        "threshold_after_reoptimisation": th2,
        "vote_flip_pairs": flips_for,
        "islands_removed": removed,
        "design_solid_nodes_before": before_heal,
        "design_solid_nodes_after_heal": after_heal,
        "volume_preserved_by_heal": bool(before_heal == after_heal),
        "discrete_swap_trials": trials,
        "discrete_swaps_accepted": accepted,
        "design_domain_solid_fraction": float(np.mean(final[geom.free_design_idx])),
        "intermediate_fraction_core": diag["intermediate_fraction_core"],
        "base_binary": _metrics(base_ev),
        "repaired_binary": _metrics(ev),
        "field": final,
    }


# ---------------------------------------------------------------------------
# 4. side-by-side comparison + automatic loss attribution
# ---------------------------------------------------------------------------
def compare_designs(cfg: RunConfig, geom: DemoGeometry,
                    evaluator: UnifiedEvaluator,
                    continuous_phys: np.ndarray,
                    binary: np.ndarray, repaired: np.ndarray) -> dict[str, Any]:
    uniform = geom.design_to_field(
        np.full(geom.n_design, float(cfg.simp.volume_fraction)),
        fill_solid=1.0, fill_void=0.0)
    designs = {
        "Original": uniform,
        "Continuous": continuous_phys,
        "Binary": binary,
        "Repaired": repaired,
    }
    rows: dict[str, Any] = {}
    for name, rho in designs.items():
        pair = evaluator.evaluate_pair(rho)
        rows[name] = {
            "continuous": _metrics(pair["continuous"]),
            "binary": _metrics(pair["binary"]),
        }
    cc = rows["Continuous"]["continuous"]
    cb = rows["Continuous"]["binary"]   # same field cut at the FIXED eta
    bb = rows["Binary"]["binary"]       # volume-preserving cut
    rr = rows["Repaired"]["binary"]
    loss = (bb["temperature_rmse_K"] - cc["temperature_rmse_K"]
            if bb["temperature_rmse_K"] is not None
            and cc["temperature_rmse_K"] is not None else None)
    repair_gain = (bb["temperature_rmse_K"] - rr["temperature_rmse_K"]
                   if bb["temperature_rmse_K"] is not None
                   and rr["temperature_rmse_K"] is not None else None)
    reasons: list[str] = []
    if loss is not None and loss > 0:
        reasons.append(
            f"二值化使评价面 RMSE 由 {cc['temperature_rmse_K']:.3f} K 升至 "
            f"{bb['temperature_rmse_K']:.3f} K（+{loss:.3f} K）。")
    dv = (cb["volume_fraction"] - cc["volume_fraction"]
          if cb["volume_fraction"] is not None
          and cc["volume_fraction"] is not None else None)
    if dv is not None and abs(dv) > 1e-4:
        reasons.append(
            f"固定 eta 阈值使同一连续场的全场材料体积分数变化 {dv:+.4f}，"
            "传热通道的可用截面随之改变；体积保持阈值已在本研究中消除该混杂因素。")
    dstar = (bb["max_von_mises_stress_Pa"] - cc["max_von_mises_stress_Pa"]
             if bb["max_von_mises_stress_Pa"] is not None
             and cc["max_von_mises_stress_Pa"] is not None else None)
    if dstar is not None and dstar > 0 and cc["max_von_mises_stress_Pa"]:
        reasons.append(
            f"二值化后最大 von Mises 应力上升 "
            f"{100.0 * dstar / cc['max_von_mises_stress_Pa']:.1f}%"
            "（灰区承载被移除导致局部应力集中；DEMO 材料未高保真确认）。")
    reasons.append(
        "SIMP 导热 k=rho^p：中间密度单元以 rho^3 提供弱桥接，硬阈值直接"
        "删除该桥接，故连续场 RMSE 不可作为可制造实体的收益。")
    if repair_gain is not None:
        reasons.append(
            f"局部修复把二值 RMSE 改变 {repair_gain:+.3f} K"
            "（正号表示改善）；以修复后实体的统一评价为最终候选。")
    return {
        "designs": rows,
        "continuous_to_binary_loss_K": loss,
        "binary_to_repaired_change_K": repair_gain,
        "loss_attribution": reasons,
        "decision": ("最终可制造候选=Rpaired 二值实体；连续密度仅作诊断，"
                     "不得作为优化收益报告"),
        "provenance": DEMO,
    }


# ---------------------------------------------------------------------------
# 5. orchestration
# ---------------------------------------------------------------------------
@dataclass
class BinaryStudyResult:
    report: dict[str, Any]
    figures: list[str] = field(default_factory=list)


def run_binary_study(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                     outdir: str | Path, x0: np.ndarray | None = None,
                     betas: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0),
                     thresholds: tuple[float, ...] = (0.35, 0.45, 0.5, 0.55, 0.65),
                     local_iter: int = 8) -> BinaryStudyResult:
    """Run the full low-cost binary-quality study and write JSON artifacts."""
    from .simp import heaviside
    from ..physics.evaluation import UnifiedEvaluator

    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    mech = ThermoElasticSolver(geom, cfg.physics)
    evaluator = UnifiedEvaluator(cfg, geom, solver, mech=mech,
                                 backend_name="fast_fv_python")
    if x0 is None:
        x0 = np.full(geom.n_design, float(cfg.simp.volume_fraction))
    else:
        x0 = np.clip(np.asarray(x0, dtype=float).ravel(), 1e-3, 1.0)

    # reference continuous design at fixed evaluation parameters
    ref = SimpMmaOptimizer(geom, solver, cfg)
    phys, rf = ref.physical(x0, cfg.simp.projection_beta)
    diag = intermediate_density_report(phys, geom)
    target_vf = float(np.mean(phys[geom.free_design_idx]))

    projection = projection_sensitivity(cfg, geom, solver, mech, evaluator,
                                        x0, betas, local_iter)
    threshold = threshold_sensitivity(cfg, geom, evaluator, phys, thresholds)
    continuation = continuation_sensitivity(cfg, geom, solver, evaluator,
                                             x0, local_iter)
    vpt = volume_preserving_threshold(phys, geom, target=target_vf)
    binary = binarize(phys, geom, vpt)
    repair = repair_binary(phys, geom, solver, cfg, evaluator, target_vf,
                           local_iter=local_iter)
    repair_field = repair.pop("field")
    comparison = compare_designs(cfg, geom, evaluator, phys, binary,
                                 repair_field)

    report: dict[str, Any] = {
        "provenance": DEMO,
        "physical_model_version": evaluator.model_version,
        "fixed_parameters": {
            "p_eval": evaluator.p_eval, "beta_eval": evaluator.beta_eval,
            "volume_fraction_design_domain": target_vf,
            "volume_preserving_threshold": vpt,
            "objective": cfg.simp.objective,
        },
        "intermediate_density": diag,
        "projection_sensitivity": projection,
        "threshold_sensitivity": threshold,
        "continuation_sensitivity": continuation,
        "repair": repair,
        "comparison": comparison,
        "note": ("All metrics from real fast-FV heat re-solves and DEMO "
                 "thermo-elastic FEM. High-fidelity COMSOL confirmation "
                 "is BLOCKED; no official scoring input available."),
    }
    write_json(out / "binary_study_report.json", report)
    figures = _make_figures(out, projection, threshold, comparison, geom,
                            phys, binary, repair_field)
    return BinaryStudyResult(report=report, figures=figures)


def _make_figures(out: Path, projection: list[dict[str, Any]],
                  threshold: list[dict[str, Any]], comparison: dict[str, Any],
                  geom: DemoGeometry, phys: np.ndarray, binary: np.ndarray,
                  repair_field: np.ndarray) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover
        return []

    made: list[str] = []
    # projection sensitivity: beta vs binary RMSE (real re-solves)
    if projection:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        bs = [r["beta"] for r in projection]
        rm = [r["binary"]["temperature_rmse_K"] for r in projection]
        ax.plot(bs, rm, "o-", color="#B23A3A", label="binary RMSE [K]")
        ax.set_xlabel("Heaviside beta"); ax.set_ylabel("RMSE [K]")
        ax.set_title("Projection sensitivity (DEMO, real PDE re-solve)")
        ax2 = ax.twinx()
        ax2.plot(bs, [r["intermediate_fraction_core"] for r in projection],
                 "s--", color="#2E5A88", label="grey fraction")
        ax2.set_ylabel("intermediate density fraction")
        fig.tight_layout()
        p = out / "projection_sensitivity.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig); made.append(str(p))

    if threshold:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ts = [r["threshold"] for r in threshold]
        ax.plot(ts, [r["binary"]["temperature_rmse_K"] for r in threshold],
                "o-", color="#B23A3A", label="binary RMSE [K]")
        ax.set_xlabel("binarisation threshold"); ax.set_ylabel("RMSE [K]")
        ax.set_title("Threshold sensitivity (DEMO)")
        ax2 = ax.twinx()
        ax2.plot(ts, [r["design_domain_solid_fraction"] for r in threshold],
                 "s--", color="#3C8C5A", label="design solid fraction")
        ax2.set_ylabel("solid fraction in design domain")
        fig.tight_layout()
        p = out / "threshold_sensitivity.png"
        fig.savefig(p, bbox_inches="tight"); plt.close(fig); made.append(str(p))

    # four design density maps
    fields = [("Continuous", phys), ("Binary", binary),
              ("Repaired", repair_field)]
    fig, axes = plt.subplots(1, len(fields), figsize=(4.6 * len(fields), 4))
    if len(fields) == 1:
        axes = [axes]
    for ax, (name, rho) in zip(axes, fields):
        im = ax.imshow(np.asarray(rho).reshape(geom.ny, geom.nx),
                       origin="lower", cmap="gray", vmin=0, vmax=1)
        ax.set_title(name + " (DEMO)"); ax.set_xlabel("x"); ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    p = out / "design_maps.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig); made.append(str(p))
    return made


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.{nd}f}"
    return str(v)


def render_markdown_report(report: dict[str, Any], path: str | Path) -> Path:
    """Write the human-readable binary-loss analysis from REAL results only."""
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    L: list[str] = [
        "# 二值结构性能损失分析（DEMO / NOT OFFICIAL）",
        "",
        "> 所有数值由真实快速热传导 PDE 重解 + DEMO 热弹性 FEM 计算。",
        "> 官方几何/材料/评分未提供；高保真 COMSOL 验证 BLOCKED（授权 UNVERIFIED）。",
        "",
        "## 1. 统一评价条件",
        "",
    ]
    fp = report["fixed_parameters"]
    for k, v in fp.items():
        L.append(f"- `{k}` = {v}")
    L += ["", "## 2. 中间密度比例与空间分布", ""]
    d = report["intermediate_density"]
    L += [
        f"- 定义域：{d['definition']['scope']}；宽频带 {d['definition']['broad_band']}，"
        f"核心灰区 {d['definition']['core_band']}。",
        f"- 中间密度比例（宽频带）：**{_fmt(d['intermediate_fraction_broad'])}**；"
        f"核心灰区：**{_fmt(d['intermediate_fraction_core'])}**"
        f"（{d['n_intermediate_core']} / {d['n_design_nodes']} 节点）。",
        "- 距热源分层的灰区比例："
        + "，".join(f"{k}={_fmt(v['core_fraction'])}" for k, v in
                   d["distance_to_source"].items()),
        "- 行/列剖面（核心灰区比例）已写入 `binary_study_report.json` 的 "
        "`row_profile_core_fraction` / `column_profile_core_fraction`。",
        "",
        "## 3. Heaviside 投影参数敏感性（同一设计向量，短 MMA 后真实二值重解）",
        "",
        "| beta | 二值阈值 | 设计域固体分数 | 灰区比例 | 二值 RMSE [K] | 二值应力 [MPa] |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["projection_sensitivity"]:
        b = r["binary"]
        st = b["max_von_mises_stress_Pa"]
        L.append(f"| {r['beta']:.1f} | {r['threshold']:.3f} | "
                 f"{_fmt(r['design_domain_solid_fraction'])} | "
                 f"{_fmt(r['intermediate_fraction_core'])} | "
                 f"{_fmt(b['temperature_rmse_K'])} | {_fmt(None if st is None else st/1e6)} |")
    L += ["", "## 4. 二值化阈值敏感性（体积保持阈值用于公平对比）", "",
          "| 阈值 | 是否体积保持 | 设计域固体分数 | 二值 RMSE [K] | 全场体积分数 |",
          "|---:|:---:|---:|---:|---:|"]
    for r in report["threshold_sensitivity"]:
        b = r["binary"]
        L.append(f"| {r['threshold']:.3f} | {'是' if r['volume_preserving'] else '否'} | "
                 f"{_fmt(r['design_domain_solid_fraction'])} | "
                 f"{_fmt(b['temperature_rmse_K'])} | {_fmt(b['volume_fraction'], 4)} |")
    L += ["", "## 5. 惩罚延续 / 投影延续策略对比", "",
          "| 策略 | p 阶段 | beta 阶段 | 灰区比例 | 二值 RMSE [K] |",
          "|---|---|---|---:|---:|"]
    for r in report["continuation_sensitivity"]:
        L.append(f"| {r['strategy']} | {r['p_steps']} | {r['beta_steps']} | "
                 f"{_fmt(r['intermediate_fraction_core'])} | "
                 f"{_fmt(r['binary']['temperature_rmse_K'])} |")
    rp = report["repair"]
    L += ["", "## 6. 二值实体局部修复 + 重新优化", "",
          f"- 成对投票翻转：{rp['vote_flip_pairs']}；移除孤立岛：{rp['islands_removed']} 节点。",
          f"- 二值域成对交换局部 polishing：{rp['discrete_swaps_accepted']} / "
          f"{rp['discrete_swap_trials']} 次被接受（每次真实热解，严格保持体积）。",
          f"- 材料预算保持：{rp['volume_preserved_by_heal']}"
          f"（{rp['design_solid_nodes_before']} → {rp['design_solid_nodes_after_heal']} 固体节点）。",
          f"- 修复前二值 RMSE：{_fmt(rp['base_binary']['temperature_rmse_K'])} K；"
          f"修复后：**{_fmt(rp['repaired_binary']['temperature_rmse_K'])} K**。",
          f"- 修复后最大应力：{_fmt(rp['repaired_binary']['max_von_mises_stress_Pa'])} Pa"
          "（DEMO 材料，未高保真确认）。",
          "", "## 7. 四种设计同条件对比（真实重解）", "",
          "| 设计 | 状态：连续/二值 RMSE [K] | 最大应力 [MPa] | 全场体积分数 | 最终可行性 |",
          "|---|---|---:|---:|---|"]
    for name, rec in report["comparison"]["designs"].items():
        c, b = rec["continuous"], rec["binary"]
        L.append(f"| {name} | {_fmt(c['temperature_rmse_K'])} / "
                 f"{_fmt(b['temperature_rmse_K'])} | "
                 f"{_fmt(None if b['max_von_mises_stress_Pa'] is None else b['max_von_mises_stress_Pa']/1e6)} | "
                 f"{_fmt(b['volume_fraction'], 4)} | {b['final_feasible']} |")
    L += ["", f"- 连续 → 二值 RMSE 损失：**{_fmt(report['comparison']['continuous_to_binary_loss_K'])} K**。",
          f"- 二值 → 修复 RMSE 变化：**{_fmt(report['comparison']['binary_to_repaired_change_K'])} K**。",
          "", "## 8. 性能下降主要原因", ""]
    for i, reason in enumerate(report["comparison"]["loss_attribution"], 1):
        L.append(f"{i}. {reason}")
    L += ["", "## 9. 结论", "",
          "最终可制造候选必须以**修复后的二值实体**统一评价为准。"
          "连续密度 RMSE 只是理论诊断量，包含 `rho^p` 弱桥接，"
          "不得作为最终优化收益对外报告。",
          "", f"机器可读结果：`binary_study_report.json`；图：`projection_sensitivity.png`、"
          f"`threshold_sensitivity.png`、`design_maps.png`。", ""]
    p.write_text("\n".join(L), encoding="utf-8")
    return p
