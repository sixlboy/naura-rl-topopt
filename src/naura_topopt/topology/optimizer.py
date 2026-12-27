"""SIMP + MMA topology optimisation orchestration (Python fast solver)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO, RHO_MIN
from ..geometry.demo_2d import DemoGeometry
from ..physics.heat import HeatSolver
from ..physics.metrics import objective_from_metrics
from ..runtime import ETATracker, get_logger, write_json
from .mma import MMA
from .simp import DensityFilter, heaviside, heaviside_grad


@dataclass
class OptimizeResult:
    best_x: np.ndarray
    best_objective: float
    best_feasible_objective: float | None
    best_feasible_x: np.ndarray | None
    history: list[dict[str, Any]] = field(default_factory=list)
    density_fields: list[np.ndarray] = field(default_factory=list)
    final_result: Any = None
    final_density: np.ndarray | None = None
    # Unified evaluations of the selected best design (fixed p_eval/beta_eval).
    unified_continuous: Any = None
    unified_binary: Any = None
    provenance: str = DEMO

    def to_summary(self) -> dict[str, Any]:
        s: dict[str, Any] = {
            "best_objective": self.best_objective,
            "best_feasible_objective": self.best_feasible_objective,
            "n_iterations": len(self.history),
            "feasible": self.best_feasible_x is not None,
            "provenance": self.provenance,
            "note": "best_objective is the UNIFIED fixed-parameter objective "
                    "(p_eval=p_k, beta_eval=projection_beta), comparable with "
                    "benchmark/re-evaluation; continuation-stage J values are "
                    "kept in history for diagnostics only.",
        }
        if self.unified_continuous is not None:
            s["unified_continuous"] = self.unified_continuous.to_dict()
        if self.unified_binary is not None:
            s["unified_binary"] = self.unified_binary.to_dict()
        return s


class SimpMmaOptimizer:
    """Minimise temperature RMSE (or std) under a volume-fraction constraint."""

    def __init__(self, geom: DemoGeometry, solver: HeatSolver, cfg: RunConfig):
        self.geom = geom
        self.solver = solver
        self.cfg = cfg
        self.filter = DensityFilter(geom, cfg.simp.filter_radius)
        self.logger = get_logger()

    # -- density pipeline ---------------------------------------------------
    def physical(self, x: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
        field = self.geom.design_to_field(x, fill_solid=1.0, fill_void=0.0)
        rf = self.filter.apply(field)
        phys = heaviside(rf, beta, self.cfg.simp.projection_eta)
        # re-apply hard masks after projection
        phys[self.geom.fixed_solid] = 1.0
        phys[self.geom.fixed_void] = 0.0
        return phys, rf

    def volume(self, phys: np.ndarray) -> float:
        return float(np.mean(phys[self.geom.free_design_idx]))

    # -- gradients ----------------------------------------------------------
    def objective_grad(self, phys: np.ndarray, p: float,
                       kind: str) -> tuple[float, np.ndarray]:
        J, dJ_dphys = self.solver.objective(phys, p, kind)
        # Fixed solid/void nodes are hard-masked AFTER projection, so their
        # physical density does not depend on design variables.  Zero their
        # sensitivities to avoid contaminating the filter/W.T chain.
        dJ_dphys = np.asarray(dJ_dphys, dtype=float).copy()
        dJ_dphys[self.geom.fixed_solid] = 0.0
        dJ_dphys[self.geom.fixed_void] = 0.0
        return J, dJ_dphys

    def volume_grad(self, rf: np.ndarray, beta: float) -> np.ndarray:
        n_free = self.geom.n_design
        h = heaviside_grad(rf, beta, self.cfg.simp.projection_eta)
        indicator = np.zeros(self.geom.n_nodes)
        indicator[self.geom.free_design_idx] = 1.0
        dvol_dphys = indicator / max(n_free, 1)
        return self.filter.chain(h * dvol_dphys)[self.geom.free_design_idx]

    # -- main loop ----------------------------------------------------------
    def run(self, x0: np.ndarray | None = None,
            n_iter: int | None = None, mech=None) -> OptimizeResult:
        s = self.cfg.simp
        n = self.geom.n_design
        x = np.full(n, s.volume_fraction) if x0 is None else np.clip(
            np.asarray(x0, dtype=float), RHO_MIN, 1.0)
        mma = MMA(np.full(n, RHO_MIN), np.ones(n),
                  move=s.move_limit, asymptote=s.mma_asymptote)
        N = n_iter or s.max_iter
        steps_p = list(s.penalty_steps) if s.continuation else [s.p_k] * 3
        steps_b = list(s.beta_steps) if s.continuation else [s.projection_beta] * 3
        per = max(1, N // max(len(steps_p), 1))
        tracker = ETATracker(total=N)
        t0 = perf_counter()
        hist: list[dict[str, Any]] = []
        fields: list[np.ndarray] = []
        # BEST design is tracked by a FIXED-parameter unified objective so it
        # is comparable across continuation stages and with the benchmark.
        p_eval, beta_eval = s.p_k, s.projection_beta

        def unified_obj(xv: np.ndarray) -> float:
            phys_v, _ = self.physical(xv, beta_eval)
            met_v = self.solver.metrics(self.solver.solve(phys_v, p_eval))
            return objective_from_metrics(met_v, s.objective)

        best_J, best_x = float("inf"), x.copy()
        best_feas_J: float | None = None
        best_feas_x: np.ndarray | None = None
        self.logger.info(f"[SIMP+MMA] provenance={DEMO} n_design={n} "
                         f"iters={N} objective={s.objective} vol<={s.volume_fraction} "
                         f"unified(p={p_eval},beta={beta_eval})")
        it = 0
        for p, beta in zip(steps_p, steps_b):
            for _ in range(per):
                if it >= N:
                    break
                phys, rf = self.physical(x, beta)
                J, dJ_dphys = self.objective_grad(phys, p, s.objective)
                # chain: dJ/dx = W.T @ (H'(rf) * dJ/dphys), restricted to free nodes
                hprime = heaviside_grad(rf, beta, s.projection_eta)
                dJ_dx = self.filter.chain(hprime * dJ_dphys)[self.geom.free_design_idx]
                vol = self.volume(phys)
                dvol_dx = self.volume_grad(rf, beta)
                g_vol = vol - s.volume_fraction
                x_new = mma.step(x, J, dJ_dx, g_vol, dvol_dx)
                x_new = np.clip(x_new, RHO_MIN, 1.0)
                sol = self.solver.solve(phys, p)
                met = self.solver.metrics(sol)
                feasible = g_vol <= 1e-3
                rec = {
                    "iter": it, "p": p, "beta": beta,
                    "objective": float(J), "volume_fraction": vol,
                    "constraint_vol": float(g_vol), "feasible": feasible,
                    **met,
                    "elapsed_s": perf_counter() - t0,
                }
                hist.append(rec)
                # Rank by UNIFIED objective, never by the continuation-stage J.
                Ju = unified_obj(x)
                rec["unified_objective"] = Ju
                if Ju < best_J:
                    best_J, best_x = float(Ju), x.copy()
                if feasible and (best_feas_J is None or Ju < best_feas_J):
                    best_feas_J, best_feas_x = float(Ju), x.copy()
                if it % max(1, N // 10) == 0 or it == N - 1:
                    tracker.tick()
                    snap = tracker.snapshot()
                    self.logger.info(
                        f"  it {it+1}/{N} J={J:.4f} K vol={vol:.3f} "
                        f"std={met['temperature_std_K']:.3f}K "
                        f"feasible={feasible} elapsed={snap['elapsed_s']:.1f}s "
                        f"eta={snap['eta_s']:.1f}s")
                if it % max(1, N // 5) == 0:
                    fields.append(self.geom.design_to_field(x).copy())
                x = x_new
                it += 1
        # Final design = best_x (unified objective), NOT the last iterate.
        final_phys, _ = self.physical(best_x, beta_eval)
        final_sol = self.solver.solve(final_phys, p_eval)
        final_res = self.solver.to_result(final_sol, final_phys,
                                          elapsed=perf_counter() - t0)
        # Unified protocol: continuous + binarised, fixed parameters, real
        # re-solves, with feasibility statuses attached.
        from ..physics.evaluation import UnifiedEvaluator
        evaluator = UnifiedEvaluator(self.cfg, self.geom, self.solver,
                                     mech=mech, backend_name="fast_fv_python")
        pair = evaluator.evaluate_pair(final_phys)
        self.logger.info(
            f"[SIMP+MMA] unified J={best_J:.4f}K "
            f"continuous_rmse={pair['continuous'].temperature_rmse:.3f}K "
            f"binary_rmse={pair['binary'].temperature_rmse:.3f}K "
            f"feasible(c/b)={pair['continuous'].final_feasible}/"
            f"{pair['binary'].final_feasible}")
        return OptimizeResult(
            best_x=best_x, best_objective=best_J,
            best_feasible_objective=best_feas_J, best_feasible_x=best_feas_x,
            history=hist, density_fields=fields, final_result=final_res,
            final_density=final_phys.copy(),
            unified_continuous=pair["continuous"],
            unified_binary=pair["binary"])


def save_optimization(result: OptimizeResult, outdir: str | Path,
                      geom: DemoGeometry | None = None) -> dict[str, str]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    np.save(outdir / "density_final.npy",
            result.final_density if result.final_density is not None
            else result.final_result.temperature_field)
    np.savez(outdir / "density_history.npz",
             fields=np.asarray(result.density_fields))
    write_json(outdir / "history.json", result.history)
    write_json(outdir / "summary.json", result.to_summary())
    if geom is not None:
        write_json(outdir / "grid_meta.json", {
            "nx": geom.nx, "ny": geom.ny,
            "length": float(geom.cfg.length), "width": float(geom.cfg.width),
            "thickness": float(geom.cfg.thickness),
            "provenance": DEMO,
        })
    return {k: str(outdir / k) for k in
            ["density_final.npy", "density_history.npz", "history.json", "summary.json"]}
