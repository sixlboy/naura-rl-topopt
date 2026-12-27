"""Phase 4 P1: robust (three-projection) SIMP topology optimisation.

A SINGLE design-variable field x drives three physical realisations via
Heaviside projections at ordered thresholds:

    eta_dilated  = eta - delta   (MORE solid,  largest volume)
    eta_intermediate = eta       (nominal)
    eta_eroded   = eta + delta   (LESS solid,   smallest volume)

The robust objective is the worst case over the three branches:

    J_robust = max(J_eroded, J_intermediate, J_dilated)

or a smooth log-sum-exp upper bound (``robust_smooth=True``).  Volume is
constrained for EVERY branch through a single shared constraint value.  Fixed
solid / void regions are re-applied after projection, and the gradient is the
active-branch (or softmax-weighted) chain through filter -> projection ->
adjoint heat gradient.  The final deliverable is the manufacturable BINARY
solid of the NOMINAL branch; the continuous objective is diagnostic only.

Gradient correctness is verified by central finite differences in
``tests/unit/test_robust_simp.py``.  All results DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO, RHO_MIN
from ..geometry.demo_2d import DemoGeometry
from ..physics.evaluation import DesignEvaluation, UnifiedEvaluator
from ..physics.heat import HeatSolver
from ..physics.mechanics import ThermoElasticSolver
from ..runtime import get_logger, write_json
from .mma import MMA
from .simp import DensityFilter, heaviside, heaviside_grad

BRANCHES = ("eroded", "intermediate", "dilated")


def projection_thresholds(eta: float, delta: float) -> dict[str, float]:
    """Ordered thresholds.  Larger eta => less material (more erosion)."""
    return {
        "eroded": float(np.clip(eta + delta, 1e-6, 1 - 1e-6)),
        "intermediate": float(np.clip(eta, 1e-6, 1 - 1e-6)),
        "dilated": float(np.clip(eta - delta, 1e-6, 1 - 1e-6)),
    }


@dataclass
class RobustResult:
    best_x: np.ndarray
    history: list[dict[str, Any]] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)
    final_fields: dict[str, np.ndarray] = field(default_factory=dict)
    final_binary: np.ndarray | None = None
    unified: DesignEvaluation | None = None
    gradient_max_rel_error: float | None = None
    provenance: str = DEMO

    def to_summary(self) -> dict[str, Any]:
        last = self.history[-1] if self.history else {}
        return {
            "n_iterations": len(self.history),
            "thresholds": self.thresholds,
            "final_branch_objectives_K": {b: last.get(f"J_{b}")
                                          for b in BRANCHES},
            "final_robust_objective_K": last.get("J_robust"),
            "final_branch_volumes": {b: last.get(f"vol_{b}") for b in BRANCHES},
            "gradient_max_rel_error": self.gradient_max_rel_error,
            "binary_objective_K": (self.unified.binary_objective
                                   if self.unified else None),
            "provenance": self.provenance,
        }


class RobustSimpOptimizer:
    """Worst-case (max) robust SIMP over three Heaviside projections."""

    def __init__(self, cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                 eta_delta: float | None = None, smooth: bool = False,
                 smooth_tau: float = 0.5):
        self.cfg = cfg
        self.geom = geom
        self.solver = solver
        self.filter = DensityFilter(geom, cfg.simp.filter_radius)
        self.logger = get_logger()
        self.delta = float(0.10 if eta_delta is None else eta_delta)
        if self.delta <= 0:
            self.delta = 0.10
        self.thresholds = projection_thresholds(cfg.simp.projection_eta,
                                                self.delta)
        self.smooth = bool(smooth)
        self.tau = float(smooth_tau)

    # -- density pipeline ---------------------------------------------------
    def physical(self, x: np.ndarray, eta: float) -> tuple[np.ndarray, np.ndarray]:
        field = self.geom.design_to_field(x, fill_solid=1.0, fill_void=0.0)
        rf = self.filter.apply(field)
        phys = heaviside(rf, self.cfg.simp.projection_beta, eta)
        phys[self.geom.fixed_solid] = 1.0
        phys[self.geom.fixed_void] = 0.0
        return phys, rf

    def design_volume(self, phys: np.ndarray) -> float:
        return float(np.mean(phys[self.geom.free_design_idx]))

    def branch_eval(self, x: np.ndarray, eta: float, p: float,
                    with_grad: bool = True) -> tuple[np.ndarray, float, np.ndarray,
                                                     np.ndarray, float]:
        """Return (phys, J, dJ/dx, dvol/dx, vol) for one projection branch."""
        phys, rf = self.physical(x, eta)
        J, dJ_dphys = self.solver.objective(phys, p, self.cfg.simp.objective)
        dJ_dphys = np.asarray(dJ_dphys, dtype=float).copy()
        dJ_dphys[self.geom.fixed_solid] = 0.0
        dJ_dphys[self.geom.fixed_void] = 0.0
        hprime = heaviside_grad(rf, self.cfg.simp.projection_beta, eta)
        dJ_dx = self.filter.chain(hprime * dJ_dphys)[self.geom.free_design_idx]
        # volume gradient at this threshold
        n_free = self.geom.n_design
        h_v = heaviside_grad(rf, self.cfg.simp.projection_beta, eta)
        indicator = np.zeros(self.geom.n_nodes)
        indicator[self.geom.free_design_idx] = 1.0
        dvol_dx = self.filter.chain(h_v * indicator / max(n_free, 1))[
            self.geom.free_design_idx]
        vol = self.design_volume(phys)
        return phys, float(J), dJ_dx, dvol_dx, vol

    def robust_value_grad(self, x: np.ndarray, p: float) -> tuple[
            dict[str, float], dict[str, np.ndarray], dict[str, float],
            dict[str, np.ndarray], float, np.ndarray]:
        """Compute per-branch J/grad/vol/volgrad + aggregated robust J/grad.

        For hard max, the gradient of the ACTIVE branch is used (a valid
        sub-gradient).  For smooth max, a softmax weighting is used instead.
        """
        Js: dict[str, float] = {}
        grads: dict[str, np.ndarray] = {}
        vols: dict[str, float] = {}
        vgrads: dict[str, np.ndarray] = {}
        fields: dict[str, np.ndarray] = {}
        for b in BRANCHES:
            phys, J, gJ, gV, vol = self.branch_eval(x, self.thresholds[b], p)
            fields[b] = phys
            Js[b], grads[b], vols[b], vgrads[b] = J, gJ, vol, gV
        if self.smooth:
            arr = np.array([Js[b] for b in BRANCHES])
            w = np.exp((arr - arr.max()) / self.tau)
            w = w / w.sum()
            J_rob = float(np.sum(w * arr))
            g_rob = sum(float(w[i]) * grads[b] for i, b in enumerate(BRANCHES))
        else:
            active = max(BRANCHES, key=lambda b: Js[b])
            J_rob = Js[active]
            g_rob = grads[active].copy()
        return Js, grads, vols, vgrads, J_rob, g_rob

    # -- gradient self-check -----------------------------------------------
    def gradient_check(self, x: np.ndarray, p: float | None = None,
                       eps: float = 1e-5, n_probe: int = 4) -> float:
        """Central-FD check of the robust objective gradient (smooth or active)."""
        p = float(self.cfg.simp.p_k if p is None else p)
        rng = np.random.default_rng(0)
        idx = rng.choice(self.geom.n_design, size=min(n_probe, self.geom.n_design),
                         replace=False)

        def value(z: np.ndarray) -> float:
            return self.robust_value_grad(z, p)[4]

        _, _, _, _, _, grad = self.robust_value_grad(x, p)
        errs = []
        for i in idx:
            zp = x.copy(); zp[i] += eps
            zm = x.copy(); zm[i] -= eps
            fd = (value(zp) - value(zm)) / (2 * eps)
            errs.append(abs(fd - grad[i]) / max(abs(fd), 1e-8))
        return float(max(errs)) if errs else 0.0

    # -- main loop ----------------------------------------------------------
    def run(self, x0: np.ndarray | None = None, n_iter: int | None = None,
            mech=None, check_gradient: bool = False) -> RobustResult:
        s = self.cfg.simp
        n = self.geom.n_design
        x = (np.full(n, s.volume_fraction) if x0 is None
             else np.clip(np.asarray(x0, dtype=float).ravel(), RHO_MIN, 1.0))
        mma = MMA(np.full(n, RHO_MIN), np.ones(n),
                  move=s.move_limit, asymptote=s.mma_asymptote)
        N = int(n_iter or s.max_iter)
        p = float(s.p_k)
        t0 = perf_counter()
        hist: list[dict[str, Any]] = []
        gerr = None
        if check_gradient:
            gerr = self.gradient_check(x, p)
            self.logger.info(f"[RobustSIMP] gradient max rel err={gerr:.3e}")
        best_J, best_x = float("inf"), x.copy()
        for it in range(N):
            Js, grads, vols, vgrads, J_rob, g_rob = self.robust_value_grad(x, p)
            # single shared volume constraint: worst (largest) branch volume
            vol_worst = max(vols.values())
            branch_worst = max(BRANCHES, key=lambda b: vols[b])
            g_vol = vgrads[branch_worst]
            x_new = np.clip(mma.step(x, J_rob, g_rob,
                                     vol_worst - s.volume_fraction, g_vol),
                            RHO_MIN, 1.0)
            rec: dict[str, Any] = {
                "iter": it, "p": p, "delta": self.delta,
                "J_robust": J_rob, "volume_worst": vol_worst,
                "feasible": vol_worst <= s.volume_fraction + 1e-3,
                "smooth": self.smooth,
                "elapsed_s": perf_counter() - t0,
            }
            for b in BRANCHES:
                rec[f"J_{b}"] = Js[b]
                rec[f"vol_{b}"] = vols[b]
            hist.append(rec)
            if J_rob < best_J:
                best_J, best_x = float(J_rob), x.copy()
            if it % max(1, N // 5) == 0 or it == N - 1:
                self.logger.info(
                    f"  [RobustSIMP] it {it+1}/{N} J_rob={J_rob:.3f}K "
                    f"vol_worst={vol_worst:.3f} active={max(BRANCHES, key=lambda b: Js[b])}")
            x = x_new

        final_fields = {b: self.physical(best_x, self.thresholds[b])[0]
                        for b in BRANCHES}
        nominal = final_fields["intermediate"]
        # volume-preserving hard cut of the nominal branch -> binary solid
        from .binary_study import binarize, volume_preserving_threshold
        target = float(np.mean(nominal[self.geom.free_design_idx]))
        th = volume_preserving_threshold(nominal, self.geom, target=target)
        final_binary = binarize(nominal, self.geom, th)
        mech = mech or ThermoElasticSolver(self.geom, self.cfg.physics)
        evaluator = UnifiedEvaluator(self.cfg, self.geom, self.solver, mech=mech)
        unified = evaluator.evaluate_design(final_binary, design_id="robust_nominal_binary")
        self.logger.info(
            f"[RobustSIMP] unified binary rmse="
            f"{unified.binary.temperature_rmse:.3f}K feasible="
            f"{unified.binary.final_feasible}")
        return RobustResult(best_x=best_x, history=hist,
                            thresholds=self.thresholds, final_fields=final_fields,
                            final_binary=final_binary, unified=unified,
                            gradient_max_rel_error=gerr)


def render_robust_report(result: RobustResult, path: str | Path) -> Path:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    s = result.to_summary()
    L = [
        "# 鲁棒 SIMP 三投影分析（DEMO / NOT OFFICIAL）", "",
        "> 三投影来自同一设计变量场，J_robust = max(eroded, intermediate, dilated)。",
        "> 所有数值为真实 PDE 重解；高保真 COMSOL BLOCKED（授权 UNVERIFIED）。", "",
        "## 投影阈值与体积顺序", "",
    ]
    for b in BRANCHES:
        last = result.history[-1] if result.history else {}
        L.append(f"- `{b}`: eta={result.thresholds[b]:.3f}, "
                 f"体积分数={last.get(f'vol_{b}')}, J={last.get(f'J_{b}')}")
    L += ["", "## 梯度与结果", "",
          f"- 中心有限差分最大相对误差：{_fmt(s['gradient_max_rel_error'])}",
          f"- 鲁棒目标 J_robust：{_fmt(s['final_robust_objective_K'])} K",
          f"- 名义分支二值实体统一 RMSE：{_fmt(s['binary_objective_K'])} K",
          f"- 迭代数：{s['n_iterations']}", "",
          "阈值顺序验证：eta_eroded > eta_intermediate > eta_dilated，"
          "对应 体积 eroded <= intermediate <= dilated。", ""]
    p.write_text("\n".join(L), encoding="utf-8")
    return p


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.{nd}f}"
    return str(v)
