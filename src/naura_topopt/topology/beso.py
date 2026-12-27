"""Phase 4 P2: BESO-style bidirectional DISCRETE topology search (DEMO).

This is an honest **BESO-inspired bidirectional discrete search**, not a claim
of textbook BESO.  It works directly on a 0/1 solid field and uses a *thermal*
sensitivity derived from the adjoint heat gradient of THIS project's objective
— NOT the classical stiffness-maximisation BESO formula.

Sensitivity derivation
----------------------
For SIMP conductivity ``k = k_void + (k_solid-k_void) rho^p`` the adjoint
gradient ``dJ/drho`` (from :class:`HeatSolver.objective`, already includes the
p-chain) measures the objective decrease per unit material at each node.  For a
binary variable switching from 0->1 the first-order change is
``dJ_add  ~= + dJ/drho`` (negative dJ/drho => adding material lowers J), and for
1->0 it is ``dJ_del ~= - dJ/drho``.  We rank candidate additions by the most
negative ``dJ/drho`` and candidate removals by the most positive ``dJ/drho``,
apply spatial smoothing, protect fixed regions, keep the solid count constant
(paired add+remove per step) and RE-SOLVE the heat PDE after every update.

Each accepted update must lower the REAL thermal objective; otherwise it is
reverted.  Mechanical constraints are evaluated separately via the unified
evaluator (never folded into the sensitivity).  Supports save/resume and
manual interruption.  All results DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy import ndimage

from ..config import RunConfig
from ..constants import DEMO, RHO_MIN
from ..geometry.demo_2d import DemoGeometry
from ..physics.evaluation import DesignEvaluation, UnifiedEvaluator
from ..physics.heat import HeatSolver
from ..physics.metrics import objective_from_metrics
from ..physics.mechanics import ThermoElasticSolver
from ..runtime import get_logger, write_json
from .simp import DensityFilter

ALGORITHM_LABEL = "BESO-inspired Bidirectional Discrete Search (thermal adjoint sensitivity)"


def _clean_binary(b: np.ndarray, geom: DemoGeometry,
                  min_component: int) -> tuple[np.ndarray, int]:
    """Keep the largest 8-connected solid component; return (field, removed)."""
    lab, n = ndimage.label(b.reshape(geom.ny, geom.nx) >= 0.5,
                           structure=np.ones((3, 3), dtype=int))
    if n <= 1:
        return b, 0
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    main = int(np.argmax(sizes))
    small = (lab > 0) & (lab != main)
    removed = int(small.sum())
    out = b.copy()
    out.reshape(geom.ny, geom.nx)[small] = 0.0
    out[geom.fixed_solid] = 1.0
    out[geom.fixed_void] = 0.0
    return out, removed


def _is_connected(b: np.ndarray, geom: DemoGeometry) -> bool:
    lab, n = ndimage.label(b.reshape(geom.ny, geom.nx) >= 0.5,
                           structure=np.ones((3, 3), dtype=int))
    return n <= 1


@dataclass
class BesoResult:
    initial_density: np.ndarray
    best_density: np.ndarray
    history: list[dict[str, Any]] = field(default_factory=list)
    unified_initial: DesignEvaluation | None = None
    unified_best: DesignEvaluation | None = None
    algorithm: str = ALGORITHM_LABEL
    pde_calls: int = 0
    provenance: str = DEMO

    def to_summary(self) -> dict[str, Any]:
        first = self.history[0] if self.history else {}
        last = self.history[-1] if self.history else {}
        return {
            "algorithm": self.algorithm,
            "iterations": len(self.history),
            "initial_objective_K": first.get("objective"),
            "best_objective_K": last.get("best_objective"),
            "initial_volume_fraction": first.get("volume_fraction"),
            "final_volume_fraction": last.get("volume_fraction"),
            "exchange_pairs": sum(h.get("exchanges", 0) for h in self.history),
            "pde_calls": self.pde_calls,
            "initial_binary_rmse_K": (self.unified_initial.binary.temperature_rmse
                                      if self.unified_initial else None),
            "best_binary_rmse_K": (self.unified_best.binary.temperature_rmse
                                   if self.unified_best else None),
            "provenance": self.provenance,
        }


class BidirectionalDiscreteSearch:
    """BESO-inspired paired add/remove search on a binary solid field."""

    def __init__(self, cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                 smooth_radius: float | None = None,
                 safe_removal: bool = False):
        self.cfg = cfg
        self.geom = geom
        self.solver = solver
        # safe_removal: only offer nodes whose deletion keeps the solid
        # connected, so a thin single-path start can still be optimised.
        # Default False keeps phase-4/6 behaviour bit-identical.
        self.safe_removal = bool(safe_removal)
        self.logger = get_logger()
        self.smooth_radius = float(cfg.simp.filter_radius if smooth_radius is None
                                   else smooth_radius)
        self.pde_calls = 0

    def _objective(self, rho: np.ndarray) -> float:
        self.pde_calls += 1
        sol = self.solver.solve(rho, float(self.cfg.simp.p_k))
        met = self.solver.metrics(sol)
        return objective_from_metrics(met, self.cfg.simp.objective)

    def _sensitivity(self, rho: np.ndarray) -> np.ndarray:
        self.pde_calls += 1
        _, dJ_drho = self.solver.objective(rho, float(self.cfg.simp.p_k),
                                            self.cfg.simp.objective)
        sens = np.asarray(dJ_drho, dtype=float).copy()
        filt = DensityFilter(self.geom, self.smooth_radius)
        sens = filt.apply(sens)
        sens[self.geom.fixed_solid] = 0.0
        sens[self.geom.fixed_void] = 0.0
        return sens

    def run(self, x0_binary: np.ndarray, n_iter: int = 15,
            exchanges_per_iter: int = 4, out: str | Path | None = None,
            resume_history: list[dict[str, Any]] | None = None,
            mech=None, check_hook=None) -> BesoResult:
        """Run paired-exchange discrete search starting from a real binary design."""
        b = np.asarray(x0_binary, dtype=float).ravel().copy()
        b[self.geom.fixed_solid] = 1.0
        b[self.geom.fixed_void] = 0.0
        # initial connectivity clean (record removals)
        b, removed0 = _clean_binary(b, self.geom, self.cfg.simp.min_feature_cells)
        initial = b.copy()
        J = self._objective(b)
        best_J, best_b = J, b.copy()
        target_count = int(np.sum(b[self.geom.free_design_idx] >= 0.5))
        hist: list[dict[str, Any]] = list(resume_history or [])
        t0 = perf_counter()
        free = self.geom.free_design_idx
        for it in range(n_iter):
            sens = self._sensitivity(b)
            solid_slots = free[b[free] >= 0.5]
            void_slots = free[b[free] < 0.5]
            if solid_slots.size == 0 or void_slots.size == 0:
                break
            # remove the nodes whose deletion hurts LEAST (largest positive dJ/drho)
            # add the nodes whose addition helps MOST (most negative dJ/drho)
            del_order = solid_slots[np.argsort(-sens[solid_slots])]
            add_order = void_slots[np.argsort(sens[void_slots])]
            if self.safe_removal:
                # keep only the deletions that do not sever the solid
                keep: list[int] = []
                for node in del_order:
                    trial = b.copy()
                    trial[node] = 0.0
                    if _is_connected(trial, self.geom):
                        keep.append(int(node))
                    if len(keep) >= exchanges_per_iter:
                        break
                if keep:
                    del_order = np.asarray(keep)
            k = min(exchanges_per_iter, del_order.size, add_order.size)
            accepted = 0
            for i in range(k):
                b_new = b.copy()
                b_new[del_order[i]] = 0.0
                b_new[add_order[i]] = 1.0
                b_new[self.geom.fixed_solid] = 1.0
                b_new[self.geom.fixed_void] = 0.0
                if not _is_connected(b_new, self.geom):
                    continue
                J_new = self._objective(b_new)
                if J_new < J - 1e-9:
                    b, J = b_new, J_new
                    accepted += 1
            if J < best_J - 1e-9:
                best_J, best_b = J, b.copy()
            count_now = int(np.sum(b[free] >= 0.5))
            rec = {
                "iter": it, "objective": J, "best_objective": best_J,
                "volume_fraction": float(np.mean(b)), "exchanges": accepted,
                "design_solid_nodes": count_now,
                "volume_preserved": count_now == target_count,
                "connected": _is_connected(b, self.geom),
                "elapsed_s": perf_counter() - t0,
            }
            hist.append(rec)
            self.logger.info(
                f"  [BESO] it {it+1}/{n_iter} J={J:.3f}K best={best_J:.3f}K "
                f"exchanges={accepted} vol={rec['volume_fraction']:.3f}")
            if check_hook is not None:
                check_hook(it, b)
            if out is not None and (it + 1) % max(1, n_iter // 3) == 0:
                self._save_state(Path(out), b, hist)

        mech = mech or ThermoElasticSolver(self.geom, self.cfg.physics)
        evaluator = UnifiedEvaluator(self.cfg, self.geom, self.solver, mech=mech)
        u0 = evaluator.evaluate_design(initial, design_id="beso_initial")
        ub = evaluator.evaluate_design(best_b, design_id="beso_best")
        result = BesoResult(initial_density=initial, best_density=best_b,
                            history=hist, unified_initial=u0, unified_best=ub,
                            pde_calls=self.pde_calls)
        if out is not None:
            self._save_state(Path(out), best_b, hist, final=True)
            write_json(Path(out) / "beso_summary.json", result.to_summary())
        return result

    def _save_state(self, out: Path, b: np.ndarray,
                    hist: list[dict[str, Any]], final: bool = False) -> None:
        out.mkdir(parents=True, exist_ok=True)
        name = "best_density.npy" if final else f"state_iter_{len(hist)}.npy"
        np.save(out / name, b)
        write_json(out / ("beso_history.json" if final else f"state_iter_{len(hist)}.json"),
                   {"history": hist, "algorithm": ALGORITHM_LABEL,
                    "provenance": DEMO})


def render_beso_report(result: BesoResult, path: str | Path) -> Path:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    s = result.to_summary()
    L = [
        "# BESO / 双向离散搜索验证（DEMO / NOT OFFICIAL）", "",
        f"- 算法身份：**{result.algorithm}**（非经典刚度 BESO）",
        "- 灵敏度来源：本项目热传导目标的伴随梯度（含 k=rho^p 链），非刚度最大化公式。",
        f"- 迭代：{s['iterations']}；成对交换接受：{s['exchange_pairs']}；PDE 调用：{s['pde_calls']}",
        f"- 初始体分数：{_fmt(s['initial_volume_fraction'],4)} → "
        f"最终：{_fmt(s['final_volume_fraction'],4)}",
        f"- 初始 RMSE：{_fmt(s['initial_objective_K'])} K → "
        f"最优：{_fmt(s['best_objective_K'])} K", "",
        "| 设计 | 二值实体 RMSE [K] | 最大应力 [MPa] | 体分数 | 可行性 |",
        "|---|---:|---:|---:|---|",
    ]
    for name, de in (("初始", result.unified_initial), ("最优", result.unified_best)):
        if de is None:
            continue
        b = de.binary
        st = b.max_von_mises_stress
        L.append(f"| {name} | {_fmt(b.temperature_rmse)} | "
                 f"{_fmt(None if st is None else st/1e6)} | "
                 f"{_fmt(b.volume_fraction,4)} | {b.final_feasible} |")
    L += ["", "每次交换真实热 PDE 重解 + 连通性检查 + 材料预算守恒（成对增删）。",
          "机械约束由统一评价器独立判定，不进入灵敏度。", ""]
    p.write_text("\n".join(L), encoding="utf-8")
    return p


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.{nd}f}"
    return str(v)
