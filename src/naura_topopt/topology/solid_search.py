"""Phase-5 improved solid search: multi-start + volume-cap BESO + exchange.

Fixes applied after the phase-5 audit:

1. ``Original`` is a legitimate starting candidate (design domain empty, real
   binary solid, volume 0.111 < cap).  The optimiser can now START there.
2. Volume is treated as an UPPER BOUND, not an equality.  The old paired-exchange
   forced ``vf`` constant; the new :meth:`grow_prune` may add OR remove material
   while ``vf <= cap``.  A separate fixed-volume mode is retained for the fair
   "layout-only" experiment (class A).
3. Source-path protection: nodes in/adjacent to the heat source region are never
   removed (they are fixed_solid already, but we also protect the near-source
   design ring from pruning so conduction paths are not severed).
4. Stagnation detection + best-feasible retention across the whole run.
5. Every accepted move is a REAL heat PDE re-solve; the best design is kept by
   the unified binary objective, never the last iterate.

All results DEMO / NOT OFFICIAL.  Not a claim of textbook BESO.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np
from scipy import ndimage

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry
from ..physics.heat import HeatSolver
from ..physics.metrics import objective_from_metrics
from ..runtime import get_logger, write_json
from .beso import BidirectionalDiscreteSearch, _clean_binary, _is_connected
from .binary_study import binarize, volume_preserving_threshold
from .simp import DensityFilter

ALGORITHM_LABEL = "Phase5 Multi-Start Volume-Cap Discrete Search (thermal adjoint)"


def original_candidate(cfg: RunConfig, geom: DemoGeometry) -> np.ndarray:
    """Real binary Original: fixed ring + source, design domain EMPTY (0)."""
    f = np.zeros(geom.n_nodes, dtype=float)
    f[geom.fixed_solid] = 1.0
    f[geom.fixed_void] = 0.0
    return f


def simp_candidate(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                   n_iter: int = 6, seed: int = 0) -> np.ndarray:
    """SIMP-MMA design binarised at a volume-preserving threshold."""
    from .optimizer import SimpMmaOptimizer
    opt = SimpMmaOptimizer(geom, solver, cfg)
    r = opt.run(n_iter=n_iter)
    phys = r.final_density if r.final_density is not None else np.full(geom.n_nodes, 0.45)
    th = volume_preserving_threshold(phys, geom)
    return binarize(phys, geom, th)


def random_feasible_candidate(cfg: RunConfig, geom: DemoGeometry,
                              seed: int = 0, fill_fraction: float = 0.5) -> np.ndarray:
    """Random 0/1 layout inside the volume cap, fixed regions respected."""
    free = geom.free_design_idx
    n = int(round(fill_fraction * free.size))
    f = np.zeros(geom.n_nodes, dtype=float)
    f[geom.fixed_solid] = 1.0
    f[geom.fixed_void] = 0.0
    pick = np.random.default_rng(seed).choice(free, size=n, replace=False)
    f[pick] = 1.0
    f, _ = _clean_binary(f, geom, cfg.simp.min_feature_cells)
    return f


def heatpath_candidate(cfg: RunConfig, geom: DemoGeometry,
                       source_solid: np.ndarray) -> np.ndarray:
    """Heuristic: Original plus a solid vertical column linking source to top.

    The phase-5 audit showed this HEATS the isolated eval surface (a diagnostic
    finding, not a claimed improvement).  Kept as an explicit candidate so the
    comparison is honest and reproducible.
    """
    f = source_solid.copy()
    X, _ = geom.meshgrid()
    src = geom.source.reshape(geom.ny, geom.nx)
    cols = np.where(src.any(axis=0))[0]
    if cols.size == 0:
        return f
    xc = int(round(cols.mean()))
    for iy in range(geom.ny):
        idx = iy * geom.nx + xc
        if idx in geom.free_design_idx:
            f[idx] = 1.0
    f[geom.fixed_solid] = 1.0
    f[geom.fixed_void] = 0.0
    return f


def rbf_candidate(cfg: RunConfig, geom: DemoGeometry, z: np.ndarray) -> np.ndarray:
    """RBF-parameterised candidate materialised to a real binary solid."""
    from ..rl.basis import RBFField
    basis = RBFField(geom, cfg.rl.n_basis, kind=cfg.rl.basis_kind)
    field = basis.field(np.asarray(z), cfg.simp.volume_fraction)
    th = volume_preserving_threshold(field, geom)
    return binarize(field, geom, th)


@dataclass
class StartResult:
    start_name: str
    initial_objective_K: float
    best_objective_K: float
    initial_volume: float
    best_volume: float
    binary_initial_K: float | None = None
    binary_best_K: float | None = None
    feasible: bool = False
    pde_calls: int = 0
    wall_time_s: float = 0.0
    iterations: int = 0
    best_density: np.ndarray | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d.pop("best_density", None)
        return d


class SolidSearch:
    """Discrete solid search with volume-cap grow/prune and multi-start."""

    def __init__(self, cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver):
        self.cfg = cfg
        self.geom = geom
        self.solver = solver
        self.logger = get_logger()
        self.cap = float(cfg.simp.volume_fraction)
        self.pde_calls = 0

    def _objective(self, rho: np.ndarray) -> float:
        self.pde_calls += 1
        sol = self.solver.solve(rho, float(self.cfg.simp.p_k))
        m = self.solver.metrics(sol)
        return objective_from_metrics(m, self.cfg.simp.objective)

    def _sensitivity(self, rho: np.ndarray) -> np.ndarray:
        self.pde_calls += 1
        _, g = self.solver.objective(rho, float(self.cfg.simp.p_k),
                                     self.cfg.simp.objective)
        s = np.asarray(g, dtype=float).copy()
        s = DensityFilter(self.geom, self.cfg.simp.filter_radius).apply(s)
        s[self.geom.fixed_solid] = 0.0
        s[self.geom.fixed_void] = 0.0
        return s

    def _protected(self) -> np.ndarray:
        """Design nodes adjacent to source are protected from pruning."""
        lab, n = ndimage.label(self.geom.source.reshape(self.geom.ny, self.geom.nx),
                               structure=np.ones((3, 3), dtype=int))
        dil = ndimage.binary_dilation(self.geom.source.reshape(self.geom.ny, self.geom.nx),
                                      structure=np.ones((3, 3), dtype=int))
        prot = np.zeros(self.geom.n_nodes, dtype=bool)
        prot[dil.ravel()] = True
        return prot

    def run_from(self, name: str, x0: np.ndarray, n_iter: int = 12,
                 per_iter: int = 4, volume_mode: str = "cap",
                 mech=None, out: str | Path | None = None,
                 check_hook: Callable[[int, np.ndarray], None] | None = None) -> StartResult:
        """Run one start. volume_mode: 'cap' (add/remove) or 'fixed' (exchange)."""
        t0 = perf_counter()
        self.pde_calls = 0
        b = np.asarray(x0, dtype=float).ravel().copy()
        b[self.geom.fixed_solid] = 1.0
        b[self.geom.fixed_void] = 0.0
        b, _ = _clean_binary(b, self.geom, self.cfg.simp.min_feature_cells)
        J = self._objective(b)
        best_J, best_b = J, b.copy()
        J0 = J
        free = self.geom.free_design_idx
        prot = self._protected()
        hist: list[dict[str, Any]] = []
        stall = 0
        for it in range(n_iter):
            sens = self._sensitivity(b)
            solid_slots = free[(b[free] >= 0.5) & ~prot[free]]
            void_slots = free[b[free] < 0.5]
            if volume_mode == "cap":
                moves: list[tuple[int, int]] = []
                # remove harmful material (largest positive dJ/drho)
                for idx in solid_slots[np.argsort(-sens[solid_slots])][:per_iter]:
                    if float(np.mean(b)) - 1.0 / self.geom.n_nodes >= 0.0:
                        moves.append((int(idx), 0))
                # add helpful material (most negative dJ/drho) if under cap
                for idx in void_slots[np.argsort(sens[void_slots])][:per_iter]:
                    if float(np.mean(b)) + 1.0 / self.geom.n_nodes <= self.cap + 1e-9:
                        moves.append((int(idx), 1))
                for idx, val in moves:
                    bn = b.copy(); bn[idx] = float(val)
                    bn[self.geom.fixed_solid] = 1.0
                    bn[self.geom.fixed_void] = 0.0
                    if not _is_connected(bn, self.geom):
                        continue
                    if float(np.mean(bn)) > self.cap + 1e-9:
                        continue
                    Jn = self._objective(bn)
                    if Jn < J - 1e-9:
                        b, J = bn, Jn
            else:  # fixed-volume paired exchange (fair layout-only experiment)
                if solid_slots.size == 0 or void_slots.size == 0:
                    break
                dels = solid_slots[np.argsort(-sens[solid_slots])]
                adds = void_slots[np.argsort(sens[void_slots])]
                k = min(per_iter, dels.size, adds.size)
                for i in range(k):
                    bn = b.copy(); bn[dels[i]] = 0.0; bn[adds[i]] = 1.0
                    bn[self.geom.fixed_solid] = 1.0
                    bn[self.geom.fixed_void] = 0.0
                    if not _is_connected(bn, self.geom):
                        continue
                    Jn = self._objective(bn)
                    if Jn < J - 1e-9:
                        b, J = bn, Jn
            if J < best_J - 1e-7:
                best_J, best_b, stall = J, b.copy(), 0
            else:
                stall += 1
            rec = {"iter": it, "J": J, "best_J": best_J,
                   "volume": float(np.mean(b)), "stall": stall,
                   "connected": _is_connected(b, self.geom),
                   "elapsed_s": perf_counter() - t0}
            hist.append(rec)
            if check_hook is not None:
                check_hook(it, b)
            if stall >= max(3, n_iter // 3):  # stagnation -> stop early
                break

        from ..physics.evaluation import UnifiedEvaluator
        from ..physics.mechanics import ThermoElasticSolver
        mech = mech or ThermoElasticSolver(self.geom, self.cfg.physics)
        ev = UnifiedEvaluator(self.cfg, self.geom, self.solver, mech=mech)
        u0 = ev.evaluate_design(np.asarray(x0), design_id=f"{name}_initial")
        ub = ev.evaluate_design(best_b, design_id=f"{name}_best")
        v = ub.binary.volume_fraction or 0.0
        return StartResult(
            start_name=name, initial_objective_K=J0, best_objective_K=best_J,
            initial_volume=float(np.mean(np.asarray(x0))), best_volume=v,
            binary_initial_K=u0.binary.temperature_rmse,
            binary_best_K=ub.binary.temperature_rmse,
            feasible=(ub.binary.final_feasible == "PASS"),
            pde_calls=self.pde_calls, wall_time_s=perf_counter() - t0,
            iterations=len(hist), best_density=best_b, history=hist)


def multistart(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
               starts: dict[str, np.ndarray] | None = None,
               n_iter: int = 12, per_iter: int = 4, volume_mode: str = "cap",
               outdir: str | Path | None = None, mech=None) -> dict[str, Any]:
    """Uniform-budget multi-start experiment with success-rate bookkeeping."""
    out = Path(outdir) if outdir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    orig = original_candidate(cfg, geom)
    if starts is None:
        starts = {
            "Original": orig,
            "SIMP-Binary": simp_candidate(cfg, geom, solver, n_iter=6),
            "Random-50%": random_feasible_candidate(cfg, geom, seed=0, fill_fraction=0.5),
            "Random-25%": random_feasible_candidate(cfg, geom, seed=1, fill_fraction=0.25),
            "HeatPath": heatpath_candidate(cfg, geom, orig),
        }
    searcher = SolidSearch(cfg, geom, solver)
    results: dict[str, StartResult] = {}
    for name, cand in starts.items():
        r = searcher.run_from(name, cand, n_iter=n_iter, per_iter=per_iter,
                              volume_mode=volume_mode, mech=mech)
        results[name] = r
        if r.best_density is not None and out:
            np.save(out / f"best_{name}.npy", r.best_density)
        logger = get_logger()
        logger.info(f"[MultiStart] {name}: J {r.initial_objective_K:.3f} -> "
                    f"{r.best_objective_K:.3f} K, vf={r.best_volume:.4f}, "
                    f"feasible={r.feasible}, pde={r.pde_calls}")
    feasible = {k: v for k, v in results.items() if v.feasible}
    best_name = min(feasible, key=lambda k: feasible[k].binary_best_K or 1e30) if feasible else None
    # compare against Original baseline under the SAME unified evaluator
    base = results.get("Original")
    report = {
        "provenance": DEMO,
        "algorithm": ALGORITHM_LABEL,
        "volume_mode": volume_mode,
        "volume_cap": cfg.simp.volume_fraction,
        "n_iter": n_iter, "per_iter": per_iter,
        "starts": {k: v.to_dict() for k, v in results.items()},
        "n_starts": len(results),
        "n_feasible": len(feasible),
        "success_rate": len(feasible) / max(len(results), 1),
        "best_feasible_start": best_name,
        "best_feasible_binary_K": (feasible[best_name].binary_best_K
                                   if best_name else None),
        "original_initial_binary_K": (base.binary_initial_K if base else None),
        "original_best_binary_K": (base.binary_best_K if base else None),
        "improvement_vs_original_K": (
            (base.binary_best_K - feasible[best_name].binary_best_K)
            if base and best_name and base.binary_best_K and feasible[best_name].binary_best_K
            else None),
        "total_pde_calls": sum(v.pde_calls for v in results.values()),
        "total_wall_time_s": sum(v.wall_time_s for v in results.values()),
        "note": ("Multi-start gain vs algorithm gain: compare each start's "
                 "initial->best delta (algorithm) with best-across-starts minus "
                 "best-initial (start selection). All final designs use the "
                 "unified binary PDE re-evaluation. DEMO / NOT OFFICIAL."),
    }
    if out:
        write_json(out / "multistart_summary.json", report)
    return report
