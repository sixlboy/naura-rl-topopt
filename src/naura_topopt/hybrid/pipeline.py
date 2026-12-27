"""RL -> candidate screening -> MMA local refinement -> COMSOL verification.

Every candidate is traceable to: design parameters, RL checkpoint, MMA config,
optimisation history, final density, and (if available) COMSOL verification.
MMA is NOT run every RL step; only for screened Top-K.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry
from ..physics.heat import HeatSolver
from ..rl.basis import RBFField
from ..runtime import get_logger, write_json
from ..topology.optimizer import SimpMmaOptimizer


@dataclass
class Candidate:
    id: int
    z: np.ndarray
    rl_checkpoint: str = ""
    origin: str = "RANDOM (UNTRAINED SAC)"   # never mislabelled as a trained policy
    screening: dict[str, Any] = field(default_factory=dict)
    mma_history: list[dict[str, Any]] = field(default_factory=list)
    final_density: np.ndarray | None = None
    comsol_result: dict[str, Any] | None = None
    unified: dict[str, Any] = field(default_factory=dict)
    feasible: bool = False
    trace: dict[str, Any] = field(default_factory=dict)


class HybridOptimizer:
    def __init__(self, cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver):
        self.cfg, self.geom, self.solver = cfg, geom, solver
        self.basis = RBFField(geom, cfg.rl.n_basis, cfg.rl.basis_kind)
        self.mma_opt = SimpMmaOptimizer(geom, solver, cfg)
        self.logger = get_logger()

    def generate_candidates(self, n: int, seed: int = 0,
                            rl_checkpoint: str = "") -> list[Candidate]:
        rng = np.random.default_rng(seed)
        # Honest provenance: candidate generation here is RANDOM sampling.
        # A declared checkpoint alone does NOT make these trained-SAC rollouts;
        # until a real policy rollout is wired in, label them accordingly.
        origin = ("RANDOM (SAC checkpoint declared but NOT used for rollout)"
                  if rl_checkpoint else "RANDOM (no SAC checkpoint, UNTRAINED)")
        cands = []
        for i in range(n):
            z = rng.uniform(self.cfg.rl.z_min, self.cfg.rl.z_max,
                            self.cfg.rl.n_basis)
            cands.append(Candidate(id=i, z=z, rl_checkpoint=rl_checkpoint,
                                   origin=origin))
        return cands

    def screen(self, candidates: list[Candidate], top_k: int) -> list[Candidate]:
        """Fast-PDE screening (no COMSOL)."""
        scored = []
        for c in candidates:
            rho = self.basis.field(c.z, self.cfg.simp.volume_fraction)
            sol = self.solver.solve(rho, self.cfg.simp.p_k)
            met = self.solver.metrics(sol)
            c.screening = met
            c.final_density = rho
            scored.append((met["temperature_rmse_K"], c))
        scored.sort(key=lambda t: t[0])
        return [c for _, c in scored[:top_k]]

    def refine(self, candidates: list[Candidate],
               local_iter: int) -> list[Candidate]:
        """Real MMA local refinement from each screened candidate."""
        for c in candidates:
            x0 = self.geom.field_to_design(c.final_density)
            x0 = np.clip(x0, 1e-3, 1.0)
            res = self.mma_opt.run(x0=x0, n_iter=local_iter)
            c.mma_history = res.history
            c.final_density = res.final_density
            c.trace = {
                "origin": c.origin,
                "rl_checkpoint": c.rl_checkpoint,
                "mma_config": self.cfg.simp.model_dump(),
                "objective_before": c.screening.get("temperature_rmse_K"),
                "objective_after": res.best_objective,
            }
        return candidates

    def verify(self, candidates: list[Candidate], backend) -> list[Candidate]:
        """Unified evaluation + optional high-fidelity verification.

        CRITICAL: ranking uses the SAME unified evaluation for every candidate,
        computed AFTER MMA refinement.  The pre-refinement screening score is
        kept only for traceability and is NEVER used to rank the final
        leaderboard (that would compare across optimisation stages).
        """
        from ..physics.evaluation import PASS, UnifiedEvaluator
        evaluator = UnifiedEvaluator(
            self.cfg, self.geom, self.solver,
            backend_name=(backend.name if backend is not None else "fast_fv_python"))
        for c in candidates:
            # Final unified evaluation of the REFINED density (real re-solve).
            pair = evaluator.evaluate_pair(c.final_density)
            c.unified = {k: v.to_dict() for k, v in pair.items()}
            final_state = pair["binary"]
            # COMSOL confirmation is required for HIGH-FIDELITY feasibility.
            res = backend.evaluate(
                c.final_density, {"case": "demo_thermal",
                                  "provenance": DEMO})
            c.comsol_result = res.to_dict()
            hf_ok = (backend is not None and backend.name != "null"
                     and res.solver_status == "ok"
                     and res.feasible(
                         stress_limit=self.cfg.rl.stress_limit,
                         volume_max=self.cfg.simp.volume_fraction,
                         volume_tol=self.cfg.rl.volume_tol))
            # Unified feasibility requires mechanical validity too; with no
            # COMSOL and no mechanics wired, final_feasible is UNKNOWN, and
            # high-fidelity confirmation is explicitly False.
            c.feasible = bool(hf_ok and final_state.final_feasible == PASS)
            c.trace["unified_objective_K"] = final_state.thermal_objective
            c.trace["final_feasible"] = final_state.final_feasible
            c.trace["high_fidelity_confirmed"] = bool(hf_ok)
            c.trace["ranking_basis"] = "unified_binary_after_mma"
        return candidates

    def run(self, outdir: str | Path, backend, n_candidates: int = 8,
            top_k: int = 3, seed: int = 0,
            rl_checkpoint: str = "") -> dict[str, Any]:
        out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
        cands = self.generate_candidates(n_candidates, seed, rl_checkpoint)
        screened = self.screen(cands, top_k)
        refined = self.refine(screened, self.cfg.benchmark.mma_local_iter)
        verified = self.verify(refined, backend)
        feasible = [c for c in verified if c.feasible]
        # Rank by the UNIFIED post-MMA objective only — same protocol for all.
        leaderboard = sorted(
            verified,
            key=lambda c: c.trace.get("unified_objective_K", float("inf")))
        payload = []
        for c in leaderboard:
            payload.append({
                "id": c.id, "z": c.z.tolist(),
                "rl_checkpoint": c.rl_checkpoint,
                "screening": c.screening, "unified": c.unified, "trace": c.trace,
                "comsol_result": c.comsol_result, "feasible": c.feasible,
                "high_fidelity_confirmed": c.trace.get("high_fidelity_confirmed", False),
            })
        write_json(out / "leaderboard.json", payload)
        for c in verified:
            if c.final_density is not None:
                np.savez_compressed(out / f"candidate_{c.id:03d}.npz",
                                    rho=c.final_density, z=c.z)
        summary = {
            "status": "completed", "provenance": DEMO,
            "n_candidates": n_candidates, "n_screened": top_k,
            "n_feasible": len(feasible),
            "leaderboard": str(out / "leaderboard.json"),
            "note": ("Feasibility requires COMSOL verification; "
                     "see each candidate's comsol_result.solver_status."),
        }
        write_json(out / "hybrid_summary.json", summary)
        self.logger.info(f"[Hybrid] feasible={len(feasible)}/{len(verified)} "
                         f"-> {out}")
        return summary
