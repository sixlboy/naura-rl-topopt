"""Phase-4 solid hybrid pipeline.

SAC candidates -> materialised 0/1 solids -> geometry check -> fast PDE screen
-> Top-K discrete local search -> thermo-structural unified re-evaluation ->
best feasible solid -> COMSOL (only when legally authorised).

Honesty rules
-------------
* Without a real trained SAC checkpoint the SAC track is ``UNTRAINED/BLOCKED``.
  A separate, explicitly named Random Search + local search track MAY run.
* Ranking always uses the unified BINARY-solid objective after all local work.
* Without a COMSOL-verified result the final label is ``DEMO_FEM_ONLY``.
* Benefits are decomposed by stage so RL and local search contributions are
  never conflated.
"""
from __future__ import annotations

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
from ..topology.beso import BidirectionalDiscreteSearch, _is_connected
from ..topology.binary_study import binarize, volume_preserving_threshold


class _Counter:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self) -> None:
        self.n += 1


class _CountingSolver:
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


class SolidHybridOptimizer:
    def __init__(self, cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver):
        self.cfg = cfg
        self.geom = geom
        self.solver = solver
        self.basis = RBFField(geom, cfg.rl.n_basis, cfg.rl.basis_kind)
        self.logger = get_logger()

    # -- materialisation ----------------------------------------------------
    def materialise(self, z: np.ndarray) -> np.ndarray | None:
        """RBF coefficients -> filtered/projected/fixed/volume-corrected solid."""
        field = self.basis.field(z, self.cfg.simp.volume_fraction)
        target = float(np.mean(field[self.geom.free_design_idx]))
        th = volume_preserving_threshold(field, self.geom, target=target)
        b = binarize(field, self.geom, th)
        b[self.geom.fixed_solid] = 1.0
        b[self.geom.fixed_void] = 0.0
        if not _is_connected(b, self.geom):
            return None
        return b

    # -- candidate generation ----------------------------------------------
    def _random_candidates(self, n: int, seed: int) -> tuple[list[np.ndarray], str]:
        rng = np.random.default_rng(seed)
        return [rng.uniform(self.cfg.rl.z_min, self.cfg.rl.z_max,
                            self.cfg.rl.n_basis) for _ in range(n)], (
            "RANDOM SEARCH (UNTRAINED SAC NOT USED)")

    def _sac_candidates(self, n: int, seed: int,
                        checkpoint: str) -> tuple[list[np.ndarray] | None, str]:
        if not checkpoint or not Path(checkpoint).exists():
            return None, "SAC UNTRAINED / BLOCKED (no checkpoint)"
        try:
            from stable_baselines3 import SAC  # type: ignore
            model = SAC.load(checkpoint, device="cpu")
        except Exception as exc:  # noqa: BLE001
            return None, f"SAC UNTRAINED / BLOCKED (load failed: {type(exc).__name__})"
        rng = np.random.default_rng(seed)
        obs = np.concatenate([np.zeros(self.cfg.rl.n_basis),
                              np.zeros(9, dtype=np.float32)]).astype(np.float32)
        zs: list[np.ndarray] = []
        z = np.zeros(self.cfg.rl.n_basis)
        for _ in range(n):
            # policy proposes a local increment; a small random restart avoids
            # a deterministic collapse at identical observations.
            action, _ = model.predict(obs, deterministic=False)
            z = np.clip(z + np.asarray(action) * self.cfg.rl.action_scale
                        + 0.02 * rng.normal(size=z.size),
                        self.cfg.rl.z_min, self.cfg.rl.z_max)
            zs.append(z.copy())
            obs[:z.size] = z.astype(np.float32)
        return zs, "SAC(trained-checkpoint)"

    # -- one optimisation track --------------------------------------------
    def _run_track(self, name: str, zs: list[np.ndarray], top_k: int,
                   out: Path, counter: _Counter,
                   csolver: _CountingSolver) -> dict[str, Any]:
        t0 = perf_counter()
        solid_candidates: list[tuple[np.ndarray, float, np.ndarray]] = []
        n_requested = len(zs)
        n_geometrically_valid = 0
        for i, z in enumerate(zs):
            b = self.materialise(z)
            if b is None:
                continue
            n_geometrically_valid += 1
            sol = csolver.solve(b, self.cfg.simp.p_k)
            met = csolver.metrics(sol)
            solid_candidates.append((b, float(met["temperature_rmse_K"]), z))
        screen_calls = counter.n
        solid_candidates.sort(key=lambda t: t[1])
        chosen = solid_candidates[:top_k]
        reference = solid_candidates[0][1] if solid_candidates else None
        refined: list[dict[str, Any]] = []
        for rank, (b0, j0, z) in enumerate(chosen):
            beso = BidirectionalDiscreteSearch(self.cfg, self.geom, csolver)
            rr = beso.run(b0, n_iter=self.cfg.benchmark.beso_iter,
                          exchanges_per_iter=self.cfg.benchmark.beso_exchanges)
            local_calls = counter.n - screen_calls
            refined.append({
                "rank": rank, "z": z.tolist(),
                "screen_rmse_K": j0,
                "local_best_rmse_K": rr.best_density is not None and float(
                    _fast_rmse(csolver, rr.best_density, self.cfg.simp.p_k)),
                "local_history": rr.history,
                "local_pde_calls": rr.pde_calls,
                "density": rr.best_density,
                "pde_calls_after_local": counter.n,
            })
            np.save(out / f"{name}_candidate_{rank:02d}.npy", rr.best_density)
        local_calls_total = counter.n - screen_calls
        # Unified thermo-structural re-evaluation of every refined solid.
        mech = ThermoElasticSolver(self.geom, self.cfg.physics)
        evaluator = UnifiedEvaluator(
            self.cfg, self.geom, csolver, mech=mech,
            backend_name="fast_fv_python(DEMO)")
        for item in refined:
            u = evaluator.evaluate_design(item["density"],
                                          design_id=f"{name}_{item['rank']}")
            item["unified"] = u.to_dict()
            item["unified_binary_rmse_K"] = u.binary.temperature_rmse
            item["final_feasible"] = u.binary.final_feasible == PASS
            item["mechanical_status"] = u.binary.mechanical_valid
        final_calls = counter.n - screen_calls - local_calls_total
        feasible = [r for r in refined if r["final_feasible"]]
        best = min(refined, key=lambda r: r["unified_binary_rmse_K"]) if refined else None
        best_feasible = (min(feasible, key=lambda r: r["unified_binary_rmse_K"])
                         if feasible else None)
        payload = [{
            "rank": r["rank"], "z": r["z"],
            "screen_rmse_K": r["screen_rmse_K"],
            "local_best_rmse_K": r["local_best_rmse_K"],
            "unified_binary_rmse_K": r["unified_binary_rmse_K"],
            "volume_fraction": r["unified"]["binary"]["volume_fraction"],
            "max_von_mises_stress_Pa":
                r["unified"]["binary"]["max_von_mises_stress"],
            "max_displacement_m": r["unified"]["binary"]["max_displacement"],
            "final_feasible": r["final_feasible"],
            "mechanical_status": r["mechanical_status"],
            "local_pde_calls": r["local_pde_calls"],
        } for r in refined]
        write_json(out / f"{name}_leaderboard.json", payload)
        return {
            "track": name,
            "n_candidates_requested": n_requested,
            "n_geometrically_valid": n_geometrically_valid,
            "n_top_k": len(chosen),
            "n_feasible": len(feasible),
            "stage_benefit": {
                "candidate_screen_rmse_K": reference,
                "local_search_rmse_K": (
                    min((r["local_best_rmse_K"] for r in refined
                         if r["local_best_rmse_K"] is not None), default=None)),
                "unified_binary_rmse_K": (
                    best["unified_binary_rmse_K"] if best else None),
                "note": ("Screening uses fast RMSE on 0/1 solids; local search "
                         "uses the same fast solver; the final number is the "
                         "unified binary re-solve including mechanics."),
            },
            "pde_calls": {
                "screen": screen_calls, "local": local_calls_total,
                "final_unified": final_calls, "total": counter.n},
            "wall_time_s": perf_counter() - t0,
            "best": (payload[0] if payload else None),
            "best_feasible": ({
                "rank": best_feasible["rank"],
                "unified_binary_rmse_K": best_feasible["unified_binary_rmse_K"],
            } if best_feasible else None),
            "label": "DEMO_FEM_ONLY (COMSOL not verified)",
        }

    def run(self, outdir: str | Path, backend=None, n_candidates: int = 8,
            top_k: int = 3, seed: int = 0,
            rl_checkpoint: str = "") -> dict[str, Any]:
        out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
        counter = _Counter()
        csolver = _CountingSolver(self.solver, counter)

        # Track 1: SAC — strictly gated by a trained checkpoint.
        zs, sac_status = self._sac_candidates(
            n_candidates, seed, rl_checkpoint)
        tracks: dict[str, Any] = {}
        if zs is None:
            tracks["SAC"] = {
                "status": "UNTRAINED / BLOCKED", "reason": sac_status,
                "note": ("Random Search is a SEPARATE baseline track below; "
                         "it is never reported as SAC."),
            }
        else:
            tracks["SAC"] = self._run_track(
                "sac", zs, top_k, out, counter, csolver)
            tracks["SAC"]["status"] = "EVALUATED"

        # Track 2: independent Random Search + the SAME discrete local search.
        rz, rlabel = self._random_candidates(n_candidates, seed)
        tracks["RandomSearch"] = self._run_track(
            "random", rz, top_k, out, counter, csolver)
        tracks["RandomSearch"]["status"] = "EVALUATED"
        tracks["RandomSearch"]["label"] = rlabel

        # High-fidelity confirmation only with a legal, available COMSOL backend.
        hf_status = "BLOCKED"
        if backend is not None and backend.name != "null":
            hf_status = "AVAILABLE (user-invoked)"
        summary = {
            "status": ("UNTRAINED / BLOCKED (SAC track only)"
                       if zs is None else "COMPLETED"),
            "provenance": DEMO, "tracks": tracks,
            "high_fidelity_status": hf_status,
            "final_label": "DEMO_FEM_ONLY",
            "note": ("UNTRAINED SAC is never replaced by random search; "
                     "both tracks are retained separately with identical "
                     "evaluation and local-search budgets."),
        }
        write_json(out / "solid_hybrid_summary.json", summary)
        self.logger.info(f"[SolidHybrid] status={summary['status']} -> {out}")
        return summary


def _fast_rmse(solver: HeatSolver, rho: np.ndarray, p: float) -> float:
    sol = solver.solve(rho, p)
    return float(solver.metrics(sol)["temperature_rmse_K"])
