"""Unified candidate-evaluation protocol.

Every design — regardless of the algorithm that produced it (SIMP+MMA, robust
SIMP, BESO/discrete search, CMA-ES, SAC, hybrid, or the original design) — is
evaluated through THIS module with a single fixed set of physical parameters.
This eliminates the historical bug where the optimiser reported an objective
at continuation p=1 while the benchmark re-evaluated at fixed p=3 (the
"11 K vs 43 K" discrepancy).

Key invariants
--------------
* ``p_eval`` and ``beta_eval`` are fixed from config and independent of any
  optimiser continuation stage.
* Continuous-field evaluation and binarised-solid evaluation are separate and
  BOTH trigger a real PDE re-solve (no recycling of an optimiser-stage result).
* A metric that was not computed stays ``None`` with an ``UNKNOWN`` status —
  it is NEVER silently treated as passing.
* ``final_feasible`` can be PASS only when thermal, mechanical AND
  manufacturing statuses are all PASS.  A THERMAL-ONLY result is UNKNOWN,
  never PASS.
* Phase 4 traceability: every evaluation records the real number of PDE calls,
  wall-clock seconds, physics backend, and BOTH continuous/binary objectives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry
from .heat import HeatSolver
from .metrics import objective_from_metrics
from .mechanics import ThermoElasticSolver

UNKNOWN = "UNKNOWN"
PASS = "PASS"
FAIL = "FAIL"

PHYSICAL_MODEL_VERSION = "heat_fv_v1+thermoelastic_cst_v1"


@dataclass
class CandidateEvaluation:
    """Machine-readable, backend-tagged evaluation of ONE design state.

    Phase-4 adds traceability fields (pde_calls, wall_time_seconds,
    physics_backend, continuous_objective, binary_objective,
    feasibility_status) while preserving all phase-2/3 field names so that
    existing callers keep working unchanged.
    """

    density_state: str = "continuous"          # continuous | binary
    thermal_objective: float | None = None     # K, unified objective (rmse|std)
    temperature_mean: float | None = None
    temperature_std: float | None = None
    temperature_rmse: float | None = None
    temperature_range: float | None = None
    temperature_max_K: float | None = None
    excess_temperature_K: float | None = None
    max_von_mises_stress: float | None = None  # Pa
    max_displacement: float | None = None      # m
    mechanical_residual: float | None = None
    volume_fraction: float | None = None
    thermal_valid: str = UNKNOWN
    mechanical_valid: str = UNKNOWN
    manufacturing_valid: str = UNKNOWN
    final_feasible: str = UNKNOWN
    constraint_violation: float = 0.0
    evaluation_backend: str = "fast_fv_python"
    physical_model_version: str = PHYSICAL_MODEL_VERSION
    p_eval: float = 3.0
    beta_eval: float = 4.0
    evaluation_domain: str = "eval_surface"
    provenance: str = DEMO
    notes: list[str] = field(default_factory=list)
    # ---- phase-4 traceability -------------------------------------------
    pde_calls: int = 0                 # real heat PDE solves for this evaluation
    fem_calls: int = 0                 # real thermo-elastic FEM solves
    wall_time_seconds: float = 0.0
    physics_backend: str = "fast_fv_python"
    continuous_objective: float | None = None   # K, continuous-field objective
    binary_objective: float | None = None       # K, binarised-solid objective
    feasibility_status: str = UNKNOWN           # aggregate alias of final_feasible

    def is_feasible(self) -> bool:
        return self.final_feasible == PASS

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["notes"] = list(self.notes)
        return d


@dataclass
class DesignEvaluation:
    """Pair of continuous + binary evaluations for ONE final design."""

    continuous: CandidateEvaluation
    binary: CandidateEvaluation
    # fields required by the phase-4 unified evaluation protocol
    continuous_objective: float | None = None
    binary_objective: float | None = None
    volume_fraction: float | None = None
    stress_max: float | None = None
    displacement_max: float | None = None
    feasibility_status: str = UNKNOWN
    pde_calls: int = 0
    fem_calls: int = 0
    wall_time_seconds: float = 0.0
    physics_backend: str = "fast_fv_python"
    provenance: str = DEMO

    def to_dict(self) -> dict[str, Any]:
        return {
            "continuous": self.continuous.to_dict(),
            "binary": self.binary.to_dict(),
            "continuous_objective": self.continuous_objective,
            "binary_objective": self.binary_objective,
            "volume_fraction": self.volume_fraction,
            "stress_max": self.stress_max,
            "displacement_max": self.displacement_max,
            "feasibility_status": self.feasibility_status,
            "pde_calls": self.pde_calls,
            "fem_calls": self.fem_calls,
            "wall_time_seconds": self.wall_time_seconds,
            "physics_backend": self.physics_backend,
            "provenance": self.provenance,
        }


class UnifiedEvaluator:
    """Fixed-parameter evaluator shared by ALL algorithms and the benchmark."""

    def __init__(self, cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                 mech: ThermoElasticSolver | None = None,
                 backend_name: str = "fast_fv_python"):
        self.cfg = cfg
        self.geom = geom
        self.solver = solver
        self.mech = mech
        self.backend_name = backend_name
        self.p_eval = float(cfg.simp.p_k)             # fixed, final penalty
        self.beta_eval = float(cfg.simp.projection_beta)
        self.objective_kind = cfg.simp.objective
        self.stress_limit = float(cfg.rl.stress_limit)
        self.volume_max = float(cfg.simp.volume_fraction)
        self.volume_tol = float(cfg.rl.volume_tol)
        self.model_version = (PHYSICAL_MODEL_VERSION if mech is not None
                              else "heat_fv_v1+THERMAL_ONLY")
        # cumulative counters (for external audit); per-call counters are set
        # inside evaluate_* and copied onto each CandidateEvaluation.
        self.total_pde_calls = 0
        self.total_fem_calls = 0
        self._pde_this_call = 0
        self._fem_this_call = 0

    def _thermal(self, rho: np.ndarray, ev: CandidateEvaluation) -> np.ndarray | None:
        """Real heat solve; fills thermal metrics. Returns T field or None."""
        try:
            self.total_pde_calls += 1
            self._pde_this_call += 1
            sol = self.solver.solve(rho, self.p_eval)
        except Exception as exc:  # noqa: BLE001
            ev.thermal_valid = FAIL
            ev.notes.append(f"heat_solve_failed: {type(exc).__name__}: {exc}")
            return None
        met = self.solver.metrics(sol)
        ev.temperature_mean = met["temperature_mean_K"]
        ev.temperature_std = met["temperature_std_K"]
        ev.temperature_range = met["temperature_range_K"]
        ev.temperature_rmse = met["temperature_rmse_K"]
        ev.temperature_max_K = met.get("temperature_max_K")
        ev.excess_temperature_K = met.get("excess_temperature_K")
        ev.thermal_objective = objective_from_metrics(met, self.objective_kind)
        ok = (sol.converged and np.isfinite(ev.temperature_rmse)
              and np.isfinite(ev.thermal_objective))
        ev.thermal_valid = PASS if ok else FAIL
        if not ok:
            ev.notes.append("thermal metrics non-finite or solver not converged")
        return sol.T

    def _mechanical(self, rho: np.ndarray, T: np.ndarray | None,
                    ev: CandidateEvaluation) -> None:
        if self.mech is None or T is None:
            ev.notes.append("mechanical metrics UNKNOWN (no validated solver or T)")
            return
        try:
            self.total_fem_calls += 1
            self._fem_this_call += 1
            m = self.mech.solve(rho, T, p_e=self.cfg.simp.p_e)
        except Exception as exc:  # noqa: BLE001
            ev.mechanical_valid = FAIL
            ev.notes.append(f"mechanical_solve_failed: {type(exc).__name__}: {exc}")
            return
        ev.max_von_mises_stress = m.max_stress
        ev.max_displacement = m.max_displacement
        ev.mechanical_residual = m.equilibrium_residual
        ok = (m.converged and np.isfinite(m.max_stress)
              and m.equilibrium_residual < 1e-6
              and m.max_stress <= self.stress_limit)
        ev.mechanical_valid = PASS if ok else FAIL
        ev.notes.append(
            "stress from DEMO thermo-elastic FEM with unverified material "
            "constants; high-fidelity COMSOL confirmation REQUIRED before "
            "treating as engineering-feasible")
        if not ok:
            ev.notes.append("stress exceeds limit or equilibrium not converged")

    def _manufacturing(self, rho: np.ndarray, ev: CandidateEvaluation) -> None:
        """Check connectivity + volume + minimum feature (DEMO heuristics)."""
        from scipy import ndimage
        b = np.asarray(rho).reshape(self.geom.ny, self.geom.nx) >= 0.5
        lab, n = ndimage.label(b, structure=np.ones((3, 3), dtype=int))
        if n == 0:
            ev.manufacturing_valid = FAIL
            ev.notes.append("no solid material after binarisation")
            return
        sizes = np.bincount(lab.ravel())[1:]
        main = int(np.argmax(sizes)) + 1
        isolated = int(np.sum(sizes < self.cfg.simp.min_feature_cells ** 2))
        issues: list[str] = []
        if isolated > 0:
            issues.append(f"{isolated} isolated/undersized component(s)")
        vf = ev.volume_fraction
        vol_ok = vf is not None and vf <= self.volume_max + self.volume_tol
        if not vol_ok:
            issues.append("volume fraction over limit")
        if issues:
            ev.manufacturing_valid = FAIL
            ev.notes.extend(issues)
        else:
            ev.manufacturing_valid = PASS
        ev.constraint_violation = (max(0.0, vf - self.volume_max - self.volume_tol)
                                   if vf is not None else 0.0)

    def _finalise(self, ev: CandidateEvaluation) -> CandidateEvaluation:
        if (ev.thermal_valid == PASS and ev.mechanical_valid == PASS
                and ev.manufacturing_valid == PASS):
            ev.final_feasible = PASS
        elif UNKNOWN in (ev.thermal_valid, ev.mechanical_valid,
                         ev.manufacturing_valid):
            ev.final_feasible = UNKNOWN
        else:
            ev.final_feasible = FAIL
        ev.feasibility_status = ev.final_feasible
        ev.physical_model_version = self.model_version
        ev.evaluation_backend = self.backend_name
        ev.physics_backend = self.backend_name
        ev.pde_calls = self._pde_this_call
        ev.fem_calls = self._fem_this_call
        return ev

    def _start_call(self) -> float:
        self._pde_this_call = 0
        self._fem_this_call = 0
        return perf_counter()

    def evaluate_continuous(self, rho: np.ndarray,
                            design_id: str = "") -> CandidateEvaluation:
        """Evaluate the continuous density field with a REAL PDE re-solve."""
        t0 = self._start_call()
        rho = np.asarray(rho, dtype=float).ravel()
        ev = CandidateEvaluation(density_state="continuous",
                                 p_eval=self.p_eval, beta_eval=self.beta_eval)
        ev.volume_fraction = float(np.mean(rho))
        T = self._thermal(rho, ev)
        self._mechanical(rho, T, ev)
        self._manufacturing(rho, ev)
        ev.continuous_objective = ev.thermal_objective
        ev.wall_time_seconds = perf_counter() - t0
        if design_id:
            ev.notes.append(f"design_id={design_id}")
        return self._finalise(ev)

    def evaluate_binary(self, rho: np.ndarray, threshold: float | None = None,
                        design_id: str = "") -> CandidateEvaluation:
        """Binarise then do a FULL independent re-solve (real re-analysis).

        Voxels below threshold become void density (k_void via SIMP), voxels at
        or above become solid.  No optimiser-stage result is reused.
        """
        t0 = self._start_call()
        th = float(self.cfg.simp.projection_eta if threshold is None else threshold)
        rho = np.asarray(rho, dtype=float).ravel()
        binary = np.where(rho >= th, 1.0, 0.0)
        ev = CandidateEvaluation(density_state="binary",
                                 p_eval=self.p_eval, beta_eval=self.beta_eval)
        ev.volume_fraction = float(np.mean(binary))
        T = self._thermal(binary, ev)
        self._mechanical(binary, T, ev)
        self._manufacturing(binary, ev)
        ev.binary_objective = ev.thermal_objective
        ev.wall_time_seconds = perf_counter() - t0
        ev.notes.append(f"binarised at threshold={th}; full PDE re-solve")
        if design_id:
            ev.notes.append(f"design_id={design_id}")
        return self._finalise(ev)

    def evaluate_pair(self, rho: np.ndarray,
                      design_id: str = "") -> dict[str, CandidateEvaluation]:
        """Return BOTH continuous and binarised unified evaluations.

        Kept for backward compatibility — returns exactly the two keys used by
        existing callers.  Use :meth:`evaluate_design` for the phase-4 summary.
        """
        return {
            "continuous": self.evaluate_continuous(rho, design_id=design_id),
            "binary": self.evaluate_binary(rho, design_id=design_id),
        }

    def evaluate_design(self, rho: np.ndarray,
                        design_id: str = "") -> DesignEvaluation:
        """Phase-4 protocol: one design -> complete traceable summary."""
        t0 = perf_counter()
        pair = self.evaluate_pair(rho, design_id=design_id)
        cont, binary = pair["continuous"], pair["binary"]
        return DesignEvaluation(
            continuous=cont, binary=binary,
            continuous_objective=cont.thermal_objective,
            binary_objective=binary.thermal_objective,
            volume_fraction=binary.volume_fraction,
            stress_max=binary.max_von_mises_stress,
            displacement_max=binary.max_displacement,
            feasibility_status=binary.final_feasible,
            pde_calls=cont.pde_calls + binary.pde_calls,
            fem_calls=cont.fem_calls + binary.fem_calls,
            wall_time_seconds=perf_counter() - t0,
            physics_backend=self.backend_name,
            provenance=DEMO,
        )
