"""Independent metric & constraint helpers (SI units)."""
from __future__ import annotations

import numpy as np

from ..comsol.backend import SimulationResult


def volume_fraction(rho: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean density; if mask given, only over masked cells."""
    a = np.asarray(rho, dtype=float)
    if mask is not None:
        a = a[mask]
    return float(np.mean(a)) if a.size else 0.0


def objective_from_metrics(met: dict[str, float], kind: str) -> float:
    """Single place mapping a metrics dict to the scalar design objective.

    ``rmse``   RMSE of the eval-surface temperature vs ``target_T``  (phase 1-5)
    ``std``    eval-surface standard deviation (uniformity)
    ``mean``   eval-surface mean temperature (excess temperature + T_sink),
               i.e. the physically meaningful thermal-resistance objective
    ``max``    eval-surface maximum temperature (hot-spot objective)
    ``hotspot`` phase-7 primary objective: ``max(T_working_surface) - T_cold``.
               Identical ranking to ``max`` but expressed as a temperature RISE,
               so the value does not depend on the sink set-point.  This is the
               physics-based objective adopted for model v3.
    """
    if kind == "rmse":
        return float(met["temperature_rmse_K"])
    if kind == "std":
        return float(met["temperature_std_K"])
    if kind == "mean":
        return float(met["temperature_mean_K"])
    if kind == "max":
        return float(met.get("temperature_max_K", met["temperature_mean_K"]))
    if kind == "hotspot":
        if "hotspot_rise_K" in met:
            return float(met["hotspot_rise_K"])
        return float(met["temperature_max_K"] - met.get("target_T_K", 0.0))
    raise ValueError(f"Unknown objective kind {kind!r}")


def constraint_violation(result: SimulationResult, volume_max: float,
                         stress_limit: float | None = None,
                         volume_tol: float = 0.0) -> dict[str, float]:
    """Return per-constraint violation (>=0 means violated)."""
    v: dict[str, float] = {}
    vf = result.volume_fraction
    v["volume"] = max(0.0, (vf - volume_max - volume_tol)) if vf is not None else 1.0
    if stress_limit is not None:
        s = result.max_stress
        v["stress"] = max(0.0, s - stress_limit) / stress_limit if s is not None else 0.0
    else:
        v["stress"] = 0.0
    v["total"] = float(sum(v.values()))
    return v


def field_metrics_from_result(result: SimulationResult) -> dict[str, float | None]:
    return {
        "temperature_mean_K": result.temperature_mean,
        "temperature_std_K": result.temperature_std,
        "temperature_range_K": result.temperature_range,
        "temperature_rmse_K": result.temperature_rmse,
        "max_stress_Pa": result.max_stress,
        "max_displacement_m": result.max_displacement,
        "volume_fraction": result.volume_fraction,
        "solver_status": result.solver_status,  # type: ignore[dict-item]
    }
