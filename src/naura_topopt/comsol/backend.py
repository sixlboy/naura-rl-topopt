"""Unified simulation backend interface: evaluate(design, physical_case) -> SimulationResult.

No COMSOL import happens at module import time.  If COMSOL/MPh is unavailable a
:class:`NullBackend` is returned which refuses to fabricate results.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..constants import (BLOCKED, DATA_VALIDITY_INVALID, DEMO,
                         DATA_VALIDITY_DEMO)


@dataclass
class SimulationResult:
    """All SI units.  ``None`` means 'not computed', never a fabricated 0."""
    temperature_mean: float | None = None
    temperature_std: float | None = None
    temperature_range: float | None = None
    temperature_rmse: float | None = None
    max_stress: float | None = None            # Pa
    max_displacement: float | None = None      # m
    volume_fraction: float | None = None
    solver_status: str = "not_run"             # ok | failed | timeout | license_error
    elapsed_seconds: float = 0.0
    source_backend: str = "none"
    model_version: str = "n/a"
    data_validity: str = DATA_VALIDITY_INVALID
    artifact_paths: dict[str, str] = field(default_factory=dict)
    provenance: str = DEMO
    notes: str = ""
    temperature_field: np.ndarray | None = field(default=None, repr=False)

    def feasible(self, stress_limit: float | None = None,
                 volume_max: float | None = None,
                 volume_tol: float = 0.0) -> bool:
        """Hard-constraint feasibility check — independent of any reward."""
        if self.solver_status != "ok":
            return False
        if self.temperature_rmse is None or not np.isfinite(self.temperature_rmse):
            return False
        if stress_limit is not None:
            if self.max_stress is None or not np.isfinite(self.max_stress):
                return False
            if self.max_stress > stress_limit:
                return False
        if volume_max is not None and self.volume_fraction is not None:
            if self.volume_fraction > volume_max + volume_tol:
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "temperature_field"}
        return d


class SimulationBackend(Protocol):
    name: str

    def evaluate(self, design: np.ndarray, physical_case: dict[str, Any]) -> SimulationResult:
        ...


class NullBackend:
    """Refuses to run.  Used when COMSOL is absent — never fabricates data."""
    name = "null"

    def __init__(self, reason: str = "COMSOL not installed or licence unavailable"):
        self.reason = reason

    def evaluate(self, design: np.ndarray,
                 physical_case: dict[str, Any]) -> SimulationResult:
        return SimulationResult(
            solver_status="failed", source_backend=self.name,
            data_validity=DATA_VALIDITY_INVALID,
            notes=f"{BLOCKED}: {self.reason}. No result fabricated.",
        )


def design_fingerprint(design: np.ndarray) -> str:
    """Version/hash helper for design->COMSOL input traceability."""
    a = np.ascontiguousarray(design, dtype=np.float64)
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def get_backend(cfg: Any):
    """Factory: return NullBackend unless COMSOL+MPh are really usable.

    Real COMSOL wiring is implemented in :mod:`naura_topopt.comsol.driver`;
    importing it is lazy and guarded.  When COMSOL is installed but MPh/JPype
    are missing (as on this machine), the driver reports the precise BLOCKED
    reason and we fall back to NullBackend.
    """
    try:
        from .driver import ComsolBackend  # type: ignore
        b = ComsolBackend(cfg.comsol)
        if b.available():
            return b
        return NullBackend(reason=b.unavailable_reason)
    except Exception as exc:  # noqa: BLE001
        return NullBackend(reason=f"driver unavailable: {type(exc).__name__}: {exc}")
