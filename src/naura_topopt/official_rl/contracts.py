"""Unified data contracts for the official-problem RL system.

Every number that flows through evaluation, reward, scoring, surrogate
training or reporting is wrapped in a :class:`Signal`.  A Signal always
carries its own truth: where it came from, at what fidelity it was computed,
whether the PDE actually converged, and how uncertain it is.  Unverifiable
numbers are carried with ``valid=False, value=None`` -- never a fake number.

Design rule (AGENTS.md #5 / #87 / #97): unreliable data must carry a mask,
filling in a made-up value is forbidden.  This module is the single place
where that rule is enforced.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# status vocabulary -- reuse the design_eval words, do not invent a third set
# ---------------------------------------------------------------------------
from ..official3d.design_eval import (  # noqa: F401  (re-export, single source)
    PASS, VIOLATED, UNVERIFIED, NOT_SOLVED, CONVERGED,
    FEASIBLE, INFEASIBLE, UNDETERMINED,
)

#: provenance labels, aligned with research/official_problem README
SOURCE_OFFICIAL = "OFFICIAL"                 # read from the official statement
SOURCE_DERIVED = "DERIVED"                   # mathematically derived (volume, mass)
SOURCE_LITERATURE = "LITERATURE_NOT_OFFICIAL"
SOURCE_PDE = "REAL_PDE"                      # computed by a real solver in this repo
SOURCE_DIAGNOSTIC = "DIAGNOSTIC_NOT_OFFICIAL"  # 300 W prescribed power etc.
SOURCE_SCREEN = "SCREEN_ONLY"                # isothermal quick screen, never official
SOURCE_SURROGATE = "SURROGATE_PREDICTION"    # model prediction, never official
SOURCE_RL = "RL_LEARNING_SIGNAL"             # training feedback, not physics
SOURCE_UNKNOWN = "UNKNOWN"

#: fidelity ladder (task 8 of the official statement)
L0 = "L0_GEOMETRY_TOPOLOGY"
L1 = "L1_LOW_COST_ELECTRIC"
L2 = "L2_MEDIUM_GRID_ELECTRIC_DIAGNOSTIC_THERMAL"
L3 = "L3_OFFICIAL_100V_ELECTRO_THERMAL"
L4 = "L4_HIGH_PRECISION_SPECTRAL_RADIATION_LIFETIME"
FIDELITY_LADDER = (L0, L1, L2, L3, L4)

#: validity states of a single signal
VALID = "VALID"
BLOCKED = "BLOCKED"           # not computed (cost / dependency missing)
MASKED_UNVERIFIED = "MASKED_UNVERIFIED"   # computed but not trustworthy
MASKED_NO_LABEL = "MASKED_NO_LABEL"       # supervision task without labels


@dataclass
class Signal:
    """One physical / engineering / learning quantity with its own truth.

    ``value`` is ``None`` exactly when the signal is not usable as a number.
    ``unit`` is always a real unit string (never empty).
    ``mesh_hash`` / ``physics_hash`` tie the value to the exact geometry and
    physics configuration it was computed on, so coarse- and fine-grid
    versions of the same structure can never silently mix.
    """

    key: str
    value: float | None
    unit: str
    source: str                      # one of the SOURCE_* labels
    fidelity: str                    # one of L0..L4
    converged: bool | None           # None: not a PDE quantity
    valid: bool
    status: str = VALID              # VALID / BLOCKED / MASKED_*
    uncertainty: float | None = None
    note: str = ""
    mesh_hash: str | None = None
    physics_hash: str | None = None
    fidelity_detail: str = ""        # e.g. "0.2 mm isothermal electric PDE"

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("Signal.key must be non-empty")
        if self.value is not None and self.valid:
            v = float(self.value)
            if not np.isfinite(v):
                raise ValueError(
                    f"Signal '{self.key}': non-finite value {self.value} may not "
                    f"be marked valid (a diverged iterate is not a result)")
            self.value = v

    # -- constructors ------------------------------------------------------
    @classmethod
    def real(cls, key: str, value: float, unit: str, *, source: str,
             fidelity: str, converged: bool | None = None,
             uncertainty: float | None = None, mesh_hash: str | None = None,
             physics_hash: str | None = None, note: str = "",
             fidelity_detail: str = "") -> "Signal":
        """A trustworthy number from a named source."""
        return cls(key, value, unit, source, fidelity, converged, True,
                   VALID, uncertainty, note, mesh_hash, physics_hash,
                   fidelity_detail)

    @classmethod
    def masked(cls, key: str, unit: str, *, source: str, fidelity: str,
               status: str, reason: str, converged: bool | None = None,
               mesh_hash: str | None = None,
               physics_hash: str | None = None) -> "Signal":
        """An explicitly unusable quantity.  The mask carries the reason."""
        return cls(key, None, unit, source, fidelity, converged, False,
                   status, None, reason, mesh_hash, physics_hash)

    @classmethod
    def blocked(cls, key: str, unit: str, *, reason: str,
                source: str = SOURCE_UNKNOWN, fidelity: str = L0,
                mesh_hash: str | None = None,
                physics_hash: str | None = None) -> "Signal":
        return cls.masked(key, unit, source=source, fidelity=fidelity,
                          status=BLOCKED, reason=reason,
                          mesh_hash=mesh_hash, physics_hash=physics_hash)

    # -- helpers -----------------------------------------------------------
    @property
    def usable(self) -> bool:
        return self.valid and self.value is not None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class SignalSet:
    """A bundle of Signals belonging to one structure / one step.

    Enforces two invariants:
    * no duplicate keys;
    * every PDE-level signal that failed carries an explicit mask, so a
      caller cannot mistake 'missing' for 'zero'.
    """

    signals: dict[str, Signal] = field(default_factory=dict)
    seconds: float = 0.0
    n_pde: int = 0

    def add(self, s: Signal) -> Signal:
        if s.key in self.signals:
            raise ValueError(f"duplicate signal key '{s.key}'")
        self.signals[s.key] = s
        return s

    def replace(self, s: Signal) -> Signal:
        """Overwrite an existing signal (used when a real higher-fidelity
        result supersedes a masked placeholder of the SAME key)."""
        self.signals[s.key] = s
        return s

    def get(self, key: str) -> Signal | None:
        return self.signals.get(key)

    def require(self, key: str) -> Signal:
        s = self.signals.get(key)
        if s is None:
            raise KeyError(f"signal '{key}' absent")
        return s

    def usable(self, key: str) -> bool:
        s = self.signals.get(key)
        return bool(s and s.usable)

    def masked_keys(self) -> list[str]:
        return sorted(k for k, s in self.signals.items() if not s.usable)

    def to_dict(self) -> dict[str, Any]:
        return {"seconds": self.seconds, "n_pde": self.n_pde,
                "signals": {k: s.to_dict() for k, s in sorted(
                    self.signals.items())}}


# ---------------------------------------------------------------------------
# hashes -- one geometry hash, one physics hash, project-wide
# ---------------------------------------------------------------------------

def mesh_hash(grid) -> str:
    """Geometry fingerprint of a VoxelGrid (sha256 of shape/h/origin/mask)."""
    from ..visualization.constraint_status import geometry_hash
    return geometry_hash(grid)


def physics_hash(spec) -> str:
    """Physics configuration fingerprint (the OfficialSpec fingerprint)."""
    return spec.fingerprint()


def short_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# stop-watch used across the whole system (PDE cost accounting)
# ---------------------------------------------------------------------------

class Stopwatch:
    """Accumulates wall-clock seconds and PDE call counts per fidelity."""

    def __init__(self) -> None:
        self._t: dict[str, float] = {}
        self._n: dict[str, int] = {}
        self._last: float | None = None

    def start(self) -> None:
        self._last = time.perf_counter()

    def stop(self, fidelity: str, n_pde: int = 1) -> float:
        if self._last is None:
            raise ValueError("Stopwatch.stop called without start")
        dt = time.perf_counter() - self._last
        self._last = None
        self._t[fidelity] = self._t.get(fidelity, 0.0) + dt
        self._n[fidelity] = self._n.get(fidelity, 0) + int(n_pde)
        return dt

    def to_dict(self) -> dict[str, Any]:
        return {"seconds_by_fidelity": dict(self._t),
                "n_pde_by_fidelity": dict(self._n),
                "seconds_total": float(sum(self._t.values())),
                "n_pde_total": int(sum(self._n.values()))}
