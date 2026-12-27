"""One honest verdict for one candidate design, in the official 100 V problem.

This module exists because ``solver_status == OK`` is not a design verdict.  A
coupled solve can converge at a prescribed 300 W while the *official* 100 V
point has no steady state at all; a resistance can be measured while the solid
is two disconnected pieces; a volume can match the analytic cylinder while the
integer design lattice is 0.64 % over it.  Reporting any one of those as
"feasible" is the mistake this module prevents.

The eight checks are reported separately:

===============================  =========================================
``solver_status``                 did the coupled PDE reach a fixed point
``electrode_status``              both terminal pads still contacted
``connectivity_status``           one 6-connected body, no floating material
``equal_volume_status``           integer cell count == official count
``steady_thermal_status``         ``T_max`` of a converged steady solve
``transient_thermal_status``      peak including the transient overshoot
``radiation_validation_status``   is the objective number trustworthy
``lifetime_status``               evaporation / lifetime verified
===============================  =========================================

plus ``overall_feasibility``, which is ``FEASIBLE`` only when every check that
can gate a design is ``PASS``.  Radiation and lifetime are objective
properties: they are reported as ``UNVERIFIED`` until independently validated,
and **no unverified number enters the search reward** -- see :func:`reward`.

Nothing here re-implements physics.  ``solve_operating_point``,
``solve_prescribed_power``, ``solve_electric`` and ``solve_transient`` are the
only solvers used, and the vocabulary is shared with
:mod:`naura_topopt.visualization.constraint_status`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import electric as EL
from . import materials, thermal, voxel as VX
from .coupled import (DIAGNOSTIC, OperatingPoint, solve_operating_point,
                      solve_prescribed_power)
from .spec import OfficialSpec, default_spec
from .voxel import VoxelGrid

# -- shared vocabulary (same strings as constraint_status) -----------------
PASS = "PASS"
VIOLATED = "VIOLATED"
UNVERIFIED = "UNVERIFIED"
NOT_SOLVED = "NOT_SOLVED"
CONVERGED = "CONVERGED"
FEASIBLE = "FEASIBLE"
INFEASIBLE = "INFEASIBLE"
UNDETERMINED = "UNDETERMINED"

#: the four checks that gate engineering feasibility.  Radiation and lifetime
#: are objectives, not gates: an unverified objective never makes a structure
#: feasible, and a verified one never rescues a violated constraint.
GATES = ("solver_status", "electrode_status", "connectivity_status",
         "equal_volume_status", "steady_thermal_status")


@dataclass
class Evaluation:
    """All eight verdicts plus the numbers each was decided from."""

    solver_status: str = NOT_SOLVED
    electrode_status: str = UNVERIFIED
    connectivity_status: str = UNVERIFIED
    equal_volume_status: str = UNVERIFIED
    steady_thermal_status: str = UNVERIFIED
    transient_thermal_status: str = UNVERIFIED
    radiation_validation_status: str = UNVERIFIED
    lifetime_status: str = UNVERIFIED
    overall_feasibility: str = UNDETERMINED

    # -- numbers.  ``official_*`` is the 100 V quantity; ``diag_*`` is the
    #    300 W prescribed-power diagnostic and is NOT the official operating
    #    point.  Never mix them into one column.
    official_status: str | None = None
    official_R_Ohm: float | None = None
    official_P_W: float | None = None
    official_T_max_K: float | None = None
    diag_status: str | None = None
    diag_R_Ohm: float | None = None
    diag_P_W: float | None = None
    diag_T_max_K: float | None = None
    diag_T_mean_K: float | None = None
    diag_P_band1_W: float | None = None
    R_cold_Ohm: float | None = None
    T_transient_max_K: float | None = None
    n_cells: int = 0
    n_official_cells: int = 0
    volume_mm3: float = 0.0
    official_volume_mm3: float = 0.0
    n_components: int = 0
    electrode_cells: list[int] = field(default_factory=list)
    seconds: float = 0.0
    detail: dict = field(default_factory=dict)

    @property
    def is_feasible(self) -> bool:
        return self.overall_feasibility == FEASIBLE

    def as_dict(self) -> dict:
        d: dict[str, Any] = {}
        for k in ("solver_status", "electrode_status", "connectivity_status",
                  "equal_volume_status", "steady_thermal_status",
                  "transient_thermal_status", "radiation_validation_status",
                  "lifetime_status", "overall_feasibility"):
            d[k] = getattr(self, k)
        for k in ("official_status", "official_R_Ohm", "official_P_W",
                  "official_T_max_K", "diag_status", "diag_R_Ohm", "diag_P_W",
                  "diag_T_max_K", "diag_T_mean_K", "diag_P_band1_W",
                  "R_cold_Ohm", "T_transient_max_K", "n_cells",
                  "n_official_cells", "volume_mm3", "official_volume_mm3",
                  "n_components", "electrode_cells", "seconds"):
            d[k] = getattr(self, k)
        d["detail"] = self.detail
        return d

    def row(self) -> str:
        return (f"solver={self.solver_status} elec={self.electrode_status} "
                f"conn={self.connectivity_status} vol={self.equal_volume_status} "
                f"T_steady={self.steady_thermal_status} "
                f"T_trans={self.transient_thermal_status} "
                f"rad={self.radiation_validation_status} "
                f"life={self.lifetime_status} -> {self.overall_feasibility}")


def official_cell_count(spec: OfficialSpec | None = None) -> int:
    """Integer cell count of the raw billet on the 0.1 mm design lattice."""
    from ..visualization.constraint_status import official_cells
    return official_cells(spec or default_spec())


def _terminal_report(grid: VoxelGrid) -> dict:
    """Contact cells on each of the two terminal faces, from ``meta['fixed']``."""
    m = np.asarray(grid.mask, bool)
    fx = np.asarray(grid.meta.get("fixed", np.zeros_like(m)), bool)
    nz = m.shape[2]
    per = [int((fx[:, :, z] & m[:, :, z]).sum()) for z in (0, nz - 1)]
    return {"cells": sum(per), "per_face": per, "faces": [0, nz - 1]}


def _converged(op: OperatingPoint | None) -> bool:
    return op is not None and str(getattr(op, "status", "")) == "OK"


def _solver_verdict(op: OperatingPoint | None) -> str:
    if op is None:
        return NOT_SOLVED
    return CONVERGED if _converged(op) else f"ABORTED_{op.status}"


def decide(
    grid: VoxelGrid,
    spec: OfficialSpec,
    *,
    official_op: OperatingPoint | None = None,
    diag_op: OperatingPoint | None = None,
    n_official_cells: int | None = None,
    radiation_status: str = UNVERIFIED,
    radiation_reason: str = "",
    lifetime_status: str = UNVERIFIED,
    transient_max_K: float | None = None,
    seconds: float = 0.0,
) -> Evaluation:
    """Turn already-computed solver outputs into eight separate verdicts.

    This function never solves.  Call :func:`evaluate` when the solvers still
    need to run, or :func:`decide` when they were already computed by a search
    step that wants to avoid double work.
    """
    ev = Evaluation()
    lim = float(spec.T_limit_K)
    ev.n_official_cells = (int(n_official_cells) if n_official_cells is not None
                           else official_cell_count(spec))
    ev.n_cells = int(grid.n_cells)
    ev.volume_mm3 = float(grid.volume * 1e9)
    # spec.volume_mm3 is ALREADY in mm^3 (spec.volume_m3 * 1e9).  Multiplying
    # by 1e9 again used to report 2.945e11 mm^3 for a 5 x 15 mm billet.
    ev.official_volume_mm3 = float(spec.volume_mm3)
    ev.seconds = float(seconds)

    # 1. solver -- the official solve, not the diagnostic one
    ev.solver_status = _solver_verdict(official_op)
    ev.official_status = (None if official_op is None
                          else str(official_op.status))

    # 2. / 3. topology and electrodes
    sizes = grid.component_sizes()
    ev.n_components = int(sizes.size)
    ev.connectivity_status = (PASS if sizes.size == 1 and
                              grid.isolated_cells() == 0 else VIOLATED)
    pads = _terminal_report(grid)
    ev.electrode_cells = pads["per_face"]
    ev.electrode_status = PASS if min(pads["per_face"]) > 0 else VIOLATED

    # 4. equal volume.  The official constraint is equality, NOT an upper
    #    bound.  It is listed separately for the 0.1 mm design lattice and for
    #    the coarse solve lattice so a coarse-grid match can never be presented
    #    as official compliance.
    ev.equal_volume_status = PASS if ev.n_cells == ev.n_official_cells else VIOLATED

    # 5. steady temperature -- only a converged OFFICIAL solve can pass.
    #    A diverged 100 V iterate has already proved no fixed point exists
    #    below the abort temperature, hence none below T_limit either.
    t_max = (float(official_op.T_max_K)
             if official_op is not None and np.isfinite(
                 getattr(official_op, "T_max_K", float("nan"))) else None)
    if official_op is None:
        ev.steady_thermal_status = UNVERIFIED
    elif not _converged(official_op):
        ev.steady_thermal_status = VIOLATED
    elif t_max is not None and t_max > lim:
        ev.steady_thermal_status = VIOLATED
    else:
        ev.steady_thermal_status = PASS
    # numbers from a diverged iterate are NOT temperatures
    if _converged(official_op):
        ev.official_T_max_K = t_max
    if official_op is not None:
        ev.official_R_Ohm = (float(official_op.resistance_Ohm)
                             if _converged(official_op) else None)
        ev.official_P_W = (float(official_op.power_W)
                           if _converged(official_op) else None)

    # 6. transient temperature -- measured only when supplied, otherwise
    #    UNVERIFIED (never silently copied from the steady value).
    if transient_max_K is None:
        ev.transient_thermal_status = UNVERIFIED
    else:
        ev.T_transient_max_K = float(transient_max_K)
        ev.transient_thermal_status = (PASS if float(transient_max_K) <= lim
                                       else VIOLATED)

    # 7. / 8. objective trust: pass through, never guessed
    ev.radiation_validation_status = radiation_status
    ev.lifetime_status = lifetime_status

    # diagnostic numbers (real PDE, but NOT official) stay in their own fields
    if diag_op is not None:
        ev.diag_status = str(diag_op.status)
        ok = _converged(diag_op)
        for attr, key in (("resistance_Ohm", "diag_R_Ohm"),
                          ("power_W", "diag_P_W"),
                          ("T_max_K", "diag_T_max_K"),
                          ("T_mean_K", "diag_T_mean_K"),
                          ("P_rad_band1_W", "diag_P_band1_W")):
            val = getattr(diag_op, attr, None)
            setattr(ev, key, float(val) if ok and val is not None
                    and np.isfinite(float(val)) else None)

    # -- overall -----------------------------------------------------------
    gate_values = [getattr(ev, g) for g in GATES]
    if VIOLATED in gate_values:
        ev.overall_feasibility = INFEASIBLE
    elif UNVERIFIED in gate_values:
        ev.overall_feasibility = UNDETERMINED
    else:
        ev.overall_feasibility = FEASIBLE

    ev.detail = {
        "T_limit_K": lim,
        "T_steady_K": ev.official_T_max_K,
        "T_steady_margin_K": (None if ev.official_T_max_K is None
                              else ev.official_T_max_K - lim),
        "last_iterate_T_K": (t_max if official_op is not None
                             and not _converged(official_op) else None),
        "solve": (str(official_op.note) if official_op is not None else
                  "no official 100 V solve was run"),
        "volume_basis": ("integer cell count; equality against the 0.1 mm "
                         "design lattice is the official constraint"),
        "volume_design_cells": ev.n_cells,
        "volume_allowed_cells": ev.n_official_cells,
        "volume_relative_error": (ev.n_cells / ev.n_official_cells - 1.0
                                  if ev.n_official_cells else None),
        "electrode": pads,
        "radiation_reason": radiation_reason,
        "gates": list(GATES),
        "official_voltage_V": float(spec.voltage_V),
        "diag_label": DIAGNOSTIC,
    }
    return ev


def evaluate(
    grid: VoxelGrid,
    spec: OfficialSpec | None = None,
    *,
    name: str = "candidate",
    solve_official: bool = True,
    solve_diagnostic: bool = True,
    diagnostic_power_W: float = 300.0,
    n_rays: int = 32,
    n_official_cells: int | None = None,
    radiation_status: str = UNVERIFIED,
    radiation_reason: str = "",
    transient_cap_K: float | None = None,
) -> Evaluation:
    """Evaluate one grid with the real solvers, then decide the eight verdicts.

    ``grid`` is assumed to be on the solve lattice (0.5 mm in the small search).
    The equal-volume gate is checked against the official integer cell count on
    the 0.1 mm design lattice; a coarse-grid match is never promoted to an
    official one.  ``solve_official=False`` is for cheap screening only and
    leaves ``solver_status`` at ``NOT_SOLVED`` (never at ``OK``).
    """
    import time as _time
    spec = spec or default_spec()
    t0 = _time.perf_counter()
    op_off = (solve_operating_point(grid, spec, voltage=float(spec.voltage_V),
                                    n_rays=n_rays, label="OFFICIAL_VOLTAGE")
              if solve_official else None)
    op_diag = (solve_prescribed_power(grid, spec, float(diagnostic_power_W),
                                      n_rays=n_rays)
               if solve_diagnostic else None)
    tr_max = None
    if transient_cap_K is not None and op_diag is not None and _converged(op_diag):
        # the transient is run on the *diagnostic* converged field.  It is a
        # real solve, but its input power is not the official 100 V condition.
        rad_mod = None
        try:
            from .radiation import RadiationModel
            rad_mod = RadiationModel(grid, n_rays=n_rays)
            tr = thermal.solve_transient(
                grid, op_diag.q_joule, rad_mod, T_env=spec.T_env_K,
                t_end=120.0, dt=2.0, T_init=op_diag.T_max_K,
                T_cap_K=float(transient_cap_K), max_steps=200,
                q_unit=op_diag.q_unit)
            tr_max = float(tr["T_max_K"])
        except Exception:
            tr_max = None
    return decide(grid, spec, official_op=op_off, diag_op=op_diag,
                  n_official_cells=n_official_cells,
                  radiation_status=radiation_status,
                  radiation_reason=radiation_reason,
                  transient_max_K=tr_max,
                  seconds=_time.perf_counter() - t0)


def cold_screen(grid: VoxelGrid, spec: OfficialSpec | None = None) -> dict:
    """Cheap, *real* isothermal electric solve used only to rank candidates.

    This is a screening quantity, not a design verdict: it has no temperature
    feedback, no radiation and no lifetime.  It is honest because it is labelled
    ``SCREEN_ONLY`` and is never written into an official reward.
    """
    spec = spec or default_spec()
    es = EL.solve_electric(grid, float(spec.voltage_V))
    sizes = grid.component_sizes()
    pads = _terminal_report(grid)
    return {
        "basis": "SCREEN_ONLY / isothermal 300 K electric PDE",
        "R_cold_Ohm": float(es.resistance_Ohm),
        "P_isothermal_W": float(es.power_W),
        "n_cells": int(grid.n_cells),
        "n_components": int(sizes.size),
        "electrode_per_face": pads["per_face"],
        "connectivity_ok": bool(sizes.size == 1 and grid.isolated_cells() == 0),
        "electrode_ok": bool(min(pads["per_face"]) > 0),
    }


def reward(evaluation: Evaluation, *, allow_unverified: bool = False) -> float | None:
    """The scalar a search may optimise, or ``None`` when nothing is credible.

    The default refuses to score anything whose radiation or lifetime verdict
    is ``UNVERIFIED``: using an unverified 0-3 um power as a reward would let
    the optimiser climb a staircase artefact.  The only quantity used when the
    verdicts are trustworthy is the *official* steady peak temperature margin,
    not the cold resistance and not the 300 W diagnostic temperature.
    """
    if (evaluation.radiation_validation_status == UNVERIFIED or
            evaluation.lifetime_status == UNVERIFIED) and not allow_unverified:
        return None
    if evaluation.official_T_max_K is None:
        return None
    return float(evaluation.official_T_max_K - float(
        default_spec().T_limit_K))   # lower is better
