"""``OfficialEvaluation`` -- the ONE evaluation object (task 2 of the brief).

Hard constraints, final performance and the three *separated* quantities
(official score / engineering objective / RL learning signal) all live here
but are NEVER mixed: an engineering objective may use a SCREEN_ONLY number,
the official score may not; an RL signal may be a surrogate prediction, the
official feasibility may not.

Key honesty rules implemented:

* 296.400 mm3 (0.1 mm raster) != 294.5243 mm3 (analytic).  A discrete
  integer-cell equality is a DESIGN-LATTICE invariant, not the official
  analytic equality.  ``VolumeConservation`` keeps both and states the
  CAD/intersection compensation still required.
* When the initial 100 V cylinder has no valid steady state, the radiation
  improvement baseline is ``UNDEFINED_BASELINE``.  A 300 W diagnostic result
  is never used as the official denominator.
* An unverified candidate is never promoted to FEASIBLE.  Failed PDE solves
  leave ``value=None`` with an explicit mask, never a fake number.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .contracts import (
    Signal, SignalSet, L0, L1, L2, L3, L4,
    SOURCE_OFFICIAL, SOURCE_DERIVED, SOURCE_PDE, SOURCE_DIAGNOSTIC,
    SOURCE_SCREEN, SOURCE_SURROGATE, SOURCE_RL, SOURCE_UNKNOWN,
    BLOCKED, MASKED_UNVERIFIED, MASKED_NO_LABEL, VALID,
    PASS, VIOLATED, UNVERIFIED, NOT_SOLVED,
    FEASIBLE, INFEASIBLE, UNDETERMINED,
    mesh_hash, physics_hash,
)
from .problem_spec import OfficialProblemSpec, official_problem_spec

UNDEFINED_BASELINE = "UNDEFINED_BASELINE"
CAD_BLOCKED = "BLOCKED_CAD_KERNEL"


# ---------------------------------------------------------------------------
# volume conservation: voxel / lattice / CAD mapping (task 2.1)
# ---------------------------------------------------------------------------
@dataclass
class VolumeConservation:
    """Three incompatible equal-volume readings, kept separate on purpose."""

    analytic_initial_mm3: float
    raster_volume_mm3: float
    n_design_cells: int
    target_design_cells: int
    cell_mm3: float
    discrete_equality: bool
    discrete_error_cells: int
    analytic_error_mm3: float
    analytic_relative_error: float
    compensation_required_mm3: float
    cad_status: str
    cad_note: str
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


def volume_conservation(grid, cfg: OfficialProblemSpec | None = None,
                        n_official_cells: int | None = None) -> VolumeConservation:
    """Compare a design grid against the analytic initial volume.

    ``discrete_equality`` is the strict integer-cell invariant used by the
    design lattice.  ``analytic_error_mm3`` is the distinct quantity that a
    real CAD/intersection compensation must eventually close.
    """
    cfg = cfg or official_problem_spec()
    s = cfg.spec
    cell_mm3 = (grid.h * 1e3) ** 3
    v_raster = float(grid.n_cells) * cell_mm3
    if n_official_cells is None:
        from ..official3d.design_eval import official_cell_count
        n_official_cells = int(official_cell_count(s))
    v_analytic = float(s.volume_mm3)
    err = v_raster - v_analytic
    discrete_eq = int(grid.n_cells) == int(n_official_cells)
    return VolumeConservation(
        analytic_initial_mm3=round(v_analytic, 6),
        raster_volume_mm3=round(v_raster, 6),
        n_design_cells=int(grid.n_cells),
        target_design_cells=int(n_official_cells),
        cell_mm3=round(cell_mm3, 9),
        discrete_equality=bool(discrete_eq),
        discrete_error_cells=int(grid.n_cells) - int(n_official_cells),
        analytic_error_mm3=round(err, 6),
        analytic_relative_error=round(err / v_analytic, 6),
        compensation_required_mm3=round(-err, 6),
        cad_status=CAD_BLOCKED,
        cad_note=("A true CAD equality needs boundary partial voxels, an exact "
                  "geometry intersection or CAD-volume compensation.  STEP/B-rep "
                  "kernel is not installed (export3d.export_step -> "
                  "CadKernelMissing), so the analytic equality is UNVERIFIED."),
        verdict=("DISCRETE_OK_ANALYTIC_UNVERIFIED" if discrete_eq
                 else "DISCRETE_VIOLATED"),
    )


# ---------------------------------------------------------------------------
# OfficialEvaluation
# ---------------------------------------------------------------------------
@dataclass
class OfficialEvaluation:
    """The unified evaluation object.  Every field is a Signal or a status."""

    name: str
    geometry_hash: str
    physics_hash: str
    hard_constraints: dict[str, str] = field(default_factory=dict)
    signals: SignalSet = field(default_factory=SignalSet)
    overall_feasibility: str = UNDETERMINED
    solver_status: str = NOT_SOLVED
    baseline_status: str = UNDEFINED_BASELINE
    radiation_improvement: Signal | None = None
    volume: VolumeConservation | None = None
    seconds: float = 0.0
    n_pde: int = 0
    notes: list[str] = field(default_factory=list)
    # the three separated quantities -- never conflate
    official_score: dict[str, Any] | None = None
    engineering_objective: Signal | None = None
    rl_learning_signals: dict[str, Signal] = field(default_factory=dict)

    # -- convenience -------------------------------------------------------
    @property
    def is_officially_feasible(self) -> bool:
        return self.overall_feasibility == FEASIBLE

    def usable(self, key: str) -> bool:
        return self.signals.usable(key)

    def require(self, key: str) -> Signal:
        return self.signals.require(key)

    def masked_keys(self) -> list[str]:
        return self.signals.masked_keys()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "geometry_hash": self.geometry_hash,
            "physics_hash": self.physics_hash,
            "hard_constraints": dict(self.hard_constraints),
            "signals": self.signals.to_dict(),
            "overall_feasibility": self.overall_feasibility,
            "solver_status": self.solver_status,
            "baseline_status": self.baseline_status,
            "radiation_improvement": (self.radiation_improvement.to_dict()
                                      if self.radiation_improvement else None),
            "volume": self.volume.to_dict() if self.volume else None,
            "seconds": self.seconds,
            "n_pde": self.n_pde,
            "notes": list(self.notes),
            "official_score": self.official_score,
            "engineering_objective": (self.engineering_objective.to_dict()
                                      if self.engineering_objective else None),
            "rl_learning_signals": {k: s.to_dict() for k, s in
                                    sorted(self.rl_learning_signals.items())},
        }


# ---------------------------------------------------------------------------
# L0 geometry / topology hard constraints (cheap, always run)
# ---------------------------------------------------------------------------
def _l0_constraints(grid, cfg: OfficialProblemSpec) -> tuple[dict[str, str], SignalSet, list[str]]:
    from ..official3d import multires3d as MR
    from ..official3d import design_eval as DE

    t0 = time.perf_counter()
    dm = MR.design_metrics(grid, cfg.spec)
    path = dm["path"]
    vol = volume_conservation(grid, cfg, dm["official_cell_count"])
    ss = SignalSet()
    gh, ph = dm["geometry_hash"], cfg.physics_hash()

    # 1. analytic CAD equality -- UNVERIFIED without a B-rep kernel
    hc: dict[str, str] = {}
    hc["cad_volume_analytic_equality"] = UNVERIFIED
    ss.add(Signal.masked("cad_volume_error_mm3", "mm3", source=SOURCE_DERIVED,
                         fidelity=L0, status=MASKED_UNVERIFIED,
                         reason=("analytic CAD equality needs partial boundary "
                                 "voxels / exact intersection; STEP kernel absent"),
                         mesh_hash=gh, physics_hash=ph))
    # 2. discrete design-lattice equality (a real, checkable invariant)
    hc["discrete_equal_volume"] = (PASS if vol.discrete_equality else VIOLATED)
    ss.add(Signal.real("volume_error_cells", float(vol.discrete_error_cells),
                       "cells", source=SOURCE_DERIVED, fidelity=L0,
                       mesh_hash=gh, physics_hash=ph,
                       fidelity_detail="0.1 mm design lattice integer equality"))
    # 3. electrode connection
    hc["electrode"] = (PASS if dm["electrode_ok"] else VIOLATED)
    ss.add(Signal.real("electrode_cells_per_face", 0.0, "cells",
                       source=SOURCE_DERIVED, fidelity=L0,
                       note=str(dm["electrode_cells_per_face"]),
                       mesh_hash=gh, physics_hash=ph))
    # 4. single-component connectivity
    hc["connectivity"] = (PASS if dm["connectivity_ok"] else VIOLATED)
    ss.add(Signal.real("n_components", float(dm["components"]), "count",
                       source=SOURCE_DERIVED, fidelity=L0,
                       mesh_hash=gh, physics_hash=ph))
    # 5. 3-D geometric validity (mask + envelope sanity)
    env = np.asarray(grid.meta.get("envelope", np.ones(grid.shape, bool)), bool)
    inside = bool(np.all((~grid.mask) | env))
    hc["geometry_valid"] = (PASS if inside and dm["n_cells"] > 0 else VIOLATED)
    # 6. minimum manufacturing scale (min conductor width / gap)
    width = path.get("min_conductor_width_cells")
    gap = path.get("min_gap_cells")
    min_ok = (width is not None and width >= 1 and
              (gap is None or gap >= 1))
    hc["minimum_manufacturing_scale"] = (PASS if min_ok else VIOLATED)
    ss.add(Signal.real("min_conductor_width_cells",
                       float(width) if width is not None else 0.0, "cells",
                       source=SOURCE_DERIVED, fidelity=L0,
                       mesh_hash=gh, physics_hash=ph))
    ss.add(Signal.real("min_gap_cells",
                       float(gap) if gap is not None else 0.0, "cells",
                       source=SOURCE_DERIVED, fidelity=L0,
                       mesh_hash=gh, physics_hash=ph))
    tort = path.get("tortuosity")
    if tort is not None:
        ss.add(Signal.real("tortuosity", float(tort), "-",
                           source=SOURCE_DERIVED, fidelity=L0,
                           mesh_hash=gh, physics_hash=ph))
    else:
        ss.add(Signal.masked(
            "tortuosity", "-", source=SOURCE_DERIVED, fidelity=L0,
            status=BLOCKED, reason="no geodesic path between electrodes",
            mesh_hash=gh, physics_hash=ph))
    geo = path.get("geodesic_min_cells")
    if geo is not None:
        ss.add(Signal.real("geodesic_path_cells", float(geo), "cells",
                           source=SOURCE_DERIVED, fidelity=L0,
                           mesh_hash=gh, physics_hash=ph))
    else:
        ss.add(Signal.masked(
            "geodesic_path_cells", "cells", source=SOURCE_DERIVED, fidelity=L0,
            status=BLOCKED, reason="no geodesic path between electrodes",
            mesh_hash=gh, physics_hash=ph))
    # 7/8. steady & transient temperature -- NOT solved at L0
    hc["steady_temperature"] = UNVERIFIED
    hc["transient_temperature"] = UNVERIFIED
    ss.add(Signal.masked("T_steady_max_K", "K", source=SOURCE_UNKNOWN,
                         fidelity=L3, status=BLOCKED,
                         reason="100 V coupled solve not run at L0",
                         mesh_hash=gh, physics_hash=ph))
    ss.add(Signal.masked("T_transient_max_K", "K", source=SOURCE_UNKNOWN,
                         fidelity=L3, status=BLOCKED,
                         reason="transient solve not run at L0",
                         mesh_hash=gh, physics_hash=ph))
    # 9. 0-3 um effective net output -- NOT the total radiation
    ss.add(Signal.masked("P_net_band1_W", "W", source=SOURCE_UNKNOWN,
                         fidelity=L4, status=BLOCKED,
                         reason=("spectral radiation with self-occlusion not run "
                                 "at L0; total radiation must NOT be substituted"),
                         mesh_hash=gh, physics_hash=ph))
    ss.add(Signal.masked("evaporation_rate_kg_s", "kg/s", source=SOURCE_UNKNOWN,
                         fidelity=L4, status=MASKED_UNVERIFIED,
                         reason="evaporation sign / lifetime definition unresolved",
                         mesh_hash=gh, physics_hash=ph))
    ss.add(Signal.masked("lifetime_h", "h", source=SOURCE_UNKNOWN,
                         fidelity=L4, status=MASKED_UNVERIFIED,
                         reason="LIFETIME_DEFINITION_AMBIGUOUS",
                         mesh_hash=gh, physics_hash=ph))
    ss.add(Signal.masked("uniformity_std_over_mean", "-",
                         source=SOURCE_UNKNOWN, fidelity=L3,
                         status=MASKED_UNVERIFIED,
                         reason="UNIFORMITY_DEF unresolved; multiple readings kept",
                         mesh_hash=gh, physics_hash=ph))
    ss.seconds = time.perf_counter() - t0
    notes = [f"L0 geometry on {grid.shape} / h={grid.h * 1e3:.3f} mm",
             f"analytic={vol.analytic_initial_mm3} mm3, "
             f"raster={vol.raster_volume_mm3} mm3, "
             f"discrete_error={vol.discrete_error_cells} cells"]
    return hc, ss, notes


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def evaluate(grid, *, name: str = "candidate",
             cfg: OfficialProblemSpec | None = None,
             fidelity: str = L0,
             initial_evaluation: "OfficialEvaluation | None" = None,
             allow_expensive: bool = False) -> OfficialEvaluation:
    """Evaluate one design grid.

    ``fidelity`` defaults to L0 (cheap).  L3/L4 real PDE solves are performed
    ONLY when ``allow_expensive=True`` (the short search / user launch), and
    their results still never overrule the UNVERIFIED open questions.
    ``initial_evaluation`` is the initial 100 V baseline; if its steady state
    is not valid the radiation improvement stays UNDEFINED_BASELINE.
    """
    cfg = cfg or official_problem_spec()
    t0 = time.perf_counter()
    hc, ss, notes = _l0_constraints(grid, cfg)
    gh = ss.require("tortuosity").mesh_hash
    ph = cfg.physics_hash()

    ev = OfficialEvaluation(
        name=name, geometry_hash=gh or "", physics_hash=ph,
        hard_constraints=hc, signals=ss,
        volume=volume_conservation(grid, cfg),
        notes=notes,
    )

    if allow_expensive and fidelity in (L1, L2, L3, L4):
        _attach_real_pde(ev, grid, cfg, fidelity)
    else:
        ev.notes.append(
            f"fidelity {fidelity} deferred: real PDE requires allow_expensive")

    # overall feasibility: any VIOLATED -> INFEASIBLE; any UNVERIFIED ->
    # UNDETERMINED; FEASIBLE only if literally everything passed AND the
    # 100 V / radiation / lifetime gates were actually verified.
    if any(v == VIOLATED for v in hc.values()):
        ev.overall_feasibility = INFEASIBLE
    else:
        ev.overall_feasibility = UNDETERMINED  # can NEVER be FEASIBLE with
        # 8 open official questions pending (100 V, scoring, lifetime, ...)
    ev.solver_status = (NOT_SOLVED if not allow_expensive
                        else ev.solver_status)

    # radiation improvement baseline
    ev.radiation_improvement = _improvement_signal(ev, initial_evaluation,
                                                   cfg, gh, ph)
    # engineering objective (continuous, clearly labelled SCREEN_ONLY)
    ev.engineering_objective = _engineering_objective(ev, cfg, gh, ph)
    # RL learning signals (may include surrogate predictions, masked)
    ev.rl_learning_signals = _learning_signals(ev, cfg, gh, ph)
    ev.seconds = time.perf_counter() - t0
    ev.n_pde = ss.n_pde
    return ev


def _attach_real_pde(ev: OfficialEvaluation, grid, cfg, fidelity: str) -> None:
    """Attach real PDE results from the existing official3d three-level
    screening chain.  Failed / vetoed solves produce masked Signals."""
    from ..official3d import search3d_s3 as S3
    ss, gh, ph = ev.signals, ev.geometry_hash, cfg.physics_hash()
    l1 = S3.level1_geometry(grid, cfg.spec)
    ev.notes.append(f"L1 geometry: {l1['status']}")
    if l1["status"] != PASS:
        ev.hard_constraints["geometry_valid"] = VIOLATED
        return
    l2 = S3.level2_electric(grid, cfg.spec)
    ev.notes.append(f"L2 electric: {l2['status']} "
                    f"R_screen={l2.get('R_screen_Ohm')} "
                    f"grid={l2.get('rank_grid')}")
    ss.n_pde += int(l2.get("n_pde", 1))
    r = l2.get("R_screen_Ohm")
    if r is not None and l2["status"] == "OK":
        ss.add(Signal.real("R_cold_screen_Ohm", float(r), "Ohm",
                           source=SOURCE_SCREEN, fidelity=L2, converged=True,
                           note="SCREEN_ONLY isothermal PDE; never official",
                           mesh_hash=gh, physics_hash=ph,
                           fidelity_detail=l2.get("rank_grid", "")))
    else:
        ss.add(Signal.masked("R_cold_screen_Ohm", "Ohm", source=SOURCE_SCREEN,
                             fidelity=L2, status=BLOCKED,
                             reason=l2.get("status", "VETO"),
                             mesh_hash=gh, physics_hash=ph))
    if fidelity in (L3, L4):
        l3 = S3.level3_official(grid, cfg.spec)
        ss.n_pde += int(l3.get("n_pde", 1))
        ev.solver_status = l3.get("official_status") or l3.get("status", "")
        op_ev = l3.get("evaluation") or {}
        if l3.get("status") == "OK" and l3.get("official_status") == "OK":
            ss.add(Signal.real("T_steady_max_K",
                               float(op_ev.get("official_T_max_K")), "K",
                               source=SOURCE_PDE, fidelity=L3, converged=True,
                               note="official 100 V coupled solve",
                               mesh_hash=gh, physics_hash=ph))
            pband = l3.get("P_rad_band1_W")
            if pband is not None:
                ss.add(Signal.real("P_net_band1_W", float(pband), "W",
                                   source=SOURCE_PDE, fidelity=L4,
                                   converged=True,
                                   note=l3.get("radiation_model", ""),
                                   mesh_hash=gh, physics_hash=ph))
        else:
            # ABORTED / OVER_TEMPERATURE -> NO fake temperature
            ss.add(Signal.masked(
                "T_steady_max_K", "K", source=SOURCE_PDE, fidelity=L3,
                status=BLOCKED,
                reason=f"solver {l3.get('official_status')} / {l3.get('status')}",
                converged=False, mesh_hash=gh, physics_hash=ph))
            ev.hard_constraints["steady_temperature"] = VIOLATED


def _improvement_signal(ev, initial, cfg, gh, ph) -> Signal:
    """Radiation improvement vs the official baseline.

    If the initial 100 V design has no valid steady state, the denominator is
    UNDEFINED_BASELINE -- a 300 W diagnostic is NEVER substituted.
    """
    if initial is None:
        return Signal.masked(
            "radiation_improvement", "fraction", source=SOURCE_OFFICIAL,
            fidelity=L4, status=MASKED_UNVERIFIED,
            reason=("initial 100 V cylinder has no verified valid steady state; "
                    "official denominator UNDEFINED_BASELINE"),
            mesh_hash=gh, physics_hash=ph)
    if not initial.usable("P_net_band1_W"):
        ev.baseline_status = UNDEFINED_BASELINE
        return Signal.masked(
            "radiation_improvement", "fraction", source=SOURCE_OFFICIAL,
            fidelity=L4, status=MASKED_UNVERIFIED,
            reason="UNDEFINED_BASELINE: initial 0-3 um net output unusable",
            mesh_hash=gh, physics_hash=ph)
    if not ev.usable("P_net_band1_W"):
        return Signal.masked(
            "radiation_improvement", "fraction", source=SOURCE_OFFICIAL,
            fidelity=L4, status=BLOCKED,
            reason="candidate 0-3 um net output not verified",
            mesh_hash=gh, physics_hash=ph)
    p0 = initial.signals.require("P_net_band1_W").value
    p1 = ev.require("P_net_band1_W").value
    ev.baseline_status = "INITIAL_100V_VERIFIED"
    return Signal.real("radiation_improvement", (p1 - p0) / p0, "fraction",
                       source=SOURCE_PDE, fidelity=L4, converged=True,
                       note="vs verified initial 100 V net band-1 output",
                       mesh_hash=gh, physics_hash=ph)


def _engineering_objective(ev, cfg, gh, ph) -> Signal:
    """Continuous optimisation objective.  May use a SCREEN_ONLY resistance
    for SEARCH guidance, but is explicitly NOT the official score."""
    if ev.usable("R_cold_screen_Ohm"):
        return Signal.real(
            "engineering_objective_R", float(ev.require(
                "R_cold_screen_Ohm").value), "Ohm", source=SOURCE_SCREEN,
            fidelity=L2, converged=True,
            note=("SCREEN_ONLY search objective; NOT official score, "
                  "NOT radiation, NOT lifetime"),
            mesh_hash=gh, physics_hash=ph)
    return Signal.masked(
        "engineering_objective_R", "Ohm", source=SOURCE_SCREEN, fidelity=L2,
        status=BLOCKED, reason="no cheap screened resistance available",
        mesh_hash=gh, physics_hash=ph)


def _learning_signals(ev, cfg, gh, ph) -> dict[str, Signal]:
    """RL auxiliary signals.  Predictions stay masked; only verified cheap
    quantities are usable.  These NEVER decide official feasibility."""
    out: dict[str, Signal] = {}
    if ev.usable("tortuosity"):
        out["geometry_tortuosity"] = Signal.real(
            "geometry_tortuosity", float(ev.require("tortuosity").value),
            "-", source=SOURCE_RL, fidelity=L0,
            note="auxiliary geometry signal, not a performance metric",
            mesh_hash=gh, physics_hash=ph)
    if ev.usable("R_cold_screen_Ohm"):
        out["resistance_screen"] = Signal.real(
            "resistance_screen", float(ev.require("R_cold_screen_Ohm").value),
            "Ohm", source=SOURCE_SCREEN, fidelity=L2,
            note="electric auxiliary signal, SCREEN_ONLY",
            mesh_hash=gh, physics_hash=ph)
    out["overtemp_risk_prediction"] = Signal.masked(
        "overtemp_risk_prediction", "probability", source=SOURCE_SURROGATE,
        fidelity=L3, status=MASKED_NO_LABEL,
        reason=("no verified 100 V labels available; surrogate head kept but "
                "not supervised, never a feasibility verdict"),
        mesh_hash=gh, physics_hash=ph)
    out["radiation_output_prediction"] = Signal.masked(
        "radiation_output_prediction", "W", source=SOURCE_SURROGATE,
        fidelity=L4, status=MASKED_UNVERIFIED,
        reason="spectral radiation model unverified (11% area-model spread)",
        mesh_hash=gh, physics_hash=ph)
    return out


def initial_baseline_evaluation(grid, cfg: OfficialProblemSpec | None = None
                                ) -> OfficialEvaluation:
    """The initial billet under official 100 V.  Its steady state is NOT
    assumed valid; callers must keep the improvement baseline undefined."""
    ev = evaluate(grid, name="initial_100V_baseline", cfg=cfg, fidelity=L0)
    ev.baseline_status = UNDEFINED_BASELINE
    ev.notes.append("initial 100 V baseline: no verified steady state; "
                    "OPERATING_POINT_UNVERIFIED / INCONSISTENT_BY_ORDERS_OF_MAGNITUDE")
    return ev
