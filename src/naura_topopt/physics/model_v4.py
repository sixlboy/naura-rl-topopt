"""Model v4 access layer: one place that builds a case and evaluates designs.

A **case** is (condition, grid).  Every downstream module — audit, single-case
optimisation, cross-evaluation, robust optimisation, RL admission — goes through
this one object, so there is exactly ONE physical calculation chain.

Design representation
---------------------
A design is a **lattice field**: ``(nxc+1)*(nyc+1) = 31*21 = 651`` nodal
densities on the 4 mm lattice.  Every evaluation grid is an exact integer
refinement of that lattice (``replicate_lattice``), so the solid node set, the
material area, the conductive network, the source area and the cooling area are
identical on 31x21 / 61x41 / 121x81 / 241x161.  A design is never upsampled by
nearest-neighbour + threshold.

Boundary conditions (phase 8)
-----------------------------
Cooling is a **Robin** boundary on the outer face of each end wall with an
explicit equivalent coefficient ``h_eq = 1/(1/h_fluid + R_contact)`` and an
explicit contact area.  ``h = 0`` switches that wall off; at least one wall must
be active.  The total surface conductance ``h_eq * A`` is distributed over the
wall nodes, so it is grid invariant exactly like the source power.

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np

from ..config import GeometryConfig, RunConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry
from ..geometry.demo_2d_v4 import (build_geometry_v4, geometry_hash,
                                   lattice_nodes, lattice_shape,
                                   scaled_geometry_v4, wall_groups)
from .cases_v4 import Condition
from .heat import HeatSolver
from .mechanics import ThermoElasticSolver
from .metrics import objective_from_metrics

MODEL_VERSION = "heat_fv_v4_three_die_dual_sink+thermoelastic_cst_v1"


def _physics_v4(cfg: RunConfig, q_ref: float) -> Any:
    """Physics config with the v4 boundary set (Robin walls, no convection)."""
    return cfg.physics.model_copy(update={
        "convection_enabled": False,
        "legacy_convection_row0": False,
        "source_area_weighting": False,     # explicit per-node weights are used
        "volumetric_heat": float(q_ref),
        "dirichlet_T": float(cfg.p8.T_coolant_K),
        "target_T": float(cfg.p8.T_coolant_K),
    })


@dataclass
class V4Case:
    """One condition evaluated on one grid of the nested family."""

    cfg: RunConfig
    cond: Condition
    gcfg: GeometryConfig
    geom: DemoGeometry
    solver: HeatSolver
    cells: int
    n_pde: int = field(default=0)
    _lat_cache: Any = field(default=None, repr=False)

    # -- design mapping ---------------------------------------------------
    @property
    def lattice_size(self) -> int:
        nx, ny = lattice_nodes(self.cfg.p8)
        return nx * ny

    def to_field(self, f_lat: np.ndarray) -> np.ndarray:
        from ..geometry.demo_2d_v3 import replicate_lattice
        return replicate_lattice(f_lat, self.gcfg, self.cfg.p8)

    def to_lattice(self, field: np.ndarray) -> np.ndarray:
        from ..geometry.demo_2d_v3 import to_lattice
        return to_lattice(field, self.gcfg, self.cfg.p8)

    def lattice_case(self) -> "V4Case":
        if self._lat_cache is None:
            self._lat_cache = make_case(self.cfg,
                                        lattice_shape(self.cfg.p8)[0], self.cond)
        return self._lat_cache

    def design_mask_lattice(self) -> np.ndarray:
        return self.lattice_case().geom.design.copy()

    # -- evaluation -------------------------------------------------------
    def solve(self, f_lat: np.ndarray, p: float = 3.0):
        self.n_pde += 1
        return self.solver.solve(self.to_field(f_lat), p)

    def metrics(self, f_lat: np.ndarray, p: float = 3.0) -> dict[str, float]:
        sol = self.solve(f_lat, p)
        met = self.solver.metrics(sol)
        met["balance"] = self.solver.energy_balance(sol)["rel_error"]
        return met

    def objective(self, f_lat: np.ndarray, kind: str | None = None,
                  p: float = 3.0) -> float:
        kind = kind or self.cfg.p8.objective
        return objective_from_metrics(self.metrics(f_lat, p), kind)

    def objective_met(self, f_lat: np.ndarray, kind: str | None = None,
                      p: float = 3.0) -> tuple[float, dict[str, float]]:
        """Objective + the raw metrics from the SAME solve (no double solve)."""
        kind = kind or self.cfg.p8.objective
        met = self.metrics(f_lat, p)
        return objective_from_metrics(met, kind), met

    def evaluate(self, f_lat: np.ndarray, kind: str | None = None,
                 state: str = "binary", p: float | None = None,
                 with_mechanics: bool = True,
                 with_balance: bool = True) -> dict[str, Any]:
        """Full evaluation record (one real PDE re-solve + optional FEM)."""
        from .evaluation import UnifiedEvaluator
        kind = kind or self.cfg.p8.objective
        p = float(self.cfg.simp.p_k if p is None else p)
        mech = (ThermoElasticSolver(self.geom, self.solver.cfg)
                if with_mechanics else None)
        ev = UnifiedEvaluator(self.cfg, self.geom, self.solver, mech=mech,
                              backend_name="fast_fv_python")
        ev.objective_kind = kind
        ev.volume_max = volume_cap_full_v4(self.cfg, self.geom)
        ev.model_version = MODEL_VERSION
        field = self.to_field(f_lat)
        t0 = perf_counter()
        rec = (ev.evaluate_binary(field, design_id=state) if state == "binary"
               else ev.evaluate_continuous(field, design_id=state))
        self.n_pde += 1
        t_ref = float(self.solver.cfg.dirichlet_T)
        q_in = float(np.sum(self.solver.source_q))
        t_max = (rec.temperature_max_K if rec.temperature_max_K is not None
                 else rec.temperature_mean)
        rise = (float(t_max) - t_ref) if t_max is not None else None
        bal = self.solver.energy_balance(self.solver.solve(field, p)) \
            if with_balance else {}
        if with_balance:
            self.n_pde += 1
        wall = bal.get("robin_by_group_W", {}) if bal else {}
        return {
            "condition": self.cond.id,
            "condition_family": self.cond.family,
            "state": state,
            "objective_K": (float(rec.thermal_objective)
                            if rec.thermal_objective is not None else None),
            "hotspot_rise_K": rise,
            "temperature_mean_K": rec.temperature_mean,
            "temperature_std_K": rec.temperature_std,
            "temperature_range_K": rec.temperature_range,
            "temperature_max_K": rec.temperature_max_K,
            "thermal_resistance_max_K_W": (rise / q_in) if (rise and q_in) else None,
            "thermal_resistance_mean_K_W": (
                (rec.excess_temperature_K / q_in)
                if (rec.excess_temperature_K is not None and q_in) else None),
            "design_fill": design_fill_lattice(self.cfg, f_lat),
            "full_vf": rec.volume_fraction,
            "stress_MPa": (rec.max_von_mises_stress / 1e6
                           if rec.max_von_mises_stress is not None else None),
            "displacement_um": (rec.max_displacement * 1e6
                                if rec.max_displacement is not None else None),
            "thermal": rec.thermal_valid,
            "mechanical": rec.mechanical_valid,
            "manufacturing": rec.manufacturing_valid,
            "feasible": rec.final_feasible,
            "energy_balance_rel_error": bal.get("rel_error"),
            "heat_in_W": bal.get("heat_in_W"),
            "heat_out_left_W": wall.get("cold_left"),
            "heat_out_right_W": wall.get("cold_right"),
            "heat_out_total_W": bal.get("robin_out_W"),
            "pde_calls": int(ev.total_pde_calls + (1 if with_balance else 0)),
            "wall_time_s": perf_counter() - t0,
            "notes": list(rec.notes),
        }


# ---------------------------------------------------------------------------
def power_weights_v4(cfg: RunConfig, geom: DemoGeometry) -> np.ndarray:
    """Per-node source weights injecting exactly ``P_k`` into slot ``k``.

    ``w = P_k / (q_ref * cell_volume * n_k)`` with ``n_k`` the number of that
    slot's nodes **on this grid**, so ``sum(q) == P_k`` on every level of the
    nested family.  A constant weight would make the injected power drift with
    the node count (phase-7 measured a 52 % drift on v3).
    """
    n = geom.n_nodes
    w = np.zeros(n, dtype=float)
    hx = float((geom.xs[-1] - geom.xs[0]) / (geom.nx - 1))
    hy = float((geom.ys[-1] - geom.ys[0]) / (geom.ny - 1))
    cell_vol = hx * hy * float(geom.cfg.thickness)
    q_ref = float(geom.meta["q_ref_W_m3"])
    groups = geom.source_groups or [geom.source]
    powers = list(geom.meta.get("group_powers_W") or [])
    for k, grp in enumerate(groups):
        cnt = int(np.sum(grp))
        if cnt == 0:
            continue
        p_k = float(powers[k]) if k < len(powers) else None
        w[grp] = (1.0 if p_k is None else p_k / (q_ref * cell_vol * cnt))
    return w


def make_case(cfg: RunConfig, cells: int | None = None,
              cond: Condition | None = None) -> V4Case:
    """Build the v4 case for ``cond`` on ``cells`` cells in x."""
    from .cases_v4 import load_conditions
    if cond is None:
        cond = load_conditions(cfg)[0]
    cells = int(cells or cfg.p8.working_cells)
    geom, gcfg = scaled_geometry_v4(cfg.geometry, cfg.p8, cells,
                                    cond.sources_W, cond.sink_left_h,
                                    cond.sink_right_h)
    phys = _physics_v4(cfg, geom.meta["q_ref_W_m3"])
    solver = HeatSolver(
        geom, phys,
        dirichlet_idx=np.array([], dtype=int),      # no Dirichlet pin at all
        source_weight=power_weights_v4(cfg, geom),
        robin_groups=wall_groups(geom, cfg.p8))
    solver.sink_T = float(phys.dirichlet_T)
    return V4Case(cfg=cfg, cond=cond, gcfg=gcfg, geom=geom, solver=solver,
                  cells=cells)


def lattice_case(cfg: RunConfig, cond: Condition) -> V4Case:
    return make_case(cfg, cells=lattice_shape(cfg.p8)[0], cond=cond)


# ---------------------------------------------------------------------------
def design_fill_lattice(cfg: RunConfig, f_lat: np.ndarray, nxc: int | None = None,
                        nyc: int | None = None) -> float:
    """Mean density over the design domain (design-domain convention)."""
    from ..geometry.demo_2d_v4 import lattice_shape as _ls
    if nxc is None or nyc is None:
        nxc, nyc = _ls(cfg.p8)
    lat_geom = lattice_shape_geometry(cfg)
    d = lat_geom.design
    return float(np.asarray(f_lat, dtype=float)[d].mean()) if d.any() else 0.0


def design_mask(cfg: RunConfig) -> np.ndarray:
    """Design mask on the lattice (condition independent)."""
    return lattice_shape_geometry(cfg).design


def lattice_shape_geometry(cfg: RunConfig) -> DemoGeometry:
    """The lattice geometry (masks only) — condition independent for *design*."""
    from .cases_v4 import load_conditions
    cond = load_conditions(cfg)[0]
    return lattice_case(cfg, cond).geom


def volume_cap_full_v4(cfg: RunConfig, geom: DemoGeometry) -> float:
    """Design-domain cap -> full-field cap, on the grid being evaluated.

    Every grid is an exact node replication of the lattice, so
    ``geom.design.sum()`` already scales exactly; applying an extra area ratio
    would mix unit bases and could return > 1.0, which silently disables the
    volume constraint inside ``UnifiedEvaluator``.
    """
    cap = float(cfg.p8.volume_cap_design)
    n_des = float(geom.design.sum())
    n_fix = float(geom.fixed_solid.sum())
    return float((n_fix + cap * n_des) / geom.n_nodes)


def empty_design(cfg: RunConfig, cond: Condition) -> np.ndarray:
    lat = lattice_case(cfg, cond)
    f = np.zeros(lat.lattice_size, dtype=float)
    f[lat.geom.fixed_solid] = 1.0
    f[lat.geom.fixed_void] = 0.0
    return f


def full_design(cfg: RunConfig, cond: Condition) -> np.ndarray:
    lat = lattice_case(cfg, cond)
    f = np.zeros(lat.lattice_size, dtype=float)
    f[lat.geom.fixed_solid | lat.geom.design] = 1.0
    return f


def design_grid(cfg: RunConfig, cond: Condition) -> dict[str, Any]:
    """Design-lattice helpers: (ny, nx) masks for rule-based layout builders."""
    lat = lattice_case(cfg, cond)
    nxc, nyc = lattice_shape(cfg.p8)
    return {
        "nx": nxc + 1, "ny": nyc + 1,
        "design": lat.geom.design.reshape(nyc + 1, nxc + 1),
        "fixed_solid": lat.geom.fixed_solid.reshape(nyc + 1, nxc + 1),
        "fixed_void": lat.geom.fixed_void.reshape(nyc + 1, nxc + 1),
        "source": lat.geom.source.reshape(nyc + 1, nxc + 1),
        "cold": lat.geom.cold.reshape(nyc + 1, nxc + 1),
        "case": lat,
    }


def case_provenance(cfg: RunConfig, case: V4Case) -> dict[str, Any]:
    from .cases_v4 import condition_hash
    from .cases_v4 import condition_summary
    return {
        "provenance": DEMO,
        "physical_model": MODEL_VERSION,
        "geometry_version": case.geom.meta["geometry_version"],
        "geometry_hash": geometry_hash(case.geom, cfg.p8),
        "condition": condition_summary(cfg, case.cond),
        "condition_hash": condition_hash(cfg, case.cond),
        "grid": {"cells": case.cells, "nx": case.geom.nx, "ny": case.geom.ny,
                 "h_mm": 1e3 * (case.geom.xs[-1] - case.geom.xs[0])
                 / (case.geom.nx - 1)},
        "objective": cfg.p8.objective,
        "boundary": {
            "sink": "Robin on the outer face of each end wall",
            "h_left_W_m2K": case.geom.meta["sink_left_h_W_m2K"],
            "h_right_W_m2K": case.geom.meta["sink_right_h_W_m2K"],
            "wall_area_m2": case.geom.meta["wall_area_m2"],
            "T_coolant_K": case.geom.meta["T_coolant_K"],
            "convection": "disabled",
        },
        "heat": {"slot_powers_W": case.geom.meta["slot_powers_W"],
                 "power_total_W": case.geom.meta["power_total_W"],
                 "q_ref_W_m3": case.geom.meta["q_ref_W_m3"]},
    }
