"""Model v3 access layer: one place that builds the case and evaluates designs.

Everything downstream (mesh study, heuristics, benchmark, layout decomposition,
RL admission) goes through this module, so there is exactly ONE physical
calculation chain (phase-7 task 9: no duplicate runners).

Design representation
---------------------
A design is a **lattice field**: a vector of ``(nxc+1)*(nyc+1)`` nodal densities
on the coarse 4 mm lattice (30 x 20 cells -> 31 x 21 nodes).  Every evaluation
grid in the nested family is an exact integer refinement of that lattice, so
``replicate_lattice`` reproduces the *same physical geometry* on 31x21, 61x41,
121x81 and 241x161 — the material area, the conductive network and the boundary
areas are identical, only the interior resolution changes.  A design is never
upsampled by "nearest neighbour + threshold" of a continuous field.

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np

from ..config import GeometryConfig, PhysicsConfig, RunConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry
from ..geometry.demo_2d_v3 import (build_geometry_v3, lattice_nodes,
                                   lattice_shape, replicate_lattice,
                                   scaled_geometry, to_lattice)
from .heat import HeatSolver
from .mechanics import ThermoElasticSolver
from .metrics import objective_from_metrics

MODEL_VERSION = "heat_fv_v3_dual_die+thermoelastic_cst_v1"


def _physics_v3(cfg: RunConfig, power_scale: float = 1.0) -> PhysicsConfig:
    """Physics config with the v3 boundary set (explicit Dirichlet, no convection)."""
    return cfg.physics.model_copy(update={
        "convection_enabled": False,
        "legacy_convection_row0": False,
        "source_area_weighting": False,   # explicit per-node weights are used
        "volumetric_heat": float(cfg.p7.q_source1 * power_scale),
    })


@dataclass
class V3Case:
    """A geometry + solver pair on one grid of the nested family."""
    cfg: RunConfig
    gcfg: GeometryConfig
    geom: DemoGeometry
    solver: HeatSolver
    cells: int                      # cells in x of this grid
    power_ratio: float = 1.0
    power_scale: float = 1.0
    n_pde: int = field(default=0)

    # -- design mapping ---------------------------------------------------
    @property
    def lattice_size(self) -> int:
        nx, ny = lattice_nodes(self.cfg.p7)
        return nx * ny

    def to_field(self, f_lat: np.ndarray) -> np.ndarray:
        return replicate_lattice(f_lat, self.gcfg, self.cfg.p7)

    def to_lattice(self, field: np.ndarray) -> np.ndarray:
        return to_lattice(field, self.gcfg, self.cfg.p7)

    def design_mask_lattice(self) -> np.ndarray:
        lat = self.lattice_case()
        return lat.geom.design.copy()

    def lattice_case(self) -> "V3Case":
        return make_case(self.cfg, cells=lattice_shape(self.cfg.p7)[0],
                         power_ratio=self.power_ratio,
                         power_scale=self.power_scale)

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
        kind = kind or self.cfg.simp.objective
        return objective_from_metrics(self.metrics(f_lat, p), kind)

    def evaluate(self, f_lat: np.ndarray, kind: str | None = None,
                 state: str = "binary", p: float | None = None,
                 with_mechanics: bool = True,
                 with_balance: bool = False) -> dict[str, Any]:
        """Full evaluation record for one design (one real PDE re-solve).

        Uses the shared :class:`UnifiedEvaluator` protocol so v3 numbers are
        directly comparable with every earlier phase: one heat solve at
        ``p_eval = simp.p_k``, optional thermo-elastic solve, manufacturing and
        volume checks, and the same PASS/FAIL composition.
        """
        from .evaluation import UnifiedEvaluator
        kind = kind or self.cfg.simp.objective
        p = float(self.cfg.simp.p_k if p is None else p)
        mech = (ThermoElasticSolver(self.geom, self.solver.cfg)
                if with_mechanics else None)
        ev = UnifiedEvaluator(self.cfg, self.geom, self.solver, mech=mech,
                              backend_name="fast_fv_python")
        ev.objective_kind = kind
        ev.volume_max = volume_cap_full(self.cfg, self.geom, self.lattice_case().geom)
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
        bal = {"rel_error": None, "conduction_share_via_sink": None}
        if with_balance:
            sol = self.solver.solve(field, p)
            self.n_pde += 1
            bal = self.solver.energy_balance(sol)
        return {
            "state": state,
            "objective_K": (float(rec.thermal_objective)
                            if rec.thermal_objective is not None else None),
            "hotspot_rise_K": rise,
            "temperature_mean_K": rec.temperature_mean,
            "temperature_std_K": rec.temperature_std,
            "temperature_max_K": rec.temperature_max_K,
            "thermal_resistance_max_K_W": (rise / q_in) if (rise is not None and q_in) else None,
            "thermal_resistance_mean_K_W": (rec.excess_temperature_K / q_in
                                            if (rec.excess_temperature_K is not None
                                                and q_in) else None),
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
            "energy_balance_rel_error": bal["rel_error"],
            "sink_share": bal["conduction_share_via_sink"],
            "pde_calls": int(ev.total_pde_calls + (1 if with_balance else 0)),
            "wall_time_s": perf_counter() - t0,
            "notes": list(rec.notes),
        }


def power_weights(cfg: RunConfig, geom: DemoGeometry,
                  power_scale: float = 1.0) -> np.ndarray:
    """Per-node source weights that inject the DECLARED power on ANY grid.

    A plain "1.0 per source node" weight is not grid invariant: the node count
    of a die grows like 1/h^2 while the cell volume shrinks like h^2 only up to
    the boundary nodes, which are included or excluded by a centre-in-rect test.
    Here each die's power is divided by the number of that die's nodes *on this
    grid*, so ``sum(q) == P_die`` exactly for every level of the nested family.
    """
    n = geom.n_nodes
    w = np.zeros(n, dtype=float)
    hx = float((geom.xs[-1] - geom.xs[0]) / (geom.nx - 1))
    hy = float((geom.ys[-1] - geom.ys[0]) / (geom.ny - 1))
    cell_area = hx * hy * float(geom.cfg.thickness)
    q = float(cfg.p7.q_source1) * float(power_scale)
    groups = geom.source_groups or [geom.source]
    powers = [geom.meta.get("power_die1_W"), geom.meta.get("power_die2_W")]
    for k, grp in enumerate(groups):
        cnt = int(np.sum(grp))
        if cnt == 0:
            continue
        p_k = powers[k] if k < len(powers) and powers[k] is not None else None
        if p_k is None:
            w[grp] = 1.0
        else:
            w[grp] = float(p_k) / (q * cell_area * cnt)
    # nodes that are a source but belong to no group keep a unit weight
    covered = np.zeros(n, dtype=bool)
    for grp in groups:
        covered |= grp
    rest = geom.source & ~covered
    if rest.any():
        w[rest] = 1.0
    return w


def make_case(cfg: RunConfig, cells: int | None = None, power_ratio: float = 1.0,
              power_scale: float = 1.0) -> V3Case:
    """Build the v3 case on ``cells`` cells in x (default: working grid)."""
    cells = int(cells or cfg.p7.working_cells)
    geom, gcfg = scaled_geometry(cfg.geometry, cfg.p7, cells,
                                 power_ratio, power_scale)
    phys = _physics_v3(cfg, power_scale)
    solver = HeatSolver(geom, phys,
                        dirichlet_idx=np.flatnonzero(geom.cold),
                        source_weight=power_weights(cfg, geom, power_scale))
    solver.sink_T = float(phys.dirichlet_T)
    return V3Case(cfg=cfg, gcfg=gcfg, geom=geom, solver=solver,
                  cells=cells, power_ratio=power_ratio, power_scale=power_scale)


def lattice_case(cfg: RunConfig, power_ratio: float = 1.0,
                 power_scale: float = 1.0) -> V3Case:
    return make_case(cfg, cells=lattice_shape(cfg.p7)[0],
                     power_ratio=power_ratio, power_scale=power_scale)


# ---------------------------------------------------------------------------
def design_fill_lattice(cfg: RunConfig, f_lat: np.ndarray) -> float:
    """Fill fraction of the design domain (design-domain convention)."""
    lat = lattice_case(cfg)
    d = lat.geom.design
    return float(np.asarray(f_lat, dtype=float)[d].mean()) if d.any() else 0.0


def lattice_to_full(cfg: RunConfig, f_lat: np.ndarray) -> float:
    """Full-field volume fraction (what the evaluator compares to its cap)."""
    lat = lattice_case(cfg)
    return float(np.mean(np.asarray(f_lat, dtype=float)))


def volume_cap_full(cfg: RunConfig, geom: DemoGeometry,
                    geom_lat: DemoGeometry) -> float:
    """Convert a design-domain cap into the full-field cap used by the evaluator.

    The lattice and the evaluation grid represent the same geometry, so the
    conversion is an area ratio and is exact on every grid.
    """
    cap = float(cfg.p7.volume_cap_design)
    # The evaluator compares a FULL-FIELD fraction, so the cap must be converted
    # on the grid actually being evaluated.  Because every grid is an exact node
    # replication of the lattice (audit V6), ``geom.design.sum()`` already scales
    # exactly with the grid and no area ratio is needed — and applying one would
    # mix unit bases and produce a value above 1.0, which silently disables the
    # volume constraint in UnifiedEvaluator.
    n_des = float(geom.design.sum())
    n_fix = float(geom.fixed_solid.sum())
    return float((n_fix + cap * n_des) / geom.n_nodes)


# ---------------------------------------------------------------------------
def empty_design(cfg: RunConfig) -> np.ndarray:
    """Design lattice with the design domain void and every fixed region solid."""
    lat = lattice_case(cfg)
    f = np.zeros(lat.lattice_size, dtype=float)
    f[lat.geom.fixed_solid] = 1.0
    f[lat.geom.fixed_void] = 0.0
    return f


def full_design(cfg: RunConfig) -> np.ndarray:
    lat = lattice_case(cfg)
    f = np.zeros(lat.lattice_size, dtype=float)
    f[lat.geom.fixed_solid | lat.geom.design] = 1.0
    return f


def with_solid(cfg: RunConfig, cells_idx: np.ndarray) -> np.ndarray:
    """Empty design plus the given design-lattice node indices set solid."""
    f = empty_design(cfg)
    lat = lattice_case(cfg)
    f[np.asarray(cells_idx, dtype=int)] = 1.0
    f[lat.geom.fixed_void] = 0.0
    return f


def design_index_grid(cfg: RunConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ix, iy, design_mask) on the design lattice, shapes (nyc+1, nxc+1)."""
    nxc, nyc = lattice_shape(cfg.p7)
    ix, iy = np.meshgrid(np.arange(nxc + 1), np.arange(nyc + 1), indexing="xy")
    lat = lattice_case(cfg)
    return ix, iy, lat.geom.design.reshape(nyc + 1, nxc + 1)
