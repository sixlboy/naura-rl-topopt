"""P2+P3 coupled driver: electric -> Joule -> thermal -> sigma(T) -> ...

Two modes, kept strictly apart:

``solve_operating_point``
    The real thing: a voltage is applied and the temperature follows.  This is
    the only mode allowed to speak about the official 100 V.

``solve_prescribed_power``
    A DIAGNOSTIC mode where the total Joule power is imposed and only the
    thermal problem is solved.  It exists to verify the thermal and radiative
    chain at a well-conditioned operating point, and it is always labelled
    ``DIAGNOSTIC_NOT_OFFICIAL``.  Its voltage is *not* an official condition.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import electric as el
from . import materials
from . import thermal as th
from .electric import W_PER_CELL, W_PER_M3
from .radiation import RadiationModel
from .spec import OfficialSpec
from .voxel import VoxelGrid

DIAGNOSTIC = "DIAGNOSTIC_NOT_OFFICIAL"


@dataclass
class OperatingPoint:
    voltage_V: float
    status: str
    resistance_Ohm: float
    current_A: float
    power_W: float
    T_max_K: float
    T_max_C: float
    T_min_K: float
    T_mean_K: float
    T_std_K: float
    P_rad_W: float
    P_rad_band1_W: float
    occlusion_loss_W: float
    occlusion_loss_fraction: float
    q_in_W: float
    q_out_W: float
    energy_imbalance: float
    volume_m3: float
    area_m2: float
    eps_eff: float
    n_components: int
    n_floating_cells: int
    seconds: float
    outer_iterations: int = 0
    T: np.ndarray | None = field(default=None, repr=False)
    q_joule: np.ndarray | None = field(default=None, repr=False)
    #: unit of :attr:`q_joule`.  This object stores W/m^3 (the thermal solver's
    #: native unit), while ``ElectricSolution.q_joule`` stores W per cell.  The
    #: tag exists so the two can never be confused silently.
    q_unit: str = W_PER_M3
    note: str = ""
    label: str = "OFFICIAL_VOLTAGE"
    coupling_converged: bool | None = None
    coupling_delta_K: float | None = None

    def q_volumetric(self) -> np.ndarray:
        """Joule field in W/m^3 -- what the thermal solvers take."""
        return self.q_joule

    def q_per_cell(self, grid: VoxelGrid) -> np.ndarray:
        """Joule field in W per cell -- what the plots and the ledger use."""
        return self.q_joule * grid.h ** 3

    def to_dict(self) -> dict:
        out = {k: v for k, v in self.__dict__.items()
               if k not in ("T", "q_joule")}
        for k in ("resistance_Ohm", "current_A", "power_W", "P_rad_W",
                  "P_rad_band1_W", "occlusion_loss_W", "q_in_W", "q_out_W",
                  "volume_m3", "area_m2", "T_std_K"):
            if k in out and out[k] is not None and np.isfinite(out[k]):
                out[k] = float(out[k])
        return out


# ---------------------------------------------------------------------------
# analytic feasibility bound (no 3-D solve required)
# ---------------------------------------------------------------------------
def feasibility_bound(spec: OfficialSpec, voltage: float | None = None,
                      area_m2: float | None = None,
                      T_env: float = 300.0) -> dict:
    """Order-of-magnitude check of whether ``voltage`` can be sustained on the
    *initial solid billet*.

    Everything here is closed form, so it is also the sanity check the 3-D
    solver has to agree with.  ``R = rho_e(T) H / A`` for a uniform rod, and the
    only loss channel is radiation, so a steady state below ``T_limit`` requires
    ``V^2 / R(T_limit) <= eps_eff(T_limit) sigma (T_limit^4 - T_env^4) A_rad``.
    """
    U = spec.voltage_V if voltage is None else float(voltage)
    A_el = spec.end_area_m2
    A_rad = spec.free_area_m2 if area_m2 is None else float(area_m2)
    Tlim = spec.T_limit_K

    R300 = materials.rho_e(300.0) * spec.height_m / A_el
    Rlim = materials.rho_e(Tlim) * spec.height_m / A_el
    P300 = U ** 2 / R300
    Plim = U ** 2 / Rlim
    eps = float(materials.emissivity_total(Tlim))
    P_rad_lim = eps * materials.SIGMA_SB * (Tlim ** 4 - T_env ** 4) * A_rad
    ratio = Plim / P_rad_lim

    # voltage that *would* balance radiation at the temperature limit
    U_bal = float(np.sqrt(P_rad_lim * Rlim))
    # time to reach the limit from room temperature, as a lower bound
    t_lim = th.time_to_temperature(Plim, A_rad, spec.mass_kg, Tlim, T_env)

    return {
        "voltage_V": U,
        "resistance_300K_Ohm": R300,
        "resistance_at_limit_Ohm": Rlim,
        "power_300K_W": P300,
        "power_at_limit_W": Plim,
        "radiative_capacity_at_limit_W": P_rad_lim,
        "power_over_capacity": ratio,
        "eps_total_at_limit": eps,
        "radiating_area_m2": A_rad,
        "equivalent_terminal_voltage_V": U_bal,
        "time_to_limit_s": t_lim,
        "verdict": ("INFEASIBLE_BY_ORDERS_OF_MAGNITUDE" if ratio > 10 else
                    "MARGINAL" if ratio > 1 else "FEASIBLE"),
        "label": DIAGNOSTIC,
    }


# ---------------------------------------------------------------------------
# voltage-driven operating point
# ---------------------------------------------------------------------------
def solve_operating_point(grid: VoxelGrid, spec: OfficialSpec,
                          voltage: float | None = None,
                          rad: RadiationModel | None = None,
                          T_env: float | None = None,
                          n_rays: int = 64, n_outer: int = 5,
                          tol_K: float = 1.0, warm_start: np.ndarray | None = None,
                          T_abort_K: float = 8000.0,
                          label: str = "OFFICIAL_VOLTAGE") -> OperatingPoint:
    """Apply a terminal voltage and iterate the electro-thermal coupling."""
    t0 = time.perf_counter()
    U = spec.voltage_V if voltage is None else float(voltage)
    T_env = spec.T_env_K if T_env is None else float(T_env)
    if rad is None:
        rad = RadiationModel(grid, n_rays=n_rays)

    T = (np.full(grid.shape, T_env) if warm_start is None else warm_start.copy())
    op = None
    it = 0
    for it in range(1, n_outer + 1):
        try:
            es = el.solve_electric(grid, U, T=T)
        except ValueError as exc:
            return OperatingPoint(
                voltage_V=U, status="OPEN_CIRCUIT", resistance_Ohm=float("nan"),
                current_A=0.0, power_W=0.0, T_max_K=float("nan"),
                T_max_C=float("nan"), T_min_K=float("nan"), T_mean_K=float("nan"),
                T_std_K=float("nan"), P_rad_W=0.0, P_rad_band1_W=0.0,
                occlusion_loss_W=0.0, occlusion_loss_fraction=0.0,
                q_in_W=0.0, q_out_W=0.0, energy_imbalance=float("nan"),
                volume_m3=grid.volume, area_m2=rad.total_area,
                eps_eff=float("nan"), n_components=int(grid.component_sizes().size),
                n_floating_cells=grid.n_cells, seconds=time.perf_counter() - t0,
                note=str(exc), label=label)

        # unit contract: ElectricSolution.q_joule is W PER CELL, while the
        # thermal solvers take W/m^3 and multiply by h^3 themselves.  Passing it
        # through unchanged silently divides the source by h^3 (1.25e-10 at
        # 0.5 mm), which turns a 1.9e8 W case into 0.024 W and reports a cool,
        # converged, completely wrong operating point.  ``q_volumetric()`` is the
        # only sanctioned conversion, and the solver re-checks the tag.
        q_vol = es.q_volumetric(grid)
        ts = th.solve_steady(grid, q_vol, rad, T_env=T_env, T_init=T,
                             tol_K=tol_K, max_iter=40, T_abort_K=T_abort_K,
                             q_unit=W_PER_M3)
        sol_rad = rad.solve(ts.T, T_env, with_reference=True)
        op = _pack(op, grid, rad, es, ts, sol_rad, U, it, t0, label, q_vol)
        if ts.status != "OK":
            op.coupling_converged = False
            return op
        dT = float(np.max(np.abs(ts.T - T)))
        T = ts.T
        op.coupling_delta_K = dT
        op.coupling_converged = dT < tol_K
        if op.coupling_converged:
            break
    return op


def _pack(prev, grid, rad, es, ts, sol_rad, U, it, t0, label,
          q_volumetric: np.ndarray) -> OperatingPoint:
    Tm = ts.T[grid.mask]
    return OperatingPoint(
        voltage_V=U, status=ts.status,
        resistance_Ohm=es.resistance_Ohm, current_A=es.current_A,
        power_W=es.power_W,
        T_max_K=ts.T_max_K, T_max_C=ts.T_max_C,
        T_min_K=float(Tm.min()), T_mean_K=float(Tm.mean()),
        T_std_K=float(Tm.std()),
        P_rad_W=sol_rad.P_net_W, P_rad_band1_W=sol_rad.P_net_band1_W,
        occlusion_loss_W=sol_rad.occlusion_loss_W,
        occlusion_loss_fraction=sol_rad.occlusion_loss_fraction,
        q_in_W=es.power_W, q_out_W=sol_rad.P_net_W,
        energy_imbalance=(es.power_W - sol_rad.P_net_W) / max(es.power_W, 1e-30),
        volume_m3=grid.volume, area_m2=rad.total_area,
        eps_eff=sol_rad.eps_eff_band1,
        n_components=int(grid.component_sizes().size),
        n_floating_cells=es.n_floating_cells,
        seconds=time.perf_counter() - t0, outer_iterations=it,
        T=ts.T, q_joule=q_volumetric, q_unit=W_PER_M3, note=ts.note, label=label)


# ---------------------------------------------------------------------------
# prescribed-power operating point (diagnostic only)
# ---------------------------------------------------------------------------
def solve_prescribed_power(grid: VoxelGrid, spec: OfficialSpec, power_W: float,
                           rad: RadiationModel | None = None,
                           T_env: float | None = None, n_rays: int = 64,
                           T_init: float | None = None,
                           tol_K: float = 0.5) -> OperatingPoint:
    """Impose the total Joule power and solve only the thermal problem.

    DIAGNOSTIC: the voltage implied by this operating point is reported as
    ``equivalent_voltage`` and is never presented as the official 100 V.
    """
    t0 = time.perf_counter()
    T_env = spec.T_env_K if T_env is None else float(T_env)
    if rad is None:
        rad = RadiationModel(grid, n_rays=n_rays)
    vol = grid.volume
    if vol <= 0:
        raise ValueError("empty structure")
    q = np.where(grid.mask, power_W / vol, 0.0)
    ts = th.solve_steady(grid, q, rad, T_env=T_env,
                         T_init=(T_env if T_init is None else T_init),
                         tol_K=tol_K, max_iter=60, T_abort_K=8000.0)
    sol_rad = rad.solve(ts.T, T_env, with_reference=True)
    Tm = ts.T[grid.mask]

    # equivalent electrical state at the same total power
    try:
        es = el.solve_electric(grid, 1.0, T=ts.T)
        R = es.resistance_Ohm
        U_eq = float(np.sqrt(power_W * R)) if R > 0 else float("nan")
        I_eq = power_W / U_eq if U_eq > 0 else float("nan")
    except ValueError:
        R, U_eq, I_eq = float("nan"), float("nan"), float("nan")

    return OperatingPoint(
        voltage_V=U_eq, status=ts.status if ts.status != "OK" else "OK",
        resistance_Ohm=R, current_A=I_eq, power_W=power_W,
        T_max_K=ts.T_max_K, T_max_C=ts.T_max_C,
        T_min_K=float(Tm.min()), T_mean_K=float(Tm.mean()),
        T_std_K=float(Tm.std()),
        P_rad_W=sol_rad.P_net_W, P_rad_band1_W=sol_rad.P_net_band1_W,
        occlusion_loss_W=sol_rad.occlusion_loss_W,
        occlusion_loss_fraction=sol_rad.occlusion_loss_fraction,
        q_in_W=power_W, q_out_W=sol_rad.P_net_W,
        energy_imbalance=(power_W - sol_rad.P_net_W) / max(power_W, 1e-30),
        volume_m3=grid.volume, area_m2=rad.total_area,
        eps_eff=sol_rad.eps_eff_band1,
        n_components=int(grid.component_sizes().size),
        n_floating_cells=0,
        seconds=time.perf_counter() - t0, outer_iterations=1,
        T=ts.T, q_joule=q, q_unit=W_PER_M3,
        note=f"prescribed total power {power_W:.1f} W; equivalent U = {U_eq:.3f} V "
             f"is a derived number, not the official condition",
        label=DIAGNOSTIC)


# ---------------------------------------------------------------------------
# resistance headroom: can *any* shape survive 100 V?
# ---------------------------------------------------------------------------
def resistance_headroom(spec: OfficialSpec, power_target_W: float,
                        T_op_K: float | None = None) -> dict:
    """How much resistance a shape must create to bring 100 V into range.

    ``R = rho L / A`` with ``V_mat = L A`` fixed by the volume constraint, so
    ``R = rho L^2 / V_mat``: the only way to raise the resistance by orders of
    magnitude is to **lengthen the electrical path**, not to thin the section.
    The maximum path length is bounded by the design resolution, because a
    conductor thinner than one voxel cannot exist::

        L_max = V_mat / h^2,   R_max = rho L_max^2 / V_mat = rho V_mat / h^4

    ``L_max`` is the length of a one-voxel-wide filament that consumes the whole
    material volume.  It is a *necessary* bound, not a design.
    """
    T_op = spec.T_limit_K if T_op_K is None else float(T_op_K)
    rho = float(materials.rho_e(T_op))
    V = spec.volume_m3
    A_min = spec.design_resolution_m ** 2
    L_solid = spec.height_m
    R_solid = rho * L_solid / spec.end_area_m2
    L_max = V / A_min
    R_max = rho * L_max ** 2 / V
    U = spec.voltage_V
    R_need = U ** 2 / power_target_W
    L_need = float(np.sqrt(R_need * V / rho))
    A_need = V / L_need

    # planar packing check: a serpentine needs L/H passes and 2*A^0.5 pitch
    n_passes = L_need / spec.height_m
    pitch = spec.envelope_diameter_m / max(n_passes, 1e-30)
    wire = math.sqrt(A_need)

    return {
        "voltage_V": U,
        "power_target_W": power_target_W,
        "temperature_for_resistivity_K": T_op,
        "rho_e_Ohm_m": rho,
        "R_solid_billet_Ohm": R_solid,
        "P_solid_billet_W": U ** 2 / R_solid,
        "R_required_Ohm": R_need,
        "resistance_gain_required": R_need / R_solid,
        "path_length_solid_m": L_solid,
        "path_length_required_m": L_need,
        "cross_section_required_m2": A_need,
        "equivalent_wire_side_m": wire,
        "equivalent_wire_side_voxels": wire / spec.design_resolution_m,
        "passes_required": n_passes,
        "planar_pitch_required_m": pitch,
        "planar_packing_feasible": bool(pitch >= 2 * spec.design_resolution_m),
        "path_length_max_m": L_max,
        "R_max_Ohm": R_max,
        "P_min_W": U ** 2 / R_max,
        "achievable": bool(R_max >= R_need),
        "fill_fraction_of_envelope": V / (np.pi * (0.5 * spec.envelope_diameter_m) ** 2
                                          * spec.height_m),
        "label": DIAGNOSTIC,
        "note": ("R scales as rho L^2 / V at fixed material volume, so the only "
                 "lever is path length. 'achievable' is a NECESSARY bound, not a "
                 "design: it says the required resistance is inside the range "
                 "that the resolution allows."),
    }
