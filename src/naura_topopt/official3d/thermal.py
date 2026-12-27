"""P3b — 3-D conduction with a two-band radiative boundary (steady + transient).

Energy equation solved here (no convection -- the official text says to ignore
gas convection explicitly, and no evaporation sink -- it says to ignore the
temperature change caused by continuous evaporation as well)::

    rho cp dT/dt = div( k(T) grad T ) + Q_J        in the material
    -k dT/dn      = q_rad,net(T)                   on every free surface
    k dT/dn       = 0                              on covered faces (electrodes)

The radiative term is nonlinear (T^4 plus the radiosity coupling).  It is
linearised with a **lagged irradiation**: the incoming irradiation ``G_i`` is
frozen at the previous iterate, so the local Jacobian is
``d q_net,i / dT_i = 4 eps_eff sigma T_i^3`` and the whole step stays a sparse
symmetric solve.  That is the standard successive-substitution scheme for
radiative enclosures; it is first order in the coupling but the local part is
Newton-exact, which is what keeps 300 K -> 3000 K transients stable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import materials
from .electric import W_PER_M3
from .radiation import RadiationModel
from .voxel import VoxelGrid


def _require_volumetric_unit(q_unit: str) -> None:
    """Reject a Joule field tagged as W per cell.

    Importing the tag rather than duplicating the string is deliberate: there
    is exactly one place that defines the unit vocabulary
    (``electric.W_PER_CELL`` / ``electric.W_PER_M3``).
    """
    if q_unit != W_PER_M3:
        raise ValueError(
            f"thermal solvers take a volumetric source (W/m^3) and multiply by "
            f"h^3 themselves; got q_unit={q_unit!r}. If you have "
            f"ElectricSolution.q_joule (W per cell), call "
            f"sol.q_volumetric(grid) first.")


@dataclass
class ThermalSolution:
    T: np.ndarray                 # (nx,ny,nz) K
    converged: bool
    iterations: int
    residual_K: float
    q_in_W: float
    q_out_W: float
    energy_imbalance: float
    T_max_K: float
    T_min_K: float
    T_mean_volume_K: float
    status: str = "OK"
    note: str = ""

    @property
    def T_max_C(self) -> float:
        return self.T_max_K - 273.15

    def summary(self) -> dict:
        return {
            "converged": bool(self.converged),
            "iterations": int(self.iterations),
            "residual_K": float(self.residual_K),
            "q_in_W": float(self.q_in_W),
            "q_out_W": float(self.q_out_W),
            "energy_imbalance": float(self.energy_imbalance),
            "T_max_K": float(self.T_max_K),
            "T_max_C": float(self.T_max_C),
            "T_min_K": float(self.T_min_K),
            "T_mean_volume_K": float(self.T_mean_volume_K),
            "status": self.status,
            "note": self.note,
        }


# ---------------------------------------------------------------------------
# assembly helpers
# ---------------------------------------------------------------------------
def cell_selector(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Flat boolean selector over material cells + their count."""
    sel = mask.ravel()
    return sel, int(sel.sum())


def assemble_conduction(mask: np.ndarray, k_cell: np.ndarray,
                        h: float) -> sp.csr_matrix:
    """7-point FV Laplacian with harmonic-mean face conductivity.

    Entries are conductances in W/K, hence ``K @ T`` is in watts.
    """
    idx = -np.ones(mask.shape, dtype=np.int64)
    idx[mask] = np.arange(int(mask.sum()))
    n = int(mask.sum())
    rows, cols, vals = [], [], []
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax] = slice(0, -1)
        b[ax] = slice(1, None)
        a, b = tuple(a), tuple(b)
        both = mask[a] & mask[b]
        if not both.any():
            continue
        ka = k_cell[a][both]
        kb = k_cell[b][both]
        g = h * 2.0 * ka * kb / np.maximum(ka + kb, 1e-300)
        ia = idx[a][both]
        ib = idx[b][both]
        rows.append(ia); cols.append(ib); vals.append(-g)
        rows.append(ib); cols.append(ia); vals.append(-g)
        rows.append(ia); cols.append(ia); vals.append(g)
        rows.append(ib); cols.append(ib); vals.append(g)
    if not vals:
        return sp.csr_matrix((n, n))
    return sp.coo_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(n, n)).tocsr()


def _scatter_cells(shape, mask: np.ndarray, cells: np.ndarray,
                   values: np.ndarray) -> np.ndarray:
    """Sum per-facet values onto owning cells; return the material-cell vector.

    Uses ``np.add.at`` because several facets share a cell (edges, corners);
    a plain ``+=`` would silently keep only one contribution per cell, which
    loses a measurable fraction of the radiative loss on a curved surface.
    """
    out = np.zeros(int(np.prod(shape)), dtype=float)
    flat = np.ravel_multi_index(cells.T, shape)
    np.add.at(out, flat, values)
    return out.reshape(shape).ravel()[mask.ravel()]


def _facet_owner(mask: np.ndarray, cells: np.ndarray) -> np.ndarray:
    sel = mask.ravel()
    idx = -np.ones(mask.shape, dtype=np.int64)
    idx.ravel()[sel] = np.arange(int(sel.sum()))
    return idx[cells[:, 0], cells[:, 1], cells[:, 2]]


# ---------------------------------------------------------------------------
# steady solve
# ---------------------------------------------------------------------------
def solve_steady(grid: VoxelGrid, q_volumetric: np.ndarray,
                 rad: RadiationModel, T_env: float = 300.0,
                 T_init: np.ndarray | float = 300.0,
                 tol_K: float = 0.5, max_iter: int = 80, relax: float = 1.0,
                 T_abort_K: float = 8000.0,
                 q_unit: str = W_PER_M3) -> ThermalSolution:
    """Steady conduction + radiation.

    ``T_abort_K`` is a hard stop: if the iteration drives the peak temperature
    above it, the function returns ``status='OVER_TEMPERATURE'`` instead of
    pretending to converge.  At the official 100 V operating point this is the
    expected outcome (see ``coupled.py``).

    ``q_unit`` is not decoration: this routine takes W/m^3 and multiplies by
    ``h^3`` itself, so a field in W per cell would be divided by ``h^3``
    (a factor 1.25e-10 at 0.5 mm) and the run would converge to a wrong, cold,
    entirely plausible answer.  Passing ``W_PER_CELL`` raises instead.
    """
    _require_volumetric_unit(q_unit)
    mask = grid.mask
    shape = mask.shape
    h = grid.h
    sel, n = cell_selector(mask)
    if n == 0:
        raise ValueError("empty structure")

    # A cold *or effectively uniform* start makes the first Newton step
    # enormous, because d(eps sigma T^4)/dT ~ T^3 is almost zero at 300 K.  In
    # that case start from the lumped isothermal equilibrium of the same total
    # power instead.  Without this, a "full field at T_env" warm start (which is
    # what an outer electro-thermal loop naturally passes on its first pass)
    # climbs only 30 % per iteration and burns all 40 iterations without
    # converging -- and worse, it can look like an over-temperature when the
    # real operating point is perfectly cool.
    if np.isscalar(T_init):
        T_arr = None
        floor = float(T_init)
    else:
        T_arr = np.asarray(T_init, dtype=float).ravel()[sel]
        floor = float(T_arr.min())
        uniform = float(T_arr.max() - T_arr.min()) < 1.0
        if not uniform:
            Tflat = T_arr.copy()
        else:
            T_arr = None
    if np.isscalar(T_init) or T_arr is None:
        q_tot = float((np.where(mask, np.asarray(q_volumetric, float), 0.0) * h ** 3).sum())
        area = float(rad.total_area)
        if q_tot > 0 and area > 0:
            guess = lumped_equilibrium_temperature(q_tot, area, T_env)
            guess = float(np.clip(guess, floor, 6000.0))
        else:
            guess = floor
        Tflat = np.full(n, guess)

    # q_volumetric is W/m^3; the residual works in W per cell
    q_flat = (np.where(mask, np.asarray(q_volumetric, float), 0.0) * h ** 3).ravel()[sel]
    facets = rad.facets
    areas = facets.areas

    def to3d(v: np.ndarray) -> np.ndarray:
        out = np.full(shape, float(T_env))
        out.ravel()[sel] = v
        return out

    sol_rad = None
    residual = np.inf
    dT = np.zeros(n)
    it = 0
    for it in range(1, max_iter + 1):
        T3 = to3d(Tflat)
        k_cell = np.where(mask, materials.k_thermal(T3), 0.0)
        K = assemble_conduction(mask, k_cell, h)

        sol_rad = rad.solve(T3, T_env, with_reference=False)
        q_rad_flat = _scatter_cells(shape, mask, facets.cells, sol_rad.q_net_W)

        res = K @ Tflat + q_rad_flat - q_flat
        residual = float(np.max(np.abs(res)))

        Tf = sol_rad.T_facet_K
        eps_eff = materials.emissivity_total(Tf)
        dqdt = 4.0 * eps_eff * materials.SIGMA_SB * np.maximum(Tf, 1.0) ** 3 * areas
        dq_cells = _scatter_cells(shape, mask, facets.cells, dqdt)

        J = (K + sp.diags(dq_cells, format="csr")).tocsc()
        try:
            lu = splu(J)
            dT = -lu.solve(res)
        except RuntimeError as exc:
            return ThermalSolution(
                T=T3, converged=False, iterations=it, residual_K=residual,
                q_in_W=float(q_flat.sum()), q_out_W=float(sol_rad.P_net_W),
                energy_imbalance=float("nan"), T_max_K=float(T3.max()),
                T_min_K=float(Tflat.min()), T_mean_volume_K=float(Tflat.mean()),
                status="SOLVER_FAILED", note=str(exc))

        Tflat = Tflat + relax * dT
        # trust region: the T^4 coupling is stiff, so a full Newton step from a
        # cold start can overshoot by orders of magnitude.  Limit each update to
        # a fraction of the current peak temperature.
        step = float(np.max(np.abs(dT)))
        cap = max(150.0, 0.30 * float(np.max(Tflat)))
        if step > cap:
            Tflat = Tflat - relax * dT + relax * dT * (cap / step)
            dT = dT * (cap / step)
        if not np.all(np.isfinite(Tflat)):
            return ThermalSolution(
                T=T3, converged=False, iterations=it, residual_K=float("nan"),
                q_in_W=float(q_flat.sum()), q_out_W=float("nan"),
                energy_imbalance=float("nan"), T_max_K=float("nan"),
                T_min_K=float("nan"), T_mean_volume_K=float("nan"),
                status="DIVERGED", note="non-finite temperature")
        T3 = to3d(Tflat)
        Tmax = float(T3.max())
        if Tmax > T_abort_K:
            return ThermalSolution(
                T=T3, converged=False, iterations=it, residual_K=residual,
                q_in_W=float(q_flat.sum()), q_out_W=float(sol_rad.P_net_W),
                energy_imbalance=float((q_flat.sum() - sol_rad.P_net_W)
                                       / max(float(q_flat.sum()), 1e-30)),
                T_max_K=Tmax, T_min_K=float(Tflat.min()),
                T_mean_volume_K=float(Tflat.mean()),
                status="OVER_TEMPERATURE",
                note=(f"peak temperature reached {Tmax:.0f} K > abort limit "
                      f"{T_abort_K:.0f} K: no steady state exists in the "
                      f"physically meaningful range at this input power"))
        if float(np.max(np.abs(dT))) < tol_K:
            break

    T3 = to3d(Tflat)
    q_out = float(sol_rad.P_net_W) if sol_rad is not None else float("nan")
    q_in = float(q_flat.sum())
    return ThermalSolution(
        T=T3, converged=bool(float(np.max(np.abs(dT))) < tol_K),
        iterations=it, residual_K=residual, q_in_W=q_in, q_out_W=q_out,
        energy_imbalance=float((q_in - q_out) / max(abs(q_in), 1e-30)),
        T_max_K=float(T3.max()), T_min_K=float(Tflat.min()),
        T_mean_volume_K=float(Tflat.mean()), status="OK")


# ---------------------------------------------------------------------------
# transient solve
# ---------------------------------------------------------------------------
def solve_transient(grid: VoxelGrid, q_volumetric: np.ndarray,
                    rad: RadiationModel, T_env: float = 300.0,
                    t_end: float = 240.0, dt: float = 2.0,
                    T_init: float = 300.0, tol_K: float = 0.05,
                    T_cap_K: float | None = None,
                    max_steps: int = 4000,
                    inner_max: int = 6,
                    q_unit: str = W_PER_M3) -> dict:
    """Backward-Euler transient with the same lagged-radiation linearisation.

    If ``T_cap_K`` is given, integration stops as soon as the peak temperature
    crosses it and ``t_cap_s`` reports when.  That is how the 100 V case is
    documented: the part is gone in microseconds because of the physics, not
    because a solver failed.  ``q_unit`` is enforced for the same reason as in
    :func:`solve_steady`.
    """
    _require_volumetric_unit(q_unit)
    mask = grid.mask
    shape = mask.shape
    h = grid.h
    sel, n = cell_selector(mask)

    C = np.where(mask, materials.DENSITY_KG_M3 * materials.cp(300.0) * h ** 3,
                 0.0).ravel()[sel]
    q_flat = (np.where(mask, np.asarray(q_volumetric, float), 0.0) * h ** 3).ravel()[sel]
    facets = rad.facets
    areas = facets.areas

    def to3d(v):
        out = np.full(shape, float(T_env))
        out.ravel()[sel] = v
        return out

    Tflat = np.full(n, float(T_init))
    hist = {"t": [], "T_max": [], "T_mean": [], "q_in": [], "q_out": []}
    t = 0.0
    t_cap = None
    sol_rad = None
    step = 0
    for step in range(1, max_steps + 1):
        T_old = Tflat.copy()
        Tnew = Tflat.copy()
        for _ in range(inner_max):
            T3 = to3d(Tnew)
            k_cell = np.where(mask, materials.k_thermal(T3), 0.0)
            K = assemble_conduction(mask, k_cell, h)
            sol_rad = rad.solve(T3, T_env, with_reference=False)
            q_rad_flat = _scatter_cells(shape, mask, facets.cells, sol_rad.q_net_W)
            Tf = sol_rad.T_facet_K
            eps_eff = materials.emissivity_total(Tf)
            dqdt = 4.0 * eps_eff * materials.SIGMA_SB * np.maximum(Tf, 1.0) ** 3 * areas
            dq_cells = _scatter_cells(shape, mask, facets.cells, dqdt)

            res = (C / dt) * (Tnew - T_old) + K @ Tnew + q_rad_flat - q_flat
            J = (K + sp.diags(C / dt + dq_cells, format="csr")).tocsc()
            lu = splu(J)
            d = -lu.solve(res)
            Tnew = Tnew + d
            if float(np.max(np.abs(d))) < tol_K:
                break
        Tflat = Tnew
        t += dt
        T3 = to3d(Tflat)
        Tmax = float(T3.max())
        hist["t"].append(t)
        hist["T_max"].append(Tmax)
        hist["T_mean"].append(float(Tflat.mean()))
        hist["q_in"].append(float(q_flat.sum()))
        hist["q_out"].append(float(sol_rad.P_net_W))
        if T_cap_K is not None and Tmax >= T_cap_K:
            t_cap = t
            break
        if t >= t_end:
            break

    T3 = to3d(Tflat)
    q_in = hist["q_in"][-1] if hist["q_in"] else 0.0
    q_out = hist["q_out"][-1] if hist["q_out"] else 0.0
    return {
        "history": hist,
        "T": T3,
        "steps": step,
        "t_end_s": t,
        "t_cap_s": t_cap,
        "T_max_K": float(T3.max()),
        "T_max_C": float(T3.max()) - 273.15,
        "steady_reached": bool(t_cap is None and
                               abs(q_in - q_out) / max(abs(q_in), 1e-30) < 1e-4),
        "energy_imbalance": float((q_in - q_out) / max(abs(q_in), 1e-30)),
    }


# ---------------------------------------------------------------------------
# 0-D bounds (used to state the 100 V verdict without a 3-D solve)
# ---------------------------------------------------------------------------
def lumped_equilibrium_temperature(power_W: float, area_m2: float,
                                   T_env: float = 300.0) -> float:
    """Equilibrium temperature of an isothermal body losing ``power_W``.

    An *upper* bound on the peak temperature of a conducting body (a real body
    is hotter inside) and exact for infinite conductivity.
    """
    return materials.equilibrium_temperature(power_W / area_m2, T_env)


def time_to_temperature(power_W: float, area_m2: float, mass_kg: float,
                        T_target: float, T_env: float = 300.0,
                        n_steps: int = 200000) -> float:
    """Lower bound on the time to heat from ``T_env`` to ``T_target``.

    Integrates ``m cp dT/dt = P - eps_eff(T) sigma A (T^4 - T_env^4)`` with an
    adaptive step.  Radiation is the only loss channel, so this is a *lower*
    bound for any real (non-isothermal) body.
    """
    T = float(T_env)
    t = 0.0
    for _ in range(n_steps):
        if T >= T_target:
            return t
        cpv = float(materials.cp(T))
        e = float(materials.emissivity_total(T))
        loss = e * materials.SIGMA_SB * area_m2 * (T ** 4 - T_env ** 4)
        dTdt = (power_W - loss) / (mass_kg * cpv)
        if dTdt <= 0:
            return float("inf")
        step = min(max(1e-14, 0.02 * max(T_target - T, 1.0) / dTdt), 1e-3)
        T += dTdt * step
        t += step
        if t > 1e9:
            break
    return t if T >= T_target else float("inf")
