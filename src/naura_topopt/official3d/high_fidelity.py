"""v7 high-fidelity physics: electrode conduction + temperature-dependent transient.

This module ADDs capability without changing the v1-v6 solvers.  Two gaps in
the standard chain are closed here, both auditable:

1. ``solve_steady_with_electrode`` -- the standard thermal solver treats the
   electrode contact faces as adiabatic (``k dT/dn = 0``), so ``P_electrode =
   0`` by construction.  Here a Robin sink is added on exactly the facets that
   :func:`radiation.electrode_face_mask` marks as contact pads::

       -k dT/dn = h_c (T_face - T_electrode)

   ``h_c=0`` reduces bit-for-bit to the standard adiabatic model; ``h_c ->
   infinity`` is an isothermal electrode.  The official statement gives no
   contact conductance (UNVERIFIED ``ELECTRODE_AREA``), so the honest output is
   a sensitivity band over ``h_c``, not one number.

2. ``solve_coupled_transient`` -- the standard ``thermal.solve_transient``
   freezes ``c_p = c_p(300 K)`` and the Joule field at its initial value.
   Here every time step solves the electric problem at the CURRENT temperature
   (``rho_e(T)``), rebuilds ``c_p(T)`` and ``k(T)``, and re-solves the radiosity
   with lagged irradiation::

       rho c_p(T) dT/dt = div(k(T) grad T) + q_J(T)      in the material
       -k dT/dn = q_rad,net(T)                          on free surfaces
       -k dT/dn = h_c (T - T_electrode)                 on electrode pads

   This is the full temperature-dependent electro-thermal-radiation transient
   the official text asks for ("钨的热导率、电阻率和比热容均是温度的函数").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg, splu

from . import electric as el
from . import materials
from . import thermal as th
from .electric import W_PER_M3
from .radiation import RadiationModel, electrode_face_mask
from .voxel import VoxelGrid

HF_VERDICT = "HF_UNVERIFIED_CONTACT"


def _electrode_conductance(grid: VoxelGrid, rad: RadiationModel,
                           h_c: float, T_electrode: float):
    """Return (per-cell conductance W/K, rhs W, facet count, area m2).

    A Robin sink ``h_c A (T - T_e)`` on each electrode contact facet.  Scatter
    the facet areas onto their owning material cells with ``np.add.at`` (one
    cell may own several facets).  ``h_c=0`` gives an all-zero contribution.
    """
    sel = np.asarray(grid.mask, bool).ravel()
    shape = grid.mask.shape
    em = electrode_face_mask(grid, rad.all_facets)
    n_el = int(em.sum())
    if n_el == 0 or h_c <= 0:
        return np.zeros(int(sel.sum())), np.zeros(int(sel.sum())), n_el, 0.0
    c = rad.all_facets.cells[em]
    a = rad.all_facets.areas[em]
    g_cell = np.zeros(int(np.prod(shape)), dtype=float)
    flat = np.ravel_multi_index(c.T, shape)
    np.add.at(g_cell, flat, a)
    g_cell = g_cell.ravel()[sel] * float(h_c)
    return g_cell, g_cell * float(T_electrode), n_el, float(a.sum())


def solve_steady_with_electrode(
        grid: VoxelGrid, q_volumetric: np.ndarray, rad: RadiationModel,
        *, T_env: float = 300.0, h_c: float = 0.0,
        T_electrode: float = 300.0, T_init=None, tol_K: float = 0.5,
        max_iter: int = 80, relax: float = 1.0, T_abort_K: float = 8000.0,
        q_unit: str = W_PER_M3) -> dict:
    """Steady conduction + radiation + Robin electrode sink.

    Returns a dict mirroring :class:`thermal.ThermalSolution.summary` plus the
    electrode channel accounting, so callers can close the energy ledger.
    """
    th._require_volumetric_unit(q_unit)
    mask = np.asarray(grid.mask, bool)
    shape = mask.shape
    h = float(grid.h)
    sel, n = th.cell_selector(mask)
    if n == 0:
        raise ValueError("empty structure")

    g_el, g_el_Te, n_fac, a_el = _electrode_conductance(
        grid, rad, h_c, T_electrode)

    q_tot = float((np.where(mask, np.asarray(q_volumetric, float), 0.0) * h ** 3).sum())
    if T_init is None:
        guess = th.lumped_equilibrium_temperature(q_tot, rad.total_area, T_env)
        Tflat = np.full(n, float(np.clip(guess, T_env, 6000.0)))
    else:
        arr = np.asarray(T_init, float)
        Tflat = (np.full(n, float(arr)) if arr.ndim == 0
                 else arr.ravel()[sel].copy())

    facets = rad.facets
    areas = facets.areas

    def to3d(v):
        out = np.full(shape, float(T_env))
        out.ravel()[sel] = v
        return out

    resid = np.inf
    dT = np.zeros(n)
    it = 0
    sol_rad = None
    for it in range(1, max_iter + 1):
        T3 = to3d(Tflat)
        k_cell = np.where(mask, materials.k_thermal(T3), 0.0)
        K = th.assemble_conduction(mask, k_cell, h)
        sol_rad = rad.solve(T3, T_env, with_reference=False)
        q_rad = th._scatter_cells(shape, mask, facets.cells, sol_rad.q_net_W)
        q_flat = (np.where(mask, np.asarray(q_volumetric, float), 0.0) * h ** 3).ravel()[sel]

        res = K @ Tflat + q_rad + g_el * Tflat - g_el_Te - q_flat
        resid = float(np.max(np.abs(res)))

        Tf = sol_rad.T_facet_K
        eps = materials.emissivity_total(Tf)
        dqdt = 4.0 * eps * materials.SIGMA_SB * np.maximum(Tf, 1.0) ** 3 * areas
        dq_cells = th._scatter_cells(shape, mask, facets.cells, dqdt)
        J = (K + sp.diags(dq_cells + g_el, format="csr")).tocsc()
        try:
            dT = -splu(J).solve(res)
        except RuntimeError as exc:
            return {"converged": False, "status": "SOLVER_FAILED", "note": str(exc),
                    "iterations": it, "T_max_K": float(T3.max())}
        nxt = Tflat + relax * dT
        step = float(np.max(np.abs(dT)))
        cap = max(150.0, 0.30 * float(np.max(nxt)))
        if step > cap:
            nxt = Tflat + relax * dT * (cap / step)
        Tflat = nxt
        if not np.all(np.isfinite(Tflat)):
            return {"converged": False, "status": "DIVERGED",
                    "iterations": it, "T_max_K": float("nan")}
        T3 = to3d(Tflat)
        if float(T3.max()) > T_abort_K:
            return {"converged": False, "status": "OVER_TEMPERATURE",
                    "iterations": it, "T_max_K": float(T3.max())}
        if float(np.max(np.abs(dT))) < tol_K:
            break

    T3 = to3d(Tflat)
    Tm = Tflat
    q_in = float(q_flat.sum())
    q_rad_W = float(sol_rad.P_net_W) if sol_rad is not None else float("nan")
    q_el_W = float((g_el * Tflat - g_el_Te).sum())
    q_band1 = float(sol_rad.P_net_band1_W) if sol_rad is not None else float("nan")
    return {
        "converged": bool(float(np.max(np.abs(dT))) < tol_K),
        "status": "OK", "iterations": it, "residual_K": resid,
        "T": T3, "T_max_K": float(T3.max()), "T_min_K": float(Tm.min()),
        "T_mean_K": float(Tm.mean()), "T_std_K": float(Tm.std()),
        "q_in_W": q_in, "q_radiation_W": q_rad_W,
        "q_radiation_band1_W": q_band1, "q_electrode_W": q_el_W,
        "energy_imbalance": float((q_in - q_rad_W - q_el_W) / max(q_in, 1e-30)),
        "h_c_W_m2K": float(h_c), "T_electrode_K": float(T_electrode),
        "electrode_facets": n_fac, "electrode_area_mm2": a_el * 1e6,
        "note": HF_VERDICT,
    }


def solve_coupled_transient(
        grid: VoxelGrid, spec, voltage: float, rad: RadiationModel,
        *, dt: float = 5e-4, t_end: float = 0.30, T_env: float = 300.0,
        h_c: float = 0.0, T_electrode: float = 300.0,
        T_init: float = 300.0, tol_inner_K: float = 0.1,
        inner_max: int = 6, T_cap_K: float | None = None,
        max_steps: int = 3000, record_every: int = 1,
        q_unit: str = W_PER_M3, linear_solver: str = "splu",
        cg_tol: float = 1e-7, cg_maxiter: int = 800,
        t_start: float = 0.0, history_init: dict | None = None,
        peak_init: tuple[float, float] | None = None) -> dict:
    """Fully coupled transient: rho_e(T), k(T), c_p(T) all live.

    Each step: solve electric at current T -> Joule field; assemble k(T) and
    c_p(T); lagged-radiation Newton with the Robin electrode sink.  Backward
    Euler is unconditionally stable, so ``dt`` is set by accuracy (how many
    steps to reach steady state), not by the explicit CFL limit.

    ``linear_solver='cg'`` replaces the dense-factorisation fallback on the
    Newton correction with preconditioned conjugate gradients on the same SPD
    matrix.  It changes only the linear algebra, not the physical residual;
    a failed CG solve falls back to sparse LU.

    ``t_start`` / ``history_init`` continue an earlier trace. ``peak_init``
    carries its (temperature, time) maximum independently of trace sampling.
    """
    th._require_volumetric_unit(q_unit)
    if not (np.isfinite(dt) and np.isfinite(t_start) and np.isfinite(t_end)
            and dt > 0 and 0 <= t_start < t_end):
        raise ValueError("expected finite dt > 0 and 0 <= t_start < t_end")
    if min(max_steps, record_every, inner_max) < 1:
        raise ValueError("max_steps, record_every and inner_max must be positive")
    mask = np.asarray(grid.mask, bool)
    shape = mask.shape
    h = float(grid.h)
    sel, n = th.cell_selector(mask)
    g_el, g_el_Te, n_fac, a_el = _electrode_conductance(
        grid, rad, h_c, T_electrode)
    facets = rad.facets
    areas = facets.areas

    def to3d(v):
        out = np.full(shape, float(T_env))
        out.ravel()[sel] = v
        return out

    if np.asarray(T_init).ndim == 0:
        Tflat = np.full(n, float(T_init))
    else:
        Tflat = np.asarray(T_init, float).reshape(-1).copy()
        if Tflat.shape != (n,):
            raise ValueError(
                f"T_init has {Tflat.size} material values, expected {n}")
    if history_init is None:
        hist = {"t": [], "T_max": [], "T_mean": [], "R_Ohm": [],
                "P_in": [], "P_rad_band1": [], "P_rad_all": [], "P_electrode": []}
    else:
        hist = {k: list(v) for k, v in history_init.items()}
    t = float(t_start)
    peak_T, t_peak = float(Tflat.max()), t
    if hist["T_max"]:
        i_peak = int(np.argmax(hist["T_max"]))
        if hist["T_max"][i_peak] >= peak_T:
            peak_T, t_peak = hist["T_max"][i_peak], hist["t"][i_peak]
    if peak_init is not None and peak_init[0] >= peak_T:
        peak_T, t_peak = peak_init
    t_cap = None
    es = None
    sol_rad = None
    q_flat = np.zeros(n)
    step = 0
    cg_fallbacks = 0
    inner_unconverged_steps = 0
    for step in range(1, max_steps + 1):
        t_next = min(t_start + step * dt, t_end)
        if t_end - t_next <= 8 * np.finfo(float).eps * t_end:
            t_next = t_end
        step_dt = t_next - t
        Told = Tflat.copy()
        T3old = to3d(Told)
        # electric at CURRENT temperature -- this is the coupling the standard
        # transient omits (it freezes the initial Joule field).
        es = el.solve_electric(grid, voltage, T=T3old)
        q_flat = (np.where(mask, es.q_volumetric(grid), 0.0) * h ** 3).ravel()[sel]
        Tnew = Told.copy()
        for _ in range(inner_max):
            T3 = to3d(Tnew)
            k_cell = np.where(mask, materials.k_thermal(T3), 0.0)
            cp_cell = np.where(mask, materials.cp(T3), 0.0)
            C = materials.DENSITY_KG_M3 * cp_cell * h ** 3
            C = C.ravel()[sel]
            K = th.assemble_conduction(mask, k_cell, h)
            sol_rad = rad.solve(T3, T_env, with_reference=False)
            q_rad = th._scatter_cells(shape, mask, facets.cells, sol_rad.q_net_W)
            Tf = sol_rad.T_facet_K
            eps = materials.emissivity_total(Tf)
            dqdt = 4.0 * eps * materials.SIGMA_SB * np.maximum(Tf, 1.0) ** 3 * areas
            dq_cells = th._scatter_cells(shape, mask, facets.cells, dqdt)
            res = (C / step_dt) * (Tnew - Told) + K @ Tnew + q_rad + g_el * Tnew \
                - g_el_Te - q_flat
            J = (K + sp.diags(C / step_dt + dq_cells + g_el, format="csr")).tocsc()
            if linear_solver == "cg":
                j_csr = J.tocsr()
                diag = np.maximum(j_csr.diagonal(), 1e-30)
                M = sp.diags(1.0 / diag, format="csr")
                d, info = cg(j_csr, -res, rtol=cg_tol, atol=0.0,
                             maxiter=cg_maxiter, M=M)
                if info != 0 or not np.all(np.isfinite(d)):
                    cg_fallbacks += 1
                    d = splu(J).solve(-res)
            elif linear_solver == "splu":
                d = splu(J).solve(-res)
            else:
                raise ValueError(f"unknown transient linear solver: {linear_solver}")
            Tnew = Tnew + d
            if float(np.max(np.abs(d))) < tol_inner_K:
                break
        else:
            inner_unconverged_steps += 1
        Tflat = Tnew
        t = t_next
        step_peak = float(Tflat.max())
        if step_peak > peak_T:
            peak_T, t_peak = step_peak, t
        if T_cap_K is not None and step_peak >= T_cap_K:
            t_cap = t
        last_step = t_cap is not None or t == t_end or step == max_steps
        if step % record_every == 0 or step == 1 or last_step:
            T3 = to3d(Tflat)
            if last_step:
                sol_rad = rad.solve(T3, T_env, with_reference=False)
            hist["t"].append(t)
            hist["T_max"].append(step_peak)
            hist["T_mean"].append(float(Tflat.mean()))
            hist["R_Ohm"].append(float(es.resistance_Ohm))
            hist["P_in"].append(float(es.power_W))
            hist["P_rad_band1"].append(float(sol_rad.P_net_band1_W))
            hist["P_rad_all"].append(float(sol_rad.P_net_W))
            hist["P_electrode"].append(float((g_el * Tflat - g_el_Te).sum()))
        if last_step:
            break

    T3 = to3d(Tflat)
    q_in = hist["P_in"][-1] if hist["P_in"] else 0.0
    q_b1 = hist["P_rad_band1"][-1] if hist["P_rad_band1"] else 0.0
    q_rad_all = hist["P_rad_all"][-1] if hist["P_rad_all"] else 0.0
    q_el = hist["P_electrode"][-1] if hist["P_electrode"] else 0.0
    # Steady state = input power balanced by ALL radiation bands + electrode
    # conduction.  Using band1 alone would leave ~25% of the input unbalanced
    # and report False forever, which is a metric bug, not physics.
    imbalance_all = abs(q_in - q_rad_all - q_el) / max(abs(q_in), 1e-30)
    capacity = materials.DENSITY_KG_M3 * h ** 3 * materials.cp(Tflat)
    dU_dt = float(np.dot(capacity, Tflat - Told) / step_dt)
    energy_residual = abs(q_in - q_rad_all - q_el - dU_dt) / max(abs(q_in), 1e-30)
    tail = hist["T_max"][-5:] if len(hist["T_max"]) >= 5 else hist["T_max"]
    tail_flat = (max(tail) - min(tail)) < 1.0 if tail else False
    return {
        "history": hist, "T": T3, "steps": step, "dt_s": dt,
        "t_start_s": float(t_start), "t_end_s": t,
        "t_cap_s": t_cap, "T_max_K": float(T3.max()),
        "T_max_C": float(T3.max()) - 273.15,
        "R_Ohm": float(es.resistance_Ohm) if es else float("nan"),
        "P_in_W": float(q_in), "P_rad_band1_W": float(q_b1),
        "P_rad_all_W": float(q_rad_all), "P_electrode_W": float(q_el),
        "energy_imbalance_all_bands": float(imbalance_all),
        "dU_dt_W": dU_dt, "energy_residual_with_storage": float(energy_residual),
        "temperature_peak_over_time_K": peak_T, "t_at_peak_s": t_peak,
        "inner_unconverged_steps": inner_unconverged_steps,
        "steady_reached": bool(t_cap is None and tail_flat and imbalance_all < 0.02),
        "h_c_W_m2K": float(h_c), "electrode_facets": n_fac,
        "linear_solver": linear_solver, "cg_fallbacks": cg_fallbacks,
        "note": HF_VERDICT,
    }
