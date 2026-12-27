"""One reusable REAL 100 V measurement for v6.

Every number produced here comes from the same coupled chain the official
re-check uses (electric -> Joule -> thermal -> sigma(T) -> radiosity):
no surrogate, no prescribed power, no interpolated temperature.

The module exists because v6 needs the SAME measurement in three places --
the radiation dataset, the direction predictor's labels and the training
runner's verified feedback -- and three private copies would be three chances
to measure different things.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..official3d import coupled as CP
from ..official3d import electric as EL
from ..official3d import materials as MT
from ..official3d import multires3d as MR
from ..official3d import radiation as RA
from ..official3d import thermal as TH

#: default settings == the v5/v6 official re-check
DEF = {"k": 2, "n_rays": 4, "far_field": 4, "n_outer": 10, "tol_K": 0.5,
       "rad_seed": 0}


def _radiation(coarse, n_rays: int, far_field: int, seed: int):
    try:
        rad = RA.RadiationModel(coarse, n_rays=n_rays, seed=seed)
        return rad, "dense"
    except ValueError:
        rad = RA.RadiationModel(coarse, n_rays=n_rays, seed=seed,
                                far_field_cells=far_field)
        return rad, f"sparse_far_field_{far_field}"


def measure_100v(grid, spec, *, k: int | None = None,
                 n_rays: int | None = None, far_field: int | None = None,
                 n_outer: int | None = None, tol_K: float | None = None,
                 rad_seed: int | None = None,
                 keep_fields: bool = False,
                 label: str = "V6_MEASURE") -> dict[str, Any]:
    """Real 100 V operating point + radiation metrics.  Never fabricates a T."""
    p = dict(DEF)
    p.update({kk: vv for kk, vv in
              dict(k=k, n_rays=n_rays, far_field=far_field, n_outer=n_outer,
                   tol_K=tol_K, rad_seed=rad_seed).items() if vv is not None})
    phs = spec.spec if hasattr(spec, "spec") else spec
    t0 = time.perf_counter()
    coarse, guard = MR.coarsen_guard(grid, int(p["k"]), spec=phs,
                                     gap_diagnostics=False)
    rad, rad_mode = _radiation(coarse, int(p["n_rays"]), int(p["far_field"]),
                               int(p["rad_seed"]))
    T = np.full(coarse.shape, phs.T_env_K)
    es = ts = sol = None
    it = 0
    try:
        for it in range(1, int(p["n_outer"]) + 1):
            es = EL.solve_electric(coarse, phs.voltage_V, T=T)
            ts = TH.solve_steady(coarse, es.q_volumetric(coarse), rad,
                                 T_env=phs.T_env_K, T_init=T,
                                 tol_K=float(p["tol_K"]), max_iter=40,
                                 T_abort_K=8000.0, q_unit=EL.W_PER_M3)
            sol = rad.solve(ts.T, phs.T_env_K, with_reference=True)
            if ts.status != "OK":
                break
            dT = float(np.max(np.abs(ts.T - T)))
            T = ts.T
            if dT < float(p["tol_K"]):
                break
    except ValueError as exc:                     # open circuit
        return {"status": "OPEN_CIRCUIT", "error": str(exc)[:200],
                "feasible": False, "seconds": time.perf_counter() - t0,
                "settings": p, "label": label}

    A = rad.facets.areas
    Tf = sol.T_facet_K
    f1 = MT.planck_band_fraction(Tf)
    ref1 = MT.EMISSIVITY_BAND1 * (
        MT.SIGMA_SB * np.maximum(Tf, 0.0) ** 4 * f1
        - MT.SIGMA_SB * phs.T_env_K ** 4 * float(MT.planck_band_fraction(phs.T_env_K))) * A
    X = float(ref1.sum())
    P1 = float(sol.P_net_band1_W)
    lam = float((X - P1) / max(X, 1e-30))
    w = A / max(float(A.sum()), 1e-30)
    T_eff = float((w * Tf ** 4).sum()) ** 0.25

    m = np.asarray(coarse.mask, bool)
    Tm = ts.T[m]
    nz = coarse.shape[2]
    zgrid = np.indices(coarse.shape)[2]
    n_el = max(2, int(0.02 * nz))

    # design-lattice validity (the official integer volume + connectivity)
    dm = np.asarray(grid.mask, bool)
    n_target = int(MR.design_grid(phs).n_cells)
    checks = {
        "steady_converged": str(ts.status) == "OK",
        "T_below_official_limit": bool(ts.T_max_K < phs.T_limit_K),
        "equal_volume_design_lattice": bool(int(dm.sum()) == n_target),
        "single_connectivity": bool(int(coarse.component_sizes().size) == 1),
        "coarse_guard_rankable": bool(
            guard.get("rankable_by_coarse_resistance", False)),
    }
    rec = {
        "status": str(ts.status),
        "label": label,
        "settings": p,
        "radiation_model": rad_mode,
        "n_outer_used": int(it),
        "R_Ohm": float(es.resistance_Ohm),
        "P_in_W": float(es.power_W),
        "current_A": float(es.current_A),
        "T_max_K": float(ts.T_max_K),
        "T_mean_K": float(Tm.mean()),
        "T_std_K": float(Tm.std()),
        "T_eff_K": T_eff,
        "T_facet_mean_K": float((w * Tf).sum()),
        "safety_margin_K": float(phs.T_limit_K - ts.T_max_K),
        "area_m2": float(A.sum()),
        "area_cm2": float(A.sum() * 1e4),
        "n_facets": int(rad.n_facets),
        "P_band1_W": P1,
        "P_band2_W": float(sol.P_net_band2_W),
        "P_ref_band1_unoccluded_W": X,
        "occlusion_loss_W": float(X - P1),
        "occlusion_fraction": lam,
        "eps_eff_band1": float(sol.eps_eff_band1),
        "eta_band1": float(P1 / max(es.power_W, 1e-30)),
        "mean_view_to_env": float(np.mean(rad.vf.F_env)),
        "joule_frac_bottom_2pct": float(
            es.q_joule[m & (zgrid < n_el)].sum()
            / max(es.q_joule[m].sum(), 1e-30)),
        "joule_frac_top_2pct": float(
            es.q_joule[m & (zgrid >= nz - n_el)].sum()
            / max(es.q_joule[m].sum(), 1e-30)),
        "checks": checks,
        "feasible": bool(all(checks.values())),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    if keep_fields:
        rec["_T"] = ts.T
        rec["_q"] = es.q_joule
        rec["_coarse"] = coarse
        rec["_sol"] = sol
    return rec


__all__ = ["measure_100v", "DEF"]
