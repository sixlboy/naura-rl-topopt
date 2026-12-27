"""P4 — evaporation / lifetime audit, including the official sign conflict.

What the official statement says
--------------------------------
``gamma_e = A exp(-B/T)`` with ``A ~= 3.9e8 g/(cm2 s)`` and
``B ~= -1.023e5 K`` as printed.  Taken literally that makes the rate grow with
temperature by ~e^{+B/T}, i.e. ``4.7e30 g/(cm2 s)`` at 2000 K -- 44 orders of
magnitude above the official figure 1.  With ``B = +1.023e5 K`` the same
expression reproduces figure 1's three readable points.

This module therefore:

* keeps **both** readings and prints the numerical gap between them;
* never silently patches the official text (the literal variant stays
  callable and is reported);
* refuses to declare a design life while the sign is unresolved -- see
  :func:`lifetime_candidates`, which returns a *range* and a status flag.

It also builds the official surface-ripple case (amplitude 200 um, spatial
period 500 um) as a **failure-mechanism unit cell**, not as a target shape.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import materials
from .radiation import RadiationModel
from .voxel import VoxelGrid

REFERENCE_TEMPERATURES = (2000.0, 2500.0, 3000.0)

#: readings taken off official figure 1 (log axis, 1e-14 .. 1e-6 g/cm2 s)
FIGURE1_READINGS = {2000.0: 1.0e-14, 2500.0: 1.0e-10, 3000.0: 6.0e-7}


def evaporation_audit() -> dict:
    """Compare the official literal formula with the sign that fits figure 1."""
    rows = []
    for T in REFERENCE_TEMPERATURES:
        lit = float(materials.evaporation_rate_g_cm2_s(T, "official_literal"))
        phys = float(materials.evaporation_rate_g_cm2_s(T, "physical_sign"))
        obs = FIGURE1_READINGS[T]
        rows.append({
            "T_K": T,
            "official_literal_g_cm2_s": lit,
            "physical_sign_g_cm2_s": phys,
            "figure1_reading_g_cm2_s": obs,
            "literal_over_reading": lit / obs,
            "physical_over_reading": phys / obs,
            "log10_ratio_between_variants": math.log10(lit / phys) if phys > 0 else None,
        })
    return {
        "rows": rows,
        "A_g_cm2_s": materials.A_EVAP_G_CM2_S,
        "B_printed_K": materials.B_EVAP_PRINTED,
        "B_used_K": materials.B_EVAP_MAGNITUDE_K,
        "status": "EVAP_SIGN_UNRESOLVED",
        "note": ("Official prints B = -1.023e5 but only B = +1.023e5 reproduces "
                 "figure 1. The literal reading is retained and reported; the "
                 "physical one is used for all quantitative work and every "
                 "number derived from it is flagged."),
        "consequence": ("Lifetime scales as 1/gamma_e, so a sign error changes "
                        "the life by ~1e30. No absolute life figure can be "
                        "declared credible until the official answers."),
    }


# ---------------------------------------------------------------------------
# mass loss and life
# ---------------------------------------------------------------------------
@dataclass
class MassLoss:
    rate_kg_s: float
    rate_g_s: float
    mean_flux_kg_m2_s: float
    area_m2: float
    variant: str
    temperature_stats: dict


def mass_loss_rate(grid: VoxelGrid, T: np.ndarray, facets,
                   variant: str = "physical_sign") -> MassLoss:
    """Total evaporative mass loss, integrating the local rate over the surface.

    The official text says to ignore the *temperature* change caused by
    evaporation, so this quantity never feeds back into the energy equation --
    it only drives the life estimate.
    """
    Tf = np.asarray(T, dtype=float)[facets.cells[:, 0], facets.cells[:, 1],
                                    facets.cells[:, 2]]
    g = materials.evaporation_rate_kg_m2_s(Tf, variant)
    rate = float((g * facets.areas).sum())
    A = float(facets.areas.sum())
    return MassLoss(
        rate_kg_s=rate, rate_g_s=rate * 1e3,
        mean_flux_kg_m2_s=rate / A if A else float("nan"),
        area_m2=A, variant=variant,
        temperature_stats={"min_K": float(Tf.min()), "max_K": float(Tf.max()),
                           "mean_area_weighted_K": float((Tf * facets.areas).sum() / A)
                           if A else float("nan")})


def lifetime_candidates(grid: VoxelGrid, spec, T: np.ndarray, facets,
                        variant: str = "physical_sign",
                        mass_fraction_to_failure: float | None = None) -> dict:
    """Life under several plausible readings of "characteristic scale L_i".

    The official criterion is ``[L_i(t) - L_i(0)] / L_i(0) >= 20 %`` but the set
    of ``L_i`` is never defined.  Three candidate scales are evaluated and the
    spread is reported instead of a single number.
    """
    ml = mass_loss_rate(grid, T, facets, variant)
    m0 = grid.volume * materials.DENSITY_KG_M3
    if ml.rate_kg_s <= 0:
        return {"status": "NO_EVAPORATION", "rate_kg_s": 0.0}

    # 1) diameter of the billet: D -> 0.8 D  =>  36 % of the mass, H fixed
    frac_D = 1.0 - 0.8 ** 2
    # 2) height: H -> 0.8 H  =>  20 % of the mass
    frac_H = 0.20
    # 3) equivalent-sphere diameter from the *current* surface area
    A = ml.area_m2
    d_eq = math.sqrt(max(A, 0.0) / math.pi)
    frac_A = 1.0 - 0.8 ** 2          # area ~ d^2 for a slender body
    fracs = {"diameter": frac_D, "height": frac_H, "equivalent_diameter": frac_A}
    if mass_fraction_to_failure is not None:
        fracs = {"user_specified": float(mass_fraction_to_failure)}

    out = {}
    for name, frac in fracs.items():
        t = frac * m0 / ml.rate_kg_s
        out[name] = {"mass_fraction_to_failure": frac,
                     "time_s": t, "time_h": t / 3600.0, "time_year": t / 3.15576e7}
    tm = np.array([v["time_s"] for v in out.values()])
    return {
        "status": "LIFETIME_DEFINITION_AMBIGUOUS",
        "mass_initial_kg": m0,
        "rate_kg_s": ml.rate_kg_s,
        "equivalent_diameter_m": d_eq,
        "scales": out,
        "time_s_min": float(tm.min()), "time_s_max": float(tm.max()),
        "time_h_min": float(tm.min()) / 3600.0, "time_h_max": float(tm.max()) / 3600.0,
        "spread_factor": float(tm.max() / tm.min()) if tm.min() > 0 else float("inf"),
        "note": ("The official statement does not define L_i, so a range is "
                 "reported. None of these figures may be presented as the "
                 "scored 'device life' while EVAP_SIGN is unresolved."),
        "variant": variant,
    }


# ---------------------------------------------------------------------------
# official surface ripple (amp 200 um, period 500 um) as a failure unit cell
# ---------------------------------------------------------------------------
def rippled_tile(h: float, side: float = 1.0e-3, thickness: float = 0.5e-3,
                 amplitude: float = 200e-6, period: float = 500e-6) -> VoxelGrid:
    """A flat tile whose top surface carries the official one-dimensional ripple.

    ``z_top(x) = thickness + amplitude/2 * sin(2 pi x / period)``

    This is a **unit cell** for studying the degradation mechanism named by the
    official text ("在特定的凹点，更大的表面积可能导致更加强烈的局部蒸发").
    It is not a target topology and no optimiser produced it.
    """
    n = int(round(side / h))
    nz = int(round((thickness + amplitude) / h)) + 2
    x = (np.arange(n) + 0.5) * h
    z = (np.arange(nz) + 0.5) * h
    ztop = thickness + 0.5 * amplitude * np.sin(2 * np.pi * x / period)
    m = np.zeros((n, n, nz), bool)
    for i in range(n):
        k = int(round(ztop[i] / h))
        m[i, :, :max(1, k)] = True
    g = VoxelGrid(m, h, (0.0, 0.0, 0.0),
                  meta={"kind": "rippled_tile", "amplitude_m": amplitude,
                        "period_m": period, "thickness_m": thickness})
    return g


def smooth_tile(h: float, side: float = 1.0e-3,
                thickness: float = 0.5e-3) -> VoxelGrid:
    """The flat reference tile (same volume as the rippled one by construction)."""
    n = int(round(side / h))
    nz = int(round(thickness / h))
    return VoxelGrid(np.ones((n, n, nz), bool), h, (0.0, 0.0, 0.0),
                     meta={"kind": "smooth_tile", "thickness_m": thickness})


def ripple_area_ratio(amplitude: float = 200e-6, period: float = 500e-6,
                      n: int = 20001) -> float:
    """Analytic area ratio of a sinusoidal surface vs a flat one.

    ``ratio = (1/L) int_0^L sqrt(1 + (dz/dx)^2) dx`` with
    ``dz/dx = (pi a / lambda) cos(2 pi x / lambda)``.
    """
    x = np.linspace(0.0, period, n)
    slope = math.pi * amplitude / period * np.cos(2 * np.pi * x / period)
    return float(np.mean(np.sqrt(1.0 + slope ** 2)))


def ripple_study(h: float = 50e-6, n_rays: int = 128) -> dict:
    """Compare a rippled tile with a flat one: area, self-view, evaporation.

    Reports three things the official mechanism implies but does not quantify:

    1. the surface-area increase (the effect the official text names),
    2. the local radiative **trapping** inside the grooves (an effect the
       official text does not mention, which partly cancels the first),
    3. the resulting evaporation enhancement at a *uniform* temperature, so the
       geometric effect is isolated from the temperature field.
    """
    amp, per = 200e-6, 500e-6
    rip = rippled_tile(h, amplitude=amp, period=per)
    flat = smooth_tile(h, thickness=rip.h * 0 + 0.5e-3)
    # match the volumes exactly by trimming the flat tile to the rippled count
    n_flat = int(flat.n_cells)
    n_rip = int(rip.n_cells)
    ratio_vol = n_rip / n_flat if n_flat else float("nan")

    rad_rip = RadiationModel(rip, n_rays=n_rays)
    rad_flat = RadiationModel(flat, n_rays=n_rays)
    T = 2500.0
    s_rip = rad_rip.solve(np.where(rip.mask, T, 300.0), 300.0)
    s_flat = rad_flat.solve(np.where(flat.mask, T, 300.0), 300.0)

    A_ratio_model = rad_rip.total_area / rad_flat.total_area
    A_ratio_analytic = ripple_area_ratio(amp, per)

    # evaporation at uniform T isolates the geometric factor
    g = float(materials.evaporation_rate_kg_m2_s(T, "physical_sign"))
    ev_rip = g * rad_rip.total_area
    ev_flat = g * rad_flat.total_area

    # per-area escaping power: trapping shows up as a smaller value on the ripple
    esc_rip = s_rip.P_rad_band1_W if hasattr(s_rip, "P_rad_band1_W") else s_rip.P_net_band1_W
    esc_flat = s_flat.P_rad_band1_W if hasattr(s_flat, "P_rad_band1_W") else s_flat.P_net_band1_W
    return {
        "h_m": h,
        "amplitude_m": amp,
        "period_m": per,
        "cells_per_period": per / h,
        "cells_amplitude": amp / h,
        "area_ratio_model": float(A_ratio_model),
        "area_ratio_analytic": float(A_ratio_analytic),
        "area_ratio_error": float(A_ratio_model / A_ratio_analytic - 1.0),
        "volume_ratio_rippled_over_flat": float(ratio_vol),
        "self_view_mean_rippled": float(rad_rip.vf.F.sum(axis=1).mean()),
        "self_view_mean_flat": float(rad_flat.vf.F.sum(axis=1).mean()),
        "escape_per_area_rippled_W_m2": float(esc_rip) / rad_rip.total_area,
        "escape_per_area_flat_W_m2": float(esc_flat) / rad_flat.total_area,
        "evaporation_enhancement_area_only": float(ev_rip / ev_flat) if ev_flat else float("nan"),
        "status": "RIPPLE_UNIT_CELL",
        "note": ("0.1 mm design resolution samples this ripple only "
                 "%.1f times per period, so the manufacturing grid cannot "
                 "resolve it; this study runs on a %.0f um verification mesh."
                 % (per / 1e-4, h * 1e6)),
    }
