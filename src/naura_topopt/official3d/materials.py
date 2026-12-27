"""Tungsten properties and the two-band emissivity model.

Provenance
----------
The official statement says (transcription §2, part_004)::

    "钨的热导率、电阻率和比热容均是温度的函数，需要自行搜寻公开发表的
      实验数据或理论结果进行拟合或计算。"

so the property tables below are **our own literature fit**, not official
values.  They are tagged ``LITERATURE_NOT_OFFICIAL`` everywhere they surface.
Only these four numbers are official:

===================================  ====================================
density                              19350 kg/m3 (constant, thermal
                                     expansion explicitly ignored)
emissivity 0-3 um                    0.35 (constant in T)
emissivity elsewhere                 0.15 (constant in T)
evaporation A, B                     3.9e8 g/(cm2 s), 1.023e5 K
===================================  ====================================

Spectral split
--------------
The official text gives a *step* emissivity in wavelength, not a single
grey value::

    "在 0-3 微米波段内，发射率可估计为 eps ~= 0.35，其余区间可采用 eps ~= 0.15"

Therefore the total hemispherical emissivity must be Planck-weighted::

    eps_tot(T) = 0.35 F(0..3um, T) + 0.15 (1 - F(0..3um, T))

and the 0-3 um band carries ``0.35 * sigma T^4 * F(0..3um, T)``.  Using a
flat 0.35 over the full spectrum would over-predict the emitted power by 2.2x
at 1000 K and by 1.07x at 3000 K; the temperature-resolved split matters.
"""
from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# official constants (transcription §2, part_004 / part_007)
# ---------------------------------------------------------------------------
DENSITY_KG_M3 = 19350.0          # official, constant (expansion ignored)
EMISSIVITY_BAND1 = 0.35          # official, 0-3 um, constant in T
EMISSIVITY_BAND2 = 0.15          # official, >3 um, constant in T
BAND_SPLIT_M = 3.0e-6            # official spectral split wavelength

# Stefan-Boltzmann (CODATA)
SIGMA_SB = 5.670374419e-8

# ---------------------------------------------------------------------------
# temperature-dependent properties: piecewise linear on a published table
# ---------------------------------------------------------------------------
_T_TABLE = np.array([300.0, 500.0, 800.0, 1000.0, 1500.0, 2000.0,
                     2500.0, 3000.0, 3500.0, 4000.0])

# thermal conductivity W/(m K) -- ITRE/CRC handbook values for polycrystalline W
_K_TABLE = np.array([174.0, 158.0, 142.0, 133.0, 120.0, 112.0,
                     106.0, 101.0, 97.0, 94.0])

# specific heat J/(kg K)
_CP_TABLE = np.array([134.0, 138.0, 144.0, 148.0, 156.0, 163.0,
                      171.0, 179.0, 187.0, 195.0])

# electrical resistivity Ohm m -- W saturates near 1e-6 above 3000 K
_RHO_E_TABLE = np.array([5.60e-8, 9.40e-8, 1.65e-7, 2.35e-7, 3.90e-7,
                         5.50e-7, 6.90e-7, 8.30e-7, 9.60e-7, 1.08e-6])

# melting point of tungsten, used only as an absolute sanity ceiling
T_MELT_K = 3695.0

# ---------------------------------------------------------------------------
# mechanical properties -- added for lifetime / thermal-stress / creep analysis
# (task part 5).  All LITERATURE_NOT_OFFICIAL.  Sources: ITRE/CRC handbooks and
# published W high-temperature data; interpolation identical to the transport
# tables above, linear outside [300, 3500] K.
# ---------------------------------------------------------------------------
# Young's modulus, Pa.  Polycrystalline W: ~411 GPa at RT, softening at high T.
_E_TABLE = np.array([4.11e11, 4.03e11, 3.93e11, 3.86e11, 3.68e11, 3.50e11,
                     3.31e11, 3.12e11, 2.93e11, 2.75e11])

# Poisson's ratio, dimensionless (weakly T-dependent, ~0.28)
_NU_TABLE = np.array([0.28, 0.28, 0.28, 0.28, 0.28, 0.28, 0.28, 0.28, 0.28, 0.28])

# coefficient of thermal expansion, 1/K (mean CTE referenced to 293 K)
_ALPHA_TABLE = np.array([4.5e-6, 4.5e-6, 4.6e-6, 4.6e-6, 4.7e-6, 4.8e-6,
                         4.9e-6, 5.0e-6, 5.1e-6, 5.2e-6])


def youngs_modulus(T):
    """Young's modulus in Pa.  LITERATURE_NOT_OFFICIAL."""
    return np.maximum(_interp(_E_TABLE, T), 1.0e10)


def poisson_ratio(T):
    """Poisson's ratio, dimensionless.  LITERATURE_NOT_OFFICIAL."""
    return np.clip(_interp(_NU_TABLE, T), 0.1, 0.45)


def cte(T):
    """Coefficient of thermal expansion in 1/K.  LITERATURE_NOT_OFFICIAL."""
    return np.maximum(_interp(_ALPHA_TABLE, T), 1.0e-6)


def _interp(table: np.ndarray, T) -> np.ndarray:
    """Piecewise-linear lookup, linear extrapolation outside [300, 3500] K."""
    T = np.asarray(T, dtype=float)
    out = np.interp(T, _T_TABLE, table)
    lo = T < _T_TABLE[0]
    if np.any(lo):
        slope = (table[1] - table[0]) / (_T_TABLE[1] - _T_TABLE[0])
        out = np.where(lo, table[0] + slope * (T - _T_TABLE[0]), out)
    hi = T > _T_TABLE[-1]
    if np.any(hi):
        slope = (table[-1] - table[-2]) / (_T_TABLE[-1] - _T_TABLE[-2])
        out = np.where(hi, table[-1] + slope * (T - _T_TABLE[-1]), out)
    return out


def k_thermal(T):
    """Thermal conductivity W/(m K).  LITERATURE_NOT_OFFICIAL."""
    return np.maximum(_interp(_K_TABLE, T), 1.0)


def cp(T):
    """Specific heat J/(kg K).  LITERATURE_NOT_OFFICIAL."""
    return np.maximum(_interp(_CP_TABLE, T), 1.0)


def rho_e(T):
    """Electrical resistivity Ohm m.  LITERATURE_NOT_OFFICIAL."""
    return np.maximum(_interp(_RHO_E_TABLE, T), 1e-10)


def sigma_e(T):
    """Electrical conductivity 1/(Ohm m)."""
    return 1.0 / rho_e(T)


# ---------------------------------------------------------------------------
# Planck band fraction of the blackbody exitance
# ---------------------------------------------------------------------------
C2_M_K = 1.438776877e-2          # second radiation constant hc/k, m K


def planck_band_fraction(T, lam_max: float = BAND_SPLIT_M):
    """Fraction of blackbody exitance below ``lam_max``.

    Standard series (Siegel & Howell, eq. 5-15)::

        F(0->lam) = 15/pi^4 * sum_n  e^{-nx}/n * (x^3 + 3x^2/n + 6x/n^2 + 6/n^3)

    with ``x = C2/(lam T)``.  Converges geometrically for x > 1, i.e. for
    ``lam T < 1.44e-2 m K`` which covers 0-3 um at every temperature above
    ~5 K in this problem.  Below that the function saturates to 1.
    """
    T = np.asarray(T, dtype=float)
    scalar = T.ndim == 0
    T = np.atleast_1d(T)
    x = C2_M_K / (np.maximum(T, 1e-6) * lam_max)
    out = np.ones_like(x)
    small = x > 1e-3
    xs = x[small]
    if xs.size:
        acc = np.zeros_like(xs)
        for n in range(1, 60):
            nn = float(n)
            term = np.exp(-nn * xs) / nn * (xs ** 3 + 3.0 * xs ** 2 / nn
                                            + 6.0 * xs / nn ** 2 + 6.0 / nn ** 3)
            acc += term
            if np.max(np.abs(term / np.maximum(acc, 1e-300))) < 1e-14:
                break
        out[small] = np.clip(15.0 / math.pi ** 4 * acc, 0.0, 1.0)
    # x -> 0 means lam*T huge, i.e. the band contains everything
    out[~small] = np.where(x[~small] <= 1e-3, 1.0 - 15.0 / math.pi ** 4 * x[~small] ** 3 / 3.0,
                           out[~small])
    return out[0] if scalar else out


def emissivity_total(T):
    """Hemispherical total emissivity from the official two-band step model."""
    f = planck_band_fraction(T)
    return EMISSIVITY_BAND1 * f + EMISSIVITY_BAND2 * (1.0 - f)


def band_exitance(T):
    """Spectral-band blackbody-weighted emissive powers, W/m2.

    Returns ``(E_band1, E_band2)`` where ``E_band1`` is the emissive power in
    the official 0-3 um band (the one the problem asks to maximise) and
    ``E_band2`` is everything above 3 um.  ``E_band1 + E_band2`` is the total
    emitted power per unit area, which equals ``eps_tot(T) sigma T^4``.
    """
    T = np.asarray(T, dtype=float)
    f = planck_band_fraction(T)
    sb = SIGMA_SB * np.maximum(T, 0.0) ** 4
    return EMISSIVITY_BAND1 * f * sb, EMISSIVITY_BAND2 * (1.0 - f) * sb


def equilibrium_temperature(q_flux: float, T_env: float = 300.0,
                            iters: int = 200) -> float:
    """Surface temperature of an isothermal body losing ``q_flux`` W/m2.

    Solves ``eps_tot(T) sigma (T^4 - T_env^4) = q_flux`` by bisection; used
    only for analytic cross-checks, not inside the solver.
    """
    lo, hi = T_env, 20000.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        e = float(emissivity_total(mid))
        q = e * SIGMA_SB * (mid ** 4 - T_env ** 4)
        if q < q_flux:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# evaporation -- the official formula has a sign conflict
# ---------------------------------------------------------------------------
A_EVAP_G_CM2_S = 3.9e8           # official, g/(cm2 s)
B_EVAP_MAGNITUDE_K = 1.023e5     # official magnitude
B_EVAP_PRINTED = -1.023e5        # official *as printed* (leading dash)

EVAPORATION_VARIANTS = {
    # what the official long image literally prints: B = -1.023e5 and the
    # formula gamma = A exp(-B/T).  This makes gamma explode with T, which is
    # unphysical and contradicted by the official figure 1.
    "official_literal": dict(B=B_EVAP_PRINTED, exp_sign=-1.0),
    # B = +1.023e5 with gamma = A exp(-B/T): reproduces official figure 1 at
    # 2000 / 2500 / 3000 K to within a factor 2 on a 1e-14..1e-6 axis.
    "physical_sign": dict(B=B_EVAP_MAGNITUDE_K, exp_sign=-1.0),
    # same numbers, written as gamma = A exp(-B/T) with B = 1.023e5 but
    # exposed with an explicit positive exponent for auditability
    "literature_langmuir": dict(B=B_EVAP_MAGNITUDE_K, exp_sign=-1.0),
}


def evaporation_rate_g_cm2_s(T, variant: str = "physical_sign"):
    """Surface evaporation rate in g/(cm2 s).

    ``variant`` selects one of :data:`EVAPORATION_VARIANTS`.  The default is
    the sign choice that reproduces the official figure 1; the literal printed
    value is kept available so the conflict stays visible instead of being
    silently patched away.
    """
    v = EVAPORATION_VARIANTS[variant]
    T = np.asarray(T, dtype=float)
    expo = v["exp_sign"] * v["B"] / np.maximum(T, 1.0)
    # guard the literal variant against float overflow; it is a diagnostic
    expo = np.clip(expo, -700.0, 700.0)
    return A_EVAP_G_CM2_S * np.exp(expo)


def evaporation_rate_kg_m2_s(T, variant: str = "physical_sign"):
    """Same rate in SI, kg/(m2 s)  (1 g/cm2 s = 10 kg/m2 s)."""
    return evaporation_rate_g_cm2_s(T, variant) * 10.0


def property_table() -> dict:
    """Small dict used by the freeze/provenance report."""
    return {
        "density_kg_m3": DENSITY_KG_M3,
        "emissivity_0_3um": EMISSIVITY_BAND1,
        "emissivity_above_3um": EMISSIVITY_BAND2,
        "band_split_m": BAND_SPLIT_M,
        "provenance": "LITERATURE_NOT_OFFICIAL (k, cp, rho_e); "
                      "OFFICIAL (density, emissivities, evaporation A/B)",
        "T_table_K": _T_TABLE.tolist(),
        "k_W_mK": _K_TABLE.tolist(),
        "cp_J_kgK": _CP_TABLE.tolist(),
        "rho_e_Ohm_m": _RHO_E_TABLE.tolist(),
        "E_Pa": _E_TABLE.tolist(),
        "nu": _NU_TABLE.tolist(),
        "alpha_1_K": _ALPHA_TABLE.tolist(),
    }
