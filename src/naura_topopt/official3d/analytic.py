"""Analytic physics models and scale priors (task part 2).

Implements the closed-form relations the problem asks us to derive *before* any
3-D computation or RL training, so that the design search starts from a
physically sane region instead of a blind sweep:

* equal-section conductor        (2.1)
* equal-volume round wire        (2.2)
* lumped thermal balance         (2.3)  ->  d_star, L_star, R_star, Pin_star
* single-helix centreline        (2.4)
* helix envelope capacity        (2.5)
* variable-section conductor     (2.6)

Everything here is a **search prior**, never a claim that a real 3-D structure
is already feasible.  The governing equations match the frozen official problem
(D5xH15 billet, 100 V, pure W, T_limit) via :mod:`spec`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np

from . import materials
from .spec import OfficialSpec


# ---------------------------------------------------------------------------
# 2.1 equal-section conductor
# ---------------------------------------------------------------------------
def equal_section_resistance(rho_e, L, V0):
    """R = rho_e * L^2 / V0  (equal section, isothermal, no parallel shortcut)."""
    return rho_e * L * L / V0


def equal_section_power(U, R):
    return U * U / R


# ---------------------------------------------------------------------------
# 2.2 equal-volume round wire
# ---------------------------------------------------------------------------
@dataclass
class RoundWire:
    d: float          # wire diameter, m
    L: float          # length, m
    S: float          # surface area, m^2
    R: float          # resistance, Ohm
    Pin: float        # input power at U, W
    U: float
    V0: float
    rho_e: float

    def asdict(self):
        return asdict(self)


def round_wire(d, rho_e, V0, U):
    """Equal-volume round wire of diameter ``d``."""
    Ac = math.pi * d * d / 4.0
    L = 4.0 * V0 / (math.pi * d * d)
    S = math.pi * d * L
    R = 16.0 * rho_e * V0 / (math.pi ** 2 * d ** 4)
    Pin = U * U / R if R > 0 else float("inf")
    return RoundWire(d=d, L=L, S=S, R=R, Pin=Pin, U=U, V0=V0, rho_e=rho_e)


# ---------------------------------------------------------------------------
# 2.3 lumped thermal balance and design scale
# ---------------------------------------------------------------------------
def _radiative_capacity(T, S, T_env, eta_esc, eps_eff):
    """P_out = eta_esc * eps_eff * sigma * S * (T^4 - T_env^4)."""
    return eta_esc * eps_eff * materials.SIGMA_SB * S * (T ** 4 - T_env ** 4)


def design_diameter(T, rho_e, V0, U, T_env, eta_esc, eps_eff):
    """d_star from lumped balance U^2/R = eta eps sigma S (T^4-T_env^4)."""
    num = 64.0 * rho_e * V0 * V0 * eta_esc * eps_eff * materials.SIGMA_SB * (T ** 4 - T_env ** 4)
    den = math.pi ** 2 * U * U
    return (num / den) ** (1.0 / 5.0)


def design_quantities(T, rho_e, V0, U, T_env=300.0, eta_esc=1.0, eps_eff=0.35):
    """d_star, L_star, R_star, Pin_star, S_star for one working temperature."""
    d = design_diameter(T, rho_e, V0, U, T_env, eta_esc, eps_eff)
    w = round_wire(d, rho_e, V0, U)
    return {
        "T_K": T,
        "rho_e_Ohm_m": rho_e,
        "d_star_m": d,
        "L_star_m": w.L,
        "R_star_Ohm": w.R,
        "Pin_star_W": w.Pin,
        "S_star_m2": w.S,
        "P_rad_balance_W": _radiative_capacity(T, w.S, T_env, eta_esc, eps_eff),
    }


def design_scan(spec: OfficialSpec, T_list=None, eta_esc_list=(0.5, 0.7, 1.0),
                eps_eff=0.35, T_env=300.0):
    """Sweep working temperature and escape factor -> scale prior table.

    ``rho_e`` is evaluated at the *working* temperature (self-consistent), which
    is the honest coupling: a hotter wire is more resistive.
    """
    V0 = spec.volume_m3
    U = spec.voltage_V
    if T_list is None:
        T_list = np.linspace(1800.0, 3200.0, 15)
    rows = []
    for T in T_list:
        rho = float(materials.rho_e(T))
        for eta in eta_esc_list:
            r = design_quantities(T, rho, V0, U, T_env=T_env, eta_esc=eta, eps_eff=eps_eff)
            r["eta_esc"] = eta
            r["eps_eff"] = eps_eff
            rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# 2.4 single helix
# ---------------------------------------------------------------------------
@dataclass
class Helix:
    r: float          # helix radius (centreline), m
    p: float          # pitch, m
    N: float          # number of turns
    d: float          # wire diameter, m
    L: float          # centreline length, m
    H: float          # total height, m
    V: float          # swept volume, m^3
    g_min: float      # minimum adjacent-turn gap, m

    def asdict(self):
        return asdict(self)


def helix_centerline_length(r, p, N):
    """L = N * sqrt((2 pi r)^2 + p^2)."""
    return N * math.sqrt((2 * math.pi * r) ** 2 + p ** 2)


def helix(r, p, N, d):
    """Single-helix swept volume (ignores end leads)."""
    L = helix_centerline_length(r, p, N)
    H = N * p
    V = math.pi * d * d * L / 4.0
    g_min = p - d
    return Helix(r=r, p=p, N=N, d=d, L=L, H=H, V=V, g_min=g_min)


# ---------------------------------------------------------------------------
# 2.5 helix envelope capacity
# ---------------------------------------------------------------------------
def helix_max_volume(d, D_envelope, H_available, g_required):
    """Ideal single-layer helix max swept volume inside the envelope.

    p >= d + g_required ; r <= (D - d)/2 ; N <= floor(H/p).
    """
    if D_envelope - d <= 0:
        return {"V_max_m3": 0.0, "feasible": False, "reason": "wire wider than envelope"}
    p_min = d + g_required
    r_max = (D_envelope - d) / 2.0
    N_max = math.floor(H_available / p_min) if p_min > 0 else 0.0
    if N_max <= 0:
        return {"V_max_m3": 0.0, "feasible": False, "reason": "no full turn fits"}
    L = helix_centerline_length(r_max, p_min, N_max)
    V = math.pi * d * d * L / 4.0
    return {
        "V_max_m3": V, "feasible": True, "p_min_m": p_min, "r_max_m": r_max,
        "N_max": N_max, "L_max_m": L, "g_min_m": g_required,
    }


def helix_capacity_scan(spec, d_list=None, g_required=0.2e-3,
                        D_envelope=None, H_available=None):
    """For a sweep of wire diameters, check whether the billet volume fits."""
    D = D_envelope if D_envelope is not None else spec.envelope_diameter_m
    H = H_available if H_available is not None else spec.height_m
    V0 = spec.volume_m3
    if d_list is None:
        d_list = np.linspace(0.1e-3, 1.0e-3, 37)
    rows = []
    for d in d_list:
        cap = helix_max_volume(d, D, H, g_required)
        rows.append({"d_m": d, **cap, "V0_m3": V0,
                     "V0_fits": bool(cap["feasible"] and cap["V_max_m3"] >= V0)})
    return rows


# ---------------------------------------------------------------------------
# 2.6 variable-section conductor (Cauchy-Schwarz bound)
# ---------------------------------------------------------------------------
def variable_section_resistance_bound(rho_e, L, V0):
    """R >= rho_e * L^2 / V0, equality iff uniform section (Cauchy-Schwarz)."""
    return rho_e * L * L / V0


def run_all(spec: OfficialSpec) -> dict:
    """Bundle every analytic prior into one dict for the report."""
    V0 = spec.volume_m3
    U = spec.voltage_V
    out = {"V0_m3": V0, "V0_mm3": V0 * 1e9, "U_V": U,
           "T_limit_K": spec.T_limit_K}

    # reference round-wire sizes at a few working temperatures
    ref = {}
    for T in (2000.0, 2500.0, 3000.0):
        rho = float(materials.rho_e(T))
        dq = design_quantities(T, rho, V0, U)
        ref[str(int(T))] = dq
    out["reference_round_wire"] = ref

    # helix capacity
    out["helix_capacity"] = helix_capacity_scan(spec)

    return out


def _main():
    spec = OfficialSpec()
    res = run_all(spec)
    print(f"V0 = {res['V0_mm3']:.4f} mm3, U = {res['U_V']} V, T_limit = {res['T_limit_K']} K")
    print("\n-- reference round wire --")
    for T, d in res["reference_round_wire"].items():
        print(f"  T={T}K: d={d['d_star_m']*1e3:.3f} mm, L={d['L_star_m']*1e3:.1f} mm, "
              f"R={d['R_star_Ohm']:.4f} Ohm, Pin={d['Pin_star_W']:.1f} W")
    print("\n-- helix capacity (first rows) --")
    for row in res["helix_capacity"][:5]:
        print(f"  d={row['d_m']*1e3:.2f} mm: V_max={row['V_max_m3']*1e9:.1f} mm3, "
              f"fits={row['V0_fits']}")


if __name__ == "__main__":
    _main()
