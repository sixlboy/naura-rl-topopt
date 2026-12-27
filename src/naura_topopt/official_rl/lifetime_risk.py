"""Frozen-field screening of local fractional recession in the RL loop."""
from __future__ import annotations

import math

import numpy as np

from ..official3d import materials
from .contracts import L3, MASKED_NO_LABEL, MASKED_UNVERIFIED, SOURCE_DERIVED, Signal

BASIS = "100V_STEADY_LOCAL_RECESSION_SCREEN_V1"
OFFICIAL_STATUS = ("EVAP_SIGN_UNRESOLVED", "LIFETIME_DEFINITION_AMBIGUOUS",
                   "UNDEFINED_BASELINE")


def _endpoints(mask, axis):
    """First and last occupied indices of the run containing each cell."""
    indices = np.arange(mask.shape[axis]).reshape(
        tuple(mask.shape[axis] if i == axis else 1 for i in range(3)))
    low = np.maximum.accumulate(np.where(mask, -1, indices), axis=axis) + 1
    high_void = np.where(mask, mask.shape[axis], indices)
    high = np.flip(np.minimum.accumulate(np.flip(high_void, axis=axis), axis=axis), axis=axis) - 1
    return low, high


def _log_recession_speed(temperature, variant):
    params = materials.EVAPORATION_VARIANTS[variant]
    scale = 10.0 * materials.A_EVAP_G_CM2_S / materials.DENSITY_KG_M3
    return math.log(scale) + params["exp_sign"] * params["B"] / temperature


def _peak_chord_rates(grid, temperature, facets):
    """Max of (speed at either exposed end)/chord width, in log space."""
    cells = facets.cells
    temperatures = temperature[tuple(cells.T)]
    variants = ("physical_sign", "official_literal")
    speeds = tuple(_log_recession_speed(temperatures, variant) for variant in variants)
    peaks = [-math.inf, -math.inf]
    hotspot = None
    for axis in range(3):
        pick = facets.axis == axis
        if not pick.any():
            continue
        sites = cells[pick]
        low, high = _endpoints(grid.mask, axis)
        lo, hi = low[tuple(sites.T)], high[tuple(sites.T)]
        width = (hi - lo + 1) * grid.h
        left, right = sites.copy(), sites.copy()
        left[:, axis], right[:, axis] = lo, hi
        for index, speed in enumerate(speeds):
            side = np.full((2,) + grid.shape, -np.inf)
            side[((facets.sign[pick] > 0).astype(int),) + tuple(sites.T)] = speed[pick]
            rate = np.logaddexp(side[0][tuple(left.T)], side[1][tuple(right.T)]) - np.log(width)
            winner = int(np.argmax(rate))
            if rate[winner] > peaks[index]:
                peaks[index] = float(rate[winner])
                if index == 0:
                    hotspot = {"axis": axis, "low_cell": left[winner].tolist(),
                               "high_cell": right[winner].tolist(),
                               "width_m": float(width[winner])}
    return peaks, hotspot


def measure_lifetime_risk(grid, temperature, facets, *, ref_temperature_K,
                          ref_width_m, cost_budget, mesh_hash, physics_hash,
                          unmeasured_reason=None):
    """Pack an L3 engineering cost and preserve both evaporation readings."""
    provenance = dict(source=SOURCE_DERIVED, fidelity=L3, mesh_hash=mesh_hash,
                      physics_hash=physics_hash)
    packet = {"basis": BASIS, "official_lifetime_h": Signal.masked(
        "lifetime_h", "h", status=MASKED_UNVERIFIED,
        reason=" / ".join(OFFICIAL_STATUS), **provenance).to_dict(),
        "official_lifetime_ratio": None, "screen_pass": None}
    if unmeasured_reason is None:
        T = np.asarray(temperature, dtype=float)
        if T.shape != grid.shape or not len(facets):
            unmeasured_reason = "Temperature grid mismatch or no free surface"
        elif not np.all(np.isfinite(T[grid.mask]) & (T[grid.mask] > 0)):
            unmeasured_reason = "Non-finite or nonpositive solid temperature"
    if unmeasured_reason is not None:
        packet["cost"] = Signal.masked("local_recession_cost", "1", status=MASKED_NO_LABEL,
                                       reason=unmeasured_reason, **provenance).to_dict()
        return packet

    peaks, hotspot = _peak_chord_rates(grid, T, facets)
    ref_log = math.log(2.0 / ref_width_m) + _log_recession_speed(ref_temperature_K, "physical_sign")
    scaled = float(np.logaddexp(0.0, peaks[0] - ref_log))
    cost = scaled / (1.0 + scaled)
    packet.update({"reference_temperature_K": ref_temperature_K,
                   "reference_width_m": ref_width_m,
                   "cost_budget": cost_budget, "screen_pass": cost <= cost_budget,
                   "solve_grid_m": grid.h, "limiting_chord": hotspot,
                   "cost": Signal.real("local_recession_cost", cost, "1", converged=True,
                       note="Uses Figure 1 sign; frozen-field engineering screen", **provenance).to_dict(),
                   "log10_fractional_loss_rate_by_variant": {
                       variant: Signal.real("log10_fractional_loss_rate", peak / math.log(10.0),
                           "log10(s^-1)", converged=True, note=variant, **provenance).to_dict()
                       for variant, peak in zip(("physical_sign", "official_literal"), peaks)
                   }})
    return packet
