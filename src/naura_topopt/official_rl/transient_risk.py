"""Credible 100 V transient over-temperature risk signal (task book §4).

The official 100 V operating point has NO steady state on these tungsten
structures (PROJECT_STATUS: infeasible by ~3e4x).  A finite-time solve that
never reaches 3273.15 K is RIGHT_CENSORED -- it is NOT a steady-state PASS.
This module implements the four strictly separated states the task requires:

    CONFIRMED_OVER_TEMPERATURE   t_hit found by a REAL transient integration
    RIGHT_CENSORED               finite horizon ended, 3273.15 K not reached
    SOLVE_FAILED                 numerical solve failed / non-finite
    STEADY_FEASIBLE              real steady solve converged below the limit
                                 (never observed for 100 V on the billet; kept
                                  as the honest fourth bucket)

The first-hit time is
    t_hit = inf{ t : T_max(t) >= 3273.15 K }
and comes from the real backward-Euler integrator in official3d.thermal with
T_cap_K = the frozen official limit.  Nothing here converts a 300 W diagnostic
temperature into a 100 V temperature, and "later over-temperature" is NEVER
presented as engineering acceptance.

INTEGRITY: no official voltage / limit / material property is modified; no
fabricated steady-state temperature is ever emitted.  The returned object is a
learning FEATURE with an explicit physics-fidelity tag, never a formal reward.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..official3d import electric as EL
from ..official3d import thermal as TH
from ..official3d import spec as SPEC
from ..official3d.radiation import RadiationModel
from ..official3d.voxel import VoxelGrid
from .contracts import L3, SOURCE_PDE

CONFIRMED_OVER_TEMPERATURE = "CONFIRMED_OVER_TEMPERATURE"
RIGHT_CENSORED = "RIGHT_CENSORED"
SOLVE_FAILED = "SOLVE_FAILED"
STADY_FEASIBLE = "STEADY_FEASIBLE"
STATES = (CONFIRMED_OVER_TEMPERATURE, RIGHT_CENSORED, SOLVE_FAILED,
          STADY_FEASIBLE)

RISK_BASIS = ("REAL_100V_TRANSIENT_BACKWARD_EULER; "
              "T_cap=official 3273.15 K; finite horizon -> RIGHT_CENSORED")


@dataclass
class TransientRisk:
    state: str
    t_hit_s: float | None              # None for censored / failed / feasible
    right_censored: bool
    T_max_K: float | None              # peak reached in the integrated window
    t_end_s: float                     # horizon actually integrated
    steps: int
    physics_valid: bool                # a real, converged integration was used
    source: str
    fidelity: str
    voltage_V: float
    T_limit_K: float
    basis: str
    seconds: float
    note: str
    #: continuous, bounded PHYSICAL features for auxiliary learning only.
    #: The full T(x) field is deliberately NOT stored in every transition;
    #: only verified scalar summaries travel with the sample.
    dTdt_max_K_per_s: float | None = None
    T_std_last_K: float | None = None
    q_in_W: float | None = None
    q_out_W: float | None = None
    energy_imbalance: float | None = None
    dt_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def risk_level(self) -> float | None:
        """Bounded [0,1] risk proxy for auxiliary learning ONLY.

        1.0 for a confirmed hit (never 'safe'), smaller for longer censored
        horizons.  This is NOT a pass/fail and NOT the official score.
        """
        if self.state == CONFIRMED_OVER_TEMPERATURE:
            return 1.0
        if self.state == RIGHT_CENSORED and self.t_end_s > 0:
            return float(np.clip(1.0 / (1.0 + self.t_end_s), 0.0, 1.0))
        return None


def assess_transient_risk(grid: VoxelGrid, spec: SPEC.OfficialSpec,
                          *, voltage: float | None = None,
                          t_end_s: float = 1.0e-2,
                          dt_s: float = 1.0e-5,
                          n_rays: int = 16,
                          label: str = "SAC_100V_TRANSIENT_RISK"
                          ) -> TransientRisk:
    """Integrate the REAL 100 V electro-thermal transient and classify it.

    Parameters
    ----------
    t_end_s, dt_s
        The official billet reaches 3273 K in ~1.9e-4 s (adiabatic lower
        bound).  A short horizon with a fine step resolves the hit without
        paying for a long transient.  A candidate that does NOT hit within
        ``t_end_s`` is RIGHT_CENSORED, never 'safe'.
    """
    t0 = time.perf_counter()
    U = float(spec.voltage_V if voltage is None else voltage)
    Tlim = float(spec.T_limit_K)
    rad = RadiationModel(grid, n_rays=n_rays)
    try:
        es = EL.solve_electric(grid, U)
        q_vol = es.q_volumetric(grid)
        res = TH.solve_transient(
            grid, q_vol, rad, T_env=float(spec.T_env_K),
            t_end=float(t_end_s), dt=float(dt_s), T_init=float(spec.T_env_K),
            T_cap_K=Tlim, max_steps=int(math.ceil(t_end_s / dt_s)) + 4,
            inner_max=4, q_unit=EL.W_PER_M3)
        hist = res.get("history", {})
        t_cap = res.get("t_cap_s")
        t_end = float(res.get("t_end_s", 0.0))
        tmax = float(res.get("T_max_K", float("nan")))
        # Continuous risk features from the REAL backward-Euler trajectory.
        # dt_refinement must be checked before these are used as labels
        # (scripts/audit_continuous_thermal_signal.py); a rate derived from a
        # single coarse step is not a verified physical derivative.
        tmax_hist = [float(v) for v in (hist.get("T_max") or [])
                     if np.isfinite(float(v))]
        rate = (max((tmax_hist[i] - tmax_hist[i - 1]) / float(dt_s)
                    for i in range(1, len(tmax_hist)))
                if len(tmax_hist) > 1 else None)
        Tfield = res.get("T")
        tstd = (float(np.std(np.asarray(Tfield, dtype=float)[grid.mask]))
                if Tfield is not None else None)
        qin = float(hist["q_in"][-1]) if hist.get("q_in") else None
        qout = float(hist["q_out"][-1]) if hist.get("q_out") else None
        if not (np.isfinite(tmax) and np.isfinite(t_end)):
            state, t_hit, valid = SOLVE_FAILED, None, False
            Tmax_out = None
        elif t_cap is not None and np.isfinite(float(t_cap)):
            state, t_hit, valid = CONFIRMED_OVER_TEMPERATURE, float(t_cap), True
            Tmax_out = tmax
        elif res.get("steady_reached") and tmax < Tlim:
            # Honest fourth bucket.  Cannot occur at 100 V today, but if a
            # future design ever converges below the limit it lands here,
            # never silently merged into the censored bucket.
            state, t_hit, valid = STADY_FEASIBLE, None, True
            Tmax_out = tmax
        else:
            state, t_hit, valid = RIGHT_CENSORED, None, True
            Tmax_out = tmax
        note = {
            CONFIRMED_OVER_TEMPERATURE:
                f"T_max crossed the official {Tlim:.2f} K at t_hit={t_hit:.3e} s",
            RIGHT_CENSORED:
                f"no hit within {t_end:.3e} s; RIGHT-CENSORED, NOT a steady-state PASS",
            STADY_FEASIBLE:
                "real steady solve converged below the official limit",
            SOLVE_FAILED:
                "non-finite or failed transient integration; no temperature claimed",
        }[state]
        return TransientRisk(
            state=state, t_hit_s=t_hit,
            right_censored=(state == RIGHT_CENSORED), T_max_K=Tmax_out,
            t_end_s=t_end, steps=int(res.get("steps", 0)),
            physics_valid=valid, source=SOURCE_PDE, fidelity=L3,
            voltage_V=U, T_limit_K=Tlim, basis=RISK_BASIS,
            seconds=round(time.perf_counter() - t0, 4), note=note,
            dTdt_max_K_per_s=(float(rate) if rate is not None else None),
            T_std_last_K=tstd, q_in_W=qin, q_out_W=qout,
            energy_imbalance=float(res.get("energy_imbalance"))
            if res.get("energy_imbalance") is not None else None,
            dt_s=float(dt_s))
    except Exception as exc:  # noqa: BLE001 -- failure is a data state
        return TransientRisk(
            state=SOLVE_FAILED, t_hit_s=None, right_censored=False,
            T_max_K=None, t_end_s=0.0, steps=0, physics_valid=False,
            source=SOURCE_PDE, fidelity=L3, voltage_V=U, T_limit_K=Tlim,
            basis=RISK_BASIS, seconds=round(time.perf_counter() - t0, 4),
            note=f"{type(exc).__name__}: {str(exc)[:160]}")
