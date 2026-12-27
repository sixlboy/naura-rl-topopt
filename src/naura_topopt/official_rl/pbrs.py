"""Bounded, versioned potential-based reward shaping (PBRS) for the 3-D SAC.

Task book §5.  This module IMPLEMENTS the corrections; it is not a demo.

What is corrected here
----------------------
1. The old signal pushed cold-state resistance toward an *unreachable*
   theoretical point (3.774 Ohm at 0.1 mm is planar-packing infeasible), so
   the agent chased an unbounded quantity.  :class:`PotentialShaper` uses a
   BOUNDED interval potential calibrated from REAL candidate data, with an
   explicit overshoot penalty: a structure whose P_in = U^2/R is too low can
   never score highest just because R is huge.
2. Strict Ng-Harada-Russell shaping  r' = r + gamma*Phi(s') - Phi(s), with
   ``gamma`` taken from the SAC config and Phi(terminal)=0 for a genuine
   ``terminated`` while a ``truncated`` (time-limit) state still bootstraps.
3. Phi depends ONLY on the complete current state (the ACCEPTED design's own
   physics features), never on the candidate that was rejected.  A repeated
   or rejected action leaves the state unchanged, hence Phi(s')=Phi(s) and
   the shaping term is exactly 0 -> no shaping can be harvested by no-ops,
   state disguise or skipped PDEs.
4. Missing physics labels are MASKED (contribute no term and are reported as
   invalid), never silently treated as a real 0.
5. Weights/bounds are frozen, normalised and version-hashed.  A run keeps ONE
   version for its whole life (no mid-run reward redefinition); curriculum
   availability changes enter through validity masks that are part of the
   state, so replay-buffer labels can never be mixed across versions.

INTEGRITY: Phi never uses an official 100 V temperature.  The heat term uses
only the 300 W diagnostic field (DIAGNOSTIC_NOT_OFFICIAL) and the transient
risk classifier (which never fabricates a steady-state temperature).  The
formal reward stays None.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import MASKED_UNVERIFIED

SOURCE_POTENTIAL = "PBRS_LEARNING_SIGNAL"
HEAT_BASIS = "DIAGNOSTIC_300W_NOT_OFFICIAL + 100V_TRANSIENT_RISK_CLASS"
R_BASIS = ("calibrated bounded interval on log10(R_SCREEN_ONLY); "
           "NOT the unreachable 3.774 Ohm 0-D point, NOT official")
GEOM_BASIS = "L0_GEOMETRY_REAL (accepted design only)"


@dataclass(frozen=True)
class PotentialConfig:
    """Frozen, versioned potential weights and calibrated bounds.

    All fields participate in ``version`` via a stable JSON hash, so a
    checkpoint can prove which reward definition produced its transitions.
    """

    gamma: float = 0.99                      # MUST equal SAC gamma
    w_R: float = 1.0
    w_H: float = 0.6
    w_G: float = 0.4
    #: "interval" gives zero potential inside the calibrated resistance band
    #: (legacy v1).  "ramp" gives a BOUNDED monotone potential from the
    #: reachable low end to a physics-derived feasible end.  The latter is
    #: required because all visited v2 resistances sit inside the v1 band and
    #: therefore receive no electrical progress signal at all.
    mode: str = "interval"
    # calibrated from real telemetry (log10 ohm), saturating interval
    logR_low: float = -4.5
    logR_high: float = -2.0
    # P_in = U^2/R below this (very large R => too cold) is penalised
    voltage_V: float = 100.0
    p_floor_W: float = 2.0e3                 # near the 0-D feasibility band
    p_ceil_W: float = 1.0e8                  # beyond observed, no extra credit
    # thermal diagnostic scale (Kelvin), from real 300 W samples
    uniformity_ref: float = 0.08            # T_std / T_mean
    # transient risk scale (seconds); later t_hit is mildly better, bounded
    t_hit_ref_s: float = 1.0e-3
    # cap on every single term so no lucky jump can dominate the buffer
    term_clip: float = 1.0
    reward_version: str = "uncalibrated"

    def frozen_payload(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("reward_version", None)
        # Backward compatibility: the legacy interval mode existed before the
        # field was named.  Omitting it keeps the historical v1 version hash
        # (v2 checkpoints must remain reproducible with the same reward id).
        if d.get("mode", "interval") == "interval":
            d.pop("mode", None)
        return d

    def with_version(self) -> "PotentialConfig":
        if self.mode not in ("interval", "ramp"):
            raise ValueError(f"unknown PBRS mode {self.mode!r}")
        payload = json.dumps(self.frozen_payload(), sort_keys=True)
        v = "pbrs-v1-" + hashlib.sha256(payload.encode()).hexdigest()[:10]
        return PotentialConfig(**{**asdict(self), "reward_version": v})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def assert_gamma(self, sac_gamma: float, tol: float = 1e-9) -> None:
        if abs(float(self.gamma) - float(sac_gamma)) > tol:
            raise ValueError(
                f"PBRS gamma={self.gamma} != SAC gamma={sac_gamma}: the shaping "
                "would change the optimal policy (task book §5.2)")


# ---------------------------------------------------------------------------
# feature extraction: ONLY from the accepted design's own measurements
# ---------------------------------------------------------------------------
def features_from_evaluation(evaluation: Any, *, diagnostic_thermal: dict | None,
                             transient: dict | None) -> dict[str, Any]:
    """Build the state feature vector for Phi(s) from a real evaluation.

    Every scalar carries a ``*_valid`` flag.  A masked physical quantity never
    becomes a real 0.  ``evaluation`` is the CURRENT accepted design's
    evaluation (``env._evaluation``), never a rejected candidate.
    """
    f: dict[str, Any] = {}
    ss = getattr(evaluation, "signals", {}) or {}

    def sig(key: str, name: str) -> tuple[float | None, bool]:
        s = ss.get(key)
        if s is not None and getattr(s, "usable", False):
            v = float(s.value)
            if math.isfinite(v):
                return v, True
        return None, False

    R, r_ok = sig("R_cold_screen_Ohm", "R")
    P, p_ok = sig("P_isothermal_screen_W", "P")
    f["R_Ohm"], f["R_valid"] = R, r_ok
    if not p_ok and r_ok and R and R > 0:
        P, p_ok = 100.0 ** 2 / R, True       # identity, same fidelity as R
    f["P_W"], f["P_valid"] = P, p_ok

    for key, name in (("tortuosity", "tortuosity"),
                      ("min_gap_cells", "min_gap_cells"),
                      ("min_conductor_width_cells", "min_width_cells"),
                      ("n_components", "n_components"),
                      ("volume_error_cells", "volume_error_cells"),
                      ("geodesic_path_cells", "geodesic_path_cells")):
        v, ok = sig(key, name)
        f[name], f[name + "_valid"] = v, ok

    hc = getattr(evaluation, "hard_constraints", {}) or {}
    n_viol = sum(1 for v in hc.values() if str(v) == "VIOLATED")
    f["hard_violations"] = float(n_viol)
    f["hard_valid"] = True                   # geometry gates are always real

    th = dict(diagnostic_thermal or {})
    if th.get("status") == "OK" and th.get("T_max_K") is not None:
        tmax, tmean, tstd = (float(th["T_max_K"]), float(th["T_mean_K"]),
                             float(th["T_std_K"]))
        f["T_diag_max_K"], f["T_diag_uniformity"] = tmax, tstd / max(tmean, 1.0)
        f["thermal_valid"] = True
    else:
        f["T_diag_max_K"] = f["T_diag_uniformity"] = None
        f["thermal_valid"] = False
    f["thermal_basis"] = HEAT_BASIS if f["thermal_valid"] else MASKED_UNVERIFIED

    tr = dict(transient or {})
    f["transient_state"] = str(tr.get("state", "NOT_RUN"))
    thit = tr.get("t_hit_s")
    f["t_hit_s"] = float(thit) if thit is not None and np.isfinite(float(thit)) else None
    f["transient_valid"] = tr.get("physics_valid", False) and f["t_hit_s"] is not None
    f["transient_censored"] = bool(tr.get("right_censored", False))
    f["solver_status"] = getattr(evaluation, "solver_status", None)
    f["geometry_hash"] = getattr(evaluation, "geometry_hash", None)
    return f


# ---------------------------------------------------------------------------
# the shaper
# ---------------------------------------------------------------------------
class PotentialShaper:
    """Stateless, bounded, versioned PBRS shaper."""

    def __init__(self, config: PotentialConfig):
        c = config.with_version()
        self.cfg = c

    # -- individual potentials -------------------------------------------
    def phi_R(self, f: dict[str, Any]) -> tuple[float, bool]:
        """Bounded electrical feasibility progress.

        * inside [logR_low, logR_high]: 0 (no infinite credit for chasing R);
        * below logR_low: linear, bounded ramp toward the interval;
        * above logR_high: linear penalty (overshoot);
        * additionally, if P_in = U^2/R < p_floor the structure is too cold
          to radiate in the feasible band and is penalised (saturating).
        """
        c = self.cfg
        if not f.get("R_valid"):
            return 0.0, False
        R = float(f["R_Ohm"])
        if not (np.isfinite(R) and R > 0):
            return 0.0, False
        x = math.log10(R)
        span = max(c.logR_high - c.logR_low, 1e-6)
        if c.mode == "ramp":
            # Bounded monotone progress toward the physics-derived feasibility
            # end.  This is still a POTENTIAL (r' = r + gamma Phi' - Phi),
            # never an unbounded dense reward: Phi is clipped to [-1, 1] by
            # term_clip and the upper endpoint is the theory feasibility band,
            # which the independent 3-D benchmark measured as reachable.
            phi = (x - c.logR_low) / span
        elif x < c.logR_low:
            phi = (x - c.logR_low) / span
        elif x > c.logR_high:
            phi = -(x - c.logR_high) / span
        else:
            phi = 0.0
        P = f.get("P_W")
        if f.get("P_valid") and P is not None and np.isfinite(P) and P > 0:
            if P < c.p_floor_W:
                phi -= math.log10(c.p_floor_W / P) / 3.0
        return float(np.clip(phi, -c.term_clip, c.term_clip)), True

    def phi_H(self, f: dict[str, Any]) -> tuple[float, bool]:
        """Bounded heat-risk potential from diagnostic fields ONLY.

        Lower 300 W hot-spot spread and later / right-censored 100 V transient
        hit time are mildly better.  A CONFIRMED_OVER_TEMPERATURE at 100 V is
        never turned into a 'safe' score; it simply removes the bonus.
        """
        c = self.cfg
        terms: list[float] = []
        if f.get("thermal_valid"):
            u = float(f["T_diag_uniformity"])
            terms.append(np.clip((c.uniformity_ref - u) / c.uniformity_ref,
                                 -1.0, 1.0))
        if f.get("transient_valid"):
            t = float(f["t_hit_s"])
            terms.append(np.clip(math.log10(max(t, 1e-9) / c.t_hit_ref_s) / 3.0,
                                 -1.0, 1.0))
        if not terms:
            return 0.0, False
        return float(np.clip(np.mean(terms), -c.term_clip, c.term_clip)), True

    def phi_G(self, f: dict[str, Any]) -> tuple[float, bool]:
        """Bounded geometry capability potential (accepted design only)."""
        c = self.cfg
        terms: list[float] = []
        if f.get("tortuosity_valid") and f.get("tortuosity") is not None:
            terms.append(np.clip(math.tanh(float(f["tortuosity"]) - 1.0), -1, 1))
        if f.get("n_components_valid") and f.get("n_components") is not None:
            terms.append(-np.clip(float(f["n_components"]) - 1.0, -1, 1))
        if f.get("min_width_cells_valid") and f.get("min_width_cells") is not None:
            terms.append(np.clip(math.tanh(float(f["min_width_cells"]) / 4.0), -1, 1))
        if f.get("hard_valid"):
            terms.append(-np.clip(float(f["hard_violations"]), -1, 1))
        if not terms:
            return 0.0, False
        return float(np.clip(np.mean(terms), -c.term_clip, c.term_clip)), True

    # -- total ------------------------------------------------------------
    def phi(self, f: dict[str, Any]) -> tuple[float, dict[str, float], dict[str, bool]]:
        """Return (Phi(s), per-term values, per-term validity)."""
        pR, vR = self.phi_R(f)
        pH, vH = self.phi_H(f)
        pG, vG = self.phi_G(f)
        c = self.cfg
        terms = {"R": pR, "H": pH, "G": pG}
        valid = {"R": vR, "H": vH, "G": vG}
        w = {"R": c.w_R, "H": c.w_H, "G": c.w_G}
        total = sum(w[k] * terms[k] for k in terms if valid[k])
        normal = sum(w[k] for k in terms if valid[k])
        if normal > 0:
            total /= normal                       # normalised: bounded in [-1, 1]
        return float(np.clip(total, -c.term_clip, c.term_clip)), terms, valid

    def shape(self, reward: float, f_s: dict[str, Any], f_s2: dict[str, Any],
              *, terminated: bool,
              state_changed: bool | None = None) -> dict[str, Any]:
        """Apply r' = r + gamma*Phi(s') - Phi(s).

        ``terminated=True`` is a genuine terminal transition: Phi(s')=0 by
        convention.  A truncated (time-limit) transition passes the real
        Phi(s') so bootstrapping stays correct.

        ``state_changed=False`` marks a REPEATED / REJECTED action (the
        accepted design did not move).  Textbook PBRS would still produce
        (gamma-1)*Phi(s) on that self-loop, which may be positive and can be
        harvested by looping no-ops.  The task book §5 explicitly forbids
        shaping gain from repeated actions, so for a no-op we DISCLOSEDLY set
        the shaping term to exactly 0.  This only removes a term; it never
        manufactures a positive one, and the raw signal already penalises
        invalid actions, so it is conservative with respect to policy choice.
        """
        c = self.cfg
        phi_s, terms_s, valid_s = self.phi(f_s)
        if terminated:
            phi_s2, terms_s2, valid_s2 = 0.0, {"R": 0.0, "H": 0.0, "G": 0.0}, {
                "R": True, "H": True, "G": True}
        else:
            phi_s2, terms_s2, valid_s2 = self.phi(f_s2)
        shaping = c.gamma * phi_s2 - phi_s
        no_op = (state_changed is False)
        if no_op:
            shaping = 0.0
        shaped = float(reward) + shaping
        return {
            "raw_reward": float(reward),
            "shaping": float(shaping),
            "shaped_reward": float(np.clip(shaped, -10.0, 10.0)),
            "phi_s": phi_s, "phi_s2": phi_s2,
            "phi_terms_s": terms_s, "phi_terms_s2": terms_s2,
            "phi_valid_s": valid_s, "phi_valid_s2": valid_s2,
            "reward_version": c.reward_version,
            "gamma": c.gamma,
            "terminated": bool(terminated),
            "state_changed": (None if state_changed is None
                              else bool(state_changed)),
            "no_op_shaping_suppressed": no_op,
            "basis": SOURCE_POTENTIAL,
        }


def shaping_only_discounted_sum(rewards: list[float],
                                phis: list[float], gamma: float,
                                *, terminal: bool = False) -> float:
    """Test helper: sum_t gamma^t [gamma Phi(s_{t+1}) - Phi(s_t)].

    ``phis`` has length len(rewards)+1: the potentials of s_0..s_T.  For a
    genuine terminal transition the caller supplies ``phis[-1] = 0``
    (Phi(terminal)=0); for a truncation the caller supplies the real Phi(s_T).
    The helper itself only telescopes the differences.  Sum =
    gamma^T*Phi(s_T) - Phi(s_0), which is endpoint-only.  The ``terminal``
    flag is accepted for call-site clarity but does not alter intermediate
    potentials.  Used by the endpoint theorem test.
    """
    total = 0.0
    n = len(rewards)
    if len(phis) < n + 1:
        raise ValueError(f"need {n + 1} potentials for {n} transitions, "
                         f"got {len(phis)}")
    for t, _r in enumerate(rewards):
        total += (gamma ** t) * (gamma * phis[t + 1] - phis[t])
    return float(total)


# ---------------------------------------------------------------------------
# calibration from REAL candidate telemetry
# ---------------------------------------------------------------------------
def calibrate_from_telemetry(paths: list[str | Path], *, gamma: float,
                             base: PotentialConfig | None = None) -> PotentialConfig:
    """Derive bounded R/P/thermal scales from measured candidate data.

    The result is frozen and versioned.  It is deliberately coarse: percentiles
    of the real measured distribution, not a fitted 'feasibility window',
    because the task forbids inventing a precise window that physics cannot
    support.
    """
    cfg = base or PotentialConfig()
    Rs: list[float] = []
    Ps: list[float] = []
    unifs: list[float] = []
    for p in paths:
        pp = Path(p)
        if not pp.exists():
            continue
        with pp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                sm = d.get("screen_meta") or {}
                if sm.get("rankable") and sm.get("R_Ohm"):
                    R = float(sm["R_Ohm"])
                    if R > 0 and np.isfinite(R):
                        Rs.append(R)
                        Ps.append(float(sm["P_W"]) if sm.get("P_W") else 100.0 ** 2 / R)
                th = d.get("thermal") or {}
                if th.get("status") == "OK" and th.get("T_mean_K"):
                    unifs.append(float(th.get("T_std_K", 0.0)) /
                                 max(float(th["T_mean_K"]), 1.0))
    def quantile(vals: list[float], q_: float, default: float) -> float:
        if not vals:
            return default
        a = sorted(vals)
        return float(a[min(len(a) - 1, int(q_ * len(a)))])

    logRs = [math.log10(r) for r in Rs if r > 0]
    logR_lo = quantile(logRs, 0.05, cfg.logR_low)
    logR_hi = quantile(logRs, 0.95, cfg.logR_high)
    if logR_hi - logR_lo < 0.5:                # too narrow -> widen honestly
        logR_hi, logR_lo = logR_hi + 0.25, logR_lo - 0.25
    p_floor = quantile([p for p in Ps if p > 0], 0.10, cfg.p_floor_W)
    p_ceil = quantile([p for p in Ps if p > 0], 0.99, cfg.p_ceil_W)
    unif_ref = quantile(unifs, 0.50, cfg.uniformity_ref) if unifs else cfg.uniformity_ref
    return PotentialConfig(
        gamma=float(gamma), w_R=cfg.w_R, w_H=cfg.w_H, w_G=cfg.w_G,
        logR_low=round(logR_lo, 6), logR_high=round(logR_hi, 6),
        voltage_V=cfg.voltage_V,
        p_floor_W=round(max(p_floor, 1.0), 3), p_ceil_W=round(max(p_ceil, p_floor * 2), 3),
        uniformity_ref=round(max(unif_ref, 1e-4), 6),
        t_hit_ref_s=cfg.t_hit_ref_s, term_clip=cfg.term_clip,
    ).with_version()


def save_calibration(config: PotentialConfig, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    return p


def load_calibration(path: str | Path) -> PotentialConfig:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return PotentialConfig(**d).with_version()
