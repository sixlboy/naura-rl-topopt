"""REAL, non-degenerate RL learning signals for the four training stages.

WHY THIS MODULE EXISTS
----------------------
The shipped ``reward.ConstrainedReward`` is a *formal-feasibility* reward:
while radiation/lifetime are UNVERIFIED, ``overall_feasibility`` is always
UNDETERMINED, so every legal step scores exactly 0 and every rejected step
scores -1.  That is a CONSTANT signal -> an SAC actor cannot learn anything
(the brief explicitly calls out "learning stagnation" and asks us to fix it).

This module supplies a SEPARATE, explicitly-labelled RL learning signal built
only from quantities that were really measured on real 3-D structures:

* L0 geometry gates (integer equal volume, single-component connectivity,
  electrode pads, minimum scale, tortuosity) -- REAL PDE-free geometry;
* L1 isothermal 0.5 mm electric PDE resistance -- REAL, but SCREEN_ONLY and
  usable ONLY when ``coarsen_guard`` says the coarse resistance is RANKABLE
  (a VETO means phantom contacts; that number is physically meaningless);
* 300 W prescribed-power electro-thermal PDE -- REAL and VERIFIED to have a
  steady state, but DIAGNOSTIC_NOT_OFFICIAL.  The official 100 V has NO steady
  state (OVER_TEMPERATURE), therefore its temperature is NEVER fabricated:
  ``official_T_max_K`` stays ``None`` everywhere.

INTEGRITY (AGENTS #55, #62, #68, #69, #70, #87):
* every component carries source/basis labels; nothing here is an official
  score, an official feasibility verdict, or a 100 V temperature;
* resistance is a MEANS, not the goal -> potential-based shaping toward the
  THEORETICAL feasibility window (phase9b: w=0.5 mm -> R~3.774 Ohm,
  P@100V~2650 W, T_eq~2583 C, marked NOT_SOLVED_AS_3D_FIELD), with a penalty
  for overshooting, so unbounded R growth cannot be reward-hacked;
* radiation / lifetime / temperature-uniformity-definition remain UNVERIFIED
  and are NEVER enabled as formal objectives in stage D.

Potential-based shaping (Ng, Harada & Russell 1999): r = gamma*Phi(s')-Phi(s)
does not change the optimal policy of the underlying task, it only densifies
the feedback.  All weights are recorded so every experiment is reproducible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

SOURCE_GEOMETRY = "L0_GEOMETRY_REAL"
SOURCE_SCREEN = "L1_SCREEN_ONLY_ISOTHERMAL_PDE"
SOURCE_DIAG = "DIAGNOSTIC_300W_NOT_OFFICIAL"
SOURCE_RL = "RL_LEARNING_SIGNAL"

#: theoretical necessary-condition design point from reports/phase9b_*.md
#: (0-D energy balance + measured folding/escape factors, NOT a solved 3-D
#: field, NOT an official feasibility verdict).  Used only as a shaping target.
THEORY_R_TARGET_OHM = 3.774
THEORY_BASIS = ("phase9b theoretical necessary-condition point "
                "(w=0.5 mm, L=1.178 m, R=3.774 Ohm, P@100V=2650 W, "
                "T_eq=2583 C); NOT_SOLVED_AS_3D_FIELD; NOT official feasible")

STAGES = ("A_geometry_capability", "B_electric_topology",
          "C_thermal_constraint", "D_multi_physics")


@dataclass
class StageWeights:
    validity: float = 1.0
    novelty: float = 0.6
    topology: float = 0.5
    screen_R: float = 0.0
    thermal: float = 0.0
    hard_constraint: float = 2.0
    physics_unusable: float = 0.4

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


STAGE_WEIGHTS: dict[str, StageWeights] = {
    "A_geometry_capability": StageWeights(validity=1.2, novelty=0.8,
                                          topology=0.9, screen_R=0.0,
                                          thermal=0.0),
    "B_electric_topology": StageWeights(validity=0.8, novelty=0.4,
                                        topology=0.4, screen_R=1.4,
                                        thermal=0.0),
    "C_thermal_constraint": StageWeights(validity=0.6, novelty=0.3,
                                         topology=0.3, screen_R=1.0,
                                         thermal=1.2),
    "D_multi_physics": StageWeights(validity=0.5, novelty=0.3,
                                    topology=0.3, screen_R=1.0,
                                    thermal=1.0),
}


@dataclass
class SignalPacket:
    step: int
    stage: str
    reward: float
    components: dict[str, float]
    basis: dict[str, str]
    formal_reward: None = None
    official_T_max_K: None = None
    notes: list[str] = None  # type: ignore[assignment]

    def to_dict(self) -> dict[str, Any]:
        return {"step": self.step, "stage": self.stage,
                "reward": round(self.reward, 6),
                "components": {k: round(v, 6) for k, v in
                               self.components.items()},
                "basis": dict(self.basis),
                "formal_reward": None, "official_T_max_K": None,
                "notes": list(self.notes or [])}


def _phi_resistance(R: float | None) -> float:
    """Shaping potential: 0 at the theoretical target, negative away from it.
    Overshooting (R far above target => P=U^2/R far below the radiative band)
    is penalised symmetrically, so reward hacking by unbounded R is impossible.
    """
    if R is None or not np.isfinite(R) or R <= 0:
        return -6.0
    d = abs(math.log10(R / THEORY_R_TARGET_OHM))
    d = min(d, 6.0)
    # mild extra penalty beyond the target discourages overshoot a bit more
    if R > THEORY_R_TARGET_OHM:
        d *= 1.15
    return -d


class TrainingSignal:
    """Stateful (previous-R / seen-hash) dense learning signal.

    Only real measurements enter.  ``info`` is the dict returned by
    ``OfficialRLEnv.step`` plus the extra keys the runner attaches.
    """

    def __init__(self, stage: str = "A_geometry_capability",
                 weights: StageWeights | None = None,
                 gamma: float = 0.99,
                 thermal_period: int = 20,
                 internal_shaping: bool = True):
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}")
        self.stage = stage
        self.weights = weights or STAGE_WEIGHTS[stage]
        self.gamma = float(gamma)
        self.thermal_period = int(thermal_period)
        # When the runner applies the bounded, versioned PBRS from pbrs.py we
        # switch OFF this module's own incremental R-difference shaping so the
        # two are never added together (double-counting the same potential).
        self.internal_shaping = bool(internal_shaping)
        self._prev_R: float | None = None
        self._seen: set[str] = set()
        self._prev_tortuosity: float | None = None

    def set_stage(self, stage: str, weights: StageWeights | None = None) -> None:
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}")
        self.stage = stage
        self.weights = weights or STAGE_WEIGHTS[stage]

    # ------------------------------------------------------------------
    def compute(self, *, step: int, info: dict[str, Any],
                hard_constraints: dict[str, str],
                geometry_signals: dict[str, float],
                screen_meta: dict[str, Any],
                diagnostic_thermal: dict[str, Any] | None = None,
                geometry_hash: str | None = None,
                engineering_costs: dict[str, float] | None = None,
                engineering_valid: dict[str, bool] | None = None) -> SignalPacket:
        w = self.weights
        comp: dict[str, float] = {}
        notes: list[str] = []
        basis = {
            "validity": SOURCE_GEOMETRY, "novelty": SOURCE_GEOMETRY,
            "topology": SOURCE_GEOMETRY, "hard_constraint": SOURCE_GEOMETRY,
            "screen_R": f"{SOURCE_SCREEN} / {THEORY_BASIS}",
            "thermal": SOURCE_DIAG,
            "engineering": SOURCE_GEOMETRY,
            "physics_unusable": SOURCE_SCREEN,
            "overall": SOURCE_RL,
        }

        status = str(info.get("action_status", "OK"))
        rankable = bool(screen_meta.get("rankable", False))
        R = screen_meta.get("R_Ohm")
        if R is not None and not np.isfinite(float(R)):
            R = None

        # 1. valid, geometry-changing actions -----------------------------
        if status == "OK":
            comp["validity"] = w.validity * 0.4
        elif status == "REPEAT":
            comp["validity"] = -w.validity * 0.6
            notes.append("repeated geometry: no new design")
        elif status in ("REJECTED", "NO_OP"):
            comp["validity"] = -w.validity * 1.0
            notes.append("illegal / no-op action")
        else:
            comp["validity"] = 0.0

        # 2. structural diversity ----------------------------------------
        if geometry_hash is not None and geometry_hash not in self._seen:
            self._seen.add(geometry_hash)
            comp["novelty"] = w.novelty * 0.5
        else:
            comp["novelty"] = 0.0

        # 3. topology modification capability (real geometry) -------------
        moved = float(info.get("cells_moved", 0) or 0)
        tort = float(geometry_signals.get("tortuosity", 1.0) or 1.0)
        dtort = (0.0 if self._prev_tortuosity is None
                 else float(np.clip(tort - self._prev_tortuosity, -1.0, 1.0)))
        self._prev_tortuosity = tort
        topo = float(np.tanh(moved / 2000.0)) + 0.8 * dtort
        comp["topology"] = w.topology * float(np.clip(topo, -1.0, 1.0)) * 0.5

        # 4. hard constraints (real, integer geometry gates) --------------
        viol = sum(1 for k, v in hard_constraints.items() if v == "VIOLATED")
        comp["hard_constraint"] = -w.hard_constraint * float(viol)

        # 5. electric topology: potential-based shaping toward feasibility --
        #    ONLY a RANKABLE coarse resistance may enter.  A VETO is not a
        #    number we may learn from (phantom contacts).
        if w.screen_R > 0.0:
            if rankable and R is not None:
                if self.internal_shaping:
                    # LEGACY (Model A only): potential difference toward the
                    # 3.774 Ohm theoretical point.  Kept frozen so the 20k
                    # historical baseline stays reproducible.
                    phi_now = _phi_resistance(float(R))
                    phi_prev = (_phi_resistance(self._prev_R)
                                if self._prev_R is not None else phi_now)
                    shaped = self.gamma * phi_now - phi_prev
                    comp["screen_R"] = w.screen_R * float(
                        np.clip(shaped, -0.8, 0.8))
                else:
                    # CORRECTED (Model B/C): the legacy _phi_resistance target
                    # 3.774 Ohm is UNREACHABLE at 0.1 mm; every achievable R
                    # (~0.005-0.009 Ohm) is far below it, so keeping it as a
                    # dense base reward still monotonically rewards raising R
                    # -- the exact direction task §3 abolishes.  PBRS now owns
                    # the ONLY electrical potential: a bounded, calibrated
                    # interval (pbrs.phi_R).  Zero this component so there is
                    # one resistance signal, not two conflicting ones.
                    comp["screen_R"] = 0.0
                self._prev_R = float(R)
            else:
                comp["screen_R"] = 0.0
                comp["physics_unusable"] = -w.physics_unusable * 0.5
                notes.append(
                    f"coarse electric label unusable "
                    f"({screen_meta.get('status')}); no electric learning "
                    "signal this step (phantom contacts / open circuit)")

        # 6. thermal constraint: REAL 300 W diagnostic PDE only ------------
        #    Never a 100 V temperature.  No steady state -> no number.
        if w.thermal > 0.0 and diagnostic_thermal is not None:
            if diagnostic_thermal.get("status") == "OK":
                tmax = float(diagnostic_thermal["T_max_K"])
                tmean = float(diagnostic_thermal["T_mean_K"])
                tstd = float(diagnostic_thermal["T_std_K"])
                uniformity = tstd / max(tmean, 1.0)
                # reward lower hot-spot spread (better uniformity)
                comp["thermal"] = w.thermal * float(
                    np.clip(0.02 - uniformity, -0.1, 0.1)) * 5.0
                notes.append(
                    "thermal feedback = DIAGNOSTIC 300 W prescribed-power "
                    "steady field (NOT the official 100 V operating point)")
            else:
                comp["thermal"] = 0.0
                notes.append("diagnostic thermal solve had no steady state; "
                             "no temperature number is invented")
        if w.thermal > 0.0:
            notes.append("official 100 V temperature = None (no steady state)")

        # 7. engineering constraints (v11) ---------------------------------
        #    The formal ConstrainedReward packet is not the reward used by the
        #    SAC actor when a TrainingSignal is attached, so the engineering
        #    violations must ALSO enter this dense learning signal.  Only
        #    explicitly valid components are charged; unmeasured thermal-tier
        #    indicators stay masked and never become an invented penalty.
        if engineering_costs is not None:
            from .reward import RewardConfig
            weights = RewardConfig().w_engineering
            eng_cost = 0.0
            measured = []
            for key, weight in weights.items():
                valid_key = bool((engineering_valid or {}).get(key, False))
                if valid_key and key in engineering_costs:
                    v = float(engineering_costs[key])
                    if np.isfinite(v):
                        eng_cost += float(weight) * max(0.0, v)
                        measured.append(key)
            # Bound the penalty so an engineering violation can never be
            # traded away by a performance bonus, but also cannot dominate
            # the whole RL update through a single noisy proxy.
            comp["engineering"] = -2.0 * float(np.clip(eng_cost, 0.0, 1.0))
            if measured:
                notes.append("engineering penalty from " +
                             ",".join(measured) +
                             " (valid components only)")
            else:
                notes.append("no valid engineering component measured")

        reward = float(np.clip(sum(comp.values()), -3.0, 3.0))
        return SignalPacket(step=int(step), stage=self.stage, reward=reward,
                            components=comp, basis=basis,
                            formal_reward=None, official_T_max_K=None,
                            notes=notes)


def stage_manifest() -> dict[str, Any]:
    return {
        "stages": list(STAGES),
        "weights": {k: v.to_dict() for k, v in STAGE_WEIGHTS.items()},
        "theory_R_target_Ohm": THEORY_R_TARGET_OHM,
        "theory_basis": THEORY_BASIS,
        "official_target_enabled": False,
        "official_target_reason": (
            "radiation BLOCKED_RADIATION_GEOMETRY, lifetime "
            "EVAP_SIGN_UNRESOLVED / LIFETIME_DEFINITION_AMBIGUOUS, official "
            "100 V has no steady state; formal reward stays None"),
        "shaping": "Ng et al. 1999 potential-based, bounded, overshoot-penalised",
    }
