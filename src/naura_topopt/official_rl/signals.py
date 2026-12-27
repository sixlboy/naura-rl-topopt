"""The full learning-signal catalogue (task 5 of the brief).

Every signal in the system is declared here with: physical origin,
reliability class, fidelity level, and whether it may supervise anything.
The catalogue is the single place a reader can answer "which physics is
actually trusted right now".

Three strict separations are enforced:

* 300 W DIAGNOSTIC vs 100 V OFFICIAL -- different source labels, never mixed.
* verified PDE quantities vs surrogate predictions -- predictions carry
  ``SOURCE_SURROGATE`` and are masked unless a verified label exists.
* RL learning signals vs official scoring inputs -- a learning signal may
  guide search, it may never decide official feasibility.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .contracts import (
    Signal, SignalSet, L0, L1, L2, L3, L4,
    SOURCE_OFFICIAL, SOURCE_DERIVED, SOURCE_PDE, SOURCE_DIAGNOSTIC,
    SOURCE_SCREEN, SOURCE_SURROGATE, SOURCE_RL, SOURCE_UNKNOWN,
    BLOCKED, MASKED_UNVERIFIED, MASKED_NO_LABEL, VALID,
)

# reliability classes
R_OFFICIAL = "OFFICIAL_VERIFIED"        # official statement itself
R_PDE = "REAL_PDE_VERIFIED"             # real solver, converged, physics vetted
R_PDE_SCREEN = "REAL_PDE_SCREEN_ONLY"   # real solver, isothermal/quick, ranking only
R_DIAGNOSTIC = "DIAGNOSTIC_300W"        # prescribed-power model, never official
R_SURROGATE = "SURROGATE_UNVERIFIED"    # network prediction, masked until labelled
R_MASKED = "MASKED_NO_TRUST"            # no number available


@dataclass(frozen=True)
class SignalDecl:
    key: str
    family: str            # geometry / electric / thermal / radiation / lifetime / training
    unit: str
    source: str
    fidelity: str
    reliability: str
    supervisable: bool     # may this supervise an auxiliary head?
    official_scoring_input: bool
    description: str
    missing_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _d(key, family, unit, source, fidelity, rel, sup, off, desc, miss=""):
    return SignalDecl(key, family, unit, source, fidelity, rel, sup, off,
                      desc, miss)


CATALOGUE: tuple[SignalDecl, ...] = (
    # ---- geometry (task 5.1) -------------------------------------------
    _d("volume_error_cells", "geometry", "cells", SOURCE_DERIVED, L0,
       R_OFFICIAL, True, False, "design-lattice integer equality error"),
    _d("n_components", "geometry", "count", SOURCE_DERIVED, L0,
       R_OFFICIAL, True, False, "6-neighbour connected components"),
    _d("tortuosity", "geometry", "-", SOURCE_DERIVED, L0,
       R_OFFICIAL, True, False, "electrode-to-electrode path tortuosity"),
    _d("min_conductor_width_cells", "geometry", "cells", SOURCE_DERIVED, L0,
       R_OFFICIAL, True, False, "thinnest conducting neck"),
    _d("min_gap_cells", "geometry", "cells", SOURCE_DERIVED, L0,
       R_OFFICIAL, True, False, "narrowest void gap between branches"),
    _d("min_xy_branches", "geometry", "count", SOURCE_DERIVED, L0,
       R_OFFICIAL, True, False, "parallel branch count (NOT a hard error; "
       "physics decides whether branches are harmful)"),
    _d("repair_fraction", "geometry", "-", SOURCE_RL, L0,
       R_MASKED, True, False, "action projection repair amount"),
    _d("novelty_hash", "geometry", "-", SOURCE_RL, L0,
       R_MASKED, False, False, "structure novelty vs visited hashes"),
    # ---- electric (task 5.2) -------------------------------------------
    _d("R_cold_screen_Ohm", "electric", "Ohm", SOURCE_SCREEN, L2,
       R_PDE_SCREEN, True, False,
       "isothermal cold resistance; guides search toward the 100 V "
       "feasible region, is NOT the official performance"),
    _d("power_imbalance", "electric", "fraction", SOURCE_PDE, L2,
       R_PDE, True, False, "P=VI vs Joule-integral closure"),
    _d("three_d_excess", "electric", "-", SOURCE_PDE, L2,
       R_PDE, True, False, "3-D current distribution excess vs 1-D"),
    _d("current_density_p95", "electric", "A/m2", SOURCE_PDE, L2,
       R_PDE_SCREEN, True, False, "current crowding descriptor"),
    _d("joule_hotspot_fraction", "electric", "-", SOURCE_PDE, L2,
       R_PDE_SCREEN, True, False, "fraction of cells above 90th-pct Joule density"),
    # ---- thermal (task 5.3) -------------------------------------------
    _d("T_steady_max_K", "thermal", "K", SOURCE_PDE, L3,
       R_PDE, True, True, "official 100 V steady-state peak temperature",
       "100 V operating point unresolved (V100_CIRCUIT); every converged "
       "solve so far is OVER_TEMPERATURE"),
    _d("T_transient_max_K", "thermal", "K", SOURCE_PDE, L3,
       R_PDE, True, True, "official 100 V transient peak",
       "transient not run until a steady state exists"),
    _d("T_diag_max_K", "thermal", "K", SOURCE_DIAGNOSTIC, L2,
       R_DIAGNOSTIC, True, False, "300 W prescribed-power diagnostic field"),
    _d("hotspot_volume_fraction", "thermal", "-", SOURCE_PDE, L3,
       R_PDE, True, False, "volume fraction above a temperature threshold"),
    _d("T_std_K", "thermal", "K", SOURCE_PDE, L3,
       R_PDE, True, True, "temperature standard deviation (uniformity)"),
    _d("safety_margin_K", "thermal", "K", SOURCE_PDE, L3,
       R_PDE, True, False, "T_limit - T_max"),
    # ---- radiation (task 5.4, gated) -----------------------------------
    _d("P_net_band1_W", "radiation", "W", SOURCE_PDE, L4,
       R_MASKED, True, True,
       "0-3 um net power crossing the circumscribing sphere",
       "surface sampling sensitivity ~11% (area model), self-occlusion "
       "validated only partially; never substitute total radiation"),
    _d("occlusion_loss_fraction", "radiation", "-", SOURCE_PDE, L4,
       R_MASKED, True, False, "self-occlusion loss", "same L4 gating"),
    _d("effective_area_m2", "radiation", "m2", SOURCE_PDE, L4,
       R_MASKED, True, False, "band-1 weighted exit area", "same L4 gating"),
    # ---- evaporation / lifetime (task 5.5, gated) ----------------------
    _d("evaporation_rate_kg_s", "lifetime", "kg/s", SOURCE_PDE, L4,
       R_MASKED, True, True, "total mass-loss rate",
       "EVAP_SIGN unresolved (1e30 magnitude swing)"),
    _d("lifetime_h", "lifetime", "h", SOURCE_PDE, L4,
       R_MASKED, True, True, "time to 20% characteristic-scale change",
       "LIFETIME_DEFINITION ambiguous; interval only, never a point value"),
    # ---- training feedback (task 5.6) ----------------------------------
    _d("pde_calls", "training", "count", SOURCE_RL, L0,
       R_MASKED, False, False, "real PDE invocations so far"),
    _d("n_invalid_actions", "training", "count", SOURCE_RL, L0,
       R_MASKED, False, False, "rejected / no-op actions"),
    _d("new_structure_rate", "training", "-", SOURCE_RL, L0,
       R_MASKED, False, False, "fraction of actions producing new hashes"),
    _d("surrogate_uncertainty", "training", "-", SOURCE_SURROGATE, L0,
       R_SURROGATE, False, False, "ensemble spread of predictions"),
)

CATALOGUE_INDEX: dict[str, SignalDecl] = {d.key: d for d in CATALOGUE}


def catalogue_by_family() -> dict[str, list[SignalDecl]]:
    out: dict[str, list[SignalDecl]] = {}
    for d in CATALOGUE:
        out.setdefault(d.family, []).append(d)
    return out


def reliability_summary() -> dict[str, Any]:
    fams = catalogue_by_family()
    rows = {}
    for fam, items in sorted(fams.items()):
        verified = [i.key for i in items if i.reliability in (R_OFFICIAL, R_PDE)]
        screen = [i.key for i in items if i.reliability == R_PDE_SCREEN]
        diag = [i.key for i in items if i.reliability == R_DIAGNOSTIC]
        masked = [i.key for i in items if i.reliability == R_MASKED]
        rows[fam] = {"verified": verified, "screen_only": screen,
                     "diagnostic_300W": diag, "masked": masked,
                     "n": len(items)}
    return {"n_signals": len(CATALOGUE), "families": rows,
            "note": ("masked signals exist as interfaces with explicit "
                     "no-data masks; they are never filled with invented "
                     "numbers")}


def collect(evaluation) -> SignalSet:
    """Extract the declared signals that an OfficialEvaluation actually
    computed, keeping their masks intact."""
    ss = SignalSet()
    for key, sig in evaluation.signals.signals.items():
        decl = CATALOGUE_INDEX.get(key)
        if decl is not None:
            ss.add(sig)
    for key, sig in evaluation.rl_learning_signals.items():
        if key in CATALOGUE_INDEX and key not in ss.signals:
            ss.add(sig)
    return ss
