"""Phase-8 operating-condition family for model v4.

A condition is a **complete physical load case**:

    sources_W  = absolute electrical power in die slot 1, 2, 3  [W]
    sink_left_h, sink_right_h = equivalent heat-transfer coefficient of each
                                liquid-cooled end wall  [W/(m^2*K)], 0 = OFF

Three families exist, and the separation between them is enforced in code
(``check_families``), because phase-8 task 3 forbids mixing them:

``source_position``  total power is CONSTANT (1.5 W); only its spatial
                     distribution changes.  Any performance difference is a
                     *layout* effect.
``total_power``      distribution is CONSTANT (equal thirds); only the total
                     changes.  Any performance difference is a *scale* effect
                     and must not be reported as a layout effect.
``sink_switch``      load is CONSTANT (equal thirds, 1.5 W); only the cooling
                     boundary changes.

Everything is DEMO / NOT OFFICIAL.  Power levels and cooling coefficients are
plausible power-module values, not official requirements.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from ..config import ConditionSpec, Phase8Config, RunConfig
from ..geometry.demo_2d_v4 import slot_areas_m2

FAMILY_SOURCE = "source_position"
FAMILY_POWER = "total_power"
FAMILY_SINK = "sink_switch"
FAMILY_REF = "reference"


@dataclass(frozen=True)
class Condition:
    """One operating condition (immutable so it can be hashed and frozen)."""

    id: str
    family: str
    sources_W: tuple[float, ...]
    sink_left_h: float
    sink_right_h: float
    note: str = ""

    @property
    def total_power_W(self) -> float:
        return float(sum(self.sources_W))

    @property
    def n_active(self) -> int:
        return int(sum(1 for p in self.sources_W if p > 0))

    @property
    def sink_state(self) -> str:
        l_on, r_on = self.sink_left_h > 0, self.sink_right_h > 0
        if l_on and r_on:
            return "both" if self.sink_left_h == self.sink_right_h else "asymmetric"
        return "left_only" if l_on else ("right_only" if r_on else "off")

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "family": self.family,
                "sources_W": list(self.sources_W),
                "sink_left_h": self.sink_left_h,
                "sink_right_h": self.sink_right_h,
                "total_power_W": self.total_power_W,
                "n_active_dies": self.n_active,
                "sink_state": self.sink_state,
                "note": self.note}

    def spec(self) -> ConditionSpec:
        return ConditionSpec(id=self.id, family=self.family,  # type: ignore[arg-type]
                             sources_W=self.sources_W,
                             sink_left_h=self.sink_left_h,
                             sink_right_h=self.sink_right_h, note=self.note)


# ---------------------------------------------------------------------------
def default_conditions(p8: Phase8Config) -> list[Condition]:
    """The documented default condition table (15 conditions)."""
    P = float(p8.total_power_W)          # 1.5 W nominal
    hN, hW, hS = (float(p8.sink_nominal_h), float(p8.sink_weak_h),
                  float(p8.sink_strong_h))
    thirds = (P / 3.0,) * 3
    return [
        # -- family A: WHERE the heat is (total power fixed at 1.5 W) --------
        Condition("A1-left", FAMILY_SOURCE, (P, 0.0, 0.0), hN, hN,
                  "only the left die is energised"),
        Condition("A2-right", FAMILY_SOURCE, (0.0, 0.0, P), hN, hN,
                  "only the right die is energised (mirror of A1-left)"),
        Condition("A3-center", FAMILY_SOURCE, (0.0, P, 0.0), hN, hN,
                  "only the centre die is energised"),
        Condition("A4-ends", FAMILY_SOURCE, (P / 2, 0.0, P / 2), hN, hN,
                  "both end dies, centre die off"),
        Condition("A5-uneven", FAMILY_SOURCE, (2 * P / 3, P / 5, P * 2 / 15),
                  hN, hN, "uneven 10:3:2 split, total still 1.5 W"),
        Condition("A6-uniform", FAMILY_SOURCE, thirds, hN, hN,
                  "reference load: three equal dies, both walls nominal"),
        Condition("A7-tilt", FAMILY_SOURCE, (0.6 * P, 0.4 * P, 0.0), hN, hN,
                  "left+centre biased, right off (validation)"),
        Condition("A8-centre-heavy", FAMILY_SOURCE, (0.1333 * P, 0.7334 * P,
                                                    0.1333 * P), hN, hN,
                  "centre-dominant with symmetric ends (held-out distribution)"),
        # -- family B: HOW MUCH heat (distribution fixed at equal thirds) ----
        Condition("B1-low", FAMILY_POWER, (0.5 * P / 3,) * 3, hN, hN,
                  "0.75 W total, equal split"),
        Condition("B2-mid", FAMILY_POWER, (0.75 * P / 3,) * 3, hN, hN,
                  "1.125 W total, equal split (validation)"),
        Condition("B3-high", FAMILY_POWER, (1.5 * P / 3,) * 3, hN, hN,
                  "2.25 W total, equal split (extrapolation beyond training)"),
        # -- family C: WHERE the cooling is (load fixed at equal thirds) -----
        Condition("C1-left-only", FAMILY_SINK, thirds, hN, 0.0,
                  "right wall switched OFF (h=0 on a real surface)"),
        Condition("C2-right-only", FAMILY_SINK, thirds, 0.0, hN,
                  "left wall switched OFF (mirror of C1)"),
        Condition("C3-asym", FAMILY_SINK, thirds, hS, hW,
                  "strong left / weak right cooling, 6.7:1"),
        Condition("C4-weak", FAMILY_SINK, thirds, hW, hW,
                  "both walls weak (below any trained strength)"),
    ]


DEFAULT_SPLITS: dict[str, tuple[str, ...]] = {
    "train": ("A1-left", "A2-right", "A3-center", "A4-ends", "A6-uniform",
              "B1-low", "C1-left-only"),
    "validation": ("A5-uneven", "A7-tilt", "B2-mid"),
    "test_id": ("C2-right-only", "A8-centre-heavy"),
    "test_ood": ("B3-high", "C3-asym", "C4-weak"),
}


# ---------------------------------------------------------------------------
def load_conditions(cfg: RunConfig) -> list[Condition]:
    """Conditions from the YAML table, or the documented default."""
    specs = list(cfg.p8.conditions)
    if not specs:
        return default_conditions(cfg.p8)
    return [Condition(s.id, s.family, tuple(float(x) for x in s.sources_W),
                      float(s.sink_left_h), float(s.sink_right_h), s.note)
            for s in specs]


def load_splits(cfg: RunConfig, conditions: Iterable[Condition]
                ) -> dict[str, tuple[str, ...]]:
    p8 = cfg.p8
    table = {
        "train": tuple(p8.split_train) or DEFAULT_SPLITS["train"],
        "validation": tuple(p8.split_validation) or DEFAULT_SPLITS["validation"],
        "test_id": tuple(p8.split_test_id) or DEFAULT_SPLITS["test_id"],
        "test_ood": tuple(p8.split_test_ood) or DEFAULT_SPLITS["test_ood"],
    }
    ids = {c.id for c in conditions}
    for name, members in table.items():
        unknown = [m for m in members if m not in ids]
        if unknown:
            raise ValueError(f"split {name!r} names unknown conditions {unknown}; "
                             f"known ids: {sorted(ids)}")
    seen: dict[str, str] = {}
    for name, members in table.items():
        for m in members:
            if m in seen:
                raise ValueError(f"condition {m!r} appears in both {seen[m]!r} "
                                 f"and {name!r} — splits must be disjoint")
            seen[m] = name
    return table


def get_condition(cfg: RunConfig, cid: str) -> Condition:
    for c in load_conditions(cfg):
        if c.id == cid:
            return c
    raise KeyError(f"unknown condition {cid!r}; available: "
                   f"{[c.id for c in load_conditions(cfg)]}")


def select(cfg: RunConfig, split: str | None = None,
           ids: Iterable[str] | None = None) -> list[Condition]:
    conds = load_conditions(cfg)
    if ids is not None:
        want = list(ids)
        by_id = {c.id: c for c in conds}
        missing = [w for w in want if w not in by_id]
        if missing:
            raise KeyError(f"unknown condition ids {missing}")
        return [by_id[w] for w in want]
    if split is None:
        return conds
    table = load_splits(cfg, conds)
    if split not in table:
        raise KeyError(f"unknown split {split!r}; choose from {list(table)}")
    by_id = {c.id: c for c in conds}
    return [by_id[m] for m in table[split]]


# ---------------------------------------------------------------------------
def condition_hash(cfg: RunConfig, cond: Condition) -> str:
    """Stable hash of a condition, including the physical boundary parameters."""
    p8 = cfg.p8
    payload = {
        "id": cond.id, "family": cond.family,
        "sources_W": [round(float(x), 12) for x in cond.sources_W],
        "sink_left_h": round(cond.sink_left_h, 6),
        "sink_right_h": round(cond.sink_right_h, 6),
        "T_coolant_K": p8.T_coolant_K,
        "wall_area_m2": p8.wall_area_m2,
        "sink_nominal_h": p8.sink_nominal_h,
        "sink_weak_h": p8.sink_weak_h,
        "sink_strong_h": p8.sink_strong_h,
        "seed": p8.seed,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def condition_summary(cfg: RunConfig, cond: Condition) -> dict[str, Any]:
    p8 = cfg.p8
    areas = slot_areas_m2(cfg.geometry, p8)
    t = float(cfg.geometry.thickness)
    flux = [p / (a * 1e4) if a > 0 else 0.0 for p, a in zip(cond.sources_W, areas)]
    gL = cond.sink_left_h * p8.wall_area_m2
    gR = cond.sink_right_h * p8.wall_area_m2
    return {
        **cond.as_dict(),
        "hash": condition_hash(cfg, cond),
        "slot_area_mm2": [a * 1e6 for a in areas],
        "slot_flux_W_cm2": flux,
        "mean_flux_W_cm2": (cond.total_power_W / (sum(areas) * 1e4)),
        "total_slot_volume_m3": sum(areas) * t,
        "wall_conductance_left_W_K": gL,
        "wall_conductance_right_W_K": gR,
        "total_sink_conductance_W_K": gL + gR,
        "T_coolant_K": p8.T_coolant_K,
        "expected_wall_dT_K": (cond.total_power_W / (gL + gR)
                               if (gL + gR) > 0 else None),
    }


def check_families(conditions: Iterable[Condition]) -> dict[str, Any]:
    """Enforce the phase-8 task-3 rule: position and magnitude are NOT mixed.

    * every ``source_position`` condition must share one total power;
    * every ``total_power`` condition must share one per-slot distribution
      shape (all slots equal, so the *shape* is constant);
    * every ``sink_switch`` condition must share one load vector.
    """
    conds = list(conditions)
    fam = {f: [c for c in conds if c.family == f]
           for f in (FAMILY_SOURCE, FAMILY_POWER, FAMILY_SINK)}
    out: dict[str, Any] = {"ok": True, "families": {}, "violations": []}
    if fam[FAMILY_SOURCE]:
        totals = {round(c.total_power_W, 9) for c in fam[FAMILY_SOURCE]}
        out["families"][FAMILY_SOURCE] = {
            "n": len(fam[FAMILY_SOURCE]), "total_power_W": sorted(totals),
            "constant_total": len(totals) == 1}
        if len(totals) != 1:
            out["ok"] = False
            out["violations"].append(
                f"source_position conditions have differing total power {sorted(totals)}")
    if fam[FAMILY_POWER]:
        shapes = set()
        for c in fam[FAMILY_POWER]:
            tot = c.total_power_W
            shapes.add(tuple(round(p / tot, 9) for p in c.sources_W))
        out["families"][FAMILY_POWER] = {
            "n": len(fam[FAMILY_POWER]),
            "total_power_W": sorted({round(c.total_power_W, 9)
                                     for c in fam[FAMILY_POWER]}),
            "constant_shape": len(shapes) == 1}
        if len(shapes) != 1:
            out["ok"] = False
            out["violations"].append(
                f"total_power conditions have differing spatial shape {shapes}")
    if fam[FAMILY_SINK]:
        loads = {tuple(round(p, 9) for p in c.sources_W)
                 for c in fam[FAMILY_SINK]}
        out["families"][FAMILY_SINK] = {
            "n": len(fam[FAMILY_SINK]), "loads": [list(x) for x in sorted(loads)],
            "constant_load": len(loads) == 1}
        if len(loads) != 1:
            out["ok"] = False
            out["violations"].append(
                f"sink_switch conditions have differing loads {loads}")
    return out


def family_table(cfg: RunConfig, conditions: Iterable[Condition]
                 ) -> list[dict[str, Any]]:
    splits = load_splits(cfg, conditions)
    where = {m: k for k, v in splits.items() for m in v}
    return [{**condition_summary(cfg, c), "split": where.get(c.id, "unassigned")}
            for c in conditions]


def freeze_manifest(cfg: RunConfig, conditions: Iterable[Condition],
                    splits: dict[str, tuple[str, ...]]) -> dict[str, Any]:
    """The frozen condition set: ids, seeds, hashes, splits.  No leakage."""
    conds = list(conditions)
    return {
        "provenance": "DEMO / NOT OFFICIAL",
        "n_conditions": len(conds),
        "seed": int(cfg.p8.seed),
        "geometry_version": "demo_2d_v4_three_die_dual_sink",
        "T_coolant_K": float(cfg.p8.T_coolant_K),
        "total_power_nominal_W": float(cfg.p8.total_power_W),
        "conditions": [condition_summary(cfg, c) for c in conds],
        "splits": {k: list(v) for k, v in splits.items()},
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "family_check": check_families(conds),
        "leakage": {"disjoint": True,
                    "note": "load_splits() raises if an id appears twice"},
        "hash": hashlib.sha256(json.dumps(
            {c.id: condition_hash(cfg, c) for c in conds},
            sort_keys=True).encode()).hexdigest()[:16],
    }
