"""Action-space / transition-data consistency audit (task book §8).

Reads a REAL ``telemetry.jsonl`` written by :class:`TrainingRunner` and
computes the statistics the task book requires -- without changing any
training data.  Every transition must carry the fields the brief lists;
where an older run lacks one, the audit reports the gap instead of faking it.

Required per-transition fields:
    state_before, raw_action, executed_action, candidate_geometry_hash,
    actual_next_state, accepted, reward_components, physics_status,
    fidelity, terminated, truncated

The runner's telemetry stores raw/executed action vectors, geometry hashes,
acceptance, reward components, solver status and fidelity tags.  This module
checks their presence and reports:
  * fraction of distinct raw actions producing distinct geometries
  * voxels actually moved
  * projection modification fraction (raw vs executed differences)
  * repeated geometry-hash rate
  * valid-action rate
  * electrode / volume constraint status counts
  * coarse shortcut probability proxy (shortcut_flag from the action record)
  * correlation between actor's raw action magnitude and real screen-R gain
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED_FIELDS = (
    "state_before", "raw_action", "executed_action",
    "candidate_geometry_hash", "actual_next_state", "accepted",
    "reward_components", "physics_status", "fidelity",
    "terminated", "truncated",
)


def audit_transitions(telemetry_path: str | Path,
                      *, max_lines: int | None = None) -> dict[str, Any]:
    """Compute the §8 statistics from one real telemetry file."""
    p = Path(telemetry_path)
    rows: list[dict] = []
    if p.exists():
        with p.open("r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if max_lines is not None and i >= max_lines:
                    break
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    continue

    n = len(rows)
    if n == 0:
        return {"schema": "official_rl.transition_audit/1",
                "telemetry": str(p), "n_transitions": 0,
                "coverage": {k: 0 for k in REQUIRED_FIELDS},
                "note": "no telemetry rows found -- nothing audited"}

    raw_actions: list[tuple] = []
    geom_hashes: list[str] = []
    cells_moved: list[float] = []
    valid = 0
    accepted = 0
    shortcut = 0
    hard_counts: dict[str, int] = {}
    repair_fractions: list[float] = []
    shortcut_flags: dict[str, int] = {}
    per_constraint: dict[str, dict[str, int]] = {}
    r_by_action: list[tuple[float, float]] = []  # (|raw action|, screen R)
    field_seen = {k: 0 for k in REQUIRED_FIELDS}
    # maps required audit names -> the real telemetry key that stores them
    present = {
        "state_before": lambda d: d.get("state_before_hash"),
        "raw_action": lambda d: d.get("action_vector"),
        "executed_action": lambda d: (d.get("executed_action") or
                                      (d.get("action") or {}).get("projected_action")),
        "candidate_geometry_hash": lambda d: d.get("geometry_hash"),
        "actual_next_state": lambda d: d.get("next_geometry_hash"),
        "accepted": lambda d: d.get("accepted"),
        "reward_components": lambda d: d.get("reward_components"),
        "physics_status": lambda d: d.get("solver_status"),
        "fidelity": lambda d: (d.get("screen_meta") or {}).get("R_basis"),
        "terminated": lambda d: d.get("terminated"),
        "truncated": lambda d: d.get("truncated"),
    }
    for d in rows:
        for k, fn in present.items():
            try:
                if fn(d) is not None:
                    field_seen[k] += 1
            except Exception:  # noqa: BLE001
                pass
        av = d.get("action_vector")
        if isinstance(av, list) and len(av) == 12:
            a = np.asarray(av, float)
            raw_actions.append(tuple(np.round(a, 6)))
            sm = d.get("screen_meta") or {}
            if sm.get("rankable") and sm.get("R_Ohm") is not None:
                r_by_action.append((float(np.mean(np.abs(a))),
                                    float(sm["R_Ohm"])))
        gh = d.get("geometry_hash")
        if gh:
            geom_hashes.append(str(gh))
        if d.get("cells_moved") is not None:
            cells_moved.append(float(d["cells_moved"]))
        if str(d.get("action_status", "")).upper() == "OK":
            valid += 1
        if d.get("accepted"):
            accepted += 1
        act = d.get("action") or {}
        if str(act.get("shortcut_flag", "")).upper().startswith("SHORTCUT"):
            shortcut += 1
        rf = d.get("projection_repair_fraction")
        if rf is None:
            rf = act.get("repair_fraction")
        if rf is not None:
            try:
                repair_fractions.append(float(rf))
            except (TypeError, ValueError):
                pass
        sf = str(d.get("shortcut_flag") or act.get("shortcut_flag") or "NONE")
        shortcut_flags[sf] = shortcut_flags.get(sf, 0) + 1
        for k, v in (d.get("hard_constraints") or {}).items():
            hard_counts[str(v)] = hard_counts.get(str(v), 0) + 1
            per_constraint[k] = per_constraint.get(k, {}) or {}
            sk = str(v)
            per_constraint[k][sk] = per_constraint[k].get(sk, 0) + 1

    distinct_raw = len(set(raw_actions))
    distinct_geom = len(set(geom_hashes))
    corr = None
    if len(r_by_action) >= 3:
        x = np.array([a for a, _ in r_by_action])
        y = np.array([r for _, r in r_by_action])
        if np.std(x) > 1e-12 and np.std(y) > 1e-12:
            corr = float(np.corrcoef(x, y)[0, 1])
    return {
        "schema": "official_rl.transition_audit/1",
        "telemetry": str(p), "n_transitions": n,
        "coverage": {k: round(v / n, 4) for k, v in field_seen.items()},
        "all_required_fields_present": all(v == n for v in field_seen.values()),
        "n_distinct_raw_actions": distinct_raw,
        "n_distinct_geometry_hashes": distinct_geom,
        "distinct_action_to_geometry_ratio": (
            round(distinct_geom / max(1, distinct_raw), 4)),
        "valid_action_rate": round(valid / n, 4),
        "accepted_rate": round(accepted / n, 4),
        "mean_cells_moved": (round(float(np.mean(cells_moved)), 2)
                             if cells_moved else None),
        "max_cells_moved": (int(max(cells_moved)) if cells_moved else None),
        "shortcut_flag_rate": round(shortcut / n, 4),
        "shortcut_flag_counts": shortcut_flags,
        "projection_repair_fraction_mean": (
            round(float(np.mean(repair_fractions)), 6)
            if repair_fractions else None),
        "projection_repair_fraction_max": (
            round(float(np.max(repair_fractions)), 6)
            if repair_fractions else None),
        "projection_repair_fraction_samples": len(repair_fractions),
        "hard_constraint_status_counts": hard_counts,
        "hard_constraint_per_gate": per_constraint,
        "raw_action_vs_screen_R_correlation": (
            round(corr, 4) if corr is not None and math.isfinite(corr) else None),
        "cells_moved_semantics": (
            "cells_moved is the SYMMETRIC DIFFERENCE of the projected mask "
            "and the current mask, i.e. voxels whose occupancy flipped "
            "(added + removed). It can therefore exceed the 296400 design "
            "cells while the FILLED cell count stays exactly 296400 "
            "(discrete_equal_volume PASS on every step)."),
        "note": ("projection modification fraction and actual_next_state hash "
                 "are reported from the richer raw action record when present; "
                 "absent fields are shown as low coverage, never fabricated"),
    }


def audit_roundtrip_state_consistency(rows: list[dict]) -> dict[str, Any]:
    """Check that consecutive telemetry rows' geometry hashes form a valid
    accepted-design sequence (each actual next state equals the next row's
    previous state).  Pure consistency check, no data mutation."""
    issues = []
    for i in range(len(rows) - 1):
        nxt = rows[i].get("next_geometry_hash")
        prev = rows[i + 1].get("state_before_hash")
        if nxt is not None and prev is not None and nxt != prev:
            issues.append(i)
    return {"n_roundtrip_issues": len(issues),
            "first_issue_steps": issues[:10],
            "pass": len(issues) == 0}
