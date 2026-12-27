"""Propagate physics evidence between library records of the SAME geometry.

The v4 library is content addressed on ``geometry_hash``.  Two records that
share a hash are the same physical object, so they must not report different
evidence strength: the original ``s1_series_box`` seed was registered before
any 100 V solve existed and still said ``UNVERIFIED`` while ``s1_base`` (same
hash ``6da96cdebb6f3aa4910f``) now carries a real coupled steady solution.

This script does exactly one thing: for every group of records sharing a
``geometry_hash``, copy the *best evidenced* record's ``steady``,
``geometry_checks``, ``trust`` and ``grading`` onto the weaker siblings and
append an explicit provenance note.  It never invents physics, never modifies
the best record, and refuses to merge records whose geometry hash differs.

Run:  python scripts/merge_library_evidence.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official3d.feasible_library import (  # noqa: E402
    FeasibleLibrary)

LIB_ROOT = ROOT / "data" / "feasible_library"
OUT = ROOT / "reports" / "library_evidence_merge.json"


def _strength_of(grading: str) -> int:
    """Evidence strength from a grading string.

    ``GRADINGS`` is an enumeration, not a ranking: ``UNVERIFIED`` sits last in
    the tuple but means "no evidence", so it must rank BELOW everything else.
    The record-level string also carries a qualified suffix
    (``PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS``), hence prefix match.
    """
    g = str(grading or "").upper()
    if g.startswith("PHYSICALLY_FEASIBLE"):
        return 3
    if g.startswith("NUMERICALLY_SOLVED"):
        return 2
    if g == "THEORETICAL":
        return 1
    return 0


def _has_steady(rec) -> bool:
    return bool(((rec.steady or {}).get("status") or "") == "OK")


def _strength(rec) -> tuple[int, int, float]:
    return (_strength_of(rec.grading), int(_has_steady(rec)),
            float((rec.steady or {}).get("power_W") or 0.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default=str(LIB_ROOT))
    args = ap.parse_args()

    lib = FeasibleLibrary(args.root)
    groups: dict[str, list[str]] = defaultdict(list)
    for cid, rec in lib.records.items():
        groups[rec.geometry_hash].append(cid)

    actions = []
    for ghash, cids in sorted(groups.items()):
        if len(cids) < 2:
            continue
        ranked = sorted(cids, key=lambda c: _strength(lib.records[c]),
                        reverse=True)
        donor_id = ranked[0]
        donor = lib.records[donor_id]
        for cid in ranked[1:]:
            rec = lib.records[cid]
            if _strength(rec) >= _strength(donor):
                continue
            if rec.geometry_hash != donor.geometry_hash:
                raise RuntimeError("hash mismatch during merge")
            action = {
                "candidate_id": cid,
                "donor": donor_id,
                "geometry_hash": ghash,
                "grading_from": rec.grading,
                "grading_to": donor.grading,
                "steady_inherited": _has_steady(donor),
                "T_max_K": (donor.steady or {}).get("T_max_K"),
                "R_Ohm": (donor.steady or {}).get("resistance_Ohm"),
                "P_rad_band1_W": (donor.steady or {}).get("P_rad_band1_W"),
            }
            actions.append(action)
            if args.dry_run:
                continue
            lib.update(
                cid,
                steady=dict(donor.steady or {}),
                geometry_checks=dict(donor.geometry_checks or {}),
                trust=dict(donor.trust or {}),
                grading=donor.grading,
                physics_config_hash=donor.physics_config_hash,
                pde_cost=dict(donor.pde_cost or {}),
                notes=[f"evidence inherited from {donor_id}: identical "
                       f"geometry_hash {ghash} (no new solve was run)"],
            )

    payload = {
        "schema": "official_rl.library_evidence_merge/1",
        "root": str(Path(args.root)),
        "dry_run": bool(args.dry_run),
        "groups_with_duplicate_hash": {
            g: c for g, c in groups.items() if len(c) > 1},
        "actions": actions,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps(actions, ensure_ascii=False, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
