"""Curriculum A-F, offline experience replay and data isolation
(tasks 6.4 / 7 of the brief).

Courses
-------
A geometry capability      -- legal material transfer, connectivity, diverse
                               morphologies            (VERIFIED physics: L0)
B electric feasibility     -- real electric feedback, feasible R/P window
                               (VERIFIED: 0.5/0.2 mm isothermal PDE, SCREEN)
C temperature feasibility  -- verified 100 V temperature risk (GATED: every
                               real 100 V solve so far is OVER_TEMPERATURE;
                               the course exists but is BLOCKED from formal
                               launch until a feasible candidate class or an
                               official circuit clarification exists)
D effective radiation      -- 0-3 um output optimisation (GATED: L4 unverified)
E lifetime & multi-object  -- evaporation/lifetime/uniformity (GATED: sign +
                               definition unresolved)
F generalisation & refine  -- seeds / perturbations / local refinement
                               (AVAILABLE on the verified layers only)

Each course records its task version; shared encoder/policy weights are
tracked; a course's reward from a previous course is NEVER reused as the
current course's true reward.

Offline experience (task 7): built from the REAL 9s / 9s2 / 9s3 search
histories (``runs/search3d*/history.json``, schema naura.history/2).  Every
sample carries geometry hash, physics-config hash, mesh level, source and
trust level.  Splits are isolated by STRUCTURE FAMILY (search run origin)
so a coarse and a fine version of one geometry cannot leak across splits.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import L0, L1, L2, L3, L4, SOURCE_PDE, SOURCE_SCREEN
from .problem_spec import OfficialProblemSpec, official_problem_spec

COURSE_A = "A_geometry_capability"
COURSE_B = "B_electric_feasibility"
COURSE_C = "C_temperature_feasibility"
COURSE_D = "D_effective_radiation"
COURSE_E = "E_lifetime_multi_objective"
COURSE_F = "F_generalisation_refinement"
COURSES = (COURSE_A, COURSE_B, COURSE_C, COURSE_D, COURSE_E, COURSE_F)


@dataclass(frozen=True)
class CourseDef:
    key: str
    name: str
    physics_required: tuple[str, ...]        # signal keys that must be VERIFIED
    fidelity: str
    available: bool                          # can this course formally launch?
    blocked_reason: str
    task_version: str
    shares_encoder: bool = True
    description: str = ""


COURSE_DEFS: tuple[CourseDef, ...] = (
    CourseDef(COURSE_A, "geometry capability",
              ("n_components", "tortuosity", "volume_error_cells"), L0,
              True, "", "courseA/1",
              description="legal material transfer, connectivity, morphology "
                          "diversity on the verified 0.1 mm design lattice"),
    CourseDef(COURSE_B, "electric feasibility",
              ("R_cold_screen_Ohm",), L2,
              True, "", "courseB/1",
              description="real isothermal electric feedback toward the "
                          "feasible resistance/power window (SCREEN_ONLY)"),
    CourseDef(COURSE_C, "temperature feasibility",
              ("T_steady_max_K",), L3,
              False, ("every real 100 V solve is OVER_TEMPERATURE so far; "
                      "V100_CIRCUIT unresolved -- the course exists but is "
                      "BLOCKED from formal launch"),
              "courseC/1",
              description="reduce verified 100 V temperature violations; "
                          "candidates may pass through infeasible states "
                          "but the final design must pass the formal gate"),
    CourseDef(COURSE_D, "effective radiation",
              ("P_net_band1_W",), L4,
              False, ("L4 spectral radiation unverified (area-model spread "
                      "~11%, sparse far-field fallback UNVERIFIED)"),
              "courseD/1",
              description="optimise 0-3 um net output on physically "
                          "constrained candidates"),
    CourseDef(COURSE_E, "lifetime & multi-objective",
              ("lifetime_h", "evaporation_rate_kg_s"), L4,
              False, ("EVAP_SIGN unresolved (1e30 magnitude swing) and "
                      "LIFETIME_DEFINITION ambiguous"),
              "courseE/1",
              description="evaporation, lifetime, temperature uniformity "
                          "under a trusted model"),
    CourseDef(COURSE_F, "generalisation & refinement",
              ("n_components", "tortuosity", "R_cold_screen_Ohm"), L2,
              True, "", "courseF/1",
              description="seed/initial-geometry perturbations and local "
                          "refinement on the verified layers only"),
)


def course_gate(course_key: str) -> dict[str, Any]:
    """Can this course be formally launched right now?  Physical courses
    stay configurable but BLOCKED until their physics is verified."""
    d = {c.key: c for c in COURSE_DEFS}[course_key]
    return {"course": d.key, "available": d.available,
            "fidelity": d.fidelity,
            "required_signals": list(d.physics_required),
            "blocked_reason": d.blocked_reason,
            "task_version": d.task_version,
            "note": ("code and interfaces are delivered regardless; a "
                     "blocked course refuses a FORMAL launch, not a "
                     "configuration or a dry-run")}


def curriculum_manifest() -> dict[str, Any]:
    return {"courses": [course_gate(k) for k in COURSES],
            "transfer": "encoder/policy weights shared across courses with "
                        "task-version stamps; a previous course's reward is "
                        "never reused as the current course's true reward",
            "gating_rule": "a course is formally available only when every "
                           "required signal is verified by real physics"}


# ---------------------------------------------------------------------------
# offline experience from REAL search histories
# ---------------------------------------------------------------------------
@dataclass
class OfflineSample:
    step: int
    geometry_hash: str
    physics_hash: str
    mesh_level: str                     # design lattice / solve lattice
    source_run: str                     # 9s / 9s2 / 9s3 (structure family)
    trust: str                          # REAL_HISTORY / DEMO
    accepted: bool
    R_screen_Ohm: float | None
    medium_R_Ohm: float | None
    rank_grid: str | None
    n_pde: int | None
    cells_moved: int | None
    shortcut_flag: str | None
    mask_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


OFFLINE_SOURCES: tuple[tuple[str, str], ...] = (
    ("search3d/history.json", "9s_local"),
    ("search3d_global/history.json", "9s2_global"),
    ("search3d_s3/history.json", "9s3_multires"),
)


def build_offline_experience(root: Path | str = Path("runs"),
                             cfg: OfficialProblemSpec | None = None
                             ) -> dict[str, Any]:
    """Load the REAL 9s/9s2/9s3 histories into labelled offline samples.

    No synthetic transitions are added.  Splits isolate whole structure
    families (search-run origin) so no geometry appears in two splits.
    """
    cfg = cfg or official_problem_spec()
    root = Path(root)
    samples: list[OfflineSample] = []
    sources_read: list[str] = []
    for rel, family in OFFLINE_SOURCES:
        p = root / rel
        if not p.exists():
            continue
        h = json.loads(p.read_text(encoding="utf-8"))
        if h.get("schema") not in ("naura.history/2", "phase9v.history/1"):
            continue
        sources_read.append(rel)
        for st in h.get("steps", []):
            samples.append(OfflineSample(
                step=int(st.get("step", 0)),
                geometry_hash=str(st.get("design_geometry_hash")
                                  or st.get("geometry_hash", "")),
                physics_hash=cfg.physics_hash(),
                mesh_level=str(st.get("design_lattice", "solve_lattice")),
                source_run=family,
                trust="REAL_HISTORY",
                accepted=bool(st.get("accepted_flag", st.get("accepted", 0))),
                R_screen_Ohm=_num(st.get("R_Ohm")),
                medium_R_Ohm=_num(st.get("medium_R_Ohm")),
                rank_grid=st.get("rank_grid"),
                n_pde=_num(st.get("n_pde")),
                cells_moved=_num(st.get("cells_moved")),
                shortcut_flag=st.get("shortcut_flag"),
                mask_path=st.get("mask_npy"),
            ))
    # split by structure family: 9s2 -> train, 9s -> validation, 9s3 -> test
    split_of = {"9s2_global": "train", "9s_local": "validation",
                "9s3_multires": "test"}
    splits: dict[str, list[OfflineSample]] = {"train": [], "validation": [],
                                              "test": []}
    for s in samples:
        splits[split_of.get(s.source_run, "train")].append(s)
    # leak audit: geometry hashes must not cross splits
    hash_sets = {k: {s.geometry_hash for s in v if s.geometry_hash}
                 for k, v in splits.items()}
    leaks = sorted((hash_sets["train"] & hash_sets["validation"]) |
                   (hash_sets["train"] & hash_sets["test"]) |
                   (hash_sets["validation"] & hash_sets["test"]))
    return {
        "schema": "official_rl.offline_experience/1",
        "n_samples": len(samples),
        "sources_read": sources_read,
        "splits": {k: len(v) for k, v in splits.items()},
        "leak_audit": {"n_cross_split_geometry_hashes": len(leaks),
                       "leaked": leaks[:10],
                       "passed": len(leaks) == 0},
        "labelled_tasks": {
            "resistance_power": "R_screen/medium_R where present (SCREEN)",
            "action_validity": "accepted vs rejected flags",
        },
        "unlabelled_tasks": [t for t in ("overtemp_risk", "lifetime",
                                         "self_occlusion")],
        "samples": [s.to_dict() for s in samples[:200]],
        "note": "REAL search steps only; no synthetic transitions",
    }


def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None
