"""The one sanctioned way to produce a ``p9v-history`` file.

Phase 9v has no optimisation history and says so (``BLOCKED_NO_REAL_HISTORY``).
That is a statement about this repository, not about the format, so the format
is defined here *before* an optimiser exists to write it.  Doing it the other way
round -- bolting a logger onto SAC after the fact -- is how surrogate numbers
and re-labelled morph frames end up in a "history" file.

The schema is deliberately richer than what ``p9v-history`` needs to draw a
frame, because the fields an optimiser is most tempted to skip (geometry hash,
solver status, feasibility, reward) are exactly the ones that make the sequence
evidence rather than animation:

===========================  ===============================================
``step``                     the optimiser's own iteration index
``accepted``                 running count of accepted designs (not steps)
``accepted_flag``            whether *this* proposal was accepted
``reward``                   the scalar the optimiser scored it with
``solver_status``            ``OK`` / ``OVER_TEMPERATURE`` / ...
``feasibility``              the seven verdicts from ``constraint_status``
``geometry_hash``            fingerprint of the design *after* the step
``geometry_before_hash``     fingerprint of the design *before* it
``mask_npy`` / ``mask_before_npy``   the two geometries, as bytes
===========================  ===============================================

``geometry_before`` defaults to the previous step's ``geometry_after``, which is
the normal case; pass ``mask_before`` explicitly when the optimiser moved
through an intermediate state it did not keep.

Version 1 files (``phase9v.history/1``, the synthetic pytest fixture) remain
readable.  This module only ever *writes* version 2.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..official3d import voxel as V
from . import constraint_status as CS

SCHEMA = "naura.history/2"
#: schemas ``p9v-history`` accepts without modification
SUPPORTED = (SCHEMA, "phase9v.history/1")


def _grid(mask: np.ndarray, h_m: float, origin=(0.0, 0.0, 0.0)) -> V.VoxelGrid:
    return V.VoxelGrid(np.asarray(mask, bool), h_m, origin)


def geometry_hash(mask: np.ndarray, h_m: float, origin=(0.0, 0.0, 0.0)) -> str:
    return CS.geometry_hash(_grid(mask, h_m, origin))


@dataclass
class DesignHistoryRecorder:
    """Append-only recorder.  One instance per optimiser run.

    Typical use from a topology or SAC loop::

        rec = DesignHistoryRecorder("runs/opt/history.json",
                                    optimiser="BESO", run_id="beso-001",
                                    h_mm=0.5)
        for step, theta in enumerate(loop):
            mask = project(theta)
            metrics = evaluate(mask)          # R, P, T_max from the real solver
            status = evaluate_status(mask)
            rec.record(step=step, mask=mask, reward=metrics["reward"],
                       accepted=accepted, solver_status=metrics["status"],
                       feasibility=status.as_dict(),
                       metrics={"volume_mm3": ..., "R_Ohm": ..., "P_W": ...,
                                "T_max_K": ...})
        rec.save()
        # then:  python -m naura_topopt p9v-history --history runs/opt/history.json
    """

    path: Path
    optimiser: str
    run_id: str
    h_mm: float
    voltage_V: float = 100.0
    note: str = ""
    mask_dir: Path | None = None
    _steps: list = field(default_factory=list)
    _accepted: int = 0
    _best: dict | None = None
    #: four distinct "bests" set by the searcher, never inferred by this class
    summaries: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if self.mask_dir is None:
            self.mask_dir = self.path.parent / (self.path.stem + "_masks")
        self.mask_dir.mkdir(parents=True, exist_ok=True)
        if not str(self.optimiser).strip() or not str(self.run_id).strip():
            raise ValueError("optimiser and run_id are required: an untraceable "
                             "history is not evidence")
        if not (float(self.h_mm) > 0):
            raise ValueError("h_mm must be positive")

    # -- the recording primitive -----------------------------------------
    def record(self, *, step: int, mask: np.ndarray, reward: float,
               accepted: bool, solver_status: str,
               feasibility: dict | None = None,
               metrics: dict | None = None,
               mask_before: np.ndarray | None = None,
               status: str = "OK", name: str | None = None,
               origin=(0.0, 0.0, 0.0)) -> dict:
        """Record one *accepted* design.  Rejections are recorded too when the
        optimiser wants them in the trail (``accepted=False``); the renderer
        will simply not draw a frame for them."""
        step = int(step)
        if self._steps and step <= int(self._steps[-1]["step"]):
            raise ValueError(f"step {step} must be greater than "
                             f"{self._steps[-1]['step']}: the sequence is "
                             "ordered evidence, not a set")
        m = np.ascontiguousarray(np.asarray(mask, bool))
        h_m = float(self.h_mm) * 1e-3
        g = _grid(m, h_m, origin)
        tag = f"step_{step:04d}"
        np.save(self.mask_dir / f"{tag}.npy", m)

        before = mask_before
        before_path = None
        if before is not None:
            mb = np.ascontiguousarray(np.asarray(before, bool))
            np.save(self.mask_dir / f"{tag}_before.npy", mb)
            before_path = f"{self.mask_dir.name}/{tag}_before.npy"
            before_hash = geometry_hash(mb, h_m, origin)
        elif self._steps:
            before_path = self._steps[-1]["mask_npy"]
            before_hash = self._steps[-1]["geometry_hash"]
        else:
            before_hash = None

        mm = dict(metrics or {})
        volume = mm.get("volume_mm3")
        if volume is None:
            volume = float(g.volume * 1e9)
        # Extra, explicitly-labelled search telemetry.  These are passed
        # through verbatim: this module never computes an unverified number.
        # A key listed here is kept only if present; missing keys stay absent,
        # so old v2 histories and the v1 fixture remain unchanged.
        extra_keys = (
            "n_pde", "cumulative_cost_s", "action", "move_kind",
            "n_removed", "n_added", "equal_volume_status",
            "connectivity_status", "official_R_Ohm", "official_status",
            "diagnostic_R_Ohm", "diagnostic_power_W", "screen_reward",
            "reward_basis", "cells_moved", "shortcut_flag", "proxy_T_K",
            "proxy_basis", "electrode_status", "official_T_max_K",
            "overall_feasibility", "move_kind",
            # Phase 9s3 design-lattice telemetry
            "design_geometry_hash", "design_lattice", "phantom_edges",
            "medium_R_Ohm", "rank_grid", "official_T_max_K",
            # Real SAC training telemetry (label-consistency audit)
            "R_basis", "rankable_by_coarse_resistance",
            "coarse_guard_verdict", "solve_mesh_hash",
            "stage", "training_reward",
        )
        row = {
            "step": step,
            "accepted": int(self._accepted),
            "accepted_flag": bool(accepted),
            "name": name or f"step_{step:04d}",
            "reward": None if reward is None else float(reward),
            "status": str(status),
            "solver_status": str(solver_status),
            "feasibility": feasibility,
            "geometry_hash": geometry_hash(m, h_m, origin),
            "geometry_before_hash": before_hash,
            "mask_npy": f"{self.mask_dir.name}/{tag}.npy",
            "mask_before_npy": before_path,
            "h_mm": float(self.h_mm),
            "n_cells": int(g.n_cells),
            "volume_mm3": float(volume),
            "R_Ohm": mm.get("R_Ohm"),
            "P_W": mm.get("P_W"),
            "T_max_K": mm.get("T_max_K"),
            "origin_m": list(origin),
        }
        for key in extra_keys:
            if key in mm:
                row[key] = mm[key]
        if accepted:
            self._accepted += 1
            row["accepted"] = int(self._accepted)
            self._track_best(row)
        self._steps.append(row)
        return row

    def _track_best(self, row: dict) -> None:
        """Keep the best *feasible* design; never promote an infeasible one.

        "Best" means highest reward among designs whose ``overall_feasibility``
        is ``FEASIBLE``.  If no design is feasible the field stays ``None`` --
        an optimiser's best infeasible iterate is not a deliverable.
        """
        feas = (row.get("feasibility") or {}).get("overall_feasibility")
        if feas != CS.FEASIBLE or row.get("reward") is None:
            return
        if self._best is None or row["reward"] > self._best["reward"]:
            self._best = {
                "step": row["step"],
                "geometry_hash": row["geometry_hash"],
                "reward": row["reward"],
                "volume_mm3": row["volume_mm3"],
                "n_cells": row["n_cells"],
                "mask_npy": row["mask_npy"],
            }

    # -- output -----------------------------------------------------------
    @property
    def steps(self) -> list:
        return self._steps

    def best_feasible(self) -> dict | None:
        return self._best

    def as_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "provenance": {
                "optimiser": str(self.optimiser),
                "run_id": str(self.run_id),
                "voltage_V": float(self.voltage_V),
                "note": self.note,
                "written_by": "naura_topopt.visualization.history."
                              "DesignHistoryRecorder",
            },
            "h_mm": float(self.h_mm),
            "n_steps": len(self._steps),
            "n_accepted": int(self._accepted),
            "best_feasible": self._best,
            "summaries": dict(self.summaries),
            "steps": list(self._steps),
        }

    def save(self) -> Path:
        if not self._steps:
            raise ValueError("refusing to write an empty history: an empty "
                             "sequence is BLOCKED_NO_REAL_HISTORY, not a file")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.as_dict(), indent=2,
                                        ensure_ascii=False, default=str),
                             encoding="utf-8")
        return self.path


def write_example(path: Path | str) -> Path:
    """A **synthetic** two-step history, for smoke-testing the reader only.

    Its provenance says ``TEST FIXTURE`` so it can never be mistaken for a real
    run, and it is not written anywhere under ``runs/`` by any CLI command.
    """
    from ..official3d.spec import default_spec
    s = default_spec()
    h = 1.0e-3
    g0 = V.solid_cylinder(h, s.diameter_m, s.height_m, s.envelope_diameter_m,
                          s.electrode_radius_m)
    m0 = np.asarray(g0.mask, bool).copy()
    m1 = m0.copy()
    m1[:, :, 0] = False
    rec = DesignHistoryRecorder(path, optimiser="TEST FIXTURE",
                                run_id="synthetic-smoke", h_mm=h * 1e3,
                                note="not a real optimisation run")
    rec.record(step=0, mask=m0, reward=0.0, accepted=True,
               solver_status="OVER_TEMPERATURE",
               feasibility={"overall_feasibility": CS.INFEASIBLE},
               metrics={"volume_mm3": float(m0.sum() * h ** 3 * 1e9),
                        "R_Ohm": 5e-5, "P_W": 2.0e5, "T_max_K": None},
               status="OVER_TEMPERATURE")
    rec.record(step=7, mask=m1, reward=1.0, accepted=True,
               solver_status="OK",
               feasibility={"overall_feasibility": CS.INFEASIBLE},
               metrics={"volume_mm3": float(m1.sum() * h ** 3 * 1e9),
                        "R_Ohm": 6e-5, "P_W": 1.7e5, "T_max_K": 3400.0})
    return rec.save()
