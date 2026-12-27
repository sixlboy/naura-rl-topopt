"""A small, real, three-dimensional topology search -- no training, no target shape.

This is the first search that runs on the *official three-dimensional* physics.
It is deliberately modest: a screened local search that generates real voxel
topologies from the initial billet, evaluates every proposal with a **real
isothermal electric PDE**, re-evaluates the shortlisted proposals with the
**validated coupled solver**, and records every step through the sanctioned
:class:`~naura_topopt.visualization.history.DesignHistoryRecorder`.

What this is not:

* not SAC, not RL, not a policy -- no weights are learned;
* not a shape generator -- no helix / meander / target mask is used anywhere;
* not an official feasibility certificate -- the 0.5 mm solve lattice cannot
  adjudicate the 0.1 mm equal-volume constraint, and the radiation objective is
  ``UNVERIFIED``.  The formal reward is therefore ``None``; the only scalar the
  search climbs is an explicitly labelled ``SCREEN_ONLY`` cold resistance.

The acceptance rule is written out in :func:`SearchResult.as_dict` so that the
run's decisions can be audited after the fact.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import design_eval as DE
from . import moves3d as MV
from . import voxel as VX
from .spec import OfficialSpec, default_spec


@dataclass
class Step:
    """One real proposal, whether it was accepted or rejected."""

    index: int
    move: dict
    accepted: bool
    reason: str
    screen: dict
    evaluation: dict | None
    geometry_hash: str
    before_hash: str
    n_cells: int
    seconds: float
    n_pde: int
    cumulative_cost_s: float


@dataclass
class SearchResult:
    spec: dict
    steps: list[Step] = field(default_factory=list)
    best: dict | None = None
    best_feasible: dict | None = None
    initial: dict = field(default_factory=dict)
    final: dict = field(default_factory=dict)
    totals: dict = field(default_factory=dict)
    acceptance_rule: str = ""

    def as_dict(self) -> dict:
        return {
            "schema": "naura.search3d/1",
            "provenance": "ACTUAL_LOW_COST_SEARCH / not official training",
            "spec": self.spec,
            "acceptance_rule": self.acceptance_rule,
            "initial": self.initial,
            "final": self.final,
            "best": self.best,
            "best_feasible": self.best_feasible,
            "totals": self.totals,
            "steps": [{"index": s.index, "move": s.move,
                       "accepted": s.accepted, "reason": s.reason,
                       "screen": s.screen, "evaluation": s.evaluation,
                       "geometry_hash": s.geometry_hash,
                       "geometry_before_hash": s.before_hash,
                       "n_cells": s.n_cells, "seconds": s.seconds,
                       "n_pde": s.n_pde,
                       "cumulative_cost_s": s.cumulative_cost_s}
                      for s in self.steps],
        }


def _hash(grid: VX.VoxelGrid) -> str:
    from ..visualization.constraint_status import geometry_hash
    return geometry_hash(grid)


def _initial_grid(spec: OfficialSpec) -> VX.VoxelGrid:
    """The official initial billet, with the *full* 8 mm envelope designable.

    ``solid_cylinder`` deliberately narrows ``designable`` to the billet itself;
    a search needs the whole envelope to be able to add material.  The electrode
    pads remain ``fixed`` and are never touched by a move.
    """
    h = float(spec.solve_resolution_m)
    g = VX.solid_cylinder(h, spec.diameter_m, spec.height_m,
                          spec.envelope_diameter_m, spec.electrode_radius_m)
    env = VX.cylinder_envelope(h, spec.diameter_m, spec.height_m,
                               spec.envelope_diameter_m, spec.electrode_radius_m)
    g.meta["designable"] = np.asarray(env, bool) & ~np.asarray(g.meta["fixed"], bool)
    g.meta["kind"] = "official_initial_billet"
    return g


def _field_snapshot(grid: VX.VoxelGrid) -> dict:
    return {
        "shape": list(grid.shape),
        "h_mm": grid.h * 1e3,
        "n_cells": int(grid.n_cells),
        "volume_mm3": float(grid.volume * 1e9),
        "geometry_hash": _hash(grid),
        "n_components": int(grid.component_sizes().size),
        "electrode_per_face": [int(v) for v in DE._terminal_report(grid)["per_face"]],
    }


class TopologySearch:
    """Screened local search on the 0.5 mm solve lattice."""

    def __init__(self, spec: OfficialSpec | None = None, *,
                 seed: int = 7,
                 n_steps: int = 8,
                 proposals: int = 2,
                 move_kinds: tuple[str, ...] = ("swap", "redistribute"),
                 n_rays: int = 32,
                 diagnostic_power_W: float = 300.0,
                 n_official_cells: int | None = None,
                 root: Path | str = "runs",
                 run_id: str = "search3d-demo") -> None:
        self.spec = spec or default_spec()
        self.seed = int(seed)
        self.n_steps = int(n_steps)
        self.proposals = int(proposals)
        self.move_kinds = tuple(move_kinds)
        self.n_rays = int(n_rays)
        self.diag_W = float(diagnostic_power_W)
        self.n_official_cells = int(n_official_cells or DE.official_cell_count(self.spec))
        self.root = Path(root)
        self.run_id = str(run_id)
        self.rng = np.random.default_rng(self.seed)
        self.t0 = time.perf_counter()
        self.n_pde = 0
        self.cost_s = 0.0

    # -- the two tiers -----------------------------------------------------
    def _screen(self, grid: VX.VoxelGrid) -> dict:
        t = time.perf_counter()
        out = DE.cold_screen(grid, self.spec)
        out["seconds"] = time.perf_counter() - t
        self.n_pde += 1
        self.cost_s += out["seconds"]
        return out

    def _faithful(self, grid: VX.VoxelGrid) -> dict:
        """The real 100 V coupled solve + a 300 W diagnostic solve."""
        t = time.perf_counter()
        ev = DE.evaluate(
            grid, self.spec, name=self.run_id,
            solve_official=True, solve_diagnostic=True,
            diagnostic_power_W=self.diag_W, n_rays=self.n_rays,
            n_official_cells=self.n_official_cells,
            radiation_status=DE.UNVERIFIED,
            radiation_reason=("phase-9b radiation audit: 0-3 um escape "
                              "area not converged on curved voxel surfaces"))
        d = ev.as_dict()
        d["seconds"] = time.perf_counter() - t
        # one coupled solve (internally electric+thermal+radiosity iterations)
        # and one prescribed-power thermal solve
        self.n_pde += 2
        self.cost_s += d["seconds"]
        d["reward"] = DE.reward(ev)     # None while radiation/lifetime UNVERIFIED
        return d

    # -- main loop ---------------------------------------------------------
    def run(self, *, verbose: bool = True, recorder=None) -> SearchResult:
        spec = self.spec
        current = _initial_grid(spec)
        initial = _field_snapshot(current)
        current_screen = self._screen(current)
        current_R = float(current_screen["R_cold_Ohm"])
        best = {"step": -1, "geometry_hash": _hash(current),
                "R_cold_Ohm": current_R,
                "basis": "SCREEN_ONLY / isothermal electric PDE",
                "volume_mm3": float(current.volume * 1e9),
                "n_cells": int(current.n_cells),
                "is_official_initial_shape": True}
        result = SearchResult(
            spec={"voltage_V": spec.voltage_V, "T_limit_C": spec.T_limit_C,
                  "solve_h_mm": spec.solve_resolution_m * 1e3,
                  "design_h_mm": spec.design_resolution_m * 1e3,
                  "official_cells_design_lattice": self.n_official_cells,
                  "seed": self.seed, "n_steps": self.n_steps,
                  "proposals_per_step": self.proposals,
                  "move_kinds": list(self.move_kinds), "n_rays": self.n_rays,
                  "diagnostic_power_W": self.diag_W, "run_id": self.run_id},
            initial=initial,
            acceptance_rule=(
                "A proposal is accepted only if (a) the move is legal "
                "(electrodes fixed, one 6-connected body, volume-neutral for "
                "swap/redistribute), (b) its SCREEN_ONLY cold resistance "
                "strictly exceeds the current one, and (c) a full 100 V "
                "coupled re-solve of the shortlisted candidate does not report "
                "OPEN_CIRCUIT.  The formal reward stays None while radiation "
                "and lifetime are UNVERIFIED."))
        seen_hashes = {best["geometry_hash"]}
        step_no = 0

        for it in range(self.n_steps):
            guidance = MV.jelly_joule_guidance(current, spec.voltage_V)
            self.n_pde += 1
            self.cost_s += 0.009    # measured ~9 ms on this machine; ledger only
            proposals: list[tuple[MV.Move, VX.VoxelGrid, dict]] = []
            tried_kinds: set[str] = set()
            attempts = 0
            while len(proposals) < self.proposals and attempts < 40:
                attempts += 1
                kind = self.move_kinds[it % len(self.move_kinds)] if len(proposals) == 0 \
                    else self.move_kinds[(it + len(proposals)) % len(self.move_kinds)]
                if kind in tried_kinds and len(self.move_kinds) > 1:
                    kind = self.move_kinds[(it + attempts) % len(self.move_kinds)]
                tried_kinds.add(kind)
                mv = MV.propose_move(current, self.rng, kind=kind,
                                     guidance=guidance, group=2)
                if mv is None:
                    continue
                trial = MV.apply_move(current, mv)
                if _hash(trial) in seen_hashes:
                    continue
                seen_hashes.add(_hash(trial))
                proposals.append((mv, trial, self._screen(trial)))
            if not proposals:
                if verbose:
                    print(f"[search3d] step {it}: no legal proposal", flush=True)
                continue

            # a legal suggestion must preserve the discrete volume; add/remove
            # moves are still recorded (as rejected) to show they were tried.
            ranked = sorted(proposals, key=lambda p: p[2]["R_cold_Ohm"],
                            reverse=True)
            shortlisted = ranked[0]
            faithful = self._faithful(shortlisted[1])
            faithful_ok = faithful.get("solver_status") != "ABORTED_OPEN_CIRCUIT"

            for rank, (mv, trial, scr) in enumerate(ranked):
                is_shortlisted = (rank == 0)
                legal = bool(scr["connectivity_ok"] and scr["electrode_ok"]
                             and mv.volume_neutral)
                improves = scr["R_cold_Ohm"] > current_R + 1e-12
                accepted = bool(legal and is_shortlisted and improves and faithful_ok)
                if not legal:
                    reason = "illegal proposal: topology or electrode constraint"
                elif not is_shortlisted:
                    reason = "rejected: worse SCREEN_ONLY cold resistance"
                elif not improves:
                    reason = "rejected: no improvement in SCREEN_ONLY cold resistance"
                elif not faithful_ok:
                    reason = "rejected: full 100 V solve reports open circuit"
                else:
                    reason = ("accepted: legal move, higher SCREEN_ONLY R, "
                              "real 100 V re-solve did not open the circuit")
                ev = faithful if is_shortlisted else None
                step = Step(
                    index=step_no, move=mv.as_dict(), accepted=accepted,
                    reason=reason, screen=scr, evaluation=ev,
                    geometry_hash=_hash(trial),
                    before_hash=_hash(current), n_cells=int(trial.n_cells),
                    seconds=float(scr["seconds"] +
                                  (ev["seconds"] if is_shortlisted else 0.0)),
                    n_pde=(2 if is_shortlisted else 0) + 1,
                    cumulative_cost_s=float(self.cost_s))
                result.steps.append(step)
                if recorder is not None:
                    metrics = {
                        "volume_mm3": float(trial.volume * 1e9),
                        # p9v-history requires a numeric R and P on every step.
                        # Use the real isothermal electric PDE result for ALL
                        # steps and label its basis explicitly; the shortlisted
                        # step also carries the full coupled 300 W diagnostic
                        # result in its own fields below.
                        "R_Ohm": float(scr["R_cold_Ohm"]),
                        "P_W": float(scr["P_isothermal_W"]),
                        "T_max_K": (faithful.get("diag_T_max_K")
                                    if is_shortlisted else None),
                        "n_pde": step.n_pde,
                        "cumulative_cost_s": step.cumulative_cost_s,
                        "screen_R_cold_Ohm": float(scr["R_cold_Ohm"]),
                        "action": mv.description,
                        "move_kind": mv.kind,
                        "n_removed": len(mv.removed),
                        "n_added": len(mv.added),
                        "equal_volume_status": (DE.PASS if mv.volume_neutral
                                                else DE.VIOLATED),
                        "connectivity_status": (DE.PASS if scr["connectivity_ok"]
                                                else DE.VIOLATED),
                        "official_R_Ohm": (faithful.get("official_R_Ohm")
                                           if is_shortlisted else None),
                        "official_status": (faithful.get("official_status")
                                            if is_shortlisted else None),
                        "diagnostic_R_Ohm": (faithful.get("diag_R_Ohm")
                                             if is_shortlisted else None),
                        "diagnostic_power_W": (faithful.get("diag_P_W")
                                               if is_shortlisted else None),
                        "screen_reward": float(scr["R_cold_Ohm"]),
                        "reward_basis": ("SCREEN_ONLY isothermal electric PDE; "
                                         "formal reward is None while radiation "
                                         "and lifetime are UNVERIFIED")
                    }
                    recorder.record(
                        step=step_no, mask=np.asarray(trial.mask, bool),
                        reward=faithful.get("reward") if is_shortlisted else None,
                        accepted=accepted,
                        solver_status=(faithful.get("solver_status") or
                                       DE.NOT_SOLVED),
                        feasibility=(faithful if is_shortlisted else
                                     {"overall_feasibility": DE.UNDETERMINED,
                                      "reason": reason}),
                        metrics=metrics,
                        mask_before=np.asarray(current.mask, bool),
                        status="OK" if accepted else "REJECTED",
                        name=f"step_{step_no:04d}_{mv.kind}")
                step_no += 1
                if accepted:
                    current = trial
                    current_R = scr["R_cold_Ohm"]
                    if current_R > best["R_cold_Ohm"]:
                        best = {"step": step_no - 1,
                                "geometry_hash": _hash(current),
                                "R_cold_Ohm": current_R,
                                "basis": "SCREEN_ONLY / isothermal electric PDE",
                                "volume_mm3": float(current.volume * 1e9),
                                "n_cells": int(current.n_cells),
                                "is_official_initial_shape": False}

            if verbose:
                n_acc = sum(1 for s in result.steps if s.accepted)
                print(f"[search3d] step {it}: proposals {len(proposals)}, "
                      f"R_screen {current_R:.5g} Ohm, accepted {n_acc}",
                      flush=True)

        result.final = _field_snapshot(current)
        result.best = best
        result.best_feasible = (None if recorder is None else
                                recorder.best_feasible())
        result.totals = {
            "n_steps": step_no,
            "n_accepted": sum(1 for s in result.steps if s.accepted),
            "n_rejected": sum(1 for s in result.steps if not s.accepted),
            "n_pde_calls": self.n_pde,
            "cumulative_cost_s": float(self.cost_s),
            "wall_clock_s": time.perf_counter() - self.t0,
            "n_feasible_found": sum(1 for s in result.steps if s.evaluation and
                                    s.evaluation.get("overall_feasibility") ==
                                    DE.FEASIBLE),
        }
        return result


def save_result(result: SearchResult, root: Path | str = "runs") -> dict:
    out = Path(root) / "search3d"
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "result": out / "search_result.json",
        "best": out / "best_candidate.json",
        "status": out / "search_status.json",
    }
    paths["result"].write_text(json.dumps(result.as_dict(), indent=2,
                                          ensure_ascii=False, default=str),
                               encoding="utf-8")
    paths["best"].write_text(json.dumps({
        "best_screen_candidate": result.best,
        "best_feasible": result.best_feasible,
        "note": ("No candidate is claimed feasible: the 0.5 mm solve lattice "
                 "cannot adjudicate the 0.1 mm equal-volume constraint and the "
                 "radiation/lifetime verdicts are UNVERIFIED."),
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    t = result.totals
    status = {
        "status": "SEARCH_COMPLETED_NO_FEASIBLE_CLAIM"
        if t.get("n_feasible_found", 0) == 0 else "SEARCH_COMPLETED_FEASIBLE_CLAIM",
        "reason": ("small real search finished; every recorded frame is a "
                   "structure actually produced and evaluated by the searcher"),
        "n_steps": t["n_steps"],
        "n_accepted": t["n_accepted"],
        "n_pde_calls": t["n_pde_calls"],
        "cumulative_cost_s": t["cumulative_cost_s"],
    }
    paths["status"].write_text(json.dumps(status, indent=2, ensure_ascii=False),
                               encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}


def run_search(spec: OfficialSpec | None = None, *, root: Path | str = "runs",
               seed: int = 7, n_steps: int = 8, proposals: int = 2,
               n_rays: int = 32, run_id: str = "search3d-demo",
               verbose: bool = True, recorder=None) -> tuple[SearchResult, dict]:
    """Convenience entry point: run the search and save its artefacts."""
    from ..visualization.history import DesignHistoryRecorder
    own_recorder = recorder is None
    if own_recorder:
        hist_path = Path(root) / "search3d" / "history.json"
        recorder = DesignHistoryRecorder(
            hist_path, optimiser="SCREENED_3D_LOCAL_SEARCH", run_id=run_id,
            h_mm=(spec or default_spec()).solve_resolution_m * 1e3,
            voltage_V=(spec or default_spec()).voltage_V,
            note=("ACTUAL real search on the official 3-D physics; no RL, no "
                  "target shape.  Formal reward is None while radiation and "
                  "lifetime are UNVERIFIED."))
    searcher = TopologySearch(
        spec, seed=seed, n_steps=n_steps, proposals=proposals,
        n_rays=n_rays, root=root, run_id=run_id)
    result = searcher.run(verbose=verbose, recorder=recorder)
    paths = save_result(result, root)
    if own_recorder:
        try:
            recorder.save()
            paths["history"] = str(recorder.path)
        except ValueError as exc:
            paths["history"] = f"BLOCKED: {exc}"
    return result, paths
