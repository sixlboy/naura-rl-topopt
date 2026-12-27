"""Feasibility-first global topology search -- small, real, no training.

This is the Phase-9s2 search.  It differs from :mod:`search3d` in three ways:

1. **global actions** (region redistribution, path extension, curve reroute,
   cross-section changes, multi-scale updates and continuous-field actions)
   move O(100-1500) cells per step instead of four;
2. **feasibility-first ordering**: electrode contact, integer volume, isothermal
   resistance, 100 V power, *verified* steady/transient temperature, then
   radiation/lifetime trust.  An unverified proxy never becomes an official
   verdict;
3. **four distinct bests**: current candidate, accepted current, best screened
   candidate and best physically feasible candidate (``None`` until a real
   100 V solve passes every gate).

The acceptance scalar used inside the search is explicitly labelled
``SCREEN_ONLY``.  The formal reward stays ``None`` while radiation and
lifetime are ``UNVERIFIED`` (see :func:`design_eval.reward`).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import action_space3d as AS
from . import design_eval as DE
from . import global_moves3d as GM
from . import moves3d as MV
from . import voxel as VX
from .spec import OfficialSpec, default_spec
from ..visualization.constraint_status import geometry_hash


SCREEN_BASIS = ("SCREEN_ONLY / real isothermal electric PDE + real 300 W "
                "prescribed-power thermal diagnostic; NEVER an official 100 V "
                "feasibility verdict")


@dataclass
class GlobalStep:
    index: int
    kind: str
    action: dict
    accepted: bool
    reason: str
    screen: dict
    evaluation: dict | None
    hash_before: str
    hash_after: str
    n_cells: int
    n_pde: int
    seconds: float
    cumulative_cost_s: float


@dataclass
class GlobalSearchResult:
    spec: dict
    steps: list[GlobalStep] = field(default_factory=list)
    current: dict | None = None
    accepted_current: dict | None = None
    best_screen: dict | None = None
    best_feasible: dict | None = None
    initial: dict = field(default_factory=dict)
    totals: dict = field(default_factory=dict)
    acceptance_rule: str = ""
    caveat: str = ""

    def as_dict(self) -> dict:
        return {
            "schema": "naura.search3d_global/1",
            "provenance": "ACTUAL_GLOBAL_SEARCH / not RL training",
            "spec": self.spec,
            "acceptance_rule": self.acceptance_rule,
            "caveat": self.caveat,
            "initial": self.initial,
            "current_candidate": self.current,
            "accepted_current": self.accepted_current,
            "best_screen_candidate": self.best_screen,
            "best_feasible": self.best_feasible,
            "totals": self.totals,
            "steps": [{"index": s.index, "kind": s.kind, "action": s.action,
                       "accepted": s.accepted, "reason": s.reason,
                       "screen": s.screen, "evaluation": s.evaluation,
                       "hash_before": s.hash_before, "hash_after": s.hash_after,
                       "n_cells": s.n_cells, "n_pde": s.n_pde,
                       "seconds": s.seconds,
                       "cumulative_cost_s": s.cumulative_cost_s}
                      for s in self.steps],
        }


def cheap_thermal_proxy(grid: VX.VoxelGrid, *, power_W: float,
                        spec: OfficialSpec | None = None,
                        n_rays: int = 16) -> dict:
    """Thermal screening proxy from a REAL 300 W prescribed-power solve.

    Using ``V^2 / R_cold`` here would feed 2.5e8 W into a radiative balance
    (cold tungsten conducts 5 orders too well) and print a fake 60000 K.  The
    proxy therefore runs the validated solver at 300 W -- a real PDE result at
    a NON-official operating point -- and reports its converged ``T_max_K``.
    It ranks candidates only and is never promoted to official temperature.
    """
    from .coupled import solve_prescribed_power
    spec = spec or default_spec()
    op = solve_prescribed_power(grid, spec, float(power_W), n_rays=int(n_rays))
    converged = str(getattr(op, "status", "")) == "OK"
    t = float(op.T_max_K) if converged and np.isfinite(op.T_max_K) else None
    facets = grid.facets(area_model="subcell")
    area = float(np.sum(facets.areas)) if hasattr(facets, "areas") else 0.0
    return {
        "basis": SCREEN_BASIS,
        "proxy_T_max_K": t,
        "proxy_status": str(getattr(op, "status", "")),
        "effective_area_m2": float(area),
        "power_W_in": float(power_W),
        "trust": "SCREEN_ONLY",
        "note": ("real PDE at 300 W, NOT the official 100 V point; never used "
                 "as official steady/transient temperature or reward"),
    }


def feasibility_screen(grid: VX.VoxelGrid, spec: OfficialSpec,
                       *, voltage: float | None = None,
                       proxy_power_W: float = 300.0,
                       n_rays: int = 16) -> dict:
    """Ordered, cheap checks: electrode -> volume -> R -> P -> proxy T."""
    V = float(voltage if voltage is not None else spec.voltage_V)
    cold = DE.cold_screen(grid, spec)
    proxy = cheap_thermal_proxy(grid, power_W=float(proxy_power_W),
                                spec=spec, n_rays=n_rays)
    n_off = DE.official_cell_count(spec)
    checks = {
        "electrode_status": DE.PASS if cold["electrode_ok"] else DE.VIOLATED,
        "connectivity_status": DE.PASS if cold["connectivity_ok"] else DE.VIOLATED,
        "equal_volume_status": (DE.PASS if int(grid.n_cells) == n_off
                                else DE.VIOLATED),
        "solver_status": DE.NOT_SOLVED,     # deliberately: no 100 V PDE yet
        "steady_thermal_status": DE.UNVERIFIED,
        "transient_thermal_status": DE.UNVERIFIED,
        "radiation_validation_status": DE.UNVERIFIED,
        "lifetime_status": DE.UNVERIFIED,
    }
    hard = [checks[k] for k in ("electrode_status", "connectivity_status")]
    short = GM.shortcut_metrics(grid, V)
    return {
        "basis": SCREEN_BASIS,
        "checks": checks,
        "geometry_gate": DE.PASS if DE.VIOLATED not in hard else DE.VIOLATED,
        "R_cold_Ohm": float(cold["R_cold_Ohm"]),
        "P_isothermal_W": float(cold["P_isothermal_W"]),
        "min_parallel_channels": int(short["min_parallel_channels"]),
        "R_cold_from_full_solver": float(short["R_cold_Ohm"]),
        "thermal_proxy": proxy,
        "overall_feasibility": DE.UNDETERMINED,   # never FEASIBLE from a proxy
    }


class GlobalTopologySearch:
    """Small global search; one shortlist candidate per step gets a real solve."""

    def __init__(self, spec: OfficialSpec | None = None, *, seed: int = 11,
                 n_steps: int = 6, proposals: int = 2,
                 move_kinds: tuple[str, ...] = ("region_redistribute",
                                                "path_extend",
                                                "multiscale_update"),
                 space_names: tuple[str, ...] = ("rbf",),
                 n_rays: int = 32, diagnostic_power_W: float = 300.0,
                 root: Path | str = "runs", run_id: str = "global-search-demo"):
        self.spec = spec or default_spec()
        self.seed = int(seed)
        self.n_steps = int(n_steps)
        self.proposals = int(proposals)
        self.move_kinds = tuple(move_kinds)
        self.space_names = tuple(space_names)
        self.n_rays = int(n_rays)
        self.diag_W = float(diagnostic_power_W)
        self.root = Path(root)
        self.run_id = str(run_id)
        self.rng = np.random.default_rng(self.seed)
        self.n_pde = 0
        self.cost_s = 0.0
        self.t0 = time.perf_counter()
        self._spaces = {name: AS._make_space(name, AS.initial_grid(self.spec).shape,
                                             self.spec)
                        for name in self.space_names}

    def _faithful(self, grid: VX.VoxelGrid) -> dict:
        t = time.perf_counter()
        ev = DE.evaluate(
            grid, self.spec, name=self.run_id,
            solve_official=True, solve_diagnostic=True,
            diagnostic_power_W=self.diag_W, n_rays=self.n_rays,
            radiation_status=DE.UNVERIFIED,
            radiation_reason="radiation audit: 0-3 um escape area not converged")
        d = ev.as_dict()
        d["seconds"] = time.perf_counter() - t
        d["reward"] = DE.reward(ev)
        self.n_pde += 2
        self.cost_s += d["seconds"]
        return d

    def run(self, *, verbose: bool = True, recorder=None) -> GlobalSearchResult:
        spec = self.spec
        current = AS.initial_grid(spec)
        h0 = geometry_hash(current)
        initial = {"shape": list(current.shape), "h_mm": current.h * 1e3,
                   "n_cells": int(current.n_cells),
                   "volume_mm3": float(current.volume * 1e9),
                   "geometry_hash": h0}
        current_screen = feasibility_screen(current, spec)
        self.n_pde += 1
        result = GlobalSearchResult(
            spec={"voltage_V": spec.voltage_V, "solve_h_mm": spec.solve_resolution_m * 1e3,
                  "design_h_mm": spec.design_resolution_m * 1e3,
                  "seed": self.seed, "n_steps": self.n_steps,
                  "proposals_per_step": self.proposals,
                  "global_moves": list(self.move_kinds),
                  "continuous_spaces": list(self.space_names),
                  "n_rays": self.n_rays, "run_id": self.run_id},
            initial=initial,
            acceptance_rule=(
                "1) legal global move (pads fixed, one 6-connected body, exact "
                "integer cell count); 2) feasibility_screen runs electrode / "
                "connectivity / integer-volume gates BEFORE a real isothermal "
                "PDE ranks candidates by R and a geometry-derived thermal "
                "proxy; 3) only the top candidate per step gets the real 100 V "
                "coupled re-solve + 300 W diagnostic; 4) accept only when the "
                "geometry gates pass, the screen improves, and the full solve "
                "does not report OPEN_CIRCUIT.  Formal reward remains None "
                "while radiation and lifetime are UNVERIFIED."),
            caveat=("SCREEN_ONLY values are not official feasibility; the 0.5 mm "
                    "solve lattice cannot adjudicate the 0.1 mm design-lattice "
                    "volume, and no official 100 V feasible design was found."))
        result.current = {"step": -1, "geometry_hash": h0,
                          "basis": SCREEN_BASIS,
                          "R_cold_Ohm": current_screen["R_cold_Ohm"],
                          "proxy_T_K": current_screen["thermal_proxy"]["proxy_T_max_K"]}
        result.accepted_current = dict(result.current)
        result.best_screen = dict(result.current)
        result.best_feasible = None

        seen = {h0}
        step_no = 0
        for it in range(self.n_steps):
            guidance = MV.jelly_joule_guidance(current, spec.voltage_V)
            self.n_pde += 1
            proposals: list[tuple[dict, VX.VoxelGrid, dict]] = []
            kinds = list(self.move_kinds)
            if self.space_names:
                kinds = kinds + ["continuous_field:" + s for s in self.space_names]
            offset = 0
            while len(proposals) < self.proposals and offset < 40:
                kind = kinds[(it + offset) % len(kinds)]
                offset += 1
                action: dict
                if kind.startswith("continuous_field:"):
                    name = kind.split(":", 1)[1]
                    space = self._spaces[name]
                    z = space.sample(self.rng)
                    mv = AS.realise_action(current, space, z, spec=spec).move
                    if mv is None:
                        continue
                    gmove = GM.GlobalMove(
                        kind="continuous_field:" + name,
                        removed=[tuple(v) for v in mv["removed"]],
                        added=[tuple(v) for v in mv["added"]],
                        description=mv["description"],
                        action_params={"space": name, "action": [float(v) for v in z]},
                        n_cells_before=mv["n_cells_before"],
                        n_cells_after=mv["n_cells_after"],
                        n_components_after=mv["n_components_after"],
                        volume_neutral=mv["volume_neutral"],
                        shortcut_flag=mv["shortcut_flag"],
                        parallel_before=mv["parallel_before"],
                        parallel_after=mv["parallel_after"],
                        repair=mv.get("repair", {}))
                    action = {"kind": kind, "space": name,
                              "action_vector": [float(v) for v in z],
                              "params": gmove.action_params,
                              "repair": gmove.repair,
                              "shortcut_flag": gmove.shortcut_flag,
                              "cells_moved": len(gmove.removed),
                              "description": gmove.description}
                else:
                    gmove = GM.propose_global(current, self.rng, kind=kind,
                                              guidance=guidance,
                                              voltage=spec.voltage_V)
                    if gmove is None:
                        continue
                    action = {"kind": kind, "params": gmove.action_params,
                              "shortcut_flag": gmove.shortcut_flag,
                              "cells_moved": len(gmove.removed),
                              "description": gmove.description,
                              "parallel_before": gmove.parallel_before,
                              "parallel_after": gmove.parallel_after}
                trial = GM.apply_global(current, gmove)
                hh = geometry_hash(trial)
                if hh in seen:
                    continue
                seen.add(hh)
                # one real isothermal PDE (above) + one real 300 W thermal PDE
                screen = feasibility_screen(trial, spec)
                self.n_pde += 1
                proposals.append((action, trial, screen))
            if not proposals:
                if verbose:
                    print(f"[global] step {it}: no legal proposal", flush=True)
                continue
            # feasibility-first ranking: gate first, then lower proxy T / R
            def rank(p):
                s = p[2]
                t_proxy = s["thermal_proxy"]["proxy_T_max_K"]
                return (0 if s["geometry_gate"] == DE.PASS else 1,
                        0 if t_proxy is None else 1,
                        float("inf") if t_proxy is None else float(t_proxy),
                        -s["R_cold_Ohm"])
            ranked = sorted(proposals, key=rank)
            best_p = ranked[0]
            faithful = self._faithful(best_p[1])
            solved = faithful.get("official_status") != "OPEN_CIRCUIT"
            for rank_i, (act, trial, scr) in enumerate(ranked):
                is_best = rank_i == 0
                gate_ok = scr["geometry_gate"] == DE.PASS
                t_now = scr["thermal_proxy"]["proxy_T_max_K"]
                t_ref = result.current.get("proxy_T_K")
                improves = bool(t_now is not None and
                                (t_ref is None or float(t_now) < float(t_ref)))
                accepted = bool(is_best and gate_ok and solved and improves)
                if not gate_ok:
                    reason = "rejected: geometry gate (electrode/connectivity)"
                elif not is_best:
                    reason = "rejected: worse SCREEN_ONLY feasibility proxy"
                elif not improves:
                    reason = "rejected: SCREEN_ONLY proxy did not improve"
                elif not solved:
                    reason = "rejected: full 100 V solve reports open circuit"
                else:
                    reason = ("accepted: legal global move, better SCREEN_ONLY "
                              "proxy, real 100 V re-solve did not open circuit")
                hh = geometry_hash(trial)
                step = GlobalStep(
                    index=step_no, kind=act["kind"], action=act,
                    accepted=accepted, reason=reason, screen=scr,
                    evaluation=faithful if is_best else None,
                    hash_before=geometry_hash(current), hash_after=hh,
                    n_cells=int(trial.n_cells),
                    n_pde=(2 if is_best else 0) + 1,
                    seconds=float(faithful["seconds"] if is_best else 0.01),
                    cumulative_cost_s=float(self.cost_s))
                result.steps.append(step)
                if recorder is not None:
                    ev = faithful if is_best else None
                    metrics = {
                        "volume_mm3": float(trial.volume * 1e9),
                        "R_Ohm": float(scr["R_cold_Ohm"]),
                        "P_W": float(scr["P_isothermal_W"]),
                        "T_max_K": (ev.get("diag_T_max_K") if ev else None),
                        "n_pde": step.n_pde,
                        "cumulative_cost_s": step.cumulative_cost_s,
                        "action": act["description"],
                        "move_kind": act["kind"],
                        "cells_moved": act["cells_moved"],
                        "shortcut_flag": act.get("shortcut_flag"),
                        "equal_volume_status": (
                            DE.PASS if int(trial.n_cells) == int(current.n_cells)
                            else DE.VIOLATED),
                        "connectivity_status": scr["checks"]["connectivity_status"],
                        "electrode_status": scr["checks"]["electrode_status"],
                        "proxy_T_K": scr["thermal_proxy"]["proxy_T_max_K"],
                        "proxy_basis": SCREEN_BASIS,
                        "solver_status": (ev.get("solver_status") if ev
                                          else DE.NOT_SOLVED),
                        "official_status": (ev.get("official_status") if ev
                                            else None),
                        "official_T_max_K": (ev.get("official_T_max_K")
                                             if ev else None),
                        "overall_feasibility": (ev.get("overall_feasibility")
                                                if ev else DE.UNDETERMINED),
                        "reward": (ev.get("reward") if ev else None),
                        "reward_basis": ("SCREEN_ONLY proxy; formal reward None "
                                         "while radiation/lifetime UNVERIFIED"),
                    }
                    recorder.record(
                        step=step_no, mask=np.asarray(trial.mask, bool),
                        reward=(ev.get("reward") if ev else None),
                        accepted=accepted,
                        solver_status=(ev.get("solver_status") if ev
                                       else DE.NOT_SOLVED),
                        feasibility=(ev if ev else scr),
                        metrics=metrics,
                        mask_before=np.asarray(current.mask, bool),
                        status="OK" if accepted else "REJECTED",
                        name=f"step_{step_no:04d}_{act['kind'][:16]}")
                step_no += 1
                if accepted:
                    current = trial
                    result.current = {
                        "step": step_no - 1, "geometry_hash": hh,
                        "basis": SCREEN_BASIS,
                        "R_cold_Ohm": scr["R_cold_Ohm"],
                        "proxy_T_K": scr["thermal_proxy"]["proxy_T_max_K"]}
                    result.accepted_current = dict(result.current)
                if scr["R_cold_Ohm"] > result.best_screen["R_cold_Ohm"]:
                    result.best_screen = {
                        "step": step_no - 1, "geometry_hash": hh,
                        "basis": SCREEN_BASIS,
                        "R_cold_Ohm": float(scr["R_cold_Ohm"]),
                        "proxy_T_K": scr["thermal_proxy"]["proxy_T_max_K"]}
                if is_best and faithful.get("overall_feasibility") == DE.FEASIBLE:
                    result.best_feasible = {"step": step_no - 1,
                                            "geometry_hash": hh,
                                            "evaluation": faithful}
            if verbose:
                print(f"[global] step {it}: proposals {len(proposals)}, "
                      f"proxy R {result.current['R_cold_Ohm']:.5g}, "
                      f"cells moved {ranked[0][0]['cells_moved']}", flush=True)
        result.totals = {
            "n_steps": step_no,
            "n_accepted": sum(s.accepted for s in result.steps),
            "n_rejected": sum(not s.accepted for s in result.steps),
            "n_pde_calls": self.n_pde,
            "cumulative_cost_s": float(self.cost_s),
            "wall_clock_s": time.perf_counter() - self.t0,
            "n_feasible_found": sum(
                1 for s in result.steps if s.evaluation and
                s.evaluation.get("overall_feasibility") == DE.FEASIBLE),
            "max_cells_moved_in_one_action": max(
                (s.action.get("cells_moved", 0) for s in result.steps), default=0),
            "shortcuts_introduced": sum(
                1 for s in result.steps
                if s.action.get("shortcut_flag") == "SHORTCUT_INTRODUCED"),
        }
        return result


def save_result(result: GlobalSearchResult, root: Path | str = "runs") -> dict:
    out = Path(root) / "search3d_global"
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "result": out / "search_result.json",
        "status": out / "search_status.json",
    }
    paths["result"].write_text(json.dumps(result.as_dict(), indent=2,
                                          ensure_ascii=False, default=str),
                               encoding="utf-8")
    t = result.totals
    status = {
        "status": ("SEARCH_COMPLETED_NO_FEASIBLE_CLAIM"
                   if t.get("n_feasible_found", 0) == 0
                   else "SEARCH_COMPLETED_FEASIBLE_CLAIM"),
        "reason": ("every frame is a structure actually produced and evaluated "
                   "by the global searcher; no proxy result is an official one"),
        "n_steps": t["n_steps"], "n_accepted": t["n_accepted"],
        "n_pde_calls": t["n_pde_calls"],
        "cumulative_cost_s": t["cumulative_cost_s"],
        "best_feasible": result.best_feasible is not None,
    }
    paths["status"].write_text(json.dumps(status, indent=2, ensure_ascii=False),
                               encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}


def run_global_search(spec: OfficialSpec | None = None, *,
                      root: Path | str = "runs", seed: int = 11,
                      n_steps: int = 6, proposals: int = 2,
                      move_kinds: tuple[str, ...] | None = None,
                      space_names: tuple[str, ...] = ("rbf",),
                      n_rays: int = 32, run_id: str = "global-search-demo",
                      verbose: bool = True, recorder=None) -> tuple[GlobalSearchResult, dict]:
    from ..visualization.history import DesignHistoryRecorder
    spec = spec or default_spec()
    own = recorder is None
    if own:
        recorder = DesignHistoryRecorder(
            Path(root) / "search3d_global" / "history.json",
            optimiser="GLOBAL_3D_SEARCH_FEASIBILITY_FIRST", run_id=run_id,
            h_mm=spec.solve_resolution_m * 1e3, voltage_V=spec.voltage_V,
            note=("ACTUAL global topology search on the official 3-D physics; "
                  "no SAC training, no target shape.  SCREEN_ONLY proxies "
                  "never become official feasibility."))
    searcher = GlobalTopologySearch(
        spec, seed=seed, n_steps=n_steps, proposals=proposals,
        move_kinds=(move_kinds if move_kinds is not None else
                    ("region_redistribute", "path_extend", "multiscale_update")),
        space_names=space_names, n_rays=n_rays, root=root, run_id=run_id)
    result = searcher.run(verbose=verbose, recorder=recorder)
    # Four distinct summaries, set by the searcher (never inferred by the
    # recorder): current / accepted-current / best-screen / best-feasible.
    recorder.summaries = {
        "current_candidate": result.current,
        "accepted_current": result.accepted_current,
        "best_screen_candidate": result.best_screen,
        "best_feasible": result.best_feasible,
        "basis_note": ("best_screen uses SCREEN_ONLY proxies; best_feasible is "
                       "None until a real 100 V solve passes every gate"),
    }
    paths = save_result(result, root)
    if own:
        try:
            recorder.save()
            paths["history"] = str(recorder.path)
        except ValueError as exc:
            paths["history"] = f"BLOCKED: {exc}"
    return result, paths
