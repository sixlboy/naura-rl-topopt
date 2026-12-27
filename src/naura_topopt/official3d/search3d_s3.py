"""Phase-9s3 — three-level screening on the 0.1 mm design lattice.

Level 1  geometry / circuit topology on the design grid (no PDE).
Level 2  real 3-D isothermal electric PDE on guarded coarse and medium grids.
Level 3  real 100 V coupled electro-thermal re-check of shortlisted candidates.

Every level records its own wall time and PDE count.  An unverified proxy is
never promoted to an official verdict: ``best_feasible`` stays ``None`` until a
100 V solve passes every gate, and the formal reward stays ``None`` while
radiation and lifetime are UNVERIFIED.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import action_space3d as AS
from . import coupled as CP
from . import design_eval as DE
from . import electric as EL
from . import global_moves3d as GM
from . import multires3d as MR
from . import moves3d as MV
from . import voxel as VX
from .spec import OfficialSpec, default_spec
from ..visualization.constraint_status import geometry_hash, official_cells

SCREEN_BASIS = ("SCREEN_ONLY / design-lattice geometry + guarded real isothermal "
                "PDE on 0.5 mm and 0.2 mm grids; never an official 100 V verdict")


# ---------------------------------------------------------------------------
# level 1 - geometry and topology on the DESIGN lattice
# ---------------------------------------------------------------------------
def level1_geometry(design: VX.VoxelGrid,
                    spec: OfficialSpec | None = None) -> dict:
    t0 = time.perf_counter()
    spec = spec or default_spec()
    dm = MR.design_metrics(design, spec)
    path = dm["path"]
    checks = {
        "equal_volume_status": DE.PASS if dm["equal_volume"] else DE.VIOLATED,
        "connectivity_status": DE.PASS if dm["connectivity_ok"] else DE.VIOLATED,
        "electrode_status": DE.PASS if dm["electrode_ok"] else DE.VIOLATED,
        "electrode_fixed_status": DE.PASS if dm["fixed_preserved"] else DE.VIOLATED,
        "isolation_gap_status": (DE.PASS if path["min_gap_cells"] is not None
                                 and path["min_gap_cells"] >= 2 else DE.UNVERIFIED),
        "conductor_width_status": (DE.PASS if path["min_conductor_width_cells"]
                                   is not None and
                                   path["min_conductor_width_cells"] >= 2
                                   else DE.UNVERIFIED),
    }
    hard = ("equal_volume_status", "connectivity_status",
            "electrode_status", "electrode_fixed_status")
    return {
        "level": 1, "basis": "0.1 mm DESIGN lattice; exact integer checks",
        "status": DE.PASS if all(checks[k] == DE.PASS for k in hard)
                  else DE.VIOLATED,
        "checks": checks, "metrics": dm,
        "seconds": time.perf_counter() - t0, "n_pde": 0,
        "geometry_hash": dm["geometry_hash"],
    }


# ---------------------------------------------------------------------------
# level 2 - real electric PDE, guarded by design->coarse topology
# ---------------------------------------------------------------------------
def level2_electric(design: VX.VoxelGrid,
                    spec: OfficialSpec | None = None, *,
                    voltage: float = 100.0) -> dict:
    t0 = time.perf_counter()
    spec = spec or default_spec()
    conv = MR.resistance_convergence(design, spec=spec, voltage=float(voltage))
    rows = conv["resolutions"]
    coarse, medium = rows["coarse"], rows["medium"]
    usable = [r for r in (medium, coarse)
              if r["status"] == "OK" and r.get("R_cold_Ohm") is not None]
    r_screen = medium["R_cold_Ohm"] if medium["status"] == "OK" else (
        coarse["R_cold_Ohm"] if coarse["status"] == "OK" else None)
    n_pde = int(coarse["n_pde"] + medium["n_pde"])
    status = "OK" if usable else "BLOCKED_TOPOLOGY"
    return {
        "level": 2, "basis": SCREEN_BASIS,
        "status": status,
        "R_screen_Ohm": r_screen,
        "rank_grid": ("medium" if medium["status"] == "OK" else
                      ("coarse" if coarse["status"] == "OK" else None)),
        "convergence": conv,
        "shortcut_flag": ("NONPHYSICAL_CONTACT" if any(
            r.get("guard", {}).get("phantom_edges", 0) > 0
            for r in (coarse, medium)) else "NONE"),
        "seconds": time.perf_counter() - t0, "n_pde": n_pde,
        "geometry_hash": MR.design_metrics(design, spec)["geometry_hash"],
    }


# ---------------------------------------------------------------------------
# level 3 - official 100 V coupled re-check, design gates kept separate
# ---------------------------------------------------------------------------
def _official_with_design_gates(grid: VX.VoxelGrid, design: VX.VoxelGrid,
                                l1: dict, spec: OfficialSpec,
                                official_op, diag_op, seconds: float) -> dict:
    """Evaluate on the PDE grid but decide volume/topology on the design grid.

    The coarse grid has fewer cells than the official count by construction;
    using its cell count as the equal-volume gate would make every candidate
    infeasible for a discretisation reason, which is not the official test.
    """
    ev = DE.decide(grid, spec, official_op=official_op, diag_op=diag_op,
                   n_official_cells=official_cells(spec), seconds=seconds,
                   radiation_status=DE.UNVERIFIED,
                   radiation_reason="0-3 um escape area not converged")
    d = ev.as_dict()
    d["equal_volume_status"] = l1["checks"]["equal_volume_status"]
    d["connectivity_status"] = l1["checks"]["connectivity_status"]
    d["electrode_status"] = l1["checks"]["electrode_status"]
    d["n_cells"] = int(design.n_cells)
    d["n_official_cells"] = int(official_cells(spec))
    d["volume_mm3"] = float(design.volume * 1e9)
    gates = [d[g] for g in DE.GATES]
    if DE.VIOLATED in gates:
        d["overall_feasibility"] = DE.INFEASIBLE
    elif DE.UNVERIFIED in gates:
        d["overall_feasibility"] = DE.UNDETERMINED
    else:
        d["overall_feasibility"] = DE.FEASIBLE
    d["reward"] = None  # radiation / lifetime remain UNVERIFIED
    d["detail"] = dict(d.get("detail") or {})
    d["detail"]["physics_grid_pitch_mm"] = float(grid.h) * 1e3
    d["detail"]["volume_gate_basis"] = "0.1 mm design lattice, not the PDE grid"
    return d


def level3_official(design: VX.VoxelGrid, spec: OfficialSpec | None = None, *,
                    l1: dict | None = None, resolution: str = "coarse",
                    n_rays: int = 16,
                    diagnostic_power_W: float = 300.0,
                    run_diagnostic: bool = True) -> dict:
    t0 = time.perf_counter()
    spec = spec or default_spec()
    l1 = l1 or level1_geometry(design, spec)
    grid, guard = MR.electric_grid(design, resolution=resolution, spec=spec)
    used = resolution
    if grid is None and resolution == "coarse":
        # a thin corridor may be unrepresentable at 0.5 mm; the real 100 V
        # re-check then moves to the gap-resolving 0.2 mm grid instead of
        # silently skipping the official solve
        grid, guard = MR.electric_grid(design, resolution="medium", spec=spec)
        used = "medium_fallback"
    if grid is None:
        return {"level": 3, "status": guard.get("status", "BLOCKED_TOPOLOGY"),
                "guard": guard, "seconds": time.perf_counter() - t0,
                "n_pde": 0, "overall_feasibility": DE.UNDETERMINED,
                "official_status": None}
    from .radiation import RadiationModel
    rad_note = "dense view factors"
    try:
        rad = RadiationModel(grid, n_rays=int(n_rays))
    except ValueError as exc:
        if "dense radiosity limit" not in str(exc):
            raise
        # the medium grid has >9000 radiating facets; the documented sparse
        # far-field option keeps the solve real but is still UNVERIFIED
        rad = RadiationModel(grid, n_rays=int(n_rays), far_field_cells=8.0)
        rad_note = "sparse far-field view factors (>8 cells dropped), UNVERIFIED"
    op = CP.solve_operating_point(grid, spec, voltage=float(spec.voltage_V),
                                  rad=rad, n_rays=int(n_rays),
                                  label="OFFICIAL_100V_S3")
    diag = (CP.solve_prescribed_power(grid, spec, float(diagnostic_power_W),
                                      rad=rad, n_rays=int(n_rays))
            if run_diagnostic else None)
    ev = _official_with_design_gates(grid, design, l1, spec, op, diag,
                                     time.perf_counter() - t0)
    return {
        "level": 3, "status": "OK", "guard": guard,
        "grid_resolution_used": used,
        "radiation_model": rad_note,
        "grid_pitch_mm": float(grid.h) * 1e3,
        "n_pde": 2 if diag is not None else 1,
        "seconds": time.perf_counter() - t0,
        "evaluation": ev,
        "overall_feasibility": ev["overall_feasibility"],
        "official_status": ev["official_status"],
        "official_T_max_K": ev["official_T_max_K"],
        "reward": ev["reward"],
    }


def evaluate_design(design: VX.VoxelGrid, spec: OfficialSpec | None = None, *,
                    l3: bool = True, resolution: str = "coarse") -> dict:
    spec = spec or default_spec()
    t0 = time.perf_counter()
    g1 = level1_geometry(design, spec)
    g2 = level2_electric(design, spec)
    g3 = (level3_official(design, spec, l1=g1, resolution=resolution)
          if l3 and g1["status"] == DE.PASS and g2["status"] == "OK"
          else {"level": 3, "status": "SKIPPED_GATE", "n_pde": 0,
                "seconds": 0.0, "overall_feasibility": DE.UNDETERMINED,
                "official_status": None})
    return {
        "level1": g1, "level2": g2, "level3": g3,
        "seconds": time.perf_counter() - t0,
        "n_pde": g1["n_pde"] + g2["n_pde"] + g3["n_pde"],
        "basis": SCREEN_BASIS,
    }


# ---------------------------------------------------------------------------
# upscale a 9s2 coarse proposal onto the design lattice
# ---------------------------------------------------------------------------
def upscale_to_design(coarse: VX.VoxelGrid,
                      spec: OfficialSpec | None = None) -> VX.VoxelGrid:
    spec = spec or default_spec()
    proto = MR.design_grid(spec)
    k = int(round((spec.solve_resolution_m / spec.design_resolution_m)))
    m = np.asarray(coarse.mask, bool)
    rep = lambda a: np.repeat(np.repeat(np.repeat(np.asarray(a, bool), k, 0),
                                       k, 1), k, 2)
    out = rep(m)
    if out.shape != proto.shape:
        raise ValueError(f"upscaled shape {out.shape} != design {proto.shape}")
    meta = dict(proto.meta)
    meta["fixed"] = rep(np.asarray(coarse.meta["fixed"], bool))
    meta["designable"] = proto.meta["designable"].copy()
    meta["envelope"] = proto.meta["envelope"].copy()
    meta["kind"] = "upscaled_from_0p5mm_proposal"
    return VX.VoxelGrid(out, proto.h, proto.origin, meta)


def propose_design_action(design: VX.VoxelGrid, rng: np.random.Generator,
                          spec: OfficialSpec | None = None, *,
                          use_spaces: bool = True) -> tuple[VX.VoxelGrid | None, dict]:
    """One shape-agnostic design-lattice proposal + its real action record."""
    spec = spec or default_spec()
    widths = (7, 9, 11, 15, 21)
    kind = "reservoir_constriction" if (not use_spaces or
                                        rng.random() < 0.55) else "continuous_field"
    if kind == "reservoir_constriction":
        w = int(widths[int(rng.integers(len(widths)))])
        field = np.zeros(design.shape, float)
        g, rep = MR.reservoir_constriction(design, field, rng, spec=spec,
                                           width_cells=w)
        if g is None:
            return None, {"kind": kind, "status": rep.get("status", "FAILED")}
        action = {"kind": kind, "params": rep["action_params"],
                  "cells_moved": rep["cells_moved"],
                  "shortcut_flag": rep["shortcut_flag"],
                  "description": rep["description"],
                  "design_metrics": rep["design_metrics"]}
        return g, action
    name = ("rbf", "local", "neural")[int(rng.integers(3))]
    shape = design.shape
    if name == "rbf":
        space = AS.MultiScaleRBF(shape, spec=spec, levels=1, coarse=2,
                                 sigma_cells=10.0)
    elif name == "local":
        space = AS.LocalBasisField(shape, spec=spec, blocks=(3, 3, 4))
    else:
        space = AS.ImplicitNeuralField(shape, spec=spec, latent_dim=8)
    z = space.sample(rng)
    t0 = time.perf_counter()
    field = space.field(z)
    g, rep = MR.gap_aware_materialise(design, field, spec=spec,
                                      min_gap_cells=3, seed=int(rng.integers(1 << 30)))
    action = {"kind": "continuous_field:" + name, "space": name,
              "action_vector": [float(v) for v in z],
              "field_seconds": time.perf_counter() - t0,
              "status": rep["status"]}
    if g is None:
        return None, action
    action.update({"cells_moved": int(np.count_nonzero(
                       np.asarray(g.mask) != np.asarray(design.mask))),
                   "shortcut_flag": rep["shortcut_flag"],
                   "repairs": rep["repairs"],
                   "description": f"gap-aware materialisation of {name} field",
                   "design_metrics": rep["design_metrics"]})
    return g, action


# ---------------------------------------------------------------------------
# audit of the six 9s2 global moves on the design lattice
# ---------------------------------------------------------------------------
def audit_global_moves(spec: OfficialSpec | None = None, *, seed: int = 7) -> dict:
    """Measured expressiveness of the six inherited global actions."""
    spec = spec or default_spec()
    coarse0 = AS.initial_grid(spec)
    design0 = MR.design_grid(spec)
    rng = np.random.default_rng(seed)
    guidance = MV.jelly_joule_guidance(coarse0, spec.voltage_V)
    rows: dict[str, dict] = {}
    for kind in GM.GLOBAL_KINDS:
        field = (np.asarray(AS.ImplicitNeuralField(coarse0.shape).sample(rng))
                 if kind == "implicit_field_update" else None)
        mv = GM.propose_global(coarse0, rng, kind=kind, guidance=guidance,
                               field=field, voltage=spec.voltage_V)
        if mv is None:
            rows[kind] = {"status": "NO_LEGAL_PROPOSAL"}
            continue
        try:
            cg = GM.apply_global(coarse0, mv)
            dg = upscale_to_design(cg, spec)
        except (ValueError, AssertionError) as exc:
            rows[kind] = {"status": "ILLEGAL_ON_REVALIDATION",
                          "reason": str(exc)[:160]}
            continue
        dm = MR.design_metrics(dg, spec)
        g2, guard2 = MR.electric_grid(dg, resolution="medium", spec=spec)
        r = (float(EL.solve_electric(g2, spec.voltage_V).resistance_Ohm)
             if g2 is not None else None)
        p = dm["path"]
        rows[kind] = {
            "status": "OK",
            "cells_moved": len(mv.removed) * int(
                round(spec.solve_resolution_m / spec.design_resolution_m)) ** 3,
            "fraction_of_billet_moved_pct": len(mv.removed) / coarse0.n_cells * 100.0,
            "geodesic_min_cells": p["geodesic_min_cells"],
            "tortuosity": p["tortuosity"],
            "min_cross_section_cells": p["min_cross_section_cells"],
            "min_xy_branches": p["min_xy_branches"],
            "R_medium_Ohm": r,
            "gain_vs_initial": (r / 4.14e-5 if r else None),
            "connectivity_ok": dm["connectivity_ok"],
            "min_gap_cells": p["min_gap_cells"],
            "shortcut_flag": mv.shortcut_flag,
            "phantom_edges": guard2.get("phantom_edges"),
            "medium_rankable": guard2.get("rankable_by_coarse_resistance"),
            "hash_after": dm["geometry_hash"],
        }
    hashes = [r.get("hash_after") for r in rows.values()]
    return {
        "schema": "naura.s3_global_move_audit/1",
        "basis": ("each inherited 9s2 move applied once, block-upscaled to the "
                  "0.1 mm design lattice and verified there; R from a guarded "
                  "0.2 mm real electric PDE (SCREEN_ONLY)"),
        "initial_R_medium_Ohm": 4.14e-5,
        "geometric_independence": {
            "n_unique_hashes": len(set(h for h in hashes if h)),
            "n_actions": len(hashes),
        },
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# continuous action interface probe on the design lattice
# ---------------------------------------------------------------------------
def probe_action_spaces(spec: OfficialSpec | None = None, *, n: int = 4,
                        seed: int = 13) -> dict:
    spec = spec or default_spec()
    design = MR.design_grid(spec)
    rng = np.random.default_rng(seed)
    out: dict[str, dict] = {}
    for name in ("rbf", "local", "neural"):
        if name == "rbf":
            space = AS.MultiScaleRBF(design.shape, spec=spec, levels=1,
                                     coarse=2, sigma_cells=10.0)
        elif name == "local":
            space = AS.LocalBasisField(design.shape, spec=spec, blocks=(3, 3, 4))
        else:
            space = AS.ImplicitNeuralField(design.shape, spec=spec, latent_dim=8)
        rows = []
        for i in range(int(n)):
            z = space.sample(rng)
            field = np.asarray(space.field(z), float)
            g, rep = MR.gap_aware_materialise(design, field, spec=spec,
                                              min_gap_cells=3, seed=1000 + i)
            row = {"action_dim": space.dim, "status": rep["status"],
                   "hash_after": rep.get("hash_after"),
                   "connectivity_ok": (rep.get("design_metrics") or {}).get(
                       "connectivity_ok"),
                   "n_repairs": len(rep.get("repairs", [])),
                   "shortcut_flag": rep.get("shortcut_flag"),
                   "seconds": 0.0}
            if g is not None:
                g2, guard = MR.electric_grid(g, resolution="medium", spec=spec)
                if g2 is not None:
                    t0 = time.perf_counter()
                    es = EL.solve_electric(g2, spec.voltage_V)
                    row["R_medium_Ohm"] = float(es.resistance_Ohm)
                    row["pde_seconds"] = time.perf_counter() - t0
                    row["medium_rankable"] = True
                else:
                    row["medium_rankable"] = False
                row["cells_changed"] = int(np.count_nonzero(
                    np.asarray(g.mask) != np.asarray(design.mask)))
            rows.append(row)
        hashes = [r["hash_after"] for r in rows if r["hash_after"]]
        rs = [r["R_medium_Ohm"] for r in rows if "R_medium_Ohm" in r]
        out[name] = {
            "action_dim": space.dim, "n_actions": len(rows),
            "n_legal": sum(r["status"] == "OK" for r in rows),
            "n_unique_hashes": len(set(hashes)),
            "unique_hash_fraction": len(set(hashes)) / max(len(hashes), 1),
            "n_repaired": sum(r["n_repairs"] > 1 for r in rows),
            "n_shortcut_flags": sum(r.get("shortcut_flag") == "SHORTCUT_INTRODUCED"
                                    for r in rows),
            "R_direction_up": sum(r > 4.14e-5 for r in rs),
            "R_direction_down": sum(r <= 4.14e-5 for r in rs),
            "mean_R_Ohm": float(np.mean(rs)) if rs else None,
            "mean_pde_seconds": float(np.mean([r["pde_seconds"] for r in rows
                                               if "pde_seconds" in r]))
                                if any("pde_seconds" in r for r in rows) else 0.0,
            "note": ("low-dimensional collapse is measured as unique geometry "
                     "hashes / legal actions; R is SCREEN_ONLY on a guarded "
                     "0.2 mm mesh"),
            "rows": rows,
        }
    return {"schema": "naura.s3_action_probe/1", "probes": out}


# ---------------------------------------------------------------------------
# short real search
# ---------------------------------------------------------------------------
@dataclass
class S3Step:
    index: int
    action: dict
    l1: dict
    l2: dict
    l3: dict
    accepted: bool
    reason: str
    hash_design: str
    hash_before: str
    n_cells: int
    n_pde: int
    seconds: float
    cumulative_cost_s: float

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in (
            "index", "action", "l1", "l2", "l3", "accepted", "reason",
            "hash_design", "hash_before", "n_cells", "n_pde", "seconds",
            "cumulative_cost_s")}


@dataclass
class S3Result:
    spec: dict
    initial: dict
    steps: list[S3Step] = field(default_factory=list)
    current: dict | None = None
    best_screen: dict | None = None
    best_feasible: dict | None = None
    totals: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "schema": "naura.search3d_s3/1",
            "provenance": "ACTUAL_S3_DESIGN_LATTICE_SEARCH / not RL training",
            "spec": self.spec, "initial": self.initial,
            "current_candidate": self.current,
            "best_screen_candidate": self.best_screen,
            "best_feasible": self.best_feasible,
            "totals": self.totals,
            "steps": [s.as_dict() for s in self.steps],
        }


def run_s3_search(spec: OfficialSpec | None = None, *, root: Path | str = "runs",
                  seed: int = 17, n_steps: int = 4, proposals: int = 2,
                  l3_resolution: str = "coarse", recorder=None,
                  verbose: bool = True) -> tuple[S3Result, dict]:
    spec = spec or default_spec()
    root = Path(root)
    from ..visualization.history import DesignHistoryRecorder
    own = recorder is None
    if own:
        recorder = DesignHistoryRecorder(
            root / "search3d_s3" / "history.json",
            optimiser="DESIGN_LATTICE_S3_FEASIBILITY_FIRST", run_id="s3-search",
            h_mm=float(spec.solve_resolution_m) * 1e3, voltage_V=spec.voltage_V,
            note=("ACTUAL 0.1 mm design-lattice search; animation masks are "
                  "guarded 0.5 mm representations of the real design solids; "
                  "SCREEN_ONLY proxies never become official feasibility"))
    rng = np.random.default_rng(seed)
    design = MR.design_grid(spec)
    l1_0 = level1_geometry(design, spec)
    l2_0 = level2_electric(design, spec)
    n_pde = l2_0["n_pde"]
    cost = l2_0["seconds"] + l1_0["seconds"]
    h0 = l1_0["geometry_hash"]
    result = S3Result(
        spec={"voltage_V": spec.voltage_V, "design_h_mm": 0.1,
              "solve_h_mm": 0.5, "verification_h_mm": 0.2,
              "seed": seed, "n_steps": n_steps, "proposals": proposals,
              "l3_resolution": l3_resolution},
        initial={"n_cells": int(design.n_cells), "geometry_hash": h0,
                 "volume_mm3": float(design.volume * 1e9),
                 "analytic_volume_mm3": float(spec.volume_mm3),
                 "R_screen_Ohm": l2_0["R_screen_Ohm"]},
        current={"step": -1, "hash": h0, "R_screen_Ohm": l2_0["R_screen_Ohm"]},
        best_screen={"step": -1, "hash": h0, "R_screen_Ohm": l2_0["R_screen_Ohm"]},
        best_feasible=None)
    seen = {h0}
    step_no = 0
    t_start = time.perf_counter()
    for it in range(int(n_steps)):
        proposals_rows: list[tuple[VX.VoxelGrid, dict, dict, dict]] = []
        attempts = 0
        while len(proposals_rows) < int(proposals) and attempts < 4 * int(proposals):
            attempts += 1
            t_attempt = time.perf_counter()
            trial, action = propose_design_action(design, rng, spec)
            if trial is None:
                cost += time.perf_counter() - t_attempt
                continue
            if action.get("shortcut_flag") == "SHORTCUT_INTRODUCED":
                # the design->coarse guard measured a new phantom bypass; such
                # a repair is not allowed into the shortlist
                cost += time.perf_counter() - t_attempt
                continue
            hh = MR.design_metrics(trial, spec)["geometry_hash"]
            if hh in seen:
                cost += time.perf_counter() - t_attempt
                continue
            l1 = level1_geometry(trial, spec)
            if l1["status"] != DE.PASS:
                cost += time.perf_counter() - t_attempt
                continue
            l2 = level2_electric(trial, spec)
            cost += time.perf_counter() - t_attempt
            n_pde += int(l2["n_pde"])
            if l2["status"] != "OK":
                continue
            seen.add(hh)
            proposals_rows.append((trial, action, l1, l2))
        if not proposals_rows:
            if verbose:
                print(f"[s3] step {it}: no legal proposal", flush=True)
            continue
        ranked = sorted(proposals_rows,
                        key=lambda p: (-(p[3]["R_screen_Ohm"] or 0.0)))
        best = ranked[0]
        l3 = level3_official(best[0], spec, l1=best[2],
                             resolution=l3_resolution)
        n_pde += l3["n_pde"]
        cost += l3["seconds"]
        r_ref = result.current["R_screen_Ohm"]
        r_new = best[3]["R_screen_Ohm"]
        improves = bool(r_new is not None and
                        (r_ref is None or r_new > r_ref))
        for rank_i, (trial, action, l1, l2) in enumerate(ranked):
            is_best = rank_i == 0
            ev3 = l3 if is_best else {"n_pde": 0, "seconds": 0.0,
                                      "overall_feasibility": DE.UNDETERMINED,
                                      "official_status": None}
            accepted = bool(is_best and improves and
                            ev3.get("official_status") != "OPEN_CIRCUIT")
            if not is_best:
                reason = "rejected: worse SCREEN_ONLY design-lattice R"
            elif not improves:
                reason = "rejected: SCREEN_ONLY R did not improve"
            elif ev3.get("official_status") == "OPEN_CIRCUIT":
                reason = "rejected: real 100 V solve reports open circuit"
            else:
                reason = ("accepted: legal design-lattice action, better "
                          "guarded SCREEN_ONLY R, real 100 V re-solve conducted")
            st = S3Step(
                index=step_no, action=action, l1=l1, l2=l2, l3=ev3,
                accepted=accepted, reason=reason,
                hash_design=l1["geometry_hash"],
                hash_before=MR.design_metrics(design, spec)["geometry_hash"],
                n_cells=int(trial.n_cells),
                n_pde=int(l2["n_pde"] + ev3["n_pde"]),
                seconds=float(l2["seconds"] + ev3["seconds"]),
                cumulative_cost_s=float(cost))
            result.steps.append(st)
            if recorder is not None:
                # animation mask: a guarded 0.5 mm representation of the REAL
                # design solid, never a synthetic interpolation
                cmask, guard = MR.coarsen_guard(trial, 5, spec=spec)
                co, _ = MR.coarsen_guard(design, 5, spec=spec)
                ev = ev3.get("evaluation") if is_best else None
                metrics = {
                    "volume_mm3": float(trial.volume * 1e9),
                    "R_Ohm": float(l2["R_screen_Ohm"] or 0.0),
                    "P_W": float(l2["convergence"]["resolutions"][
                        l2["rank_grid"]]["P_isothermal_W"]),
                    "T_max_K": ev.get("diag_T_max_K") if ev else None,
                    "n_pde": st.n_pde, "cumulative_cost_s": st.cumulative_cost_s,
                    "action": action.get("description", action["kind"]),
                    "move_kind": action["kind"],
                    "cells_moved": action.get("cells_moved", 0),
                    "shortcut_flag": action.get("shortcut_flag"),
                    "equal_volume_status": l1["checks"]["equal_volume_status"],
                    "connectivity_status": l1["checks"]["connectivity_status"],
                    "electrode_status": l1["checks"]["electrode_status"],
                    "proxy_T_K": (ev.get("diag_T_max_K") if ev else None),
                    "proxy_basis": SCREEN_BASIS,
                    "solver_status": (ev.get("solver_status") if ev
                                      else DE.NOT_SOLVED),
                    "official_status": (ev.get("official_status") if ev else None),
                    "official_T_max_K": (ev.get("official_T_max_K") if ev
                                         else None),
                    "overall_feasibility": (ev.get("overall_feasibility") if ev
                                            else DE.UNDETERMINED),
                    "reward": None,
                    "reward_basis": "formal reward None: radiation/lifetime UNVERIFIED",
                    "design_geometry_hash": l1["geometry_hash"],
                    "design_lattice": "0.1 mm; animation mask is a guarded coarse view",
                    "phantom_edges": guard["phantom_edges"],
                    "medium_R_Ohm": l2["convergence"]["resolutions"]["medium"][
                        "R_cold_Ohm"],
                    "rank_grid": l2["rank_grid"],
                }
                recorder.record(
                    step=step_no, mask=np.asarray(cmask.mask, bool),
                    reward=None, accepted=accepted,
                    solver_status=(ev.get("solver_status") if ev
                                   else DE.NOT_SOLVED),
                    feasibility=(ev if ev else {
                        "overall_feasibility": DE.UNDETERMINED,
                        "basis": SCREEN_BASIS}),
                    metrics=metrics,
                    mask_before=np.asarray(co.mask, bool),
                    status="OK" if accepted else "REJECTED",
                    name=f"step_{step_no:04d}_{action['kind'][:16]}")
            step_no += 1
            if accepted:
                design = trial
                result.current = {"step": step_no - 1, "hash": l1["geometry_hash"],
                                  "R_screen_Ohm": r_new}
            if r_new is not None and (result.best_screen["R_screen_Ohm"] is None or
                                      r_new > result.best_screen["R_screen_Ohm"]):
                result.best_screen = {"step": step_no - 1,
                                      "hash": l1["geometry_hash"],
                                      "R_screen_Ohm": r_new}
            if is_best and l3.get("overall_feasibility") == DE.FEASIBLE:
                result.best_feasible = {"step": step_no - 1,
                                        "hash": l1["geometry_hash"],
                                        "evaluation": l3}
        if verbose:
            print(f"[s3] step {it}: proposals {len(proposals_rows)}, "
                  f"R_screen {result.current['R_screen_Ohm']:.5g}, "
                  f"cells_moved {best[1].get('cells_moved', 0)}", flush=True)
    result.totals = {
        "n_steps": step_no,
        "n_accepted": sum(s.accepted for s in result.steps),
        "n_rejected": sum(not s.accepted for s in result.steps),
        "n_pde_calls": n_pde + l1_0["n_pde"] + l2_0["n_pde"],
        "cumulative_cost_s": cost,
        "wall_clock_s": time.perf_counter() - t_start,
        "n_feasible_found": sum(1 for s in result.steps if
                                (s.l3.get("evaluation") or {}).get(
                                    "overall_feasibility") == DE.FEASIBLE),
        "shortcuts_introduced": sum(1 for s in result.steps if
                                    s.action.get("shortcut_flag") ==
                                    "SHORTCUT_INTRODUCED"),
        "coarse_topology_vetoes": sum(1 for s in result.steps if
                                      s.l2["convergence"]["resolutions"][
                                          "coarse"]["status"] == "VETO"),
    }
    out = root / "search3d_s3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "search_result.json").write_text(
        json.dumps(result.as_dict(), indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    paths = {"result": str(out / "search_result.json")}
    status = {
        "status": ("SEARCH_COMPLETED_NO_FEASIBLE_CLAIM"
                   if result.best_feasible is None
                   else "SEARCH_COMPLETED_FEASIBLE_CLAIM"),
        "reason": ("every frame is a real design-lattice action; SCREEN_ONLY "
                   "resistances and 300 W proxy temperatures are never "
                   "official 100 V verdicts"),
        "n_steps": result.totals["n_steps"],
        "n_accepted": result.totals["n_accepted"],
        "n_pde_calls": result.totals["n_pde_calls"],
        "cumulative_cost_s": result.totals["cumulative_cost_s"],
        "best_feasible": result.best_feasible is not None,
    }
    (out / "search_status.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    if own:
        recorder.summaries = {
            "current_candidate": result.current,
            "best_screen_candidate": result.best_screen,
            "best_feasible": result.best_feasible,
            "basis_note": ("best_screen is SCREEN_ONLY on a guarded 0.2 mm mesh; "
                           "best_feasible is None until a real 100 V solve "
                           "passes every gate"),
        }
        try:
            recorder.save()
            paths["history"] = str(recorder.path)
        except ValueError as exc:
            paths["history"] = f"BLOCKED: {exc}"
    return result, paths


def run_all(spec: OfficialSpec | None = None, *, root: Path | str = "runs",
            seed: int = 17, n_steps: int = 4, proposals: int = 2,
            probe_n: int = 4, verbose: bool = True) -> dict:
    """One reproducible low-cost Phase-9s3 pass; no training, no COMSOL."""
    spec = spec or default_spec()
    root = Path(root)
    out = root / "search3d_s3"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    design0 = MR.design_grid(spec)
    ledger = MR.volume_ledger(design0, spec)
    bench = MR.series_path_benchmark(spec, width_cells=15, gap_cells=5, passes=3)
    (out / "resolution_ledger.json").write_text(
        json.dumps({"schema": "naura.s3_resolution_ledger/1",
                    "resolutions": MR.RESOLUTIONS, "volumes": ledger,
                    "series_path_benchmark": bench},
                   indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if verbose:
        print(f"[s3] benchmark: series gain {bench['gain_vs_straight']:.2f}x, "
              f"coarse {bench['resistance']['resolutions']['coarse']['status']}",
              flush=True)
    audit = audit_global_moves(spec, seed=seed + 1)
    (out / "global_move_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    probe = probe_action_spaces(spec, n=probe_n, seed=seed + 2)
    (out / "action_space_probe.json").write_text(
        json.dumps(probe, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    result, paths = run_s3_search(spec, root=root, seed=seed,
                                  n_steps=n_steps, proposals=proposals,
                                  verbose=verbose)
    summary = {
        "schema": "naura.s3_run/1",
        "volume": ledger,
        "series_gain": bench["gain_vs_straight"],
        "series_r_medium_Ohm": bench["resistance"]["resolutions"]["medium"][
            "R_cold_Ohm"],
        "series_coarse_status": bench["resistance"]["resolutions"]["coarse"][
            "status"],
        "global_move_audit": audit,
        "action_probe": probe,
        "search_totals": result.totals,
        "best_screen": result.best_screen,
        "best_feasible": result.best_feasible,
        "paths": paths,
        "seconds": time.perf_counter() - t0,
    }
    (out / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    return summary
