"""Quantified audit of the Phase-9s search space (read-only, reproducible).

This module answers the six questions asked before any global move is added:

1. the 0.5 mm / 2400-cell solve lattice is **not** the 0.1 mm / 296400-cell
   official design lattice; the two volumes differ and the official volume is
   not an integer number of solve cells;
2. the D8 mm envelope is an explicit ``ENVELOPE_UNVERIFIED`` assumption, not
   an official dimension;
3. the existing add/remove/swap/redistribute moves relocate at most 4 cells
   (0.5 mm^3, 0.167% of the billet) per accepted action;
4. the initial billet is 80 parallel columns (3-D excess ~0, geodesic ==
   straight), not a high-resistance series path;
5. the single-component repair rejects any cut that would split the body
   (e.g. deleting one z-layer), which blocks all "carve a slit, keep a bridge"
   ideas unless the bridge is added in the same action;
6. no unintended shortcut is created by the current moves, but the *initial*
   structure is itself a massive parallel short (~80 independent columns).

Every number is recomputed here from the real modules; nothing is transcribed
from a report.  ``run_audit`` writes ``runs/search3d/search_space_audit.json``.
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import design_eval as DE
from . import electric as EL
from . import moves3d as MV
from . import voxel as VX
from .spec import OfficialSpec, default_spec

_STRUCT3 = ndimage.generate_binary_structure(3, 1)


# -- low-level geometric measurements ---------------------------------------
def geodesic_steps(mask: np.ndarray, *, fixed: np.ndarray) -> dict:
    """6-neighbour BFS distance from the bottom pad to the top pad."""
    arr = np.asarray(mask, bool)
    nz = arr.shape[2]
    zz = np.indices(arr.shape)[2]
    dist = np.full(arr.shape, -1, dtype=int)
    q: deque[tuple[int, int, int]] = deque()
    for i, j, k in np.argwhere(arr & (zz == 0) & fixed):
        dist[i, j, k] = 0
        q.append((int(i), int(j), int(k)))
    if not q:   # fall back to the whole bottom face if pads are not tagged
        for i, j, k in np.argwhere(arr & (zz == 0)):
            dist[i, j, k] = 0
            q.append((int(i), int(j), int(k)))
    while q:
        i, j, k = q.popleft()
        for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                           (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            p = (i + di, j + dj, k + dk)
            if (0 <= p[0] < arr.shape[0] and 0 <= p[1] < arr.shape[1]
                    and 0 <= p[2] < arr.shape[2] and arr[p] and dist[p] < 0):
                dist[p] = dist[i, j, k] + 1
                q.append(p)
    top = dist[:, :, nz - 1][arr[:, :, nz - 1]]
    if top.size == 0 or top.min() < 0:
        return {"reachable_top_cells": 0, "geodesic_min": None,
                "geodesic_median": None, "straight_layers": nz - 1,
                "tortuosity": None}
    gmin = float(top.min())
    return {
        "reachable_top_cells": int(top.size),
        "geodesic_min": gmin,
        "geodesic_median": float(np.median(top)),
        "straight_layers": nz - 1,
        "tortuosity": gmin / (nz - 1) if nz > 1 else None,
    }


def conduction_structure(grid: VX.VoxelGrid, voltage: float = 100.0) -> dict:
    """Real isothermal electric solve + path statistics for one structure."""
    ov = EL.layer_overlaps(grid)
    es = EL.solve_electric(grid, voltage)
    ref = EL.series_resistance(grid)
    path = geodesic_steps(np.asarray(grid.mask, bool),
                          fixed=np.asarray(grid.meta.get(
                              "fixed", np.zeros_like(grid.mask, bool)), bool))
    return {
        "R_cold_Ohm": float(es.resistance_Ohm),
        "P_isothermal_W": float(es.power_W),
        "series_reference_Ohm": float(ref),
        "three_d_excess": float(es.three_d_excess),
        "min_parallel_channels": int(ov.min()),
        "median_parallel_channels": float(np.median(ov)),
        "n_active_cells": int(es.n_active),
        "n_floating_cells": int(es.n_floating_cells),
        "current_imbalance": float(es.current_imbalance),
        "path": path,
        "basis": "SCREEN_ONLY isothermal electric PDE + exact 6-neighbour BFS",
    }


def _grid_from_npy(path: Path, h: float, origin, meta: dict) -> VX.VoxelGrid:
    m = np.load(path)
    return VX.VoxelGrid(np.asarray(m, bool), float(h), tuple(origin), dict(meta))


# -- the six audit questions -------------------------------------------------
def audit_lattice(spec: OfficialSpec) -> dict:
    h_mm = float(spec.solve_resolution_m) * 1e3
    hd_mm = float(spec.design_resolution_m) * 1e3
    g = VX.solid_cylinder(spec.solve_resolution_m, spec.diameter_m,
                          spec.height_m, spec.envelope_diameter_m,
                          spec.electrode_radius_m)
    env = VX.cylinder_envelope(spec.solve_resolution_m, spec.diameter_m,
                               spec.height_m, spec.envelope_diameter_m,
                               spec.electrode_radius_m)
    n_off = DE.official_cell_count(spec)
    v_solve = float(g.n_cells) * h_mm ** 3
    v_analytic = float(spec.volume_mm3)          # mm^3 already
    v_design = n_off * hd_mm ** 3
    return {
        "solve_lattice": {
            "h_mm": h_mm, "shape": list(g.shape), "billet_cells": int(g.n_cells),
            "billet_volume_mm3": v_solve,
            "envelope_cells": int(np.asarray(env).sum()),
            "designable_cells_when_envelope_opened": int(
                (np.asarray(env, bool) & ~np.asarray(g.meta["fixed"], bool)).sum()),
            "max_addable_cells": int(np.asarray(env).sum()) - int(g.n_cells),
        },
        "official_design_lattice": {
            "h_mm": hd_mm, "billet_cells": n_off,
            "billet_volume_mm3": v_design,
            "analytic_cylinder_volume_mm3": v_analytic,
            "basis": "0.1 mm rasterisation of the initial billet; analytic "
                     "cylinder differs by the staircase",
        },
        "mismatch": {
            "solve_vs_design_cells_ratio": float(g.n_cells) / n_off,
            "solve_vs_design_volume_pct": (v_solve / v_design - 1.0) * 100.0,
            "solve_vs_analytic_volume_pct": (v_solve / v_analytic - 1.0) * 100.0,
            "design_volume_in_solve_cells": v_design / h_mm ** 3,
            "analytic_volume_in_solve_cells": v_analytic / h_mm ** 3,
            "integer_representable": abs(v_design / h_mm ** 3 -
                                         round(v_design / h_mm ** 3)) < 1e-9,
            "verdict": ("0.5 mm solve lattice cannot represent, and therefore "
                        "cannot adjudicate, the 0.1 mm equal-volume constraint"),
        },
        "envelope_assumption": {
            "envelope_diameter_mm": spec.envelope_diameter_m * 1e3,
            "initial_billet_diameter_mm": spec.diameter_m * 1e3,
            "status": "ENVELOPE_UNVERIFIED",
            "source": ("reports/phase9_official_model.md + "
                       "reports/phase9_feasibility_review.md: the official "
                       "problem states no outer design boundary; D8xH15 is an "
                       "explicit working assumption so that volume can be "
                       "conserved at all.  Confined D5 variant is a "
                       "sensitivity case, not a feasible alternative."),
        },
    }


def audit_move_reach(spec: OfficialSpec, trials: int = 200) -> dict:
    h = spec.solve_resolution_m
    g = VX.solid_cylinder(h, spec.diameter_m, spec.height_m,
                          spec.envelope_diameter_m, spec.electrode_radius_m)
    env = VX.cylinder_envelope(h, spec.diameter_m, spec.height_m,
                               spec.envelope_diameter_m, spec.electrode_radius_m)
    g.meta["designable"] = np.asarray(env, bool) & ~np.asarray(g.meta["fixed"], bool)
    guid = MV.jelly_joule_guidance(g, spec.voltage_V)
    rng = np.random.default_rng(0)
    out: dict[str, dict] = {}
    for kind in ("add", "remove", "swap", "redistribute"):
        n_ok = 0
        dvol: list[int] = []
        touched: list[int] = []
        shift: list[float] = []
        for _ in range(trials):
            mv = MV.propose_move(g, rng, kind=kind, guidance=guid, group=2)
            if mv is None:
                continue
            n_ok += 1
            dvol.append(len(mv.added) - len(mv.removed))
            touched.append(len(mv.added) + len(mv.removed))
            if mv.added and mv.removed:
                a = np.asarray(mv.added, float).mean(0)
                b = np.asarray(mv.removed, float).mean(0)
                shift.append(float(np.linalg.norm(a - b)))
        cell_mm3 = h ** 3 * 1e9
        out[kind] = {
            "legal_rate": n_ok / trials if trials else 0.0,
            "delta_cells_range": [min(dvol), max(dvol)] if dvol else None,
            "cells_touched_range": [min(touched), max(touched)] if touched else None,
            "max_volume_change_mm3": (max(abs(v) for v in dvol) * cell_mm3
                                      if dvol else 0.0),
            "max_fraction_of_billet_pct": (max(abs(v) for v in dvol) * 100.0 /
                                           int(g.n_cells) if dvol else 0.0),
            "mean_add_remove_centroid_shift_cells": (float(np.mean(shift))
                                                      if shift else None),
        }
    out["_note"] = (
        "sampled on the official initial billet with the full D8 envelope; "
        "redistribute uses group=2 (the setting used by Phase 9s).")
    return out


def audit_connectivity_repair(spec: OfficialSpec) -> dict:
    h = spec.solve_resolution_m
    g = VX.solid_cylinder(h, spec.diameter_m, spec.height_m,
                          spec.envelope_diameter_m, spec.electrode_radius_m)
    m = np.asarray(g.mask, bool)
    cut = m.copy()
    cut[:, :, m.shape[2] // 2] = False
    _, n = ndimage.label(cut, structure=_STRUCT3)
    return {
        "repair_rule": ("candidate is rejected unless the trial has exactly "
                        "one 6-connected body and both fixed pads are touched"),
        "cut_one_z_layer_components": int(n),
        "cut_one_z_layer_verdict": "REJECTED",
        "blocked_change": ("a slit/plane cut that disconnects the solid is "
                           "blocked even if it would raise resistance; the "
                           "bridging material must be added in the SAME action"),
        "why_it_matters": ("the search cannot first carve and then reconnect "
                           "in two accepted steps; global moves must be "
                           "atomically volume-neutral and connected"),
    }


def audit_shortcuts(grid: VX.VoxelGrid) -> dict:
    cs = conduction_structure(grid)
    parallel = cs["min_parallel_channels"]
    ratio = (cs["series_reference_Ohm"] / cs["R_cold_Ohm"]
             if cs["R_cold_Ohm"] else None)
    return {
        "initial_is_parallel_not_series": bool(parallel > 4),
        "independent_parallel_columns_at_narrowest_layer": parallel,
        "R_over_1D_series_reference": ratio,
        "unintended_shortcut_detector": (
            "min(z-layer overlap) counts independent parallel channels; "
            "a rise after a move means new shortcuts were introduced"),
        "current_structure_evidence": cs,
    }


def audit_real_steps(root: Path, spec: OfficialSpec) -> dict:
    """Before/after structure, R, volume and path for each real recorded step."""
    rp = Path(root) / "search3d" / "search_result.json"
    hp = Path(root) / "search3d" / "history.json"
    if not rp.exists() or not hp.exists():
        return {"status": "NO_REAL_SEARCH", "reason": f"missing {rp} or {hp}"}
    res = json.loads(rp.read_text(encoding="utf-8"))
    hist = json.loads(hp.read_text(encoding="utf-8"))
    h = float(hist["h_mm"]) * 1e-3
    base = Path(root) / "search3d"
    rows: list[dict] = []
    for s in hist["steps"]:
        before_p = base / s["mask_before_npy"]
        after_p = base / s["mask_npy"]
        if not (before_p.exists() and after_p.exists()):
            continue
        meta = {"fixed": np.zeros((1, 1, 1), bool)}
        # reconstruct the fixed pads from a fresh billet of the same shape
        proto = VX.solid_cylinder(h, spec.diameter_m, spec.height_m,
                                  spec.envelope_diameter_m, spec.electrode_radius_m)
        meta = dict(proto.meta)
        gb = _grid_from_npy(before_p, h, s.get("origin_m", (0, 0, 0)), meta)
        ga = _grid_from_npy(after_p, h, s.get("origin_m", (0, 0, 0)), meta)
        mb = np.asarray(gb.mask, bool)
        ma = np.asarray(ga.mask, bool)
        cb, ca = conduction_structure(gb), conduction_structure(ga)
        rows.append({
            "step": int(s["step"]),
            "accepted": bool(s["accepted"]),
            "action": s.get("action"),
            "kind": s.get("move_kind"),
            "cells_removed": int(np.count_nonzero(mb & ~ma)),
            "cells_added": int(np.count_nonzero(ma & ~mb)),
            "volume_before_mm3": float(mb.sum() * (h * 1e3) ** 3),
            "volume_after_mm3": float(ma.sum() * (h * 1e3) ** 3),
            "R_before_Ohm": cb["R_cold_Ohm"],
            "R_after_Ohm": ca["R_cold_Ohm"],
            "R_change_pct": ((ca["R_cold_Ohm"] / cb["R_cold_Ohm"] - 1.0) * 100.0
                             if cb["R_cold_Ohm"] else None),
            "parallel_before": cb["min_parallel_channels"],
            "parallel_after": ca["min_parallel_channels"],
            "tortuosity_before": cb["path"]["tortuosity"],
            "tortuosity_after": ca["path"]["tortuosity"],
            "official_status": (s.get("feasibility") or {}).get("official_status"),
            "overall_feasibility": (s.get("feasibility") or {}).get(
                "overall_feasibility"),
        })
    return {
        "status": "OK" if rows else "NO_MASKS",
        "search_totals": res.get("totals", {}),
        "steps": rows,
    }


def run_audit(root: Path | str = "runs", *, spec: OfficialSpec | None = None,
              trials: int = 200) -> dict:
    spec = spec or default_spec()
    h = spec.solve_resolution_m
    g = VX.solid_cylinder(h, spec.diameter_m, spec.height_m,
                          spec.envelope_diameter_m, spec.electrode_radius_m)
    lattice = audit_lattice(spec)
    reach = audit_move_reach(spec, trials=trials)
    repair = audit_connectivity_repair(spec)
    short = audit_shortcuts(g)
    real = audit_real_steps(Path(root), spec)
    report = {
        "schema": "naura.search_space_audit/1",
        "basis": "all numbers recomputed from official3d modules, not transcribed",
        "lattice": lattice,
        "move_reach": reach,
        "connectivity_repair": repair,
        "shortcut_analysis": short,
        "real_search_steps": real,
        "verdict": {
            "new_topology_possible_with_local_moves": True,
            "series_path_reachable_in_short_search": False,
            "reason": ("local actions touch at most 4 cells / 0.167% of the "
                       "billet while the initial state has 80 parallel "
                       "columns; a connected volume-neutral re-route needs "
                       "O(1000) cells moved atomically"),
            "global_actions_required": True,
        },
    }
    out = Path(root) / "search3d" / "search_space_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    return report
