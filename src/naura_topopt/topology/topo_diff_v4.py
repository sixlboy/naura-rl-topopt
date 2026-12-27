"""Phase-8 task 7: how different ARE the per-condition optima, quantitatively.

Pictures are not evidence.  This module measures four things per condition pair:

1. ``iou``                 intersection-over-union of the two binary layouts on
                           the design domain;
2. ``material_diff``       ``|A xor B| / |A or B|`` — the share of material that
                           sits in a different place;
3. ``path_*``              shortest solid path from the dominant die to the
                           nearest ACTIVE cooling face (length in mm), plus the
                           mean width along it — a topology, not just an overlap;
4. **cross performance**   the matrix ``J[i][j]`` = the design optimised for
                           condition ``i``, re-solved on condition ``j``.

The matrix is the only one of the four that has engineering meaning on its own:
a low IoU between two designs that perform identically on both cases is *not*
an engineering difference.  Every claim about "different topology" must therefore
be backed by ``J[i][j] - J[j][j]`` (the regret of using the wrong design)
**and** by that difference being larger than its own paired numerical
uncertainty.

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

import numpy as np
from scipy import ndimage

from ..config import RunConfig
from ..constants import DEMO
from ..physics import model_v4 as M
from ..physics.cases_v4 import Condition, load_conditions
from ..physics.mesh_v3 import richardson
from ..runtime import get_logger, write_json
from . import heuristics_v4 as H

CROSS_VERSION = "phase8_v4_cross_v1"


# ---------------------------------------------------------------------------
def load_designs(outdir: str | Path, conds: Iterable[Condition]
                 ) -> dict[str, dict[str, np.ndarray]]:
    out = Path(outdir)
    designs: dict[str, dict[str, np.ndarray]] = {}
    for c in conds:
        d: dict[str, np.ndarray] = {}
        for p in out.glob(f"design_{c.id}__*.npy"):
            d[p.stem.split("__", 1)[1]] = np.load(p)
        if d:
            designs[c.id] = d
    return designs


# ---------------------------------------------------------------------------
def iou(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    A = (np.asarray(a) >= 0.5) & mask
    B = (np.asarray(b) >= 0.5) & mask
    union = A | B
    return float((A & B).sum() / union.sum()) if union.any() else 1.0


def material_diff(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    A = (np.asarray(a) >= 0.5) & mask
    B = (np.asarray(b) >= 0.5) & mask
    union = A | B
    return float((A ^ B).sum() / union.sum()) if union.any() else 0.0


def hamming(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> int:
    A = (np.asarray(a) >= 0.5) & mask
    B = (np.asarray(b) >= 0.5) & mask
    return int((A ^ B).sum())


# ---------------------------------------------------------------------------
def _cooled_columns(cfg: RunConfig, cond: Condition) -> list[int]:
    p = cfg.p8
    cols = []
    if cond.sink_left_h > 0:
        cols.append(0)
    if cond.sink_right_h > 0:
        cols.append(int(p.lattice_cells[0]))
    return cols


def path_stats(cfg: RunConfig, cond: Condition, f: np.ndarray) -> dict[str, Any]:
    """Shortest solid path from the dominant die to the nearest ACTIVE face.

    BFS on the 4-connected lattice graph of solid nodes.  Start = the node of
    the dominant die closest to the target wall; goal = a node on the cooled
    outer face.  Returns length in mm, the mean width along that path, and the
    number of independent solid components that touch both a die and a face
    (a coarse "number of heat paths").
    """
    lat = M.lattice_case(cfg, cond)
    nx, ny = lat.geom.nx, lat.geom.ny
    solid = (np.asarray(f) >= 0.5).reshape(ny, nx)
    src = np.asarray(lat.geom.source, dtype=bool).reshape(ny, nx)
    cols = _cooled_columns(cfg, cond)
    cell = float(cfg.geometry.length) / max(nx - 1, 1)
    dom = int(np.argmax(np.asarray(cond.sources_W, dtype=float)))
    i0, i1 = cfg.p8.source_slots[dom]
    die_nodes = [(j, i) for j in range(ny) for i in range(i0, i1 + 1)
                 if src[j, i]]
    if not die_nodes:
        return {"reachable": False}
    target_cols = set(cols)
    # BFS
    dist = -np.ones((ny, nx), dtype=int)
    q: deque[tuple[int, int]] = deque()
    for (j, i) in die_nodes:
        if solid[j, i]:
            dist[j, i] = 0
            q.append((j, i))
    end = None
    while q:
        j, i = q.popleft()
        if i in target_cols:
            end = (j, i)
            break
        for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            jj, ii = j + dj, i + di
            if 0 <= jj < ny and 0 <= ii < nx and solid[jj, ii] and dist[jj, ii] < 0:
                dist[jj, ii] = dist[j, i] + 1
                q.append((jj, ii))
    if end is None:
        return {"reachable": False, "path_length_nodes": None,
                "path_length_mm": None, "mean_width_nodes": None}
    n_seg = int(dist[end])
    # mean width: solid design nodes divided by the path length (a documented
    # proxy, not a measured cross-section)
    design_mask = np.asarray(lat.geom.design, dtype=bool).reshape(ny, nx)
    n_design_solid = int((solid & design_mask).sum())
    width = (n_design_solid / n_seg) if n_seg > 0 else float(n_design_solid)

    # components that touch both a die and a cooled face
    lab, ncomp = ndimage.label(solid, structure=np.ones((3, 3), dtype=int))
    n_paths = 0
    for c in range(1, ncomp + 1):
        m = lab == c
        if np.any(m & src) and np.any(m[:, list(target_cols)]):
            n_paths += 1
    return {
        "reachable": True,
        "path_length_nodes": n_seg,
        "path_length_mm": n_seg * cell * 1e3,
        "mean_width_nodes": width,
        "n_paths": int(n_paths),
        "n_components": int(ncomp),
        "design_solid_nodes": n_design_solid,
    }


# ---------------------------------------------------------------------------
def pair_uncertainty(cfg: RunConfig, cond: Condition, fa: np.ndarray,
                     fb: np.ndarray,
                     cells: tuple[int, ...] | None = None) -> dict[str, Any]:
    """Richardson uncertainty of the PAIRED difference J_a - J_b on ``cond``.

    The uncertainty of a comparison is the uncertainty of *that pair's*
    difference at the level it is reported on — ``|series[finest] - T_inf|`` —
    never the worst absolute error over all designs (phase-7 lesson).
    """
    cells = tuple(cells or (30, 60, 120, 240))
    series = []
    for c in cells:
        case = M.make_case(cfg, c, cond)
        series.append(float(case.objective(fa) - case.objective(fb)))
    d = richardson(series, [1.0 / c for c in cells])
    t_inf = float(d.get("T_inf", series[-1]))
    return {"cells": list(cells), "series_K": series,
            "order_q": float(d.get("q", float("nan"))), "T_inf_K": t_inf,
            "uncertainty_K": float(abs(series[-1] - t_inf)),
            "relative_uncertainty": (float(abs(series[-1] - t_inf) / abs(t_inf))
                                     if t_inf else None)}


# ---------------------------------------------------------------------------
def run_cross(cfg: RunConfig, outdir: str | Path,
              split: str | None = None,
              ids: list[str] | None = None,
              method: str = "auto",
              with_ablation: bool = True) -> dict[str, Any]:
    """Cross-evaluation matrix over the per-condition optima.

    ``method='auto'`` uses, for each condition, the best FEASIBLE optimiser
    design found by ``v4-caseopt``.  A fixed method can be forced for a
    like-for-like comparison across conditions.
    """
    from ..physics.cases_v4 import select, condition_hash
    log = get_logger()
    t0 = perf_counter()
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    conds = select(cfg, split=split, ids=ids)
    designs = load_designs(out, conds)
    missing = [c.id for c in conds if not designs.get(c.id)]
    if missing:
        raise FileNotFoundError(
            f"no saved designs for {missing} in {out}; run v4-caseopt first")

    # pick one design per condition
    chosen: dict[str, np.ndarray] = {}
    chosen_meta: dict[str, str] = {}
    for c in conds:
        cand = designs[c.id]
        if method != "auto":
            if method not in cand:
                raise KeyError(f"design {method!r} missing for {c.id}")
            chosen[c.id] = cand[method]
            chosen_meta[c.id] = method
            continue
        best_name, best_J = None, float("inf")
        ev = M.make_case(cfg, cfg.p8.verify_cells, c)
        for name, f in cand.items():
            if name in ("H8-full-solid", "H0-no-spreader"):
                continue
            J = float(ev.objective(f))
            if J < best_J:
                best_name, best_J = name, J
        chosen[c.id] = cand[best_name]
        chosen_meta[c.id] = best_name

    # ---- cross-evaluation matrix ---------------------------------------
    K = len(conds)
    J = np.zeros((K, K))
    diag_pde = 0
    for j, cj in enumerate(conds):
        ev = M.make_case(cfg, cfg.p8.verify_cells, cj)
        for i, ci in enumerate(conds):
            J[i, j] = float(ev.objective(chosen[ci.id]))
            diag_pde += 1
    regret = J - np.diag(J)[None, :]        # regret[i,j] = J_ij - J_jj
    off = ~np.eye(K, dtype=bool)
    worst = np.unravel_index(np.argmax(np.where(off, regret, -np.inf)), regret.shape)

    # ---- topology metrics ----------------------------------------------
    lat0 = M.lattice_case(cfg, conds[0])
    dmask = np.asarray(lat0.geom.design, dtype=bool)
    iou_m = np.eye(K)
    diff_m = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            a, b = chosen[conds[i].id], chosen[conds[j].id]
            iou_m[i, j] = iou(a, b, dmask)
            diff_m[i, j] = material_diff(a, b, dmask)
    paths = {c.id: path_stats(cfg, c, chosen[c.id]) for c in conds}

    # ---- paired uncertainty of the worst regret -------------------------
    ci, cj = conds[worst[0]], conds[worst[1]]
    unc = pair_uncertainty(cfg, cj, chosen[ci.id], chosen[cj.id])
    max_regret = float(regret[worst])
    ratio = (max_regret / unc["uncertainty_K"]) if unc["uncertainty_K"] else None
    mean_J = float(np.mean(np.diag(J)))
    rel = max_regret / mean_J if mean_J else None

    # ---- is a single layout enough? -------------------------------------
    # regret of using design i for ALL cases, versus case-specific optima
    mean_regret_by_design = {
        conds[i].id: float(np.mean([regret[i, j] for j in range(K)]))
        for i in range(K)}
    best_single = min(mean_regret_by_design, key=mean_regret_by_design.get)
    best_single_row = {
        "design_from": best_single,
        "mean_regret_K": mean_regret_by_design[best_single],
        "max_regret_K": float(max(regret[conds.index(next(
            c for c in conds if c.id == best_single)), j] for j in range(K))),
    }

    rep: dict[str, Any] = {
        "provenance": DEMO,
        "version": CROSS_VERSION,
        "physical_model": M.MODEL_VERSION,
        "n_conditions": K,
        "conditions": [c.as_dict() for c in conds],
        "condition_hashes": {c.id: condition_hash(cfg, c) for c in conds},
        "chosen_design": chosen_meta,
        "objective_matrix_K": {"ids": [c.id for c in conds],
                               "matrix": J.tolist(),
                               "definition": "J[i][j] = design optimised for "
                                             "case i, re-solved on case j"},
        "regret_matrix_K": {"ids": [c.id for c in conds],
                            "matrix": regret.tolist(),
                            "definition": "J[i][j] - J[j][j]"},
        "diagonal_K": {c.id: float(J[k, k]) for k, c in enumerate(conds)},
        "max_regret": {"from": ci.id, "on": cj.id, "value_K": max_regret,
                       "relative": rel,
                       "uncertainty_K": unc["uncertainty_K"],
                       "ratio": ratio,
                       "resolved": bool(ratio is not None and ratio > 2.0)},
        "mean_offdiag_regret_K": float(np.mean(regret[off])),
        "max_offdiag_regret_K": float(np.max(regret[off])),
        "iou_matrix": {"ids": [c.id for c in conds], "matrix": iou_m.tolist()},
        "material_diff_matrix": {"ids": [c.id for c in conds],
                                 "matrix": diff_m.tolist()},
        "mean_offdiag_iou": float(np.mean(iou_m[off])),
        "min_offdiag_iou": float(np.min(iou_m[off])),
        "path_stats": paths,
        "single_layout": {"mean_regret_by_design_K": mean_regret_by_design,
                          "best_single": best_single_row},
        "uncertainty_detail": unc,
        "wall_time_s": perf_counter() - t0,
        "note": ("IoU / material difference are reported but never used alone "
                 "as evidence of an engineering difference; the matrix J[i][j] "
                 "and its paired uncertainty decide. DEMO / NOT OFFICIAL."),
    }

    # ---- optional component ablation on the largest-regret pair ---------
    if with_ablation:
        rep["ablation"] = component_ablation(cfg, cj, chosen[ci.id])

    write_json(out / "v4_cross.json", rep)
    log.info(f"[v4-cross] max regret {max_regret:.4f} K ({ci.id}->{cj.id}), "
             f"unc {unc['uncertainty_K']:.4f} K, ratio {ratio}, "
             f"mean IoU {rep['mean_offdiag_iou']:.3f}")
    return rep


def component_ablation(cfg: RunConfig, cond: Condition, f: np.ndarray
                       ) -> list[dict[str, Any]]:
    """Remove each solid design component in turn and measure the cost.

    Gives the number of *effective* heat paths without guessing: a component
    whose removal costs almost nothing is not carrying heat.
    """
    lat = M.lattice_case(cfg, cond)
    nx, ny = lat.geom.nx, lat.geom.ny
    solid = (np.asarray(f) >= 0.5).reshape(ny, nx)
    dmask = np.asarray(lat.geom.design, dtype=bool).reshape(ny, nx)
    lab, ncomp = ndimage.label(solid & dmask, structure=np.ones((3, 3)))
    case = M.make_case(cfg, cfg.p8.working_cells, cond)
    J0 = float(case.objective(f))
    rows = []
    for c in range(1, ncomp + 1):
        g = (lab == c)
        if not g.any():
            continue
        f2 = np.asarray(f, dtype=float).copy().reshape(ny, nx)
        f2[g] = 0.0
        f2 = f2.ravel().copy()
        f2[lat.geom.fixed_solid] = 1.0
        J = float(case.objective(f2))
        rows.append({"component": int(c), "nodes": int(g.sum()),
                     "fill_removed": float(g.sum() / max(dmask.sum(), 1)),
                     "objective_without_K": J,
                     "delta_K": J - J0})
    rows.sort(key=lambda r: -r["delta_K"])
    return rows
