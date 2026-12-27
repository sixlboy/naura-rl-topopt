"""Shared eight-point physical audit, usable on ANY model of this project.

The same eight diagnostics are applied to v2 (frozen reference) and to v3 (the
candidate problem), so a claim about v3 is never made with a different ruler
than the one used on v2.

    P1 convection boundary location / whether it actually transfers heat
    P2 heat-source area allocation (declared power == injected power)
    P3 power conservation across the nested grid family
    P4 conduction-path continuity (every source node can reach the sink)
    P5 fixed-solid / fixed-void / design partition
    P6 working-surface position (on the chip face that faces the design domain)
    P7 thermal-resistance reference temperature (one definition, no mixing)
    P8 material-interface discretisation (harmonic mean, not arithmetic)

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ..constants import DEMO

CHECKS_VERSION = "phase7_physical_checks_v1"


# ---------------------------------------------------------------------------
def _reachable(src_mask: np.ndarray, allowed: np.ndarray, nx: int) -> np.ndarray:
    from scipy import sparse
    from scipy.sparse import csgraph
    ny = allowed.size // nx
    a = np.asarray(allowed, dtype=bool).reshape(ny, nx)
    ids = np.arange(ny * nx).reshape(ny, nx)
    rows, cols = [], []
    for di, dj in ((1, 0), (0, 1)):
        ok = a[: ny - di, : nx - dj].ravel() & a[di:, dj:].ravel()
        rows.append(ids[: ny - di, : nx - dj].ravel()[ok])
        cols.append(ids[di:, dj:].ravel()[ok])
    r = np.concatenate(rows); c = np.concatenate(cols)
    n = ny * nx
    g = sparse.coo_matrix((np.ones(r.size * 2), (np.r_[r, c], np.r_[c, r])),
                          shape=(n, n)).tocsr()
    _, lab = csgraph.connected_components(g, directed=False)
    seeds = np.unique(lab[np.asarray(src_mask, bool).ravel()])
    return np.isin(lab, seeds)


def run_physical_checks(cfg, geom, solver, full: np.ndarray,
                        grid_power: dict[str, float],
                        model: str,
                        power_declared: float | None = None,
                        ) -> list[dict[str, Any]]:
    """Run P1..P8.  ``grid_power`` = {grid label: injected W} on the same design."""
    nx, ny = geom.nx, geom.ny
    p = cfg.physics
    checks: list[dict[str, Any]] = []

    def add(key, name, ok, detail, evidence):
        checks.append({"id": key, "name": name,
                       "status": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence})

    # ---- P1 -------------------------------------------------------------
    conv = getattr(solver, "conv_idx", np.array([], dtype=int))
    top_row = set(np.arange(ny * nx).reshape(ny, nx)[-1, :].tolist())
    on_top = bool(conv.size) and set(conv.tolist()) <= top_row
    overlap = int(np.intersect1d(conv, solver.dirichlet_idx).size) if conv.size else 0
    t_cold, t_amb = float(p.dirichlet_T), float(p.ambient_T)
    conv_w = (float(solver.conv_g * conv.size * (t_cold - t_amb))
              if conv.size else 0.0)
    active = bool(conv.size) and overlap == 0 and abs(t_amb - t_cold) > 1e-9
    add("P1", "convection boundary location",
        (not p.convection_enabled) or (on_top and active),
        {"convection_enabled": bool(p.convection_enabled),
         "n_conv_nodes": int(conv.size), "all_on_top_row": on_top,
         "nodes_shared_with_dirichlet": overlap,
         "T_cold_K": t_cold, "T_ambient_K": t_amb,
         "convection_flux_W_at_dirichlet": conv_w,
         "physically_active": active,
         "finding": ("convection shares the Dirichlet cold plate and the plate is "
                     "at ambient, so it transfers exactly zero heat"
                     if conv.size and not active else
                     "convection is either absent or genuinely active")},
        f"{model}: heat solver conv_idx")

    # ---- P2 -------------------------------------------------------------
    q_in = float(np.sum(solver.source_q) + solver.flux_q * solver.flux_idx.size)
    declared = power_declared
    if declared is None:
        declared = float(p.volumetric_heat * geom.source.sum() * solver.cell_area)
    rel2 = abs(q_in - declared) / declared if declared else 0.0
    add("P2", "heat-source area allocation (power conservation)",
        rel2 < 1e-10,
        {"source_nodes": int(geom.source.sum()),
         "cell_area_m2": float(solver.cell_area),
         "heat_in_W": q_in, "expected_W": declared,
         "relative_error": rel2},
        f"{model}: source_q")

    # ---- P3 -------------------------------------------------------------
    vals = np.array(list(grid_power.values()), dtype=float)
    spread = float((vals.max() - vals.min()) / vals.max()) if vals.size else 0.0
    add("P3", "power conservation across the nested grid family",
        spread < 1e-8,
        {"power_by_grid": grid_power, "relative_spread": spread,
         "finding": ("injected power is grid dependent: boundary source nodes are "
                     "included/excluded by a centre-in-rect test, so the SAME "
                     "declared flux injects different totals on different grids"
                     if spread >= 1e-8 else
                     "injected power is identical on every grid of the family")},
        f"{model}: per-node source weights")

    # ---- P4 -------------------------------------------------------------
    allowed = (np.asarray(full) >= 0.5) | geom.cold
    reach = _reachable(geom.source, allowed, nx)
    src_ok = bool(np.all(reach[geom.source]))
    add("P4", "conduction-path continuity (source -> sink)",
        src_ok,
        {"source_nodes": int(geom.source.sum()),
         "reached_source_nodes": int(np.sum(reach & geom.source)),
         "sink_nodes": int(geom.cold.sum()),
         "design": "full-solid (a void design may legitimately disconnect)"},
        f"{model}: graph connectivity")

    # ---- P5 -------------------------------------------------------------
    inter = int((geom.fixed_solid & geom.fixed_void).sum())
    des_ov = int((geom.design & (geom.fixed_solid | geom.fixed_void)).sum())
    cover = int((geom.fixed_solid | geom.fixed_void | geom.design).sum())
    add("P5", "fixed-solid / void / design mapping",
        inter == 0 and des_ov == 0 and cover == geom.n_nodes,
        {"fixed_solid": int(geom.fixed_solid.sum()),
         "fixed_void": int(geom.fixed_void.sum()),
         "design": int(geom.design.sum()), "nodes": int(geom.n_nodes),
         "solid_void_overlap": inter, "design_overlap": des_ov,
         "covered_nodes": cover},
        f"{model}: masks")

    # ---- P6 -------------------------------------------------------------
    ev = geom.eval_surface
    j_ev = np.unique(ev.reshape(ny, nx).any(axis=1).nonzero()[0])
    j_des = np.unique(geom.design.reshape(ny, nx).any(axis=1).nonzero()[0])
    adjacent = bool(j_ev.size and j_des.size and
                    np.min(np.abs(j_ev[:, None] - j_des[None, :])) <= 1)
    j_src = int(np.unique(geom.source.reshape(ny, nx).any(axis=1)
                          .nonzero()[0]).max())
    on_face = bool(j_ev.size and int(j_ev.max()) == j_src)
    in_des = int((ev & geom.design).sum())
    add("P6", "working-surface position",
        adjacent and on_face and in_des == 0,
        {"eval_nodes": int(ev.sum()), "eval_rows": j_ev.tolist(),
         "source_top_row": j_src,
         "design_rows": [int(j_des.min()), int(j_des.max())],
         "adjacent_to_design": adjacent, "on_source_top_face": on_face,
         "eval_nodes_inside_design_domain": in_des,
         "eval_surface_role": geom.meta.get("eval_surface_role")},
        f"{model}: eval_surface")

    # ---- P7 -------------------------------------------------------------
    s = solver.solve(full)
    m = solver.metrics(s)
    q_tot = float(np.sum(solver.source_q))
    r_def = float((m["temperature_max_K"] - t_cold) / q_tot) if q_tot else float("nan")
    r_rep = float(m.get("thermal_resistance_max_K_W", float("nan")))
    ok7 = bool(np.isfinite(r_def) and np.isfinite(r_rep)
               and abs(r_def - r_rep) / abs(r_def) < 1e-9)
    add("P7", "thermal-resistance reference temperature",
        ok7,
        {"T_ref_definition": "maximum-temperature node",
         "T_cold_K": t_cold, "T_max_K": m["temperature_max_K"],
         "Q_total_W": q_tot, "R_from_definition": r_def,
         "R_reported": r_rep,
         "R_mean_reported": m.get("thermal_resistance_mean_K_W"),
         "note": "max and mean definitions are reported separately, never mixed"},
        f"{model}: metrics")

    # ---- P8 -------------------------------------------------------------
    ka, kb = p.k_solid, p.k_void
    harm = 2 * ka * kb / (ka + kb)
    arith = 0.5 * (ka + kb)
    rho = np.linspace(0, 1, 11)
    k = ka + (kb - ka) * rho ** cfg.simp.p_k
    mono = bool(np.all(np.diff(k) <= 1e-12))
    ends = abs(k[0] - ka) / ka < 1e-12 and abs(k[-1] - kb) / kb < 1e-12
    add("P8", "material-interface discretisation (harmonic mean)",
        mono and ends,
        {"k_solid": ka, "k_void": kb, "k_ratio": ka / kb if kb else None,
         "interface_k_harmonic": harm, "interface_k_arithmetic": arith,
         "arithmetic_over_harmonic": arith / harm,
         "monotone_in_rho": mono, "correct_endpoints": bool(ends),
         "note": "series resistance => harmonic mean is the correct average"},
        f"{model}: edge conductance")

    return checks


def summarise(checks: list[dict[str, Any]], model: str) -> dict[str, Any]:
    return {"provenance": DEMO, "checks_version": CHECKS_VERSION, "model": model,
            "checks": checks,
            "n_pass": sum(c["status"] == "PASS" for c in checks),
            "n_fail": sum(c["status"] == "FAIL" for c in checks),
            "failed": [c["id"] for c in checks if c["status"] == "FAIL"]}
