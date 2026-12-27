"""Phase-6 task 2: heat-transfer mechanism audit.

Answers, with measured numbers and no estimates:

1. What do the boundary conditions actually impose?  (Dirichlet line vs face,
   convection length, source power density, evaluation-surface role.)
2. Where does the heat go?  (global balance, vertical flux profile, share that
   crosses the chip face, share that leaks sideways/downwards.)
3. What are the series resistances along the path?  (segment dT and R = dT/Q.)
4. Is "void" a low-conductivity material or a true insulator?  (sweep k_void
   over 6 decades and watch the objective — this decides whether SIMP's
   k_void = 0.2 is a modelling choice or the dominant physics.)

Every function takes a geometry from either ``demo_2d`` (v1) or
``demo_2d_v2`` (v2) and a solver bound to it, so the same audit runs on both
models and the numbers are directly comparable.  DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry
from ..runtime import write_json
from .heat import HeatSolver, HeatSolution
from .mesh_study import bilinear_sample

AUDIT_VERSION = "phase6_thermal_audit_v1"


# ---------------------------------------------------------------------------
# 1. boundary conditions
# ---------------------------------------------------------------------------
def boundary_condition_audit(geom: DemoGeometry, solver: HeatSolver) -> dict[str, Any]:
    idx = np.arange(geom.n_nodes).reshape(geom.ny, geom.nx)
    d_rows = sorted({int(i // geom.nx) for i in solver.dirichlet_idx.tolist()})
    c_cols = sorted({int(i % geom.nx) for i in solver.conv_idx.tolist()})
    sink_area = (solver.conv_idx.size * solver.hx * solver.t
                 if solver.conv_idx.size else 0.0)
    q_tot = float(np.sum(solver.source_q))
    src_area = float(geom.source.sum()) * solver.hx * solver.hy
    return {
        "dirichlet": {
            "mode": solver.dirichlet_mode,
            "n_nodes": int(solver.dirichlet_idx.size),
            "rows": d_rows,
            "thickness_mm": (len(d_rows) * solver.hy * 1e3 if d_rows else 0.0),
            "is_single_line": len(d_rows) == 1,
            "temperature_K": float(solver.cfg.dirichlet_T),
            "comment": ("a pinned NODE ROW is a 1-D line sink, not a cooled "
                        "face; the heat it can absorb is limited by conduction "
                        "into that line"),
        },
        "convection": {
            "enabled": bool(solver.conv_idx.size),
            "n_nodes": int(solver.conv_idx.size),
            "edge_length_m": float(solver.conv_idx.size * solver.hx),
            "h_W_m2K": float(solver.cfg.convection_h),
            "ambient_K": float(solver.cfg.ambient_T),
            "max_removal_W": float(np.sum(solver.conv_g)
                                   * (400.0 - solver.cfg.ambient_T)),
            "comment": ("convection is applied on the TOP row only; with "
                        "h=250 W/m^2K and 5 mm thickness it can remove a few W "
                        "at a large surface-to-ambient dT"),
        },
        "source": {
            "n_nodes": int(geom.source.sum()),
            "node_area_mm2": src_area * 1e6,
            "true_area_mm2": ((geom.source_rect[1] - geom.source_rect[0])
                              * (geom.source_rect[3] - geom.source_rect[2]) * 1e6
                              if geom.source_rect is not None else None),
            "area_weighted": bool(solver.cfg.source_area_weighting),
            "total_power_W": q_tot,
            "flux_density_W_m2": q_tot / (src_area * solver.t) if src_area else 0.0,
            "inside_design_domain": int(np.sum(geom.source & geom.design)),
            "always_solid": bool(not np.any(geom.source & geom.design)),
            "comment": ("the volumetric source must stay solid; if it overlaps "
                        "the design domain the optimiser can delete its own "
                        "heat-generating component"),
        },
        "eval_surface": {
            "n_nodes": int(geom.eval_surface.sum()),
            "rows": sorted({int(i // geom.nx) for i in np.flatnonzero(geom.eval_surface)}),
            "in_design": int(np.sum(geom.eval_surface & geom.design)),
            "in_fixed_solid": int(np.sum(geom.eval_surface & geom.fixed_solid)),
            "in_void": int(np.sum(geom.eval_surface & geom.fixed_void)),
            "is_material_interface": bool(np.all(
                (geom.fixed_solid | geom.design)[geom.eval_surface])
                if np.any(geom.eval_surface) else False),
            "comment": ("v1: the 'surface' is a line inside the insulation gap "
                        "(not a surface of the part, not reachable by the "
                        "optimiser). v2: it is the chip top face, i.e. a real "
                        "material interface attached to the design domain."),
        },
    }


# ---------------------------------------------------------------------------
# 2. heat budget
# ---------------------------------------------------------------------------
def heat_budget(geom: DemoGeometry, solver: HeatSolver,
                sol: HeatSolution) -> dict[str, Any]:
    bal = solver.energy_balance(sol)
    prof = solver.vertical_flux_profile(sol)          # upward flow across row i|i+1
    row_of = lambda idx: idx // geom.nx                # noqa: E731
    # heat crossing the chip face (interface just above the source top row)
    iy_top = int(max(row_of(solver.source_idx)))
    q_face = float(prof[iy_top]) if iy_top < prof.size else float("nan")
    q_max = float(np.max(np.abs(prof))) if prof.size else float("nan")
    loc = int(np.argmax(np.abs(prof))) if prof.size else -1
    src_row_mean = float(geom.ys[min(iy_top, geom.ny - 1)])
    return {
        **bal,
        "chip_face_row": iy_top,
        "chip_face_y_mm": src_row_mean * 1e3,
        "power_crossing_chip_face_W": q_face,
        "share_through_chip_face": q_face / bal["heat_in_W"] if bal["heat_in_W"] else 0.0,
        "peak_vertical_flux_W": float(prof[loc]) if loc >= 0 else None,
        "peak_vertical_flux_row": loc,
        "vertical_flux_profile_W": [float(v) for v in prof],
        "sink_share": bal["conduction_share_via_sink"],
        "convection_share": bal["convection_share"],
        "verdict": ("all injected power must leave through the cold sink / "
                    "convection; the split shows which path is thermally "
                    "relevant"),
    }


# ---------------------------------------------------------------------------
# 3. series resistance along the heat path
# ---------------------------------------------------------------------------
def vertical_profile(geom: DemoGeometry, T: np.ndarray, x_m: float | None = None,
                     n: int = 200) -> dict[str, list[float]]:
    xq = (0.5 * (geom.xs[0] + geom.xs[-1])) if x_m is None else x_m
    yq = np.linspace(geom.ys[0], geom.ys[-1], n)
    Tq = bilinear_sample(geom, T, np.full_like(yq, xq), yq)
    return {"x_m": [float(xq)], "y_m": yq.tolist(), "T_K": Tq.tolist()}


def resistance_breakdown(geom: DemoGeometry, solver: HeatSolver,
                         sol: HeatSolution) -> dict[str, Any]:
    T = sol.T
    q = float(np.sum(solver.source_q))
    T_sink = float(solver.cfg.dirichlet_T)
    T_chip = float(T[geom.eval_surface].mean()) if np.any(geom.eval_surface) else float("nan")
    r_total = (T_chip - T_sink) / q if q else float("nan")

    # row-averaged temperature through the part
    Tr = T.reshape(geom.ny, geom.nx).mean(axis=1)
    ys = geom.ys
    iy_chip = int(max(np.flatnonzero(geom.source) // geom.nx))
    # NOTE: ``dirichlet_idx`` already holds NODE IDS, so flatnonzero() on it
    # would return 0..n-1 and silently give row 0 (the same slice-index trap as
    # the phase-6 convection bug).  Use the ids directly.
    iy_sink = int(min(np.asarray(solver.dirichlet_idx).ravel() // geom.nx))
    seg = []
    direction = "up" if iy_sink > iy_chip else "down"
    # split the chip->sink path into 4 equal physical slices
    nseg = 4
    edges = np.linspace(ys[iy_chip], ys[iy_sink], nseg + 1)
    for k in range(nseg):
        y0, y1 = edges[k], edges[k + 1]
        i0 = int(np.argmin(np.abs(ys - y0)))
        i1 = int(np.argmin(np.abs(ys - y1)))
        dT = abs(float(Tr[i1] - Tr[i0]))
        r = dT / q if q else float("nan")
        seg.append({"segment": f"{k+1}", "y_from_mm": y0 * 1e3, "y_to_mm": y1 * 1e3,
                    "dT_K": dT, "R_K_per_W": r,
                    "share_of_total": r / r_total if r_total else None})
    return {
        "T_chip_K": T_chip, "T_sink_K": T_sink, "power_W": q,
        "R_total_K_per_W": r_total,
        "segments_chip_to_sink": seg,
        "path_direction": direction,
        "segment_note": ("segments are |dT| of the ROW-MEAN temperature over "
                         "equal slices; when the profile is non-monotone (v1) "
                         "they do not sum to the endpoint difference, so only "
                         "R_total is exact"),
        "T_max_K": float(T.max()),
        "T_max_location_mm": [float(geom.xs[int(np.argmax(T) % geom.nx)] * 1e3),
                              float(geom.ys[int(np.argmax(T) // geom.nx)] * 1e3)],
    }


# ---------------------------------------------------------------------------
# 4. finite void conductivity vs true insulation
# ---------------------------------------------------------------------------
def insulation_limit_study(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                           factors: tuple[float, ...] = (1.0, 0.1, 1e-2, 1e-4, 1e-6),
                           ) -> list[dict[str, Any]]:
    """Scale k_void and re-solve.  A true insulator makes the problem ill-posed."""
    rho = np.zeros(geom.n_nodes)
    rho[geom.fixed_solid] = 1.0
    rho[geom.fixed_void] = 0.0
    out = []
    k0 = float(solver.cfg.k_void)
    for f in factors:
        s2 = HeatSolver(geom, solver.cfg.model_copy(update={"k_void": k0 * f}),
                        dirichlet_idx=solver.dirichlet_idx,
                        dirichlet_val=solver.dirichlet_val,
                        source_weight=None)
        s2.source_q = solver.source_q.copy()          # keep the load identical
        try:
            sol = s2.solve(rho, float(cfg.simp.p_k))
            met = s2.metrics(sol)
            ok = True
            T_chip = float(met["temperature_mean_K"])
            rth = (T_chip - s2.cfg.dirichlet_T) / max(np.sum(s2.source_q), 1e-30)
        except Exception as exc:  # noqa: BLE001
            met, ok, T_chip, rth = {"temperature_rmse_K": None}, False, None, None
            sol = None
        out.append({
            "k_void_scale": f, "k_void_W_mK": k0 * f,
            "k_ratio_solid_void": (s2.cfg.k_solid / (k0 * f)) if f > 0 else None,
            "solved": ok,
            "T_chip_K": T_chip,
            "excess_K": (T_chip - s2.cfg.dirichlet_T) if T_chip is not None else None,
            "R_th_K_per_W": rth,
            "T_max_K": float(sol.T.max()) if sol is not None else None,
        })
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run_thermal_audit(cfg: RunConfig, outdir: str | Path,
                      cases: dict[str, tuple[DemoGeometry, HeatSolver]] | None = None,
                      ) -> dict[str, Any]:
    t0 = perf_counter()
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    if cases is None:
        raise ValueError("run_thermal_audit needs explicit (geom, solver) cases")

    report: dict[str, Any] = {
        "provenance": DEMO,
        "audit_version": AUDIT_VERSION,
        "target_T_K": float(cfg.physics.target_T),
        "sink_T_K": float(cfg.physics.dirichlet_T),
        "cases": {},
        "wall_time_s": 0.0,
    }
    for name, (geom, solver) in cases.items():
        rho = np.zeros(geom.n_nodes)
        rho[geom.fixed_solid] = 1.0
        rho[geom.fixed_void] = 0.0
        sol = solver.solve(rho, float(cfg.simp.p_k))
        bc = boundary_condition_audit(geom, solver)
        budget = heat_budget(geom, solver, sol)
        res = resistance_breakdown(geom, solver, sol)
        ins = insulation_limit_study(cfg, geom, solver,
                                     tuple(cfg.phase6.insulation_factors))
        prof = vertical_profile(geom, sol.T)
        report["cases"][name] = {
            "grid": {"nx": geom.nx, "ny": geom.ny},
            "geometry_meta": geom.meta,
            "boundary_conditions": bc,
            "heat_budget": budget,
            "resistance": res,
            "insulation_limit": ins,
            "vertical_T_profile": prof,
            "objective": {k: float(v) for k, v in solver.metrics(sol).items()},
            "volume_fraction": float(np.mean(rho)),
        }
    report["wall_time_s"] = perf_counter() - t0
    write_json(out / "thermal_audit.json", report)
    return report
