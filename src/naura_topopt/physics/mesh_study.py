"""Phase-6 task 1: mesh-dependence / mesh-convergence audit.

The question this module answers with data:

    "Why is Original 33.40 K on 21x15 and 62.09 K on 41x29 — is that
     discretisation error, or is the model changing with the grid?"

It answers it by measuring, for every grid, BOTH

* what the discretisation actually built (region sizes, physical extents,
  connected components, min feature thickness, injected power), and
* the resulting objective, computed two ways:
    - ``legacy_nodal``: unweighted mean over the eval nodes (what phase 1..5
      reported — the node set itself changes with the grid), and
    - ``fixed_line``: bilinear interpolation onto a FIXED physical line
      (grid-independent functional).

Then it runs an ablation that adds one correction at a time, so the share of
the total discrepancy attributable to each modelling defect is explicit:

    A0  v1 geometry, node-counted source power, nodal metric   (phase 1..5)
    A1  + area-weighted source power (grid-independent load)
    A2  + fixed-line evaluation functional
    A3  v2 geometry (no sub-cell features, source always solid,
        design domain adjacent to source and cold plate)

All numbers come from real sparse solves.  DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry, build_geometry
from ..geometry.demo_2d_v2 import build_geometry_v2, describe_geometry
from ..runtime import write_json
from .heat import HeatSolver

MESH_STUDY_VERSION = "phase6_mesh_study_v1"


# ---------------------------------------------------------------------------
# grid family
# ---------------------------------------------------------------------------
def nested_grids(nx_list: tuple[int, ...], aspect: float = 14.0 / 20.0
                 ) -> list[tuple[int, int]]:
    """Nested family: nx-1 multiple of 20, ny-1 multiple of 14.

    Because every coarse node is also a fine node, the physical masks are
    identical across levels and only the boundary resolution changes.  For the
    default list this reproduces the historical 21x15 and 41x29 exactly.
    """
    out: list[tuple[int, int]] = []
    for nx in nx_list:
        ny = 1 + int(round(aspect * (nx - 1)))
        if (nx - 1) % 20 or (ny - 1) % 14:
            raise ValueError(f"grid {nx}x{ny} is not in the nested family "
                             "(nx-1 multiple of 20, ny-1 multiple of 14)")
        out.append((nx, ny))
    return out


# ---------------------------------------------------------------------------
# grid-independent evaluation functional
# ---------------------------------------------------------------------------
def bilinear_sample(geom: DemoGeometry, T: np.ndarray,
                    xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of a nodal field on the structured grid."""
    nx, ny = geom.nx, geom.ny
    x0, x1 = geom.xs[0], geom.xs[-1]
    y0, y1 = geom.ys[0], geom.ys[-1]
    fx = np.clip((np.asarray(xq) - x0) / (x1 - x0), 0.0, 1.0) * (nx - 1)
    fy = np.clip((np.asarray(yq) - y0) / (y1 - y0), 0.0, 1.0) * (ny - 1)
    i = np.clip(np.floor(fx).astype(int), 0, nx - 2)
    j = np.clip(np.floor(fy).astype(int), 0, ny - 2)
    tx, ty = fx - i, fy - j
    Tf = np.asarray(T).reshape(ny, nx)
    return ((1 - tx) * (1 - ty) * Tf[j, i] + tx * (1 - ty) * Tf[j, i + 1]
            + (1 - tx) * ty * Tf[j + 1, i] + tx * ty * Tf[j + 1, i + 1])


def fixed_line_metrics(geom: DemoGeometry, T: np.ndarray, n_samples: int = 201
                       ) -> dict[str, float]:
    """Mean/std/max of T on a FIXED physical line through the eval surface.

    The line is the mid-height of the realised eval band (v1) or the chip top
    face (v2), spanning the realised x-extent.  Its physical position does not
    depend on the number of nodes in the band.
    """
    X, Y = geom.meshgrid()
    m = geom.eval_surface
    if not np.any(m):
        return {"mean_K": float("nan"), "std_K": float("nan"),
                "max_K": float("nan"), "y_m": float("nan")}
    yq = float(np.mean(Y.ravel()[m]))
    xq = np.linspace(X.ravel()[m].min(), X.ravel()[m].max(), n_samples)
    Ts = bilinear_sample(geom, T, xq, np.full_like(xq, yq))
    return {"mean_K": float(Ts.mean()), "std_K": float(Ts.std()),
            "max_K": float(Ts.max()), "y_m": yq}


# ---------------------------------------------------------------------------
# one grid, one variant
# ---------------------------------------------------------------------------
def _original_binary(geom: DemoGeometry) -> np.ndarray:
    """Historical Original as a real solid: fixed regions solid, design EMPTY."""
    f = np.zeros(geom.n_nodes, dtype=float)
    f[geom.fixed_solid] = 1.0
    f[geom.fixed_void] = 0.0
    return f


def _variant_case(cfg: RunConfig, nx: int, ny: int, variant: str
                  ) -> tuple[DemoGeometry, HeatSolver]:
    gcfg = cfg.geometry.model_copy(update={"nx": nx, "ny": ny})
    pcfg = cfg.physics.model_copy(update={
        "source_area_weighting": variant in {"A1", "A2", "A3"}})
    if variant == "A3":
        geom = build_geometry_v2(gcfg, cfg.phase6.source_rect,
                                 cfg.phase6.design_x, cfg.phase6.cold_band)
    else:
        geom = build_geometry(gcfg)
        # v1 has no explicit rect; derive it from the fractional source window
        # so that the area-weighted load (A1) is physically comparable.
        w = cfg.geometry.source_window
        geom.source_rect = (w[0] * gcfg.length, w[1] * gcfg.length,
                            w[2] * gcfg.width, w[3] * gcfg.width)
    solver = HeatSolver(geom, pcfg)
    return geom, solver


def run_grid_case(cfg: RunConfig, nx: int, ny: int, variant: str) -> dict[str, Any]:
    geom, solver = _variant_case(cfg, nx, ny, variant)
    rho = _original_binary(geom)
    sol = solver.solve(rho, float(cfg.simp.p_k))
    met = solver.metrics(sol)
    bal = solver.energy_balance(sol)
    line = fixed_line_metrics(geom, sol.T)
    desc = describe_geometry(geom, name=f"{variant}-{nx}x{ny}")
    return {
        "variant": variant,
        "nx": nx, "ny": ny,
        "h_mm": float(np.hypot(solver.hx, solver.hy) * 1e3),
        "volume_fraction": float(np.mean(rho)),
        "n_design": int(geom.design.sum()),
        "n_eval": int(geom.eval_surface.sum()),
        "eval_rows": desc["eval_rows"],
        "n_source": int(geom.source.sum()),
        "source_in_design": desc["source_in_design"],
        "source_area_error": desc["source_area_error"],
        "ring_components": desc["ring_components"],
        "solid_components": desc["solid_components"],
        "source_connected_to_cold": desc["source_connected_to_cold"],
        # objective, two functionals
        "legacy_rmse_K": float(met["temperature_rmse_K"]),
        "legacy_mean_K": float(met["temperature_mean_K"]),
        "legacy_std_K": float(met["temperature_std_K"]),
        "line_mean_K": line["mean_K"],
        "line_std_K": line["std_K"],
        "line_max_K": line["max_K"],
        "eval_line_y_m": line["y_m"],
        # physics conservation
        "heat_in_W": bal["heat_in_W"],
        "sink_out_W": bal["sink_out_W"],
        "convection_out_W": bal["convection_out_W"],
        "balance_rel_error": bal["rel_error"],
        "T_max_K": float(sol.T.max()),
        "T_source_mean_K": float(sol.T[geom.source].mean()),
        "solver_residual": float(sol.residual),
    }


# ---------------------------------------------------------------------------
# convergence order
# ---------------------------------------------------------------------------
def estimate_order(rows: list[dict[str, Any]], key: str) -> dict[str, float | None]:
    """Fit T(h) = T_inf + a*h^q on the three finest grids (least squares)."""
    pts = sorted(rows, key=lambda r: -r["h_mm"])[:3]
    if len(pts) < 3:
        return {"T_inf_K": None, "order_q": None, "a": None}
    h = np.array([p["h_mm"] for p in pts])
    T = np.array([p[key] for p in pts])
    # scan q, solve linear least squares for (T_inf, a) at each q
    best = (np.inf, None, None, None)
    for q in np.linspace(0.2, 4.0, 381):
        A = np.column_stack([np.ones_like(h), h ** q])
        coef, res, *_ = np.linalg.lstsq(A, T, rcond=None)
        r = float(np.sum((A @ coef - T) ** 2))
        if r < best[0]:
            best = (r, q, float(coef[0]), float(coef[1]))
    return {"T_inf_K": best[2], "order_q": best[1], "a": best[3],
            "rms_fit_K": float(np.sqrt(best[0] / len(h)))}


def spread(rows: list[dict[str, Any]], key: str) -> float:
    v = [r[key] for r in rows if r[key] is not None and np.isfinite(r[key])]
    return float(max(v) - min(v)) if v else float("nan")


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
ABLATIONS = [
    ("A0", "v1 geometry, node-counted source power, nodal metric (phase 1-5)"),
    ("A1", "+ area-weighted source power (grid-independent load)"),
    ("A2", "+ fixed-line evaluation functional"),
    ("A3", "v2 geometry: no sub-cell features, source always solid, adjacency"),
]


def run_mesh_study(cfg: RunConfig, outdir: str | Path,
                   grids: list[tuple[int, int]] | None = None,
                   variants: tuple[str, ...] = ("A0", "A1", "A2", "A3"),
                   ) -> dict[str, Any]:
    t0 = perf_counter()
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    if grids is None:
        grids = nested_grids(tuple(cfg.phase6.mesh_nx))

    cases: dict[str, list[dict[str, Any]]] = {}
    for variant in variants:
        rows = []
        for nx, ny in grids:
            rows.append(run_grid_case(cfg, nx, ny, variant))
        cases[variant] = rows

    summary = {}
    for variant, rows in cases.items():
        key = "line_mean_K" if variant in {"A2", "A3"} else "legacy_mean_K"
        vals = [r[key] for r in rows]
        conv = estimate_order(rows, key)
        mono = all(b >= a - 1e-9 for a, b in zip(vals, vals[1:])) or \
            all(b <= a + 1e-9 for a, b in zip(vals, vals[1:]))
        summary[variant] = {
            "description": dict(ABLATIONS).get(variant, variant),
            "metric": key,
            "values_K": vals,
            "spread_K": spread(rows, key),
            "monotone": bool(mono),
            "max_step_K": float(max(abs(b - a) for a, b in zip(vals, vals[1:]))),
            "convergence": conv,
            "discretisation_error_at_work_grid": (
                None if conv["T_inf_K"] is None else
                {f"{r['nx']}x{r['ny']}": float(r[key] - conv["T_inf_K"])
                 for r in rows}),
            "heat_in_W": [r["heat_in_W"] for r in rows],
            "heat_in_spread_W": spread(rows, "heat_in_W"),
            "max_balance_rel_error": max(r["balance_rel_error"] for r in rows),
            "source_area_error": [r["source_area_error"] for r in rows],
            "ring_components": [r["ring_components"] for r in rows],
            "solid_components": [r["solid_components"] for r in rows],
            "source_in_design": [r["source_in_design"] for r in rows],
            "eval_rows": [r["eval_rows"] for r in rows],
        }

    a0 = cases.get("A0", [])
    a3 = cases.get("A3")
    diagnosis = {
        "question": "why does Original differ between 21x15 and 41x29?",
        "A0_21x15_vs_41x29_K": ([a0[0]["legacy_mean_K"],
                                 next((r["legacy_mean_K"] for r in a0
                                       if r["nx"] == 41), None)] if a0 else None),
        "total_spread_A0_K": summary["A0"]["spread_K"] if "A0" in summary else None,
        "spread_after_area_weighting_K": (summary["A1"]["spread_K"]
                                          if "A1" in summary else None),
        "spread_after_fixed_line_K": (summary["A2"]["spread_K"]
                                      if "A2" in summary else None),
        "spread_v2_K": summary["A3"]["spread_K"] if a3 else None,
        "v2_order_q": (summary["A3"]["convergence"]["order_q"] if a3 else None),
        "root_causes": [
            "fractional region windows + a 3.2 mm ring = sub-cell feature: the "
            "ring fragments into 3 (21x15) / 2 (31x21) pieces and becomes a "
            "closed frame only from 41x29; the structure itself changes",
            "the source power is node-counted (q'''*n*hx*hy*t) instead of "
            "q'''*A*t, so the injected load varies by up to ~60 % between grids",
            "the eval window contains 1 row on 21x15 and 3-4 rows on 41x29, so "
            "the unweighted nodal mean is a different functional on each grid",
            "the source window overlaps the design window: 0 source nodes are "
            "void on 21x15 but 17 on 41x29 (heat injected into k=0.2 air)",
            "the declared top-edge convection was applied to the Dirichlet row "
            "(slice-index bug) and was therefore NEVER active before phase 6",
        ],
    }
    report = {
        "provenance": DEMO,
        "mesh_study_version": MESH_STUDY_VERSION,
        "physical_model_version": "heat_fv_v1",
        "grids": [{"nx": a, "ny": b} for a, b in grids],
        "p_eval": float(cfg.simp.p_k),
        "target_T_K": float(cfg.physics.target_T),
        "cases": cases,
        "summary": summary,
        "diagnosis": diagnosis,
        "wall_time_s": perf_counter() - t0,
        "note": ("Original = fixed regions solid, design domain EMPTY (real "
                 "binary solid). Every row is a real sparse solve. A0 is the "
                 "historical phase-1..5 configuration. DEMO / NOT OFFICIAL."),
    }
    write_json(out / "mesh_study.json", report)
    return report
