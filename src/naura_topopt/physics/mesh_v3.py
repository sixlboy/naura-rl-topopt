"""Phase-7 task 4: three-level mesh convergence for model v3.

The design is always defined on the 4 mm lattice, so every evaluation grid is an
EXACT integer refinement of it: the solid node set, the material area, the
source area and the boundary areas are identical on 31x21, 61x41, 121x81 and
241x161.  Refining therefore changes only the interior resolution of the same
physical problem — no nearest-neighbour upsampling of a continuous field, no
thresholding, no geometry drift.

What is measured
----------------
* absolute convergence of ``J_hotspot`` for the fixed reference designs
  (Original, Full-Solid, best heuristic, best optimiser),
* Richardson estimate ``T_inf`` and observed order ``q``,
* energy-balance residual at every level (must stay ~1e-11),
* the *difference* between designs, which is what the ranking conclusions rest
  on, and its drift between levels,
* whether the ranking survives refinement.

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..physics.model_v3 import empty_design, lattice_case, make_case
from ..runtime import get_logger, write_json

MESH_VERSION = "phase7_v3_mesh_v1"


def richardson(values: Sequence[float], ratios: Sequence[float]
               ) -> dict[str, float]:
    """Fit ``T(h) = T_inf + a h^q`` on three levels by least squares in log space.

    ``values`` are ordered coarse -> fine, ``ratios`` are ``h_i / h_{i+1}``.
    With three levels the three unknowns are solved exactly by scanning ``q``
    and solving the linear 2x2 system for ``(a, T_inf)`` at each ``q``.
    """
    v = np.asarray(values, dtype=float)
    if v.size < 3:
        return {"q": float("nan"), "T_inf": float(v[-1]), "a": float("nan")}
    # heights relative to the finest level
    h = np.ones(v.size)
    for k in range(v.size - 2, -1, -1):
        h[k] = h[k + 1] * float(ratios[k])
    best = None
    for q in np.linspace(0.05, 4.0, 4000):
        A = np.vstack([h ** q, np.ones_like(h)]).T
        sol, res, *_ = np.linalg.lstsq(A, v, rcond=None)
        rss = float(np.sum((A @ sol - v) ** 2))
        if best is None or rss < best[0]:
            best = (rss, q, sol)
    assert best is not None
    _, q, sol = best
    return {"q": float(q), "a": float(sol[0]), "T_inf": float(sol[1]),
            "rss": float(best[0])}


def run_v3_mesh_study(cfg: RunConfig, outdir: str | Path,
                      designs: dict[str, np.ndarray] | None = None
                      ) -> dict[str, Any]:
    log = get_logger()
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    cells = tuple(cfg.p7.mesh_cells)
    lat = lattice_case(cfg)

    if designs is None:
        from ..topology.heuristics_v3 import heuristic_family
        fam = heuristic_family(cfg, cfg.p7.volume_cap_design)
        designs = {"Original": empty_design(cfg),
                   "Full-Solid": np.where(lat.geom.fixed_solid, 1.0, 0.0).repeat(1)}
        designs["Full-Solid"][lat.geom.design] = 1.0
        best_h = min((k for k in fam if not k.startswith("H11")),
                     key=lambda k: make_case(cfg, cfg.p7.working_cells).objective(fam[k]))
        designs[f"heuristic:{best_h}"] = fam[best_h]

    levels: dict[int, Any] = {}
    table: dict[str, dict[str, float]] = {n: {} for n in designs}
    balances: dict[str, dict[str, float]] = {n: {} for n in designs}
    grids: dict[str, dict[str, Any]] = {}
    for c in cells:
        case = make_case(cfg, c)
        grids[str(c)] = {"nx": case.geom.nx, "ny": case.geom.ny,
                         "h_mm": 1e3 * (case.geom.xs[-1] - case.geom.xs[0]) / (case.geom.nx - 1),
                         "nodes": case.geom.n_nodes}
        levels[c] = case
        for name, f in designs.items():
            met = case.metrics(f)
            table[name][str(c)] = float(met["hotspot_rise_K"])
            balances[name][str(c)] = float(met["balance"])
        log.info(f"[v3-mesh] {case.geom.nx}x{case.geom.ny} done")

    # one refinement ratio per coarse->fine step (h_i / h_{i+1})
    ratios = [cells[k + 1] / cells[k] for k in range(len(cells) - 1)]

    conv: dict[str, Any] = {}
    for name in designs:
        v = [table[name][str(c)] for c in cells]
        r = richardson(v, ratios)
        conv[name] = {
            "values_K": v,
            "T_inf_K": r["T_inf"], "order_q": r["q"],
            "error_finest_K": v[-1] - r["T_inf"],
            "error_working_pct": (100.0 * (table[name][str(cfg.p7.verify_cells)]
                                           - r["T_inf"]) / r["T_inf"]
                                  if str(cfg.p7.verify_cells) in table[name] else None),
            "max_balance": max(balances[name].values()),
        }

    # difference-based uncertainty: the ranking rests on differences, and the
    # discretisation bias is largely common to all designs
    key = cfg.p7.verify_cells
    diffs: dict[str, float] = {}
    diffs_fine: dict[str, float] = {}
    diff_detail: dict[str, Any] = {}
    if str(key) in grids:
        finer = [c for c in cells if c > key]
        base = next(n for n in designs if n == "Original")
        for name in designs:
            if name == base:
                continue
            series = [table[base][str(c)] - table[name][str(c)] for c in cells]
            r = richardson(series, ratios)
            d1 = table[base][str(key)] - table[name][str(key)]
            diffs[name] = float(d1)
            if finer:
                diffs_fine[name] = float(table[base][str(finer[-1])]
                                         - table[name][str(finer[-1])])
            # the honest error bar on a DESIGN DIFFERENCE is its own Richardson
            # residual, not the residual of either absolute value
            diff_detail[name] = {
                "series_K": series,
                "T_inf_K": r["T_inf"], "order_q": r["q"],
                "error_at_working_grid_K": float(d1 - r["T_inf"]),
                "error_at_finest_grid_K": float(series[-1] - r["T_inf"]),
                "uncertainty_K": float(abs(d1 - r["T_inf"])),
            }
    diff_drift = {k: diffs_fine[k] - diffs[k] for k in diffs if k in diffs_fine}
    worst_u = max((d["uncertainty_K"] for d in diff_detail.values()), default=None)

    def _rank(level: int) -> list[str]:
        return [n for n in sorted(designs, key=lambda n: table[n][str(level)])]

    rankings = {str(c): _rank(c) for c in cells}
    ref_rank = rankings[str(key)]
    rank_stable = {str(c): rankings[str(c)] == ref_rank for c in cells}

    report = {
        "provenance": DEMO,
        "mesh_version": MESH_VERSION,
        "physical_model": "heat_fv_v3_dual_die",
        "design_lattice": {"cells": cfg.p7.lattice_cells,
                           "note": "designs are defined here; every grid below "
                                   "is an exact integer refinement"},
        "levels": grids,
        "objective": "hotspot rise K = max(T_working_surface) - T_cold",
        "table_K": table,
        "balance": balances,
        "convergence": conv,
        "difference_vs_original": {"at_working_grid": diffs,
                                   "at_finest_grid": diffs_fine,
                                   "drift_K": diff_drift,
                                   "max_abs_drift_K": (max(abs(v) for v in diff_drift.values())
                                                       if diff_drift else None),
                                   "detail": diff_detail,
                                   "max_uncertainty_K": worst_u},
        "ranking": rankings,
        "ranking_stable": rank_stable,
        "resolved_differences": {
            "criterion": "a design difference is RESOLVED only if |diff| > its "
                         "own Richardson uncertainty",
            "status": {k: ("RESOLVED" if abs(diffs[k]) > d["uncertainty_K"]
                           else "INCONCLUSIVE")
                       for k, d in diff_detail.items()},
        },
        "note": ("Absolute values carry a first-order discretisation bias that is "
                 "common to all designs; differences drift far less but are NOT "
                 "exact. Every claimed gain must be compared with "
                 "difference_vs_original.max_uncertainty_K. DEMO / NOT OFFICIAL."),
    }
    write_json(out / "v3_mesh.json", report)
    return report
