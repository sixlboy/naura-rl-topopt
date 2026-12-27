"""Phase-8 task 11: grid refinement and paired-difference uncertainty on v4.

The phase-7 lesson that this module must not lose (L10):

    **a difference between two designs does not carry the absolute error of
    either design.**  Richardson extrapolation of ``J_A`` and ``J_B``
    separately gives two error bars that are dominated by a bias common to both
    (the same discretisation on the same grid), so comparing them makes a real
    0.1 K difference look unresolved.  The honest error bar on ``J_A - J_B`` is
    the Richardson residual of the DIFFERENCE series itself, and that is what is
    reported and used.

Also reported, because a node-centred scheme on a replicated mask drifts:

* the discrete solid area at every level (``n_solid * hx * hy``) with its O(h)
  perimeter bias and the implied volume-fraction drift;
* the injected power and the energy-balance residual at every level;
* every candidate re-evaluated on the SAME grid before any difference is quoted.

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d_v4 import geometry_hash
from ..physics import model_v4 as M
from ..physics.cases_v4 import load_conditions
from ..runtime import get_logger, write_json
from .mesh_v3 import richardson

MESH_VERSION = "phase8_v4_mesh_v1"


def _candidates(cfg: RunConfig, cond, outdir: Path | None) -> dict[str, np.ndarray]:
    """Empty, full, best rule and (if available) the best optimiser design."""
    from ..topology.heuristics_v4 import REFERENCE, heuristic_family
    cap = float(cfg.p8.volume_cap_design)
    fam = heuristic_family(cfg, cond, cap)
    case = M.make_case(cfg, cfg.p8.working_cells, cond)
    scored = {k: (float(case.objective(f)), f) for k, f in fam.items()}
    best_rule = min((k for k in scored if k != REFERENCE),
                    key=lambda k: scored[k][0])
    out = {"empty": M.empty_design(cfg, cond),
           "full-solid": M.full_design(cfg, cond),
           f"rule:{best_rule}": np.asarray(fam[best_rule], dtype=float)}
    if outdir is not None:
        import json
        p = outdir / "v4_caseopt.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            e = (d.get("conditions") or {}).get(cond.id)
            if e:
                nm = e["best_optimiser"]["name"]
                q = outdir / f"design_{cond.id}__{nm}.npy"
                if q.exists():
                    out[f"opt:{nm}"] = np.load(q)
    return out


def run_v4_mesh_study(cfg: RunConfig, outdir: str | Path,
                      ids: list[str] | None = None,
                      designs: dict[str, np.ndarray] | None = None
                      ) -> dict[str, Any]:
    log = get_logger()
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    cells = tuple(cfg.p8.mesh_cells)
    conds = load_conditions(cfg)
    pick = [c for c in conds if c.id in (ids or ("A6-uniform", "A4-ends",
                                                 "C1-left-only"))]
    conds = pick or conds[:3]
    ratios = [cells[k + 1] / cells[k] for k in range(len(cells) - 1)]

    report: dict[str, Any] = {
        "provenance": DEMO, "version": MESH_VERSION,
        "physical_model": M.MODEL_VERSION,
        "mesh_cells": list(cells),
        "ratios": ratios,
        "conditions": [c.id for c in conds],
        "per_condition": {},
        "note": ("differences carry their own Richardson residual, never the "
                 "absolute error of either design. DEMO / NOT OFFICIAL."),
    }

    for cond in conds:
        designs = _candidates(cfg, cond, out)
        table: dict[str, dict[str, float]] = {}
        fills: dict[str, dict[str, float]] = {}
        power: dict[str, float] = {}
        grids: dict[str, dict[str, Any]] = {}
        for c in cells:
            case = M.make_case(cfg, c, cond)
            g = case.geom
            hx = (g.xs[-1] - g.xs[0]) / (g.nx - 1)
            hy = (g.ys[-1] - g.ys[0]) / (g.ny - 1)
            grids[str(c)] = {"nx": g.nx, "ny": g.ny, "nodes": int(g.n_nodes),
                             "h_mm": 1e3 * hx}
            power[str(c)] = float(np.sum(case.solver.source_q))
            for name, f in designs.items():
                case2 = M.make_case(cfg, c, cond)
                rec = case2.evaluate(f, state="binary", with_mechanics=False)
                table.setdefault(name, {})[str(c)] = float(rec["objective_K"])
                area = float((np.asarray(f) >= 0.5).sum() * hx * hy * 1e6)
                fills.setdefault(name, {})[str(c)] = {
                    "solid_nodes": int((np.asarray(f) >= 0.5).sum()),
                    "area_mm2": area,
                    "design_fill": float(rec["design_fill"]),
                    "balance_rel_error": rec["energy_balance_rel_error"],
                }
            log.info(f"[v4-mesh] {cond.id} {g.nx}x{g.ny} done")

        conv = {}
        for name in designs:
            v = [table[name][str(c)] for c in cells]
            r = richardson(v, ratios)
            area = [fills[name][str(c)]["area_mm2"] for c in cells]  # noqa: F841
            conv[name] = {
                "values_K": v, "T_inf_K": r["T_inf"], "order_q": r["q"],
                "error_finest_K": v[-1] - r["T_inf"],
                "total_drift_pct": (100.0 * (v[0] - r["T_inf"]) / r["T_inf"]
                                    if r["T_inf"] else None),
                "solid_area_mm2": area,
                # A node-defined region has area n*hx*hy, so the SAME node set
                # measures a larger area on a coarser grid by exactly
                # (h_coarse/h_fine)^2.  That is a property of the node-centred
                # discretisation, not a change of material: the node set is
                # preserved exactly (mask replication below).  The ratio is
                # reported instead of a percentage drift because the percentage
                # is meaningless (it only restates the grid ratio).
                "area_ratio_coarsest_over_finest": (area[0] / area[-1]
                                                    if area[-1] else None),
                "expected_area_ratio": (cells[-1] / cells[0]) ** 2,
                "design_fill": {k: v2["design_fill"]
                                for k, v2 in fills[name].items()},
                "max_balance_rel_error": max(
                    v2["balance_rel_error"] or 0.0
                    for v2 in fills[name].values()),
            }

        # paired differences with their OWN Richardson residual
        names = list(designs)
        ref_name = "full-solid" if "full-solid" in names else names[0]
        diffs: dict[str, Any] = {}
        for name in names:
            if name == ref_name:
                continue
            series = [table[ref_name][str(c)] - table[name][str(c)] for c in cells]
            r = richardson(series, ratios)
            d_work = table[ref_name][str(cfg.p8.verify_cells)] \
                - table[name][str(cfg.p8.verify_cells)]
            err = abs(d_work - r["T_inf"])
            diffs[f"{ref_name} - {name}"] = {
                "series_K": series, "difference_at_working_grid_K": d_work,
                "difference_T_inf_K": r["T_inf"], "order_q": r["q"],
                "uncertainty_K": err,
                "ratio": (abs(d_work) / err) if err > 0 else None,
                "resolved": bool(err > 0 and abs(d_work) / err > 5),
            }
        report["per_condition"][cond.id] = {
            "candidates": conv, "grids": grids, "power_by_grid": power,
            "power_spread_rel": ((max(power.values()) - min(power.values()))
                                 / max(power.values())),
            "paired_differences": diffs,
        }

    # every mask must be identical across the family (W6) - re-checked here
    from ..geometry.demo_2d_v4 import replicate_lattice_v4
    ref = conds[0]
    lat = M.lattice_case(cfg, ref)
    rep_ok = {}
    for c in cells:
        cc = M.make_case(cfg, c, ref)
        bad = [nm for nm in ("design", "fixed_solid", "fixed_void", "source",
                             "cold", "eval_surface")
               if not np.array_equal(
                   replicate_lattice_v4(getattr(lat.geom, nm).astype(float),
                                        cc.gcfg, cfg.p8) >= 0.5,
                   getattr(cc.geom, nm))]
        rep_ok[str(c)] = {"mismatched": bad, "identical": not bad}
    report["mask_replication"] = rep_ok
    report["geometry_hash"] = geometry_hash(lat.geom, cfg.p8)
    write_json(out / "v4_mesh.json", report)
    log.info(f"[v4-mesh] {len(conds)} conditions x {len(cells)} grids -> "
             f"{out / 'v4_mesh.json'}")
    return report
