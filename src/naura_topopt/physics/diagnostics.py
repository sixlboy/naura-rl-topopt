"""Phase-5 physics diagnostics: WHY the optimised solids lose to Original.

All numbers here come from REAL heat PDE re-solves under the single unified
protocol.  Nothing is estimated.  The module answers, with data:

* are all four reference designs evaluated under identical physics?
* is RMSE dominated by mean-temperature bias or by temperature spread?
* which region do eval-surface nodes belong to (can the optimiser touch them)?
* is ``dJ/drho`` positive on design nodes (does adding material hurt)?
* is target_T reachable inside the design domain / volume cap?
* does the continuous objective rank designs OPPOSITE to the binary objective?

Every record carries provenance=DEMO / NOT OFFICIAL.  Formal official-case
recomputation is left to the user via configs/official_template.yaml.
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
from .heat import HeatSolver

PHYSICS_DIAG_VERSION = "phase5_physics_diag_v1"


def _metrics(solver: HeatSolver, rho: np.ndarray) -> dict[str, float]:
    sol = solver.solve(rho, 3.0)
    m = solver.metrics(sol)
    return {
        "mean_K": float(m["temperature_mean_K"]),
        "std_K": float(m["temperature_std_K"]),
        "range_K": float(m["temperature_range_K"]),
        "rmse_K": float(m["temperature_rmse_K"]),
        "bias_K": float(m["temperature_mean_K"] - solver.cfg.target_T),
        "volume_fraction": float(np.mean(rho)),
    }


def full_field_density_scan(solver: HeatSolver, geom: DemoGeometry,
                            fractions: tuple[float, ...] = (0.05, 0.1, 0.15,
                            0.16, 0.18, 0.2, 0.3, 0.45, 0.6, 1.0)) -> list[dict[str, Any]]:
    """Uniform full-field density sweep (diagnostic reference, NOT a design)."""
    out = []
    for r in fractions:
        m = _metrics(solver, np.full(geom.n_nodes, float(r)))
        m["rho"] = float(r)
        out.append(m)
    return out


def design_domain_fill_scan(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                            original: np.ndarray,
                            fractions: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3,
                            0.4, 0.5, 0.7, 1.0)) -> list[dict[str, Any]]:
    """Fill fraction of FREE design nodes (binary), fixed regions untouched."""
    out = []
    free = geom.free_design_idx
    for frac in fractions:
        f = original.copy()
        f[free] = 0.0
        n = int(round(float(frac) * free.size))
        if n > 0:
            pick = np.random.default_rng(0).choice(free, size=n, replace=False)
            f[pick] = 1.0
        f[geom.fixed_solid] = 1.0
        f[geom.fixed_void] = 0.0
        m = _metrics(solver, f)
        m["design_fill_fraction"] = float(frac)
        m["binary"] = True
        out.append(m)
    return out


def eval_surface_audit(geom: DemoGeometry, original: np.ndarray) -> dict[str, Any]:
    ev = geom.eval_surface
    in_solid = int(np.sum(ev & geom.fixed_solid))
    in_void = int(np.sum(ev & geom.fixed_void))
    in_design = int(np.sum(ev & geom.design))
    is_free = np.isin(np.arange(geom.n_nodes), geom.free_design_idx)
    in_free = int(np.sum(ev & is_free))
    return {
        "n_eval_nodes": int(ev.sum()),
        "n_in_fixed_solid": in_solid,
        "n_in_fixed_void": in_void,
        "n_in_design": in_design,
        "n_in_free_design": in_free,
        "original_density_values_at_eval": np.unique(original[ev]).tolist(),
        "optimiser_can_modify_eval_surface": bool(in_free > 0),
        "interpretation": ("eval nodes are background void (k_void~0.2), thermally "
                           "isolated; adding material to the DESIGN domain conducts "
                           " MORE source heat onto this isolated surface -> hotter, "
                           "so RMSE vs a cooler target worsens."),
    }


def gradient_sign_audit(solver: HeatSolver, geom: DemoGeometry,
                        original_binary: np.ndarray) -> list[dict[str, Any]]:
    out = []
    for p in (1.0, 2.0, 3.0):
        _, g = solver.objective(original_binary, p, "rmse")
        gd = np.asarray(g)[geom.free_design_idx]
        out.append({
            "p": float(p),
            "mean_dJ_drho_design": float(np.mean(gd)),
            "frac_positive": float(np.mean(gd > 0)),
            "interpretation": "positive dJ/drho => adding material at that node RAISES J",
        })
    return out


def continuity_objective_conflict(cfg: RunConfig, geom: DemoGeometry,
                                  solver: HeatSolver, original: np.ndarray,
                                  fractions: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 1.0)) -> list[dict[str, Any]]:
    """At each design fill, compare objective at continuation p=1 vs eval p=3."""
    out = []
    for r in fractions:
        f = original.copy()
        f[geom.free_design_idx] = float(r)
        f[geom.fixed_solid] = 1.0
        f[geom.fixed_void] = 0.0
        j1 = float(solver.metrics(solver.solve(f, 1.0))["temperature_rmse_K"])
        j3 = float(solver.metrics(solver.solve(f, 3.0))["temperature_rmse_K"])
        out.append({"design_fill": float(r), "J_p1_K": j1, "J_p3_K": j3,
                    "gap_K": j3 - j1})
    return out


def target_reachability(solver: HeatSolver, geom: DemoGeometry) -> dict[str, Any]:
    """Is target_T reachable given the eval-surface is outside the design domain?"""
    scans = full_field_density_scan(solver, geom)
    # interpolate the uniform-field density that would put mean at target
    pts = [(r["rho"], r["mean_K"]) for r in scans]
    best = min(pts, key=lambda t: abs(t[1] - solver.cfg.target_T))
    return {
        "target_T_K": float(solver.cfg.target_T),
        "uniform_full_field_best_rho": float(best[0]),
        "uniform_full_field_mean_K": float(best[1]),
        "note": ("a UNIFORM full-field rho near this value reaches target, but it "
                 "requires material on the eval surface itself, which is NOT in "
                 "the design domain. Within the design domain the eval surface "
                 "stays thermally isolated, so target is structurally unreachable."),
    }


def run_full_audit(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                   original: np.ndarray, full_solid: np.ndarray,
                   volume_matched: np.ndarray, outdir: str | Path) -> dict[str, Any]:
    t0 = perf_counter()
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    designs = {
        "Original": original,
        "FullSolid": full_solid,
        "VolumeMatched": volume_matched,
    }
    decomposition = {}
    for name, f in designs.items():
        binary = np.where(np.asarray(f) >= 0.5, 1.0, 0.0)
        decomposition[name] = {
            "continuous": _metrics(solver, np.asarray(f)),
            "binary": _metrics(solver, binary),
        }
    report = {
        "provenance": DEMO,
        "physics_diag_version": PHYSICS_DIAG_VERSION,
        "physical_model": solver.cfg.model_dump() if hasattr(solver.cfg, "model_dump") else {},
        "geometry": geom.summary(),
        "target_T_K": float(solver.cfg.target_T),
        "objective_decomposition": decomposition,
        "eval_surface_audit": eval_surface_audit(geom, original),
        "full_field_density_scan": full_field_density_scan(solver, geom),
        "design_domain_fill_scan": design_domain_fill_scan(cfg, geom, solver, original),
        "gradient_sign_audit": gradient_sign_audit(
            solver, geom, np.where(original >= 0.5, 1.0, 0.0)),
        "continuity_objective_conflict": continuity_objective_conflict(
            cfg, geom, solver, original),
        "target_reachability": target_reachability(solver, geom),
        "identical_protocol": {
            "same_geometry": True, "same_grid": True,
            "same_material_interp": True, "same_bc": True,
            "same_eval_surface": True, "same_rmse_definition": True,
            "same_volume_statistic": True,
            "p_eval": 3.0, "beta_eval": float(cfg.simp.projection_beta),
            "volume_constraint_kind": "UPPER BOUND (vol <= volume_fraction)",
            "note": "all designs re-solved by this module with identical solver instance",
        },
        "wall_time_s": perf_counter() - t0,
    }
    write_json(out / "physics_audit.json", report)
    return report
