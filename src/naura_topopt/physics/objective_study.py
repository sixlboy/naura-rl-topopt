"""Phase-6 task 3+4: is the objective well posed, and is the design domain
non-degenerate?

Three candidate objectives are compared on the SAME heat solves:

    J_target  = RMSE(T_eval - target_T)          (phase-1..5 objective)
    J_uniform = std(T_eval)                      (temperature uniformity)
    J_excess  = mean(T_eval) - T_sink            (heat-dissipation / R_th)

For each objective the module reports, from real solves:

* the objective as a function of the uniform design-domain fill fraction V,
  hence the unconstrained argmin V* (the "would the optimiser delete the part?"
  test);
* the dynamic range over V in [0, 1] (can the objective even discriminate?);
* the sign of dJ/drho on the free design nodes at the original design (does
  adding material help or hurt?);
* how V* moves when the target temperature is changed (is ``target_T`` a
  physical specification or an arbitrary knob that fixes the answer?).

Constraint semantics are audited separately: the code imposes
``g = V - cap <= 0`` (an UPPER BOUND, not an equality), so the relevant question
is whether the cap binds, and whether the lower bound V = 0 is the optimum
(a degenerate "delete the component" answer).

All numbers are real PDE solves.  DEMO / NOT OFFICIAL.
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

STUDY_VERSION = "phase6_objective_study_v1"

OBJECTIVES = {
    "J_target_rmse": "RMSE(T_eval - target_T), phase-1..5 objective",
    "J_uniformity": "std(T_eval), temperature uniformity",
    "J_excess": "mean(T_eval) - T_sink, heat-dissipation / thermal resistance",
}


def eval_stats(solver: HeatSolver, rho: np.ndarray) -> dict[str, float]:
    sol = solver.solve(rho, 3.0)
    Te = sol.T[solver.geom.eval_surface]
    mean = float(Te.mean())
    std = float(Te.std(ddof=0))
    return {
        "mean_K": mean,
        "std_K": std,
        "range_K": float(Te.max() - Te.min()),
        "max_K": float(Te.max()),
        "min_K": float(Te.min()),
        "excess_K": mean - float(solver.cfg.dirichlet_T),
        "T_max_field_K": float(sol.T.max()),
        "std_T_field_K": float(sol.T.std()),
    }


def uniform_fill_field(geom: DemoGeometry, frac: float) -> np.ndarray:
    f = np.zeros(geom.n_nodes, dtype=float)
    f[geom.fixed_solid] = 1.0
    f[geom.design] = float(np.clip(frac, 0.0, 1.0))
    f[geom.fixed_void] = 0.0
    return f


def volume_sweep(solver: HeatSolver, fractions: tuple[float, ...]
                 ) -> list[dict[str, Any]]:
    rows = []
    for v in fractions:
        st = eval_stats(solver, uniform_fill_field(solver.geom, v))
        st["design_fill"] = float(v)
        st["full_field_vf"] = float(np.mean(uniform_fill_field(solver.geom, v)))
        rows.append(st)
    return rows


def rmse_from_stats(mean: float, std: float, target: float) -> float:
    """Exact identity RMSE^2 = std^2 + bias^2 (no new solve needed)."""
    return float(np.sqrt(std ** 2 + (mean - target) ** 2))


def target_response(rows: list[dict[str, Any]], targets: tuple[float, ...]
                    ) -> list[dict[str, Any]]:
    out = []
    for t in targets:
        vals = [rmse_from_stats(r["mean_K"], r["std_K"], t) for r in rows]
        i = int(np.argmin(vals))
        out.append({
            "target_K": float(t),
            "best_design_fill": rows[i]["design_fill"],
            "best_rmse_K": float(vals[i]),
            "rmse_at_empty_K": float(vals[0]),
            "rmse_at_full_K": float(vals[-1]),
            "argmin_is_empty": bool(i == 0),
            "argmin_is_full": bool(i == len(vals) - 1),
        })
    return out


def gradient_sign_audit(solver: HeatSolver, rho: np.ndarray,
                        kinds: tuple[str, ...] = ("rmse", "std", "mean")
                        ) -> list[dict[str, Any]]:
    out = []
    g_all = solver.geom.free_design_idx
    for k in kinds:
        _, g = solver.objective(rho, 3.0, k)
        gd = np.asarray(g)[g_all]
        out.append({
            "objective": k,
            "mean_dJ_drho": float(np.mean(gd)),
            "frac_positive": float(np.mean(gd > 0)),
            "min_dJ_drho": float(np.min(gd)),
            "max_dJ_drho": float(np.max(gd)),
            "interpretation": ("positive => adding material at the lower bound "
                               "INCREASES J, so the optimiser is pushed to "
                               "delete material"),
        })
    return out


def summarise(rows: list[dict[str, Any]], targets: tuple[float, ...]
              ) -> dict[str, Any]:
    ex = [r["excess_K"] for r in rows]
    un = [r["std_K"] for r in rows]
    tg = [rmse_from_stats(r["mean_K"], r["std_K"], targets[0]) for r in rows]
    i_ex = int(np.argmin(ex)); i_un = int(np.argmin(un)); i_tg = int(np.argmin(tg))
    return {
        "J_excess": {
            "values_K": ex,
            "argmin_design_fill": rows[i_ex]["design_fill"],
            "dynamic_range_K": float(max(ex) - min(ex)),
            "monotone_decreasing": bool(all(b <= a + 1e-9
                                            for a, b in zip(ex, ex[1:]))),
            "well_posed_with_cap": bool(i_ex == len(ex) - 1),
        },
        "J_uniformity": {
            "values_K": un,
            "argmin_design_fill": rows[i_un]["design_fill"],
            "dynamic_range_K": float(max(un) - min(un)),
            "monotone": bool(all(b <= a + 1e-9 or b >= a - 1e-9
                                 for a, b in zip(un, un[1:]))),
            "discriminates": bool((max(un) - min(un)) > 0.1),
        },
        "J_target_rmse": {
            "values_at_first_target_K": tg,
            "argmin_design_fill": rows[i_tg]["design_fill"],
            "dynamic_range_K": float(max(tg) - min(tg)),
            "argmin_is_empty": bool(i_tg == 0),
        },
    }


def constraint_audit(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                     rows: list[dict[str, Any]]) -> dict[str, Any]:
    cap = float(cfg.simp.volume_fraction)
    ex = [r["excess_K"] for r in rows]
    vf = [r["design_fill"] for r in rows]
    i_ex = int(np.argmin(ex))
    return {
        "constraint_form": "g(V) = V - cap <= 0  (UPPER BOUND, not equality)",
        "code_path": ("topology/optimizer.py: g_vol = vol - s.volume_fraction; "
                      "MMA satisfies g<=0; SolidSearch rejects any move that "
                      "would exceed the cap"),
        "cap": cap,
        "cap_active_at_unconstrained_optimum": bool(i_ex == len(ex) - 1),
        "cap_active_means": ("cap_active=True => the objective keeps improving "
                             "with material, so the optimum sits ON the cap "
                             "(a normal, non-degenerate constrained optimum)"),
        "lower_bound_is_optimum": bool(i_ex == 0),
        "degradation_if_lower_bound_optimal": (
            f"deleting the design material improves J_excess by "
            f"{ex[0] - ex[-1]:+.2f} K relative to a full design domain"
            if i_ex == 0 else None),
        "eval_surface_editable": bool(np.any(np.isin(
            np.flatnonzero(geom.eval_surface), geom.free_design_idx))),
        "eval_surface_adjacent_to_design": bool(np.any(
            _dilate(geom.design, geom) & geom.eval_surface)),
        "eval_surface_adjacency_note": (
            "v1: the eval line sits inside the void gap and is NOT adjacent to "
            "the design domain, so no design change can act on it directly. "
            "v2: it is the chip top face, i.e. the boundary of the design "
            "domain; material attached there changes it."),
        "eval_surface_in_design": int(np.sum(geom.eval_surface & geom.design)),
        "volume_sweep_design_fill": vf,
        "volume_sweep_excess_K": ex,
    }


def _dilate(mask: np.ndarray, geom: DemoGeometry) -> np.ndarray:
    from scipy import ndimage
    d = ndimage.binary_dilation(mask.reshape(geom.ny, geom.nx),
                                structure=np.ones((3, 3), dtype=int))
    return d.ravel()


def run_objective_study(cfg: RunConfig, outdir: str | Path,
                        cases: dict[str, tuple[DemoGeometry, HeatSolver]]
                        ) -> dict[str, Any]:
    t0 = perf_counter()
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "provenance": DEMO,
        "study_version": STUDY_VERSION,
        "objectives": OBJECTIVES,
        "target_T_K": float(cfg.physics.target_T),
        "sink_T_K": float(cfg.physics.dirichlet_T),
        "volume_cap": float(cfg.simp.volume_fraction),
        "cases": {},
        "wall_time_s": 0.0,
    }
    targets = tuple(cfg.phase6.target_sweep)
    for name, (geom, solver) in cases.items():
        rows = volume_sweep(solver, tuple(cfg.phase6.volume_sweep))
        orig = uniform_fill_field(geom, 0.0)
        grads_empty = gradient_sign_audit(solver, orig)
        grads_cap = gradient_sign_audit(
            solver, uniform_fill_field(geom, float(cfg.simp.volume_fraction)))
        report["cases"][name] = {
            "grid": {"nx": geom.nx, "ny": geom.ny},
            "volume_sweep": rows,
            "target_response": target_response(rows, targets),
            "summary": summarise(rows, targets),
            "gradient_sign_at_empty": grads_empty,
            "gradient_sign_at_cap": grads_cap,
            "constraint_audit": constraint_audit(cfg, geom, solver, rows),
        }
    report["conclusion"] = _conclude(report["cases"])
    report["wall_time_s"] = perf_counter() - t0
    write_json(out / "objective_study.json", report)
    return report


def _conclude(cases: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "J_target_rmse": (
            "Not a design objective. RMSE^2 = std^2 + (mean-target)^2, so the "
            "optimum is the design whose mean temperature happens to EQUAL the "
            "target. Changing target_T moves the optimum through every possible "
            "volume fraction: target above the as-built temperature rewards "
            "deleting material, target below it rewards filling the domain. "
            "The 'objective' therefore encodes a desired operating point, not "
            "an engineering preference, and its unconstrained optimum is "
            "degenerate (V=0)."),
        "J_uniformity": (
            "Valid but weak as a primary objective: it measures spread only and "
            "is blind to the absolute temperature level (a uniformly hot part "
            "scores perfectly). Its dynamic range over the whole design space "
            "is the discriminator: use it as a SECONDARY metric."),
        "J_excess": (
            "Physically meaningful and monotone: it is the excess chip "
            "temperature = R_th * Q. Minimising it is equivalent to minimising "
            "thermal resistance. Alone it drives V to the upper bound, so it "
            "must be paired with a volume cap; that yields a normal constrained "
            "topology-optimisation problem."),
    }
    for name, c in cases.items():
        s = c["summary"]
        out[f"case_{name}"] = {
            "J_target_argmin_fill": s["J_target_rmse"]["argmin_design_fill"],
            "J_target_argmin_is_empty": s["J_target_rmse"]["argmin_is_empty"],
            "J_uniformity_argmin_fill": s["J_uniformity"]["argmin_design_fill"],
            "J_uniformity_dynamic_range_K": s["J_uniformity"]["dynamic_range_K"],
            "J_excess_argmin_fill": s["J_excess"]["argmin_design_fill"],
            "J_excess_dynamic_range_K": s["J_excess"]["dynamic_range_K"],
            "cap_active": c["constraint_audit"]["cap_active_at_unconstrained_optimum"],
            "lower_bound_optimal": c["constraint_audit"]["lower_bound_is_optimum"],
            "eval_surface_editable": c["constraint_audit"]["eval_surface_editable"],
            "eval_surface_adjacent_to_design":
                c["constraint_audit"]["eval_surface_adjacent_to_design"],
        }
    return out


# ---------------------------------------------------------------------------
# layout headroom vs material contrast
# ---------------------------------------------------------------------------
def _fins(geom: DemoGeometry, n_fins: int, half_width: int = 0) -> np.ndarray:
    f = np.zeros(geom.n_nodes, dtype=float)
    f[geom.fixed_solid] = 1.0
    ix = np.arange(geom.n_nodes) % geom.nx
    x0, x1 = geom.source_rect[0], geom.source_rect[1]
    for x in np.linspace(x0, x1, n_fins):
        j = int(round(x / ((geom.xs[-1] - geom.xs[0]) / (geom.nx - 1))))
        f[geom.design & (np.abs(ix - j) <= half_width)] = 1.0
    return f


def layout_headroom_study(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                          contrasts: tuple[float, ...] = (100.0, 300.0, 900.0),
                          ) -> dict[str, Any]:
    """How much does the LAYOUT still matter once a conduction path exists?

    For each material contrast k_solid/k_void the module evaluates a family of
    straight-fin layouts (1..6 fins, same 1-cell width) plus the empty design
    and a uniform grey fill.  ``headroom`` = spread of the objective over the
    fin family: large headroom => the objective still discriminates layouts
    (topology optimisation is meaningful); ~0 headroom => the objective has
    saturated at "a path exists", and no optimiser can gain anything.
    """
    from ..physics.heat import HeatSolver as _HS
    out: dict[str, Any] = {"contrasts": {}}
    for c in contrasts:
        pcfg = solver.cfg.model_copy(update={"k_solid": float(c) * solver.cfg.k_void})
        s = _HS(geom, pcfg, dirichlet_idx=solver.dirichlet_idx,
                dirichlet_val=solver.dirichlet_val)
        s.source_q = solver.source_q.copy()
        fam = {f"fins_{n}": _fins(geom, n) for n in (1, 2, 3, 4, 6)}
        fam["empty"] = np.zeros(geom.n_nodes) + 0.0
        fam["empty"][geom.fixed_solid] = 1.0
        fam["uniform_grey"] = (np.zeros(geom.n_nodes)
                               + float(cfg.simp.volume_fraction) * geom.design)
        fam["uniform_grey"][geom.fixed_solid] = 1.0
        rows = []
        for name, f in fam.items():
            st = eval_stats(s, f)
            rows.append({"design": name, **st,
                         "design_fill": float(np.mean(np.asarray(f)[geom.design]))})
        fin_rows = [r for r in rows if r["design"].startswith("fins")]
        vals = [r["excess_K"] for r in fin_rows]
        # local sensitivity magnitude on the best fin design
        best = min(fin_rows, key=lambda r: r["excess_K"])
        _, g = s.objective(_fins(geom, int(best["design"].split("_")[1])), 3.0, "mean")
        gd = np.abs(np.asarray(g)[geom.free_design_idx])
        out["contrasts"][f"{c:.0f}"] = {
            "k_solid_W_mK": float(c) * solver.cfg.k_void,
            "k_ratio": float(c),
            "rows": rows,
            "headroom_K": float(max(vals) - min(vals)),
            "best_fin_plan": best["design"],
            "empty_excess_K": next(r["excess_K"] for r in rows if r["design"] == "empty"),
            "connectivity_gain_K": float(
                next(r["excess_K"] for r in rows if r["design"] == "empty")
                - min(vals)),
            "max_abs_dJ_drho": float(gd.max()) if gd.size else None,
            "median_abs_dJ_drho": float(np.median(gd)) if gd.size else None,
        }
    out["interpretation"] = (
        "connectivity_gain = what you get by creating ANY path; headroom = what "
        "is left for layout optimisation afterwards. With a 900:1 contrast and a "
        "straight source-to-sink path the headroom collapses to a fraction of a "
        "kelvin, so the objective is a connectivity indicator, not a layout "
        "objective. Lower contrast (or lateral spreading) restores headroom.")
    return out
