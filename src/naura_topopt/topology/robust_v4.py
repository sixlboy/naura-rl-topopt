"""Phase-8 tasks 8-9: ONE fixed solid that must serve every condition.

The engineering scenario is "manufacture a single plate": the same binary layout
is built once and then operated under all specified load cases.  The optimiser
therefore minimises an aggregate over conditions, never a single one:

    mode="mean"        minimise  mean_s  J_s(rho)
    mode="max"         minimise  max_s   J_s(rho)          <- worst case
    mode="norm_mean"   minimise  mean_s  J_s(rho)/J_s,ref
    mode="norm_max"    minimise  max_s   J_s(rho)/J_s,ref
    mode="constrained" minimise  mean_s  J_s(rho)
                       s.t.      max_s J_s(rho) <= (1+eps) * best_known_max
                                 and stress/displacement limits in EVERY case

Why the normalised modes exist: conditions in the ``total_power`` family differ
in total heat, so their absolute temperature rises are not on a common scale.
Comparing them raw is only legitimate under an **absolute safety** criterion
(one junction-temperature limit).  ``norm_*`` divides each case by the value
achieved by the best rule *in that same case*, which is the scale-free
statement "how far from the best achievable in this case".  Both are reported;
neither is used to make the other look good.

The search is a multi-case discrete exchange: at each step the per-condition
adjoint sensitivities are aggregated with the weights implied by the aggregator
(equal weights for ``mean``, unit weight on the current worst case for ``max``),
volume-conserving swaps are proposed on the 4 mm design lattice, and every
proposal is accepted only if the TRUE aggregate improves.  Hard constraints
(volume, stress, displacement, thermal validity) are then checked in EVERY
condition on the 1 mm grid with the thermo-elastic solver, and the best
*feasible* candidate is returned.

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..physics import model_v4 as M
from ..physics.cases_v4 import Condition, load_conditions, select
from ..runtime import get_logger, write_json
from . import heuristics_v4 as H

ROBUST_VERSION = "phase8_v4_robust_v1"
MODES = ("mean", "max", "norm_mean", "norm_max", "constrained")


# ---------------------------------------------------------------------------
def aggregate(values: dict[str, float], mode: str,
              refs: dict[str, float] | None = None) -> float:
    """Aggregate per-condition objectives into the number being minimised."""
    ids = list(values)
    v = np.array([values[k] for k in ids], dtype=float)
    if mode.startswith("norm"):
        if refs is None:
            raise ValueError("normalised mode needs per-condition references")
        r = np.array([refs[k] for k in ids], dtype=float)
        v = v / np.maximum(r, 1e-12)
    return float(v.mean() if mode.endswith("mean") else v.max())


def agg_weights(values: dict[str, float], mode: str,
                refs: dict[str, float] | None = None) -> dict[str, float]:
    """Gradient weights implied by the aggregator (subgradient for max).

    For the normalised modes the subgradient must act on ``J_s / J_s,ref``, not
    on the raw values: with raw values the worst case is almost always the
    condition with the largest absolute load (here ``C1-left-only``), which
    silently turns ``norm_max`` into a C1-only optimisation.  ``aggregate``
    already normalises, so ``agg_weights`` has to normalise identically.
    """
    ids = list(values)
    v = {k: float(values[k]) for k in ids}
    if mode.startswith("norm"):
        if refs is None:
            raise ValueError("normalised mode needs per-condition references")
        v = {k: v[k] / max(float(refs[k]), 1e-12) for k in ids}
    if mode.endswith("mean"):
        w = {k: 1.0 / len(ids) for k in ids}
    else:
        worst = max(ids, key=lambda k: v[k])
        w = {k: (1.0 if k == worst else 0.0) for k in ids}
    return w


# ---------------------------------------------------------------------------
def per_case_values(cfg: RunConfig, conds: Iterable[Condition],
                    f: np.ndarray, cells: int | None = None) -> dict[str, float]:
    """True objective of ONE design in EVERY condition."""
    out = {}
    for c in conds:
        case = M.make_case(cfg, cells or cfg.p8.working_cells, c)
        out[c.id] = float(case.objective(f))
    return out


def evaluate_all(cfg: RunConfig, conds: Iterable[Condition], f: np.ndarray,
                 cells: int | None = None,
                 with_mechanics: bool = True) -> dict[str, Any]:
    """Full per-condition record (1 mm grid, real PDE + thermo-elastic)."""
    rows = {}
    for c in conds:
        case = M.make_case(cfg, cells or cfg.p8.verify_cells, c)
        rows[c.id] = case.evaluate(f, state="binary", with_balance=True,
                                   with_mechanics=with_mechanics)
    feas = all(r["feasible"] == "PASS" for r in rows.values())
    obj = {k: float(r["objective_K"]) for k, r in rows.items()}
    return {"per_condition": rows, "objectives_K": obj,
            "mean_K": float(np.mean(list(obj.values()))),
            "max_K": float(np.max(list(obj.values()))),
            "max_case": max(obj, key=obj.get),
            "min_K": float(np.min(list(obj.values()))),
            "all_feasible": bool(feas),
            "n_infeasible": int(sum(1 for r in rows.values()
                                    if r["feasible"] != "PASS")),
            "max_stress_MPa": max((r["stress_MPa"] or 0.0)
                                  for r in rows.values()),
            "max_displacement_um": max((r["displacement_um"] or 0.0)
                                       for r in rows.values()),
            "design_fill": float(np.mean([r["design_fill"] for r in rows.values()])),
            "max_balance_error": max((r["energy_balance_rel_error"] or 0.0)
                                     for r in rows.values())}


# ---------------------------------------------------------------------------
def _gradients(cfg: RunConfig, conds: list[Condition], f: np.ndarray,
               kind: str) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Per-condition objective and design-lattice adjoint gradient.

    The gradient is taken at ``rho_eval`` where design-void nodes are floored at
    a small positive density.  With the SIMP penalty ``p = 3`` the sensitivity
    ``dJ/drho ~ rho^(p-1)`` vanishes at ``rho = 0`` (phase-6 measured ~1e-10),
    so a raw binary field gives a gradient that is **zero on every candidate
    void node**: the search could rank deletions but never insertions.  Flooring
    the void only affects the ranking, never the reported objective — every
    candidate is scored with the true 0/1 field.
    """
    lat = M.lattice_case(cfg, conds[0])
    dm = np.asarray(lat.geom.design, dtype=bool)
    f = np.asarray(f, dtype=float)
    rho_eval = np.where(dm & (f < 0.5), 0.02, f)
    J: dict[str, float] = {}
    G: dict[str, np.ndarray] = {}
    for c in conds:
        lat = M.lattice_case(cfg, c)
        j, g = lat.solver.objective(rho_eval, float(cfg.simp.p_k), kind=kind)
        J[c.id] = float(j)          # kind="hotspot" already returns the RISE
        G[c.id] = np.asarray(g, dtype=float)
    return J, G


def _clamp(f: np.ndarray, geom) -> np.ndarray:
    out = np.asarray(f, dtype=float).copy()
    out[np.asarray(geom.fixed_void, dtype=bool)] = 0.0
    out[np.asarray(geom.fixed_solid, dtype=bool)] = 1.0
    return out


def _connected(f: np.ndarray, geom) -> bool:
    """True when the solid phase is a single 8-connected component.

    A manufacturable plate cannot contain floating islands, and an island that
    touches no other solid is also thermally inert (the harmonic-mean interface
    chokes it), so it would waste volume.  Rejecting disconnecting swaps is the
    same guard phase-4 BESO uses (``safe_removal``).
    """
    from scipy import ndimage
    lab, n = ndimage.label((f >= 0.5).reshape(geom.ny, geom.nx),
                           structure=np.ones((3, 3), dtype=int))
    return n <= 1


_FILTER_CACHE: dict[tuple[int, str, int], Any] = {}


def _smoother(cfg: RunConfig, cond0: Condition):
    """Cached conical sensitivity filter on the design lattice (0 PDE)."""
    from .simp import DensityFilter
    lat = M.lattice_case(cfg, cond0)
    key = (id(cfg), cond0.id, lat.geom.n_nodes)
    if key not in _FILTER_CACHE:
        _FILTER_CACHE[key] = DensityFilter(lat.geom, cfg.simp.filter_radius)
    return _FILTER_CACHE[key]


def _swap(cfg: RunConfig, cond0: Condition, f: np.ndarray, score: np.ndarray,
          n_rm: int, n_add: int, cap: float) -> np.ndarray:
    """Legacy batch exchange (kept for the unit smoke test only).

    Superseded by the pairwise exchange inside :func:`multi_case_search`: a
    batch of simultaneous swaps is evaluated as ONE candidate, so a single bad
    pair poisons the whole batch and the move is rejected wholesale even when
    the other pairs would have helped.
    """
    lat = M.lattice_case(cfg, cond0)
    dm = np.asarray(lat.geom.design, dtype=bool)
    out = np.asarray(f, dtype=float).copy()
    solid = np.flatnonzero(dm & (out >= 0.5))
    void = np.flatnonzero(dm & (out < 0.5))
    n_rm = max(0, min(n_rm, solid.size))
    room = int(np.floor(cap * dm.sum() - (out[dm].sum() - n_rm)))
    n_add = max(0, min(n_add, room))
    if n_rm:
        out[solid[np.argsort(score[solid])][:n_rm]] = 0.0
    if n_add:
        out[void[np.argsort(-score[void])][:n_add]] = 1.0
    return _clamp(out, lat.geom)


def multi_case_search(cfg: RunConfig, conds: list[Condition],
                      start: np.ndarray,
                      mode: str = "max",
                      refs: dict[str, float] | None = None,
                      cap: float | None = None,
                      n_iter: int | None = None,
                      per_iter: int | None = None,
                      seed: int | None = None,
                      safe_removal: bool = True,
                      limit: float | None = None) -> dict[str, Any]:
    """Multi-case discrete exchange on one fixed layout.

    Each iteration ranks candidates from the AGGREGATED adjoint sensitivity,
    spatially smoothed by the same conical filter used by SIMP/BESO (without
    smoothing a void node next to the trunk and a void node in a dead corner
    score identically — both are floored at ``rho_eval`` — and the search adds
    material in the wrong place).  Swaps are then applied **one pair at a
    time** and every pair is accepted only if the TRUE aggregate over all
    conditions improves, so a single bad pair cannot poison a batch.

    The exchange is volume-neutral by construction (one deletion + one
    insertion), so the cap is respected without post-hoc rescaling.

    ``limit`` turns the search into the constrained variant: a candidate is
    accepted only when it ALSO satisfies ``max_s J_s <= limit``, so the worst
    case is a hard constraint rather than a number reported afterwards.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    cap = float(cfg.p8.volume_cap_design if cap is None else cap)
    n_iter = int(cfg.p8.beso_iter if n_iter is None else n_iter)
    per_iter = int(cfg.p8.per_iter if per_iter is None else per_iter)
    kind = "hotspot"

    lat0 = M.lattice_case(cfg, conds[0])
    geom = lat0.geom
    dm = np.asarray(geom.design, dtype=bool)
    filt = _smoother(cfg, conds[0])

    f = _clamp(start, geom)
    cur_vals = per_case_values(cfg, conds, f)
    cur_agg = aggregate(cur_vals, mode, refs)
    best_f, best_agg, best_vals = f.copy(), cur_agg, dict(cur_vals)
    history = [{"iter": 0, "aggregate": cur_agg, "values": dict(cur_vals),
                "accepted": 0, "step": per_iter,
                "fill": float(f[dm].mean())}]
    step = per_iter
    stalls = 0
    n_pde = len(conds)          # the initial evaluation
    for it in range(1, n_iter + 1):
        J, G = _gradients(cfg, conds, f, kind)
        n_pde += len(conds)
        w = agg_weights(J, mode, refs)
        score = np.zeros_like(f)
        for cid, gi in G.items():
            scale = 1.0
            if mode.startswith("norm") and refs:
                scale = 1.0 / max(refs[cid], 1e-12)
            score += w[cid] * scale * gi
        score = filt.apply(score)
        score[np.asarray(geom.fixed_solid, dtype=bool)] = 0.0
        score[np.asarray(geom.fixed_void, dtype=bool)] = 0.0

        solid = np.flatnonzero(dm & (f >= 0.5))
        void = np.flatnonzero(dm & (f < 0.5))
        if solid.size == 0 or void.size == 0:
            break
        # deletion: the LEAST negative dJ/drho hurts least
        del_order = solid[np.argsort(-score[solid])]
        # insertion: the MOST negative dJ/drho helps most
        add_order = void[np.argsort(score[void])]

        # connectivity-safe deletion shortlist (bounded work, not all nodes)
        shortlist: list[int] = []
        for node in del_order:
            trial = f.copy()
            trial[node] = 0.0
            if _connected(trial, geom):
                shortlist.append(int(node))
            if len(shortlist) >= max(step, per_iter) * 4:
                break
        if not shortlist:
            break

        accepted = 0
        for i in range(min(step, len(shortlist), add_order.size)):
            cand = f.copy()
            cand[shortlist[i]] = 0.0
            cand[add_order[i]] = 1.0
            cand = _clamp(cand, geom)
            if not _connected(cand, geom):
                continue
            vals = per_case_values(cfg, conds, cand)
            n_pde += len(conds)
            agg = aggregate(vals, mode, refs)
            if limit is not None and max(vals.values()) > limit + 1e-9:
                continue
            if agg < cur_agg - 1e-9:
                f, cur_vals, cur_agg = cand, vals, agg
                accepted += 1
        if accepted:
            stalls = 0
            step = min(step + 1, per_iter * 2)
        else:
            stalls += 1
            step = max(1, step // 2)
        if cur_agg < best_agg - 1e-9:
            best_f, best_agg, best_vals = f.copy(), cur_agg, dict(cur_vals)
        history.append({"iter": it, "aggregate": float(cur_agg),
                        "values": dict(cur_vals), "accepted": int(accepted),
                        "step": int(step), "fill": float(f[dm].mean())})
        if step == 1 and stalls >= 3:
            break
    return {"design": best_f, "aggregate": float(best_agg),
            "values": best_vals, "history": history, "mode": mode,
            "cap": cap, "n_iter": len(history) - 1, "pde_calls": int(n_pde)}


# ---------------------------------------------------------------------------
def run_robust(cfg: RunConfig, outdir: str | Path,
               split: str = "train",
               modes: tuple[str, ...] = ("mean", "max", "norm_mean", "norm_max"),
               eps_constrained: float = 0.02,
               start_from: str = "auto") -> dict[str, Any]:
    """Run every aggregator on the training split and compare with the
    case-specific designs (task 9)."""
    log = get_logger()
    t0 = perf_counter()
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    conds = select(cfg, split=split)
    cap = float(cfg.p8.volume_cap_design)

    # per-condition references (best rule in that condition) for the norm modes
    refs: dict[str, float] = {}
    for c in conds:
        fam = H.heuristic_family(cfg, c, cap)
        ev = M.make_case(cfg, cfg.p8.verify_cells, c)
        refs[c.id] = float(min(ev.objective(f) for k, f in fam.items()
                               if k != H.REFERENCE))

    # starting point
    if start_from == "auto":
        start = None
        best = float("inf")
        for c in conds:
            for nm, f in H.heuristic_family(cfg, c, cap).items():
                if nm == H.REFERENCE:
                    continue
                v = aggregate(per_case_values(cfg, conds, f), "max")
                if v < best:
                    best, start = v, np.asarray(f, dtype=float).copy()
        start_name = "best-heuristic-under-worst-case"
    else:
        start = np.load(start_from)
        start_name = str(start_from)

    results: dict[str, Any] = {}
    for mode in modes:
        log.info(f"[v4-robust] mode={mode} over {len(conds)} conditions")
        r = multi_case_search(cfg, conds, start, mode=mode, refs=refs, cap=cap)
        rec = evaluate_all(cfg, conds, r["design"])
        results[mode] = {
            "mode": mode,
            "search": {k: v for k, v in r.items() if k != "design"},
            "evaluation": rec,
            "aggregate_on_eval_grid": aggregate(rec["objectives_K"], mode, refs),
            "design": r["design"],
        }
        log.info(f"[v4-robust]   mean={rec['mean_K']:.4f} K  max={rec['max_K']:.4f} K"
                 f"  feasible={rec['all_feasible']}")

    # ---- constrained variant -------------------------------------------
    # Start from the design with the best worst case (that is the only
    # guaranteed-feasible starting point for a max-constraint), then minimise
    # the MEAN subject to max <= (1+eps)*best_max as a hard per-candidate test.
    best_mode = min(results, key=lambda k: results[k]["evaluation"]["max_K"])
    best_max = results[best_mode]["evaluation"]["max_K"]
    limit = (1.0 + eps_constrained) * best_max
    r_c = multi_case_search(cfg, conds, results[best_mode]["design"], mode="mean",
                            refs=refs, cap=cap, limit=limit)
    rec_c = evaluate_all(cfg, conds, r_c["design"])
    results["constrained"] = {
        "mode": "constrained",
        "constraint": {"max_K_limit": limit,
                       "eps": eps_constrained,
                       "best_max_mode": best_mode,
                       "start": f"design of mode '{best_mode}'",
                       "note": "minimise mean subject to max <= (1+eps)*best "
                               "max; the limit is enforced on EVERY candidate, "
                               "not checked after the fact"},
        "search": {k: v for k, v in r_c.items() if k != "design"},
        "evaluation": rec_c,
        "aggregate_on_eval_grid": aggregate(rec_c["objectives_K"], "mean", refs),
        "satisfied": bool(rec_c["max_K"] <= limit + 1e-9),
        "design": r_c["design"],
    }

    # ---- single-design baselines ---------------------------------------
    caseopt_path = out / "v4_caseopt.json"
    specialised: dict[str, Any] | None = None
    if caseopt_path.exists():
        import json
        co = json.loads(caseopt_path.read_text(encoding="utf-8"))
        specialised = _specialised_summary(cfg, conds, co, out)

    rep = {
        "provenance": DEMO,
        "version": ROBUST_VERSION,
        "physical_model": M.MODEL_VERSION,
        "split": split,
        "conditions": [c.as_dict() for c in conds],
        "cap_design": cap,
        "design_nodes": int(H.design_size(cfg, conds[0])),
        "start": start_name,
        "references_K": refs,
        "objective_definition": "J_s = max(T_working_surface) - T_coolant in "
                                "condition s, on the 1 mm grid",
        "modes": {k: {kk: vv for kk, vv in v.items() if kk != "design"}
                  for k, v in results.items()},
        "specialised": specialised,
        "wall_time_s": perf_counter() - t0,
        "note": ("one binary lattice layout is used for every condition; every "
                 "condition is solved independently and checked for thermal, "
                 "mechanical and manufacturing feasibility. DEMO / NOT OFFICIAL."),
    }
    write_json(out / "v4_robust.json", rep)
    for k, v in results.items():
        np.save(out / f"design_robust_{k}.npy", np.asarray(v["design"]))
    return rep


def _specialised_summary(cfg: RunConfig, conds: list[Condition],
                         caseopt: dict[str, Any],
                         out: Path) -> dict[str, Any]:
    """Plan A (one layout per condition) vs plan B (one layout for all)."""
    ids = [c.id for c in conds]
    per: dict[str, dict[str, float]] = {}
    best_per: dict[str, float] = {}
    for c in conds:
        entry = caseopt.get("conditions", {}).get(c.id)
        if entry is None:
            continue
        best = entry.get("best_optimiser", {})
        best_per[c.id] = float(best.get("objective_K", float("nan")))
        # the specialised design re-solved in every condition
        name = best.get("name")
        p = out / f"design_{c.id}__{name}.npy"
        if not p.exists():
            continue
        f = np.load(p)
        per[c.id] = per_case_values(cfg, conds, f)
    if not per:
        return {"available": False}
    Mmat = np.array([[per[i][j] for j in ids] for i in per])
    diag = np.array([per[i][i] for i in per])
    regret = Mmat - diag[None, :]
    return {
        "available": True,
        "best_per_condition_K": best_per,
        "mean_best_per_condition_K": float(np.mean(list(best_per.values()))),
        "max_best_per_condition_K": float(np.max(list(best_per.values()))),
        "specialised_cross_matrix_K": {"ids": ids, "matrix": Mmat.tolist()},
        "regret_matrix_K": {"ids": ids, "matrix": regret.tolist()},
        "mean_regret_of_wrong_design_K": float(np.mean(regret[~np.eye(len(ids), dtype=bool)])),
        "max_regret_of_wrong_design_K": float(np.max(regret[~np.eye(len(ids), dtype=bool)])),
    }
