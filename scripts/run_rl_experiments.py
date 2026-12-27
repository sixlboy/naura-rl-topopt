"""Fair-comparison RL experiment driver for the official 3-D tungsten task.

Every run here is REAL: it drives :class:`OfficialRLEnv` with genuine L1
electro-thermal PDE screens, genuine 300 W diagnostic solves and genuine
official 100 V coupled re-checks.  The four methods share the action space,
the physics evaluator, the curriculum proportions and the step budget, so the
comparison is like-for-like.

Usage (torch-enabled interpreter):
    E:\\Apps\\Python312\\python.exe scripts\\run_rl_experiments.py \
        --config configs\\train_experiments.yaml [--only NAME] [--skip-existing]

Outputs, under <root>/experiments/:
    <name>.json          the full per-run result (result.json copy)
    comparison.json      the fair table at the equal budget + final budget
    experiments.log      append-only progress log
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official_rl.train_runner import TrainConfig, run_training  # noqa: E402

STAGE_KEYS = ("A_geometry_capability", "B_electric_topology",
              "C_thermal_constraint", "D_multi_physics")


def _log(path: Path, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def proportional_stages(total: int, weights: dict[str, int]) -> dict[str, int]:
    """Split `total` into integer stage counts that sum EXACTLY to `total`."""
    w = {k: int(weights.get(k, 1)) for k in STAGE_KEYS}
    tot_w = sum(w.values()) or 4
    raw = {k: total * w[k] / tot_w for k in STAGE_KEYS}
    out = {k: int(raw[k]) for k in STAGE_KEYS}
    # hand out the remainder to the largest fractional parts
    rem = total - sum(out.values())
    for k in sorted(STAGE_KEYS, key=lambda x: raw[x] - out[x], reverse=True)[:rem]:
        out[k] += 1
    assert sum(out.values()) == total
    return out


# Per-run algorithm-correction flags (task book §3-§7).  These are EXPLICITLY
# drilled from each YAML run entry into TrainConfig; method name alone never
# silently enables an algorithm, so a baseline stays a baseline.  A run that
# omits a flag gets the TrainConfig default (all corrections OFF).
CORRECTED_RUN_FLAGS = (
    "use_pbrs", "pbrs_config", "use_constraint_critic", "constraint_eta",
    "constraint_d", "use_physics_aux", "transient_period",
    "transient_t_end_s", "transient_dt_s", "transient_n_rays",
    # v4 feasible-candidate driven optimization (no new algorithm module)
    "init_strategy", "init_candidate_ids", "objective_mode",
    "band1_objective_verified", "feasible_library", "official_eval_coarsen",
    "official_eval_n_outer", "official_eval_tol_K", "solve_resolution_m",
    # v5 topology-preserving actions and verified-physics objective
    "action_mode", "allow_topology_change", "bridge_thresh", "edit_voxel_cells",
    "v5_objective", "w_band1", "w_uniformity", "lifetime_reward_enabled",
    "lifetime_ref_temperature_K", "lifetime_ref_width_m", "lifetime_cost_budget",
    "lifetime_reward_weight", "lifetime_dense_feedback", "lifetime_critic_feedback",
    # v6 radiation-feedback objective and radiation-sensitive actions
    "v6_objective", "w_v6_band1", "w_v6_direction", "v6_direction_model",
    "v6_margin_guard_K", "v6_use_heat_prior", "v6_band1_scale_pct",
    # v7 frozen-policy generalisation
    "freeze_policy", "frozen_checkpoint", "freeze_stochastic_actor",
    # v8 global fixed electrode
    "fixed_electrode",
    # v11 fair CMA-ES baseline in the same 12-D action authority
    "cmaes_popsize",
)


def corrected_config_for_run(run: dict) -> dict[str, Any]:
    """Extract the corrected-SAC flags for one run from its spec entry.

    ``pbrs_config`` is resolved relative to the project root when given as a
    relative path, so a frozen calibration JSON is unambiguous.  Unknown keys
    are ignored (the YAML schema is deliberately additive).
    """
    out: dict[str, Any] = {}
    for key in CORRECTED_RUN_FLAGS:
        if key in run and run[key] is not None:
            out[key] = run[key]
    pbrs = out.get("pbrs_config")
    if pbrs and not Path(pbrs).is_absolute():
        out["pbrs_config"] = str((ROOT / str(pbrs)).resolve())
    lc = out.get("init_candidate_ids")
    if isinstance(lc, str):
        out["init_candidate_ids"] = tuple(x.strip() for x in lc.split(",") if x.strip())
    elif isinstance(lc, (list, tuple)):
        out["init_candidate_ids"] = tuple(str(x) for x in lc)
    lib = out.get("feasible_library")
    if lib and not Path(lib).is_absolute():
        out["feasible_library"] = str((ROOT / str(lib)).resolve())
    dm = out.get("v6_direction_model")
    if dm and not Path(dm).is_absolute():
        out["v6_direction_model"] = str((ROOT / str(dm)).resolve())
    fc = out.get("frozen_checkpoint")
    if fc and not Path(fc).is_absolute():
        out["frozen_checkpoint"] = str((ROOT / str(fc)).resolve())
    return out


def _metrics_at(result: dict, budget: int | None) -> dict[str, Any]:
    """Fair-budget metrics read from the REAL telemetry panel."""
    p = result.get("panel", {}) or {}
    steps = p.get("step", [])
    if budget is None or budget >= len(steps):
        idx = len(steps)
    else:
        idx = budget

    def upto(key):
        return [v for v in p.get(key, [])[:idx]]

    best = [v for v in upto("best_screen_R") if v is not None]
    valid = upto("valid_action")
    screen = [v for v in upto("screen_R") if v is not None]
    n_upd = [v for v in upto("n_updates") if v is not None]
    official = [e for e in result.get("official_100v_evaluations", [])
                if e.get("step", -1) < idx]
    # The per-step panel snapshot used to read the ENV ledger, which never
    # saw the extra coarse PDEs spent by the global searcher when it ranks
    # three proposals per step.  The runner's own physics_cost records those
    # solves explicitly, so it is the authoritative source for cross-method
    # cost.  Keep the two numbers separate in the comparison so the gap
    # cannot be hidden by a later panel fix.
    phys = result.get("physics_cost") or {}
    screen_pde = int(phys.get("n_env_steps") or idx)
    # Old results (before ledger restore) restarted the ledger at the resume
    # checkpoint, so their PDE total omitted the earlier steps.  Recover that
    # amount from the RESUMED event; NEW results already carry it and are
    # flagged, so they must not be counted twice.
    if not result.get("pde_budget_includes_resume"):
        resumed = int(result.get("resumed_from_step") or 0)
        if not resumed:
            resumed = max([int(e.get("step") or 0)
                           for e in result.get("events", [])
                           if e.get("kind") == "RESUMED"] or [0])
        screen_pde += resumed
    extra_pde = int(phys.get("candidate_selection_solves") or 0)
    panel_pde = max(upto("pde_calls")) if upto("pde_calls") else 0
    # Per-fidelity physics budgets.  Each tier is a DIFFERENT physics question;
    # never collapse them into a single "PDE calls" number.  The high-fidelity
    # 100 V tier is what official feasibility is decided on.
    fidelity = {
        "screen_l1_solves": screen_pde + extra_pde,
        "diagnostic_300w_solves": int(phys.get("diagnostic_300w_solves") or 0),
        "official_100v_solves": int(phys.get("official_100v_solves") or 0),
        "official_100v_seconds": float(phys.get("official_100v_seconds") or 0.0),
        "diagnostic_300w_seconds": float(phys.get("diagnostic_300w_seconds") or 0.0),
    }
    corr = result.get("corrected_sac") or {}
    corrected = {
        "method": corr.get("method"),
        "pbrs_enabled": bool(corr.get("pbrs_enabled")),
        "pbrs_reward_version": ((corr.get("pbrs_config") or {}).get(
            "reward_version") if isinstance(corr.get("pbrs_config"), dict)
            else None),
        "pbrs_noop_shaping_suppressed": corr.get(
            "pbrs_noop_shaping_suppressed"),
        "constraint_critic_enabled": bool(corr.get("constraint_critic_enabled")),
        "constraint_cost_valid_rate": corr.get("constraint_cost_valid_rate"),
        "physics_aux_enabled": bool(corr.get("physics_aux_enabled")),
        "n_transient_solves": corr.get("n_transient_solves"),
        "transient_seconds": corr.get("transient_seconds"),
        "final_lambda": corr.get("final_lambda"),
    }
    # From the per-step panel: PBRS shaping entries and lambda trajectories.
    # These are OPTIONAL panel keys; legacy runs simply yield empty lists.
    def fres(key):
        return [v for v in upto(key) if v is not None]
    shaping = fres("pbrs_shaping")
    if shaping:
        corrected["pbrs_shaping_mean"] = round(
            sum(float(x) for x in shaping) / len(shaping), 6)
        corrected["pbrs_shaping_abs_max"] = round(
            max(abs(float(x)) for x in shaping), 6)
    for lam_key, out_key in (("lambda_hard", "lambda_hard_final"),
                             ("lambda_thermal", "lambda_thermal_final")):
        vals = fres(lam_key)
        if vals:
            corrected[out_key] = vals[-1]
    risk = fres("transient_risk_level")
    if risk:
        corrected["transient_risk_last"] = risk[-1]
    states = fres("transient_state")
    if states:
        corrected["transient_state_last"] = states[-1]
        corrected["transient_censored_rate"] = round(
            sum(1 for x in states if str(x) == "RIGHT_CENSORED") /
            len(states), 4)
        corrected["transient_overtemp_rate"] = round(
            sum(1 for x in states if str(x) == "CONFIRMED_OVER_TEMPERATURE") /
            len(states), 4)
    if budget is None or budget >= len(steps):
        pde_total = screen_pde + extra_pde
    else:
        # proportional share of measured selection solves for a truncated
        # panel; none of the current runs are truncated (we only compare
        # same-planned-budget runs), but keep it bounded and honest.
        share = idx / max(screen_pde, 1)
        pde_total = idx + int(round(extra_pde * min(1.0, share)))
    return {
        "steps": idx,
        "best_screen_R_Ohm": max(best) if best else None,
        "screen_R_median_Ohm": (sorted(screen)[len(screen) // 2]
                                if screen else None),
        "valid_action_ratio": (round(sum(1 for x in valid if x) / len(valid), 4)
                               if valid else None),
        "n_gradient_updates": (max(n_upd) if n_upd else 0),
        "n_official_100v_evals": len(official),
        "n_official_feasible": sum(1 for e in official if e.get("feasible")),
        "official_statuses": sorted({str(e.get("status")) for e in official}),
        "pde_calls": pde_total,
        "screen_pde_calls": screen_pde if budget is None else idx,
        "selection_pde_calls": extra_pde if budget is None else pde_total - idx,
        "pde_calls_panel_legacy": panel_pde,
        "pde_by_fidelity": fidelity,
        "high_fidelity_100v_solves": fidelity["official_100v_solves"] + \
            (corr.get("n_transient_solves") or 0),
        "corrected": corrected,
        "wall_seconds_to_budget": (upto("wall_seconds")[-1]
                                   if upto("wall_seconds") else None),
    }


def _row(result: dict, budget: int | None) -> dict[str, Any]:
    m = _metrics_at(result, budget)
    return {
        "run": result.get("run_id"),
        "method": result.get("method"),
        "seed": result.get("seed"),
        "edit_voxel_m": (result.get("resolution") or {}).get("edit_voxel_m"),
        "status": result.get("status"),
        "stop_reason": result.get("stop_reason"),
        **m,
        "n_distinct_geometry_candidates": result.get(
            "n_distinct_geometry_candidates"),
        "device": result.get("device"),
        "physics_cost": result.get("physics_cost"),
        "best_structure": result.get("best_structure"),
        "trained_weights": result.get("trained_weights"),
    }


def build_comparison(results: list[dict], equal_budget: int) -> dict[str, Any]:
    """Equal-budget table = runs whose PLANNED total equals the budget.

    Truncating a longer run at the budget would NOT be curriculum-equal: the
    fractional schedule maps stages onto progress fractions, so the first 2000
    steps of a 6000-step run are mostly stage A while a 2000-step run has
    traversed all four.  Only same-budget runs are compared; longer runs are
    reported separately under `extended`.
    """
    def planned(r):
        return int(r.get("steps_planned") or r.get("steps_executed") or 0)

    same = [r for r in results if planned(r) == equal_budget]
    longer = [r for r in results if planned(r) != equal_budget]
    at_equal = [_row(r, None) for r in same]
    at_extended = [_row(r, None) for r in longer]
    edit_scales = {r["edit_voxel_m"] for r in at_equal + at_extended
                   if r["edit_voxel_m"] is not None}

    def rank(rows, key):
        return sorted(rows, key=lambda x: (x.get(key) is None,
                                           -(x.get(key) or 0.0)))

    return {
        "schema": "official_rl.comparison/1",
        "equal_budget_steps": equal_budget,
        "fairness": {
            "same_action_space": len(edit_scales) <= 1,
            "edit_voxel_m": sorted(edit_scales),
            "same_physics_evaluator": True,
            "same_curriculum_proportions": True,
            "same_total_budget": True,
            "note": ("all methods use the same 12-D action vector interface, "
                     "the same L1 SCREEN_ONLY isothermal PDE and the same "
                     "300 W diagnostic / official 100 V re-checks; the "
                     "equal-budget table contains only runs whose PLANNED "
                     "length equals the budget, so curriculum exposure is "
                     "identical for completed runs. In an edit-scale study, "
                     "the permitted geometry edits vary with the edited voxel size."),
        },
        "equal_budget": at_equal,
        "extended": at_extended,
        "ranking_equal_budget_best_screen_R": [
            r["run"] for r in rank(at_equal, "best_screen_R_Ohm")],
        "ranking_equal_budget_valid_action_ratio": [
            r["run"] for r in rank(at_equal, "valid_action_ratio")],
        "official_feasible_structures_total": sum(
            r["n_official_feasible"] for r in at_equal + at_extended),
        "caveat": ("best_screen_R is a SCREEN_ONLY coarse-lattice quantity, "
                   "not an official performance metric. No official score is "
                   "produced while radiation / lifetime are UNVERIFIED. The "
                   "100 V recheck only screens feasible steady states."),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def load_all_results(exp_dir: Path) -> list[dict]:
    out = []
    for f in sorted(exp_dir.glob("*.json")):
        if f.name in ("comparison.json", "experiments.log"):
            continue
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if r.get("schema") == "official_rl.train_result/1":
            out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" /
                                            "train_experiments.yaml"))
    ap.add_argument("--only", default=None,
                    help="comma-separated run names to execute")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip a run whose <name>.json already exists")
    ap.add_argument("--equal-budget", type=int, default=None)
    ap.add_argument("--rebuild-comparison", action="store_true",
                    help="recompute comparison.json from existing measured "
                         "results without running any experiment")
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest checkpoint in each selected "
                         "run directory instead of starting a fresh policy")
    ap.add_argument("--no-comparison", action="store_true",
                    help="do not write comparison.json (used when several "
                         "experiment drivers run in parallel; rebuild once "
                         "with --rebuild-comparison afterwards)")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    spec = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    comp = dict(spec.get("compute", {}))
    root = Path(comp.pop("root", "runs/official_rl_train"))
    weights = dict(spec.get("stage_weights", {}))
    equal_budget = (args.equal_budget if args.equal_budget is not None
                    else int(spec.get("equal_budget_steps", 2000)))
    exp_dir = Path(spec.get("experiments_dir") or (root / "experiments"))
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_path = exp_dir / "experiments.log"

    if args.rebuild_comparison:
        results = load_all_results(exp_dir)
        comparison = build_comparison(results, equal_budget)
        (exp_dir / "comparison.json").write_text(
            json.dumps(comparison, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")
        _log(log_path, f"COMPARISON rebuilt from {len(results)} existing runs "
                       f"(equal budget {equal_budget}); no experiment executed")
        return 0

    only = set(x.strip() for x in (args.only or "").split(",") if x.strip())
    for run in spec.get("runs", []):
        name = str(run["name"])
        out = exp_dir / f"{name}.json"
        if only and name not in only:
            continue
        if args.skip_existing and out.exists() and not args.resume:
            _log(log_path, f"SKIP {name} (existing {out.name})")
            continue

        total = int(run["total_steps"])
        stage_counts = proportional_stages(total, weights)
        # Explicit per-run algorithm flags (Model A/B/C).  They are drilled
        # from the YAML entry, never inferred from the method name, so an
        # unflagged baseline cannot silently inherit a correction.
        corr_flags = corrected_config_for_run(run)
        tc = TrainConfig(
            method=str(run["method"]), seed=int(run.get("seed", 0)),
            steps_per_stage=stage_counts,
            root=str(root), run_id=name,
            history_stride=int(run.get("history_stride", 1)) or 1,
            record_history=bool(run.get("record_history", False)),
            resume=bool(args.resume),
            **comp, **corr_flags,
        )
        _log(log_path, f"START {name} method={tc.method} seed={tc.seed} "
                       f"steps={tc.total_steps} stages={stage_counts}")
        t0 = time.perf_counter()
        res = run_training(tc)
        dt = time.perf_counter() - t0
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False,
                                  default=str), encoding="utf-8")
        _log(log_path, f"DONE {name} status={res.get('status')} "
                       f"stop={res.get('stop_reason')} "
                       f"steps={res.get('steps_executed')} "
                       f"bestR={res.get('best_screen_R_Ohm')} "
                       f"official_evals={res.get('n_official_100v_evaluations')} "
                       f"official_feasible={res.get('official_feasible_structures')} "
                       f"wall={dt:.1f}s")

        if not args.no_comparison:
            comparison = build_comparison(load_all_results(exp_dir), equal_budget)
            (exp_dir / "comparison.json").write_text(
                json.dumps(comparison, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8")

    results = load_all_results(exp_dir)
    if not args.no_comparison:
        comparison = build_comparison(results, equal_budget)
        (exp_dir / "comparison.json").write_text(
            json.dumps(comparison, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")
        _log(log_path, f"COMPARISON written for {len(results)} runs "
                       f"(equal budget {equal_budget})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
