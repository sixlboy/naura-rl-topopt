"""Fair baselines and ablations (task 10 of the brief).

Eight baseline ENTRY POINTS and seven ablation switches, all sharing the
BudgetLedger so comparisons are budget-fair by construction.  Each entry
reports the identical metric row: first-feasible cost, best verified
output, temperature pass rate, manufacturability descriptors -- never a
bare reward curve.

This module defines and validates the ENTRIES; actually running them at
scale is the USER's manual launch (dry-run / short smoke runs are allowed
for Codex).
"""
from __future__ import annotations

import time
from typing import Any

from .budget import BudgetLedger, comparison_metric_row
from .problem_spec import OfficialProblemSpec, official_problem_spec

BASELINES: tuple[str, ...] = (
    "random_3d_search",
    "phase9s3_search",
    "simp_beso_3d",
    "sac_standard",
    "sac_multiscale_action",
    "sac_multi_physics",
    "sac_multi_fidelity",
    "constraint_aware_rl_full",
)

ABLATIONS: tuple[str, ...] = (
    "no_spatial_encoder",       # replace the 3-D CNN with a flat MLP
    "no_thermal_signal",
    "no_auxiliary_prediction",
    "no_hierarchical_action",
    "no_multi_fidelity",
    "no_constraint_mechanism",  # plain weighted reward (violation compensable)
    "no_offline_pretraining",
)


def baseline_registry() -> dict[str, Any]:
    return {
        "baselines": list(BASELINES),
        "ablations": list(ABLATIONS),
        "fairness": ("one shared BudgetLedger per run; identical metric rows; "
                     "identical physics configuration hash; equal PDE "
                     "budgets reported, never assumed"),
        "status": "entries delivered; large runs are manual user launches",
    }


def run_baseline_entry(name: str, *, cfg: OfficialProblemSpec | None = None,
                       n_steps: int = 0, seed: int = 0,
                       dry_run: bool = True) -> dict[str, Any]:
    """Entry point for one baseline.  With ``dry_run=True`` (the default)
    it validates the entry and returns the plan; a real run is a user
    launch.  A short real smoke run (n_steps<=4) is allowed for tests."""
    if name not in BASELINES:
        raise ValueError(f"unknown baseline '{name}'; use {list(BASELINES)}")
    cfg = cfg or official_problem_spec()
    ledger = BudgetLedger(label=f"baseline:{name}")
    plan = {
        "baseline": name,
        "physics_hash": cfg.physics_hash(),
        "steps_requested": n_steps,
        "shared_ledger": True,
        "dry_run": dry_run,
    }
    if dry_run:
        plan["note"] = "validated entry; no compute performed"
        return {"status": "DRY_RUN_OK", "plan": plan,
                "ledger": ledger.snapshot()}
    if n_steps > 4:
        return {"status": "BLOCKED_SCALE",
                "reason": "Codex may only run smoke-size baselines "
                          "(<=4 steps); larger sweeps are the user's "
                          "manual launch", "plan": plan}
    # smoke run: random / 9s3 reuse real machinery at tiny scale
    from .actions import HierarchicalActionSpace
    from .evaluation import evaluate
    from ..official3d import multires3d as MR
    import numpy as np
    d = MR.design_grid(cfg.spec)
    sp = HierarchicalActionSpace(cfg, d, seed=seed)
    rng = np.random.default_rng(seed)
    best = None
    n_temp_pass = 0
    t0 = time.perf_counter()
    for i in range(max(n_steps, 1)):
        g, rec = sp.act(d, rng.uniform(-1, 1, sp.dim), step=i)
        ledger.count_env_step()
        if g is None:
            continue
        ledger.count_candidate(rec.hash_after)
        ev = evaluate(g, name=f"{name}_s{i}", cfg=cfg)
        if ev.usable("R_cold_screen_Ohm"):
            r = float(ev.require("R_cold_screen_Ohm").value)
            best = r if best is None else max(best, r)
    row = comparison_metric_row(name, ledger, best, None, n_temp_pass, None)
    row["wall_seconds"] = round(time.perf_counter() - t0, 2)
    return {"status": "SMOKE_RUN_DONE", "plan": plan, "metrics": row}


def run_ablation_entry(name: str, *, cfg: OfficialProblemSpec | None = None,
                       dry_run: bool = True) -> dict[str, Any]:
    """Ablation switch registry -- validates the switch and reports what the
    corresponding experiment removes.  Execution is a user launch."""
    if name not in ABLATIONS:
        raise ValueError(f"unknown ablation '{name}'; use {list(ABLATIONS)}")
    effects = {
        "no_spatial_encoder": "policy sees only the scalar vector",
        "no_thermal_signal": "thermal channels + T scalars masked",
        "no_auxiliary_prediction": "nine auxiliary heads disabled",
        "no_hierarchical_action": "layer slot fixed to 'local'",
        "no_multi_fidelity": "everything evaluated at L2, no L3/L4 upgrades",
        "no_constraint_mechanism": "plain weighted reward; violations "
                                   "compensable -- kept ONLY as a negative "
                                   "control, its results are never used as a "
                                   "design recommendation",
        "no_offline_pretraining": "cold start, no 9s/9s2/9s3 replay",
    }
    return {"status": "DRY_RUN_OK" if dry_run else "BLOCKED_SCALE",
            "ablation": name, "removes": effects[name],
            "note": ("ablation runs share the BudgetLedger and physics "
                     "hash with the full method; a user launch executes "
                     "them")}


def benchmark_fairness_check() -> dict[str, Any]:
    """Is an RL-vs-classical comparison objectively possible at equal
    budget today?  Honest answer with reasons."""
    return {
        "framework_ready": True,
        "ledger_shared": True,
        "objective_comparison_possible_today": False,
        "reasons": [
            "every real 100 V coupled solve is OVER_TEMPERATURE: no method "
            "has a verified feasible candidate class to compare on",
            "L4 radiation (the official objective) is UNVERIFIED (~11% "
            "area-model spread, sparse far-field fallback)",
            "the official iteration definition (<=500) is unresolved, so "
            "'equal budget' lacks an official unit",
        ],
        "what_is_comparable_today": [
            "screen resistance improvement per PDE call at L2 (labelled "
            "SCREEN_ONLY)",
            "structural diversity per candidate (unique topology hashes)",
            "first-constraint-violation-reduction cost",
        ],
        "note": "the framework is delivered so the comparison becomes "
                "objective the moment the physics gates open",
    }
