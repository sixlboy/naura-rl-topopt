"""Regression tests for the *reported* cost of the fair RL comparison.

Defects covered here are not optimiser bugs: they are accounting bugs that
made three methods with very different physics budgets look identical, and a
summary that selected the most flattering baseline silently.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import build_rl_deliverables as B
import run_rl_experiments as X


def _result(run, method, steps, best_r, extra_pde, panel_pde=None):
    return {
        "run_id": run, "method": method, "seed": 0,
        "steps_planned": steps, "steps_executed": steps,
        "panel": {
            "step": list(range(steps)),
            "best_screen_R": [best_r] * steps,
            "pde_calls": [panel_pde if panel_pde is not None else steps] * steps,
            "wall_seconds": [float(i) for i in range(steps)],
        },
        "official_100v_evaluations": [],
        "physics_cost": {"n_env_steps": steps,
                         "candidate_selection_solves": extra_pde},
        "best_screen_R_Ohm": best_r,
    }


def test_corrected_flags_drilled_from_run_entry_e2e():
    """Model B/C algorithm flags must reach TrainConfig, not be inferred from
    the method name.  A relative pbrs_config resolves against project root."""
    run = {
        "name": "sac_physics_s0_2000", "method": "sac_physics",
        "use_pbrs": True, "pbrs_config": "configs/pbrs_calibration.json",
        "use_constraint_critic": True, "constraint_eta": 0.03,
        "constraint_d": 0.1, "use_physics_aux": True,
        "transient_period": 100, "transient_t_end_s": 2e-4,
        "unknown_future_key": 7,
    }
    flags = X.corrected_config_for_run(run)
    assert flags["use_pbrs"] is True
    assert flags["use_constraint_critic"] is True
    assert flags["constraint_eta"] == 0.03
    assert flags["constraint_d"] == 0.1
    assert flags["use_physics_aux"] is True
    assert flags["transient_period"] == 100
    assert "unknown_future_key" not in flags
    assert Path(flags["pbrs_config"]).name == "pbrs_calibration.json"
    assert Path(flags["pbrs_config"]).is_absolute()
    # A baseline run with no flags gets NO corrections.
    assert X.corrected_config_for_run(
        {"method": "sac_full", "name": "sac_full_s0_2000"}) == {}


def test_pde_by_fidelity_and_corrected_signals_reported():
    r = _result("c", "sac_physics", 10, 0.02, 0)
    r["physics_cost"].update({"diagnostic_300w_solves": 3,
                              "official_100v_solves": 2,
                              "official_100v_seconds": 1.5})
    r["corrected_sac"] = {
        "pbrs_enabled": True, "constraint_critic_enabled": True,
        "physics_aux_enabled": True, "n_transient_solves": 4,
        "constraint_cost_valid_rate": 0.9, "final_lambda": [0.2, 0.1],
        "pbrs_config": {"reward_version": "pbrs-v1-test"},
        "pbrs_noop_shaping_suppressed": 5,
    }
    r["panel"]["pbrs_shaping"] = [0.01, -0.02] + [None] * 8
    r["panel"]["lambda_hard"] = [0.1, 0.2] + [None] * 8
    r["panel"]["transient_risk_level"] = [1.0, 0.5] + [None] * 8
    r["panel"]["transient_state"] = ["RIGHT_CENSORED",
                                      "CONFIRMED_OVER_TEMPERATURE"] + \
                                      [None] * 8
    m = X._metrics_at(r, None)
    f = m["pde_by_fidelity"]
    assert f["screen_l1_solves"] == 10
    assert f["diagnostic_300w_solves"] == 3
    assert f["official_100v_solves"] == 2
    assert m["high_fidelity_100v_solves"] == 6  # 2 coupled + 4 transient
    c = m["corrected"]
    assert c["pbrs_reward_version"] == "pbrs-v1-test"
    assert c["constraint_cost_valid_rate"] == 0.9
    assert c["lambda_hard_final"] == 0.2
    assert c["transient_censored_rate"] == 0.5
    assert c["pbrs_noop_shaping_suppressed"] == 5


def test_global_search_selection_pdes_are_counted():
    r = _result("gs", "global_search", 10, 0.01, 23, panel_pde=10)
    m = X._metrics_at(r, None)
    assert m["pde_calls"] == 33
    assert m["screen_pde_calls"] == 10
    assert m["selection_pde_calls"] == 23
    assert m["pde_calls_panel_legacy"] == 10  # kept visible, not hidden


def test_single_candidate_methods_are_unchanged():
    r = _result("sac", "sac_full", 10, 0.02, 0)
    m = X._metrics_at(r, None)
    assert m["pde_calls"] == 10
    assert m["selection_pde_calls"] == 0


def test_pde_normalised_lists_every_near_budget_baseline():
    rows = [
        X._row(_result("sac", "sac_full", 100, 0.020, 0), None),
        X._row(_result("rand", "random", 100, 0.010, 0), None),
        X._row(_result("gs", "global_search", 30, 0.030, 70), None),
    ]
    pn = B._pde_normalised(rows)
    assert pn is not None
    assert {c["base_run"] for c in pn["comparisons"]} == {"rand", "gs"}
    assert pn["base_run"] == "rand"   # exact PDE budget, not the best R
    assert pn["comparisons"][1]["pde_ratio"] == 1.0
    assert pn["comparisons"][1]["base_R"] > pn["sac_R"]


def test_reading_picks_the_learned_long_run_not_the_baseline():
    cmp = {
        "equal_budget": [],
        "extended": [
            X._row(_result("rand6k", "random", 6000, 0.006, 0), None),
            X._row(_result("sac6k", "sac_full", 6000, 0.008, 0), None),
        ],
    }
    lines = B.comparison_reading(cmp)["lines"]
    assert any("sac_full_s0_6000" in x for x in lines) or \
        any("`sac6k`" in x for x in lines)
    assert not any("比值 **1.00×**" in x for x in lines)


def test_model_abc_config_fairness_contract():
    """The formal config must keep A/B/C at equal budget with only the
    algorithm flags differing -- no physics/action/curriculum drift."""
    import yaml
    import json
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts"))
    import run_rl_experiments as X

    cfg = yaml.safe_load((root / "configs" /
                          "train_corrected_experiments.yaml").read_text(
                              encoding="utf-8"))
    runs = {r["name"]: r for r in cfg["runs"]}
    b = [r for n, r in runs.items() if n.startswith("sac_pbrs_s")]
    c = [r for n, r in runs.items() if n.startswith("sac_physics_s")]
    assert len(b) >= 3 and len(c) >= 3
    # same planned budget for every corrected run
    assert {r["total_steps"] for r in b + c} == {cfg["equal_budget_steps"]}
    # B = PBRS only; C = PBRS + constraint + physics multitask
    for r in b:
        assert r["use_pbrs"] is True
        assert r.get("use_constraint_critic", False) is False
        assert r.get("use_physics_aux", False) is False
    for r in c:
        assert r["use_pbrs"] is True
        assert r["use_constraint_critic"] is True
        assert r["use_physics_aux"] is True
    # seeds are distinct -> the comparison is a distribution, not one run
    assert len({r["seed"] for r in b}) >= 3
    assert len({r["seed"] for r in c}) >= 3
    # frozen calibration referenced, gamma matches
    cal = json.loads((root / "configs" / "pbrs_calibration.json").read_text(
        encoding="utf-8"))
    assert cal["gamma"] == cfg["compute"]["gamma"]
    assert cal["reward_version"].startswith("pbrs-v1-")
    # flags survive the driver's drill-down into TrainConfig
    for r in b + c:
        f = X.corrected_config_for_run(r)
        assert f["use_pbrs"] is True
        assert f["pbrs_config"].endswith("pbrs_calibration.json")


def test_model_abc_v2_config_contract():
    """The v2 config must differ from v1 ONLY by the two documented fixes.

    Everything else (action space, physics evaluator, curriculum, budget,
    seeds, frozen PBRS calibration) must stay identical so the v1 -> v2
    delta is attributable and the A/B/C comparison stays fair.
    """
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    v1 = yaml.safe_load((root / "configs" /
                       "train_corrected_experiments.yaml").read_text(
                       encoding="utf-8"))
    v2 = yaml.safe_load((root / "configs" /
                       "train_corrected_experiments_v2.yaml").read_text(
                       encoding="utf-8"))

    # compute settings identical
    assert v1["compute"] == v2["compute"]
    assert v1["stage_weights"] == v2["stage_weights"]
    assert v1["equal_budget_steps"] == v2["equal_budget_steps"] == 2000

    r1 = {r["name"]: r for r in v1["runs"]}
    r2 = {r["name"]: r for r in v2["runs"]}
    assert len(r2) == 6
    for name, run in r2.items():
        old = r1[name.replace("_v2", "")]
        for key in ("seed", "total_steps", "history_stride",
                    "record_history", "use_pbrs", "pbrs_config",
                    "use_constraint_critic", "use_physics_aux",
                    "constraint_eta", "constraint_d", "transient_period",
                    "transient_t_end_s", "transient_dt_s",
                    "transient_n_rays"):
            if key in old:
                assert run.get(key) == old.get(key), (name, key)
        assert run["use_pbrs"] is True
        assert run["pbrs_config"] == "configs/pbrs_calibration.json"

    # B v2: PBRS only.  C v2: PBRS + constraint + physics multitask.
    for name, run in r2.items():
        if name.startswith("sac_pbrs_v2"):
            assert run["use_constraint_critic"] is False
            assert run["use_physics_aux"] is False
        else:
            assert run["use_constraint_critic"] is True
            assert run["use_physics_aux"] is True

    # 3 distinct seeds per model
    assert len({r["seed"] for n, r in r2.items()
                if n.startswith("sac_pbrs_v2")}) == 3
    assert len({r["seed"] for n, r in r2.items()
                if n.startswith("sac_physics_v2")}) == 3

    # the v2 experiments directory must be separate so v1 is never overwritten
    assert v2["experiments_dir"] != v1["experiments_dir"]
