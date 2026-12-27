"""Official-RL unified system tests.

Every assertion encodes an honesty rule from the formal brief: unverified
physics is masked, UNDEFINED_BASELINE is never replaced by a 300 W number,
an unverified candidate is never FEASIBLE, a reward can never compensate a
temperature violation, and no test here is a training run.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from naura_topopt.official_rl.contracts import (
    Signal, SignalSet, L0, L1, L2, L3, L4, SOURCE_SCREEN, SOURCE_SURROGATE,
    BLOCKED, MASKED_UNVERIFIED, FEASIBLE, INFEASIBLE, UNDETERMINED,
)
from naura_topopt.official_rl.problem_spec import (
    official_problem_spec, volume_ledger,
)
from naura_topopt.official_rl.evaluation import (
    evaluate, volume_conservation, initial_baseline_evaluation,
    UNDEFINED_BASELINE,
)
from naura_topopt.official_rl.scoring import OfficialScoreEvaluator


@pytest.fixture(scope="module")
def cfg():
    return official_problem_spec()


@pytest.fixture(scope="module")
def design(cfg):
    from naura_topopt.official3d import multires3d as MR
    return MR.design_grid(cfg.spec)


# ---------------------------------------------------------------------------
# 1. signal contract
# ---------------------------------------------------------------------------
def test_signal_rejects_nonfinite_as_valid():
    with pytest.raises(ValueError):
        Signal("bad", float("inf"), "K", SOURCE_SCREEN, L2, True, True)


def test_masked_signal_has_no_value_and_reason():
    s = Signal.masked("t", "K", source=SOURCE_SURROGATE, fidelity=L3,
                      status=MASKED_UNVERIFIED, reason="no labels")
    assert s.value is None and not s.usable and "no labels" in s.note


def test_signalset_rejects_duplicate_keys():
    ss = SignalSet()
    ss.add(Signal.real("a", 1.0, "m", source=SOURCE_SCREEN, fidelity=L0))
    with pytest.raises(ValueError):
        ss.add(Signal.real("a", 2.0, "m", source=SOURCE_SCREEN, fidelity=L0))


# ---------------------------------------------------------------------------
# 2. frozen problem spec
# ---------------------------------------------------------------------------
def test_spec_is_singleton_and_hashable(cfg):
    assert official_problem_spec() is cfg
    assert cfg.config_hash().startswith("sha256:")
    assert cfg.config_hash() == official_problem_spec().config_hash()


def test_official_numbers_are_frozen(cfg):
    assert cfg.spec.voltage_V == 100.0
    assert cfg.spec.design_resolution_m == 0.1e-3
    assert cfg.spec.T_limit_C == 3000.0
    assert abs(cfg.spec.volume_mm3 - 294.524) < 0.01


def test_open_questions_stay_open(cfg):
    keys = cfg.unverified_keys()
    for must in ("V100_CIRCUIT", "SCORING_2026_07_02", "EVAP_SIGN",
                 "LIFETIME_DEFINITION", "ITERATION_DEF"):
        assert must in keys


def test_volume_ledger_three_bases_never_mixed(cfg):
    v = volume_ledger(cfg.spec)
    assert abs(v.analytic_cylinder_mm3 - 294.524) < 0.01
    assert abs(v.design_raster_mm3 - 296.4) < 0.01
    assert abs(v.solve_raster_mm3 - 300.0) < 0.01
    assert v.analytic_vs_design_pct > 0.6   # the raster is NOT the analytic


# ---------------------------------------------------------------------------
# 3. evaluation honesty
# ---------------------------------------------------------------------------
def test_l0_evaluation_never_feasible(cfg, design):
    ev = evaluate(design, name="t", cfg=cfg)
    # 8 open questions -> hard constraints contain UNVERIFIED -> never
    # FEASIBLE, and the temperature stays masked
    assert ev.overall_feasibility == UNDETERMINED
    assert ev.hard_constraints["steady_temperature"] == "UNVERIFIED"
    assert not ev.usable("T_steady_max_K")
    assert not ev.usable("P_net_band1_W")


def test_volume_conservation_flags_discrete_equality(cfg, design):
    v = volume_conservation(design, cfg)
    assert v.discrete_equality
    assert v.verdict == "DISCRETE_OK_ANALYTIC_UNVERIFIED"
    assert v.cad_status == "BLOCKED_CAD_KERNEL"
    assert v.compensation_required_mm3 != 0.0  # analytic gap is real


def test_baseline_is_undefined_not_300w(cfg, design):
    base = initial_baseline_evaluation(design, cfg)
    assert base.baseline_status == UNDEFINED_BASELINE
    imp = base.radiation_improvement
    assert imp is not None and not imp.usable
    assert "UNDEFINED_BASELINE" in imp.note


# ---------------------------------------------------------------------------
# 4. versioned scorer
# ---------------------------------------------------------------------------
def test_scorer_never_scores_unverified_inputs(cfg, design):
    ev = evaluate(design, name="t", cfg=cfg)
    sc = OfficialScoreEvaluator(cfg)
    score = sc.evaluate_official_score(ev)
    assert score.scoring_status == "SCORING_VERSION_UNVERIFIED"
    scored = [r for r in score.rows if r.status == "SCORED"]
    assert not scored                      # nothing verified -> no points
    assert score.total_points is None
    for r in score.rows:
        if r.item in ("engineering_completeness", "physics_insight",
                      "innovation", "presentation", "teamwork"):
            assert r.status == "N/A"        # human rubric, never self-scored


def test_scorer_rejects_screen_substitute(cfg, design):
    # even with a usable SCREEN_ONLY resistance the lifetime/radiation/
    # uniformity sub-scores stay BLOCKED
    ev = evaluate(design, name="t", cfg=cfg)
    ev.signals.replace(Signal.real("R_cold_screen_Ohm", 1e-3, "Ohm",
                               source=SOURCE_SCREEN, fidelity=L2,
                               converged=True))
    sc = OfficialScoreEvaluator(cfg)
    score = sc.evaluate_official_score(ev)
    rows = {r.item: r for r in score.rows}
    assert rows["lifetime_vs_initial"].status == "BLOCKED_UNVERIFIED_INPUTS"
    assert rows["radiation_gain"].status == "BLOCKED_UNVERIFIED_INPUTS"
    assert rows["uniformity"].status == "BLOCKED_UNVERIFIED_INPUTS"
    assert rows["iterations"].status == "BLOCKED_UNVERIFIED_INPUTS"


def test_scorer_gives_points_only_for_verified_radians(cfg, design):
    ev = evaluate(design, name="t", cfg=cfg)
    ev.radiation_improvement = Signal.real(
        "radiation_improvement", 0.35, "fraction", source=SOURCE_SCREEN,
        fidelity=L4, converged=True)
    ev.baseline_status = "INITIAL_100V_VERIFIED"
    sc = OfficialScoreEvaluator(cfg)
    rows = {r.item: r for r in sc.evaluate_official_score(ev).rows}
    assert rows["radiation_gain"].status == "SCORED"
    assert rows["radiation_gain"].points == 15


# ---------------------------------------------------------------------------
# 5. actions: hierarchy, projection, records
# ---------------------------------------------------------------------------
def test_hierarchical_action_projection_record(cfg, design):
    from naura_topopt.official_rl.actions import (
        HierarchicalActionSpace, ACTION_DIM,
    )
    sp = HierarchicalActionSpace(cfg, design, seed=5)
    rng = np.random.default_rng(5)
    a = rng.uniform(-1, 1, ACTION_DIM)
    g, rec = sp.act(design, a, step=0)
    # the record always carries raw action, hashes, repair amount
    assert len(rec.raw_action) == ACTION_DIM
    assert rec.hash_before != ""
    assert 0.0 <= rec.repair_fraction <= 1.0
    if g is not None:
        assert rec.status == "OK"
        assert rec.hash_after != rec.hash_before
        # projection invariants: discrete volume, electrode, connectivity
        from naura_topopt.official3d import multires3d as MR
        dm = MR.design_metrics(g, cfg.spec)
        assert dm["equal_volume"]
        assert dm["connectivity_ok"]
        assert dm["electrode_ok"]


def test_action_layers_exist_and_sampled_action_bounded(cfg, design):
    from naura_topopt.official_rl.actions import (
        HierarchicalActionSpace, LAYERS, ACTION_DIM,
    )
    sp = HierarchicalActionSpace(cfg, design, seed=1)
    assert set(LAYERS) == {"global", "meso", "local"}
    a = sp.sample()
    assert a.shape == (ACTION_DIM,) and np.all(np.abs(a) <= 1.0)


# ---------------------------------------------------------------------------
# 6. reward: feasibility-first, Lagrange, formal None
# ---------------------------------------------------------------------------
def test_reward_formal_is_none_while_unverified(cfg, design):
    from naura_topopt.official_rl.reward import ConstrainedReward
    ev = evaluate(design, name="t", cfg=cfg)
    rw = ConstrainedReward(cfg)
    pkt = rw.compute(ev, step=0)
    assert pkt.formal_reward is None


def test_lambda_grows_monotonically_with_violation(cfg):
    from naura_topopt.official_rl.reward import ConstrainedReward
    rw = ConstrainedReward(cfg)
    l0 = rw.lambda_T
    rw.update_lambda(1.0)
    l1 = rw.lambda_T
    rw.update_lambda(0.0)          # no violation -> no growth
    assert rw.lambda_T == l1
    rw.update_lambda(2.0)
    assert rw.lambda_T > l1 > l0


def test_violation_cannot_be_compensated(cfg, design):
    """A huge engineering bonus may never beat a temperature violation."""
    from naura_topopt.official_rl.reward import ConstrainedReward
    ev = evaluate(design, name="t", cfg=cfg)
    ev.signals.replace(Signal.real("R_cold_screen_Ohm", 1e9, "Ohm",
                               source=SOURCE_SCREEN, fidelity=L2,
                               converged=True))       # absurd "good" screen
    ev.signals.replace(Signal.real("T_steady_max_K", 9000.0, "K",
                               source=SOURCE_SCREEN, fidelity=L3,
                               converged=True))       # violation
    ev.hard_constraints["steady_temperature"] = "VIOLATED"
    rw = ConstrainedReward(cfg)
    pkt = rw.compute(ev, step=0)
    # infeasible region: ONLY constraint cost, no performance bonus term
    assert "resistance_screen" not in pkt.components
    assert pkt.training_reward < 0.0
    assert pkt.temperature_violation_K > 0.0


# ---------------------------------------------------------------------------
# 7. curriculum gates + offline experience
# ---------------------------------------------------------------------------
def test_courses_cde_blocked_until_physics_verified():
    from naura_topopt.official_rl.curriculum import course_gate
    for k in ("C_temperature_feasibility", "D_effective_radiation",
              "E_lifetime_multi_objective"):
        g = course_gate(k)
        assert not g["available"]
        assert g["blocked_reason"]
    for k in ("A_geometry_capability", "B_electric_feasibility"):
        assert course_gate(k)["available"]


def test_offline_experience_real_and_leak_free():
    from naura_topopt.official_rl.curriculum import build_offline_experience
    oe = build_offline_experience()
    if oe["n_samples"] == 0:       # no history files -> honest empty, skip
        pytest.skip("no real search histories present")
    assert oe["n_samples"] > 0
    assert oe["leak_audit"]["passed"]
    assert all(s["trust"] == "REAL_HISTORY" for s in oe["samples"])


# ---------------------------------------------------------------------------
# 8. budget ledger
# ---------------------------------------------------------------------------
def test_budget_ledger_counts_separately():
    from naura_topopt.official_rl.budget import BudgetLedger
    b = BudgetLedger()
    b.count_gradient_update()
    b.count_gradient_update()
    b.count_env_step(3)
    b.count_pde(L1, 2)
    b.count_pde(L3, 1)
    b.count_candidate("h1")
    b.count_candidate("h1")            # duplicate -> not a new candidate
    snap = b.snapshot()
    assert snap["n_gradient_updates"] == 2
    assert snap["n_env_steps"] == 3
    assert snap["n_geometry_candidates"] == 1
    assert snap["n_pde_by_level"][L1] == 2
    assert snap["n_high_fidelity"] == 1
    assert "ITERATION_DEF" in snap["iteration_definition_status"]


# ---------------------------------------------------------------------------
# 9. baselines / ablations
# ---------------------------------------------------------------------------
def test_baseline_registry_and_gates():
    from naura_topopt.official_rl.baselines import (
        BASELINES, ABLATIONS, run_baseline_entry, run_ablation_entry,
    )
    assert len(BASELINES) == 8 and len(ABLATIONS) == 7
    dr = run_baseline_entry("random_3d_search", dry_run=True)
    assert dr["status"] == "DRY_RUN_OK"
    with pytest.raises(ValueError):
        run_baseline_entry("no_such_baseline", dry_run=True)
    ab = run_ablation_entry("no_constraint_mechanism")
    assert "negative control" in ab["removes"]


def test_baseline_scale_gate_for_codex():
    from naura_topopt.official_rl.baselines import run_baseline_entry
    res = run_baseline_entry("sac_standard", n_steps=50, dry_run=False)
    assert res["status"] == "BLOCKED_SCALE"


# ---------------------------------------------------------------------------
# 10. networks: masked loss / probe / status
# ---------------------------------------------------------------------------
def test_network_status_honest():
    from naura_topopt.official_rl.networks import network_status
    ns = network_status()
    assert ns["status"] in ("TORCH_OK", "BLOCKED_NO_TORCH")
    assert ns["torch_available"] == (ns["status"] == "TORCH_OK")


def test_numpy_probe_masked_supervision():
    from naura_topopt.official_rl.networks import probe_report
    pr = probe_report(seed=1)
    assert pr["loss_decreased"]
    assert pr["zero_mask_no_gradient"]       # unlabelled task: zero grad
    assert pr["gradient_check_passed"]       # finite differences agree
    assert pr["label"] == "INTERFACE_PROBE_NOT_TRAINING"


def test_aux_task_registry_has_nine_tasks():
    from naura_topopt.official_rl.networks import AUX_TASKS
    assert len(AUX_TASKS) == 9
    assert "overtemp_risk" in AUX_TASKS and "compute_cost" in AUX_TASKS


# ---------------------------------------------------------------------------
# 11. policy
# ---------------------------------------------------------------------------
def test_sac_status_and_gated_launch():
    from naura_topopt.official_rl.policy import ConstraintSAC, sac_status
    from naura_topopt.official_rl.trainer import Trainer, USER_LAUNCH_REQUIRED
    st = sac_status()
    assert st["training_started"] is False
    cfg = official_problem_spec()
    sac = ConstraintSAC(cfg)
    ck = sac.save_checkpoint(Path("runs/official_rl/ck_test.json"))
    assert ck.exists()
    t = Trainer(cfg, root="runs")
    # 1. no explicit launch flag -> always blocked, even for an open course
    res = t.launch(course="A_geometry_capability",
                   total_env_steps=100, explicit_launch=False)
    assert res["status"] == USER_LAUNCH_REQUIRED
    assert "explicit user flag" in " ".join(res["reasons"])
    # 2. physics-blocked course -> blocked with the course reason
    res_b = t.launch(course="C_temperature_feasibility",
                     total_env_steps=100, explicit_launch=True)
    assert res_b["status"] == USER_LAUNCH_REQUIRED
    assert "BLOCKED" in " ".join(res_b["reasons"])
    # 3. open course + torch available -> gate passes (the 2026-11-23
    #    authorisation allows the agent to launch the real loop)
    res2 = t.launch(course="A_geometry_capability", total_env_steps=100,
                    explicit_launch=True)
    if st["torch_available"]:
        assert res2["status"] == "LAUNCH_READY"
        assert res2["authorised_by"]
    else:
        assert res2["status"] == USER_LAUNCH_REQUIRED
        assert any("torch" in r for r in res2["reasons"])


# ---------------------------------------------------------------------------
# 12. environment + real history
# ---------------------------------------------------------------------------
def test_env_reset_step_and_history(tmp_path):
    pytest.importorskip("gymnasium")
    from naura_topopt.official_rl.env import OfficialRLEnv
    env = OfficialRLEnv(episode_length=1, seed=3, root=tmp_path,
                        run_id="pytest_env")
    assert env.action_space.shape == (12,)
    obs, info = env.reset(seed=3)
    assert obs["field_coarse"].shape == (8, 8, 8, 16)
    assert obs["field_medium"].shape == (8, 16, 16, 32)
    assert obs["scalars"].shape == obs["scalar_valid"].shape
    # A real history frame requires a geometry change. Gymnasium seeds its
    # action space separately from the environment's reset.
    env.action_space.seed(0)
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    assert isinstance(r, float)
    assert info["action"]["status"] == "OK"
    assert info["overall_feasibility"] in (UNDETERMINED, INFEASIBLE)
    p = env.save_history()
    h = json.loads(Path(p).read_text(encoding="utf-8"))
    assert h["schema"] == "naura.history/2"
    assert h["summaries"]["best_feasible"] is None   # no official feasibility
    s0 = h["steps"][0]
    assert s0["R_Ohm"] is not None    # numeric: real L1 SCREEN_ONLY PDE
    assert s0["reward"] is None       # formal reward None while UNVERIFIED


def test_env_observation_masks_missing_physics(tmp_path, cfg):
    pytest.importorskip("gymnasium")
    from naura_topopt.official_rl.env import OfficialRLEnv
    env = OfficialRLEnv(cfg, episode_length=1, seed=2, root=tmp_path,
                        record_history=False)
    env.reset(seed=2)
    # no verified 100 V solve exists -> temperature scalar stays masked
    assert not env._evaluation.signals.usable("T_steady_max_K")
    obs = env._observation()
    assert obs["scalar_valid"].sum() < len(obs["scalar_valid"])


# ---------------------------------------------------------------------------
# 13. instability scenario
# ---------------------------------------------------------------------------
def test_official_ripple_parameters(cfg):
    from naura_topopt.official_rl.instability import official_ripple_parameters
    rp = official_ripple_parameters(cfg)
    assert abs(rp["amplitude_m"] - 200e-6) < 1e-12
    assert abs(rp["period_m"] - 500e-6) < 1e-12
    assert rp["resolvable_on_design_grid"]
    assert "NOT a target shape" in rp["note"]


def test_ripple_amplification_uses_real_unit_cell():
    from naura_topopt.official_rl.instability import ripple_amplification
    rip = ripple_amplification()
    assert rip["area_ratio_analytic"] is not None
    assert rip["area_ratio_analytic"] > 1.0
    assert "MASKED_UNVERIFIED" in rip["evaporation_flux_comparison"]


# ---------------------------------------------------------------------------
# 14. fidelity scheduler
# ---------------------------------------------------------------------------
def test_high_fidelity_failure_is_never_overwritten():
    from naura_topopt.official_rl.fidelity import FidelityScheduler
    fs = FidelityScheduler()
    fs.record_prediction("h", "overtemp_risk", 0.1)
    fs.record_label("h", "overtemp_risk", None, L3, solve_status="FAILED")
    # a later optimistic prediction may NOT overwrite the failure
    fs.record_prediction("h", "overtemp_risk", 0.99)
    rec = [r for r in fs.records if r.geometry_hash == "h"][0]
    assert rec.status == "FAILED" and rec.label is None


def test_upgrade_score_promotes_novelty_and_boundary():
    from naura_topopt.official_rl.fidelity import FidelityScheduler
    s_novel = FidelityScheduler.upgrade_score(
        predicted_objective=0.5, predicted_uncertainty=0.1,
        constraint_violation_estimate=0.0, is_novel_structure=True,
        may_refresh_best=False)
    s_repeat = FidelityScheduler.upgrade_score(
        predicted_objective=0.5, predicted_uncertainty=0.1,
        constraint_violation_estimate=0.0, is_novel_structure=False,
        may_refresh_best=False, seen_hashes={"h"}, geometry_hash="h")
    assert s_novel > s_repeat


# ---------------------------------------------------------------------------
# 15. delivery
# ---------------------------------------------------------------------------
def test_requirement_matrix_and_four_questions():
    from naura_topopt.official_rl.delivery import (
        requirement_matrix, four_questions,
    )
    m = requirement_matrix()
    statuses = {row["status"] for row in m}
    assert any(s.startswith("READY") for s in statuses)
    assert "BLOCKED" in " ".join(statuses)      # honest blockers present
    keys = four_questions()
    assert len(keys) == 4
    txt = keys["1_current_system_able_to_train_real_3d_rl"]
    # honest either way: an unstarted campaign says UNTRAINED, a finished one
    # reports the real run and still states that no official strategy exists
    assert ("UNTRAINED" in txt) or ("真实三维 SAC 训练" in txt)


def test_report_generation(tmp_path, cfg):
    from naura_topopt.official_rl.delivery import generate_report
    p = generate_report(tmp_path / "runs", tmp_path / "rep")
    txt = Path(p).read_text(encoding="utf-8")
    assert "UNTRAINED" in txt
    assert "SCORING_VERSION_UNVERIFIED" in txt
    assert "四问" in txt or "1_current_system" in txt
    assert (tmp_path / "rep" / "official_rl_delivery.json").exists()
