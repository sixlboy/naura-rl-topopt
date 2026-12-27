"""Unit tests for the REAL training runner's audit fixes.

These cover the three defects found in the first smoke run:
1. ``n_distinct_geometry_candidates`` was hard-wired to 0 (counter never
   incremented);
2. ``official_feasible_structures`` was hard-coded 0 with a fabricated
   "all 100 V candidates are OVER_TEMPERATURE" reason even though the run had
   never executed a single 100 V solve;
3. the animation history stored a 960 KB mask for every geometry-changing
   step (multi-GB per run) with no principled sampling.
"""
from __future__ import annotations

import numpy as np
import pytest

from naura_topopt.official_rl.problem_spec import official_problem_spec
from naura_topopt.official_rl.train_runner import TrainConfig, TrainingRunner


def _cfg(tmp_path, **kw):
    base = dict(root=tmp_path, run_id="pytest_train", resume=False,
                monitor_enabled=False, terminal_monitor=False,
                tensorboard=False)
    base.update(kw)
    return TrainConfig(**base)


def test_total_steps_sums_stage_schedule():
    c = TrainConfig(steps_per_stage={"A_geometry_capability": 3,
                                     "B_electric_topology": 4,
                                     "C_thermal_constraint": 5,
                                     "D_multi_physics": 6})
    assert c.total_steps == 18


def test_fractional_curriculum_covers_all_four_stages(tmp_path):
    c = _cfg(tmp_path, steps_per_stage={"A_geometry_capability": 1,
                                        "B_electric_topology": 1,
                                        "C_thermal_constraint": 1,
                                        "D_multi_physics": 1})
    assert c.total_steps == 4
    r = TrainingRunner(c)
    assert [r._stage_for_step(i) for i in range(4)] == list(c.stages)


def test_fractional_curriculum_scales_with_budget(tmp_path):
    """A 12-step and a 48-step run must traverse the same stage fractions."""
    def schedule(n):
        c = _cfg(tmp_path, steps_per_stage={"A_geometry_capability": 1,
                                            "B_electric_topology": 1,
                                            "C_thermal_constraint": 1,
                                            "D_multi_physics": 1},
                  )
        c.steps_per_stage = {k: n // 4 for k in c.stages}
        r = TrainingRunner(c)
        return [r._stage_for_step(i) for i in range(n)]

    for n in (12, 48):
        s = schedule(n)
        assert s[0] == "A_geometry_capability"
        assert s[-1] == "D_multi_physics"
        assert set(s) == set(TrainConfig().stages)


def test_official_reason_without_evaluations_is_honest(tmp_path):
    r = TrainingRunner(_cfg(tmp_path))
    txt = r._official_reason()
    assert "NO_100V_EVALUATION_PERFORMED" in txt
    assert "formal reward stays None" in txt


def test_official_100v_eval_never_fabricates_temperature(tmp_path):
    """A real 100 V coupled solve: T_max is a number only when status is OK."""
    pytest.importorskip("gymnasium")
    from naura_topopt.official_rl.env import OfficialRLEnv
    spec = official_problem_spec()
    env = OfficialRLEnv(spec, episode_length=2, seed=0, root=tmp_path,
                        run_id="pytest_train_eval", record_history=False)
    env.fast_gap_diagnostics = True
    env.reset(seed=0)
    r = TrainingRunner(_cfg(tmp_path))
    rec = r._official_eval(env, 0, "t0")
    assert rec["voltage_V"] == 100.0
    assert rec["basis"] == "REAL_100V_COUPLED_ELECTRO_THERMAL_PDE"
    if rec["status"] == "OK":
        assert rec["T_max_K"] is not None and rec["T_max_K"] > 0
    else:
        assert rec["T_max_K"] is None, "a non-converged solve has no temperature"
    assert isinstance(rec["feasible"], bool)
    assert "equal_volume_design_lattice" in rec["checks"]


def test_latest_training_reads_real_result(tmp_path):
    """The four-answer report must read the real campaign, not hard-code it."""
    import json
    from naura_topopt.official_rl.delivery import latest_training, four_questions
    d = tmp_path / "official_rl_train" / "experiments"
    d.mkdir(parents=True)
    (d / "short.json").write_text(json.dumps({
        "schema": "official_rl.train_result/1", "run_id": "short",
        "steps_executed": 10, "n_gradient_updates": 2,
        "weight_update_verified": True, "device": "cuda",
        "n_official_100v_evaluations": 1,
        "official_feasible_structures": 0,
        "best_screen_R_Ohm": 1e-3}), encoding="utf-8")
    (d / "long.json").write_text(json.dumps({
        "schema": "official_rl.train_result/1", "run_id": "long",
        "steps_executed": 99, "n_gradient_updates": 50,
        "weight_update_verified": True, "device": "cuda",
        "n_official_100v_evaluations": 9,
        "official_feasible_structures": 0,
        "best_screen_R_Ohm": 2e-3}), encoding="utf-8")
    (d / "comparison.json").write_text(json.dumps({"schema": "other"}),
                                       encoding="utf-8")
    tr = latest_training(tmp_path)
    assert tr is not None and tr["run_id"] == "long"
    txt = four_questions(tmp_path)["1_current_system_able_to_train_real_3d_rl"]
    assert "long" in txt and "99" in txt
    assert "正式 reward" in txt or "reward" in txt


def test_proportional_stages_sums_exactly():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[2] / "scripts" / "run_rl_experiments.py"
    spec = importlib.util.spec_from_file_location("rl_exp", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w = {"A_geometry_capability": 1, "B_electric_topology": 1,
         "C_thermal_constraint": 1, "D_multi_physics": 1}
    for total in (7, 24, 2000, 6001):
        out = mod.proportional_stages(total, w)
        assert sum(out.values()) == total
        assert all(v >= 0 for v in out.values())
    assert mod.proportional_stages(24, w) == {
        "A_geometry_capability": 6, "B_electric_topology": 6,
        "C_thermal_constraint": 6, "D_multi_physics": 6}


def test_history_stride_reduces_frames_but_keeps_real_steps(tmp_path):
    """stride=2 stores ~half the frames; every stored step is a real one."""
    pytest.importorskip("gymnasium")
    from naura_topopt.official_rl.env import OfficialRLEnv
    spec = official_problem_spec()
    env = OfficialRLEnv(spec, episode_length=8, seed=0, root=tmp_path,
                        run_id="pytest_stride", record_history=True)
    env.fast_gap_diagnostics = True
    env.history_stride = 2
    env.history_provenance = "PYTEST REAL STRIDE HISTORY"
    env.reset(seed=0)
    n_ok = 0
    for i in range(6):
        a = np.zeros(12, np.float32)
        a[0] = -0.9                       # force a global (geometry-changing) move
        _, _, _, _, info = env.step(a)
        if info.get("action_status") == "OK":
            n_ok += 1
    hp = env.save_history()
    if n_ok == 0 or hp is None:
        pytest.skip("no legal geometry-changing action under this seed")
    import json
    h = json.loads(open(hp, encoding="utf-8").read())
    steps = [s["step"] for s in h["steps"]]
    assert steps == sorted(set(steps))
    assert h["n_steps"] <= n_ok
    if n_ok >= 4:
        assert h["n_steps"] <= (n_ok // 2) + 1
    assert "STRIDE" in h["summaries"]["provenance"] or \
        h["summaries"]["history_sampling"]["stride"] == 2


def test_resume_reattaches_l1_screen_meta(tmp_path):
    """A resumed run must keep reporting a REAL coarse-mesh screen R.

    The 20k continuation once died after ~1 minute with
    ANOMALY_PDE_ERROR_RATE: the restored grid had no L1 screen attached, so
    every post-resume `screen_meta` was empty and every screen_R was None.
    """
    pytest.importorskip("gymnasium")
    from naura_topopt.official_rl.train_runner import run_training
    common = dict(root=tmp_path, run_id="resume_l1", device="cpu",
                  batch_size=2, warmup_steps=1, checkpoint_every=1,
                  record_history=False, history_stride=0,
                  monitor_enabled=False, terminal_monitor=False,
                  tensorboard=False,
                  official_eval_period=1000, thermal_period=1000,
                  # RESUMED events + full panel are standard-level outputs:
                  # this test inspects both, so it must opt into that level.
                  output_level="standard")
    sched = lambda n: {"A_geometry_capability": n,
                       "B_electric_topology": 0,
                       "C_thermal_constraint": 0,
                       "D_multi_physics": 0}
    first = run_training(TrainConfig(**common, steps_per_stage=sched(2),
                                     resume=False))
    assert first["status"] == "TRAINED"
    second = run_training(TrainConfig(**common, steps_per_stage=sched(4),
                                      resume=True))
    assert any(e.get("kind") == "RESUMED" for e in second["events"])
    assert second["stop_reason"] != "ANOMALY_PDE_ERROR_RATE"
    tail = second["panel"]["screen_R"][-2:]
    assert tail and all(v is not None for v in tail), \
        "resumed steps lost their L1 SCREEN_ONLY resistance"
    # A resumed run must inherit the PRE-checkpoint physics budget, otherwise
    # the fair-comparison table understates its PDE cost.
    assert second["pde_budget_includes_resume"] is True
    assert second["physics_cost"]["n_env_steps"] == 4
