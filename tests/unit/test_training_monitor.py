"""Short, real-data acceptance tests for the integrated training monitor.

No formal long training is launched here: every test is a tiny CPU run in a
temporary directory (2-8 environment steps).
"""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from naura_topopt.official_rl.monitoring import (
    GROUPS, MonitorConfig, TrainingMonitor, X_AXIS)


def _monitor(tmp_path, **kw):
    base = dict(enabled=True, terminal=False, tensorboard=False,
                log_every_env_steps=2, window=8, eval_period=0,
                eval_steps=2)
    base.update(kw)
    return TrainingMonitor(MonitorConfig(**base), tmp_path,
                           method="random", seed=0, run_id="mon_test")


def _observe(m, step, *, reward=0.1, R=0.01, status="OK", rankable=True):
    m.observe(step, {
        "stage": "A_geometry_capability", "reward": reward,
        "info": {"action_status": status, "layer": "global",
                 "hard_constraints": {"equal_volume": "SATISFIED"},
                 "learning_signal": {"components": {"validity": 0.4}}},
        "screen_meta": {"rankable": rankable, "R_Ohm": R, "status": "RANKABLE"},
        "layer": "global", "action": np.zeros(12, np.float32),
        "action_vector": np.zeros(12), "act_meta": {"log_std": [0.0] * 12},
        "losses": None, "n_updates": 0, "best_screen_R": R,
        "dt": 0.2, "update_seconds": 0.1, "wall_seconds": float(step) * 0.2,
        "pde_calls": step + 1, "thermal_T_max_K": None,
        "replay_size": None, "actor_weight_delta": None,
        "critic_weight_delta": None, "action_norm_mean": 0.0,
        "final": False,
    })


def test_snapshot_uses_na_for_metrics_that_do_not_exist(tmp_path):
    m = _monitor(tmp_path)
    m.start(total_steps=10, start_step=0, episode_length=12, config={})
    s = m.snapshot(0)
    assert s["step"] == "0/10"
    assert s["episode"] == "1"
    for k in ("actor_loss", "critic_loss", "q_mean", "entropy_logp",
              "alpha", "eval_reward", "success", "gpu_MiB", "eta_s"):
        assert s[k] == "N/A", (k, s[k])
    assert s["algorithm"] == "N/A"
    m.close()


def test_aggregate_csv_jsonl_and_six_tb_groups(tmp_path):
    m = _monitor(tmp_path, tensorboard=True)
    m.start(total_steps=4, start_step=0, episode_length=6, config={})
    for i in range(4):
        _observe(m, i, reward=0.1 * (i + 1), R=0.01 * (i + 1))
    rows = list(csv.DictReader(m.csv_path.open(encoding="utf-8", newline="")))
    assert [int(r["step"]) for r in rows] == [1, 3]
    assert float(rows[-1]["reward_mean"]) == pytest.approx(0.25)
    agg = [json.loads(x) for x in m.agg_jsonl.read_text(
        encoding="utf-8").splitlines() if x.strip()]
    assert len(agg) == 2
    evfile = next(m.tb_dir.glob("events.out.tfevents.*"))
    blob = evfile.read_bytes()
    for group in GROUPS:
        assert f"{group}/".encode() in blob, group
    assert set(X_AXIS) == set(GROUPS)
    m.close()


def test_terminal_table_renders_real_values_and_na(tmp_path):
    import io
    from rich.console import Console
    m = _monitor(tmp_path, terminal=True)
    m.start(total_steps=10, start_step=0, episode_length=12, config={})
    _observe(m, 0)
    snap = m.snapshot(0)
    buf = io.StringIO()
    Console(file=buf, width=160).print(m._table(snap))
    text = buf.getvalue()
    assert "REAL TRAINING MONITOR" in text
    assert "N/A" in text
    assert "0/10" in text
    assert snap["actor_loss"] == "N/A"
    m.close()


def test_gpu_sampler_called_only_on_flush_or_refresh(tmp_path):
    calls = []
    m = _monitor(tmp_path, log_every_env_steps=3,
                 terminal_refresh_s=10_000)
    m.set_gpu_sampler(lambda: (calls.append(1) or 123.0, 456.0))
    m.start(total_steps=3, start_step=0, episode_length=5, config={})
    for i in range(2):
        _observe(m, i)
    assert not calls, "no GPU query on ordinary steps"
    _observe(m, 2)  # aggregate flush boundary
    assert calls
    m.close()


def test_eval_uses_isolated_env_signal_and_no_normaliser_update(tmp_path):
    pytest.importorskip("gymnasium")
    from naura_topopt.official_rl.sac_core import SACAgent, SACConfig
    agent = SACAgent(SACConfig(device="cpu", batch_size=2, seed=0))
    before = int(agent.norm.count)
    m = _monitor(tmp_path, eval_period=2, eval_steps=2)
    from naura_topopt.official_rl.problem_spec import official_problem_spec
    from naura_topopt.official_rl.env import OfficialRLEnv
    spec = official_problem_spec()

    def factory():
        return OfficialRLEnv(spec, episode_length=4, seed=99,
                             root=tmp_path, run_id="eval_only",
                             record_history=False, history_path=None)

    m.start(total_steps=2, start_step=0, episode_length=4, config={})
    rec = m.maybe_evaluate(2, agent=agent, make_env=factory)
    assert rec is not None
    assert agent.norm.count == before, "evaluation polluted the normaliser"
    assert rec["config"]["normaliser_updated"] is False
    assert rec["config"]["gradient_updates"] == 0
    assert rec["config"]["replay_buffer_writes"] == 0
    assert rec["success_definition"].startswith("action_status==OK")
    assert rec["official_feasible_rate"] is None
    assert len(rec["reward_samples"]) == 2
    m.close()


def test_resume_does_not_duplicate_steps_or_evaluations(tmp_path):
    pytest.importorskip("gymnasium")
    from naura_topopt.official_rl.train_runner import TrainConfig, run_training
    common = dict(root=tmp_path, run_id="resume_mon", device="cpu",
                  batch_size=2, warmup_steps=1, checkpoint_every=2,
                  monitor_enabled=True, terminal_monitor=False,
                  tensorboard=False, monitor_log_every=2, eval_period=2,
                  eval_steps=2, record_history=False, history_stride=0,
                  official_eval_period=1000, thermal_period=1000,
                  # telemetry.jsonl is a standard-level output; this test
                  # asserts on its resume continuity, so opt into that level.
                  output_level="standard")
    sched = lambda n: {"A_geometry_capability": n,
                       "B_electric_topology": 0,
                       "C_thermal_constraint": 0,
                       "D_multi_physics": 0}
    run_training(TrainConfig(**common, steps_per_stage=sched(4), resume=False))
    run_training(TrainConfig(**common, steps_per_stage=sched(8), resume=True))
    base = tmp_path / "official_rl_train" / "resume_mon"
    rows = list(csv.DictReader((base / "monitor_metrics.csv").open(
        encoding="utf-8", newline="")))
    steps = [int(r["step"]) for r in rows]
    assert len(steps) == len(set(steps)), steps
    ev = [json.loads(x) for x in (base / "evaluations.jsonl").read_text(
        encoding="utf-8").splitlines() if x.strip()]
    ev_steps = [int(r["step"]) for r in ev]
    assert len(ev_steps) == len(set(ev_steps)), ev_steps
    assert max(ev_steps) >= 6
    # Telemetry is the runner's own raw log and resumes from the last
    # checkpoint (not the last telemetry line); its replayed steps are
    # expected.  What must be duplicate-free is the MONITOR aggregate log.
    tele = [json.loads(x) for x in (base / "telemetry.jsonl").read_text(
        encoding="utf-8").splitlines() if x.strip()]
    assert max(int(t["step"]) for t in tele) == 7
    agg = [json.loads(x) for x in (base / "monitor_aggregates.jsonl").read_text(
        encoding="utf-8").splitlines() if x.strip()]
    asteps = [int(r["step"]) for r in agg]
    assert len(asteps) == len(set(asteps)), asteps


def test_raw_telemetry_records_objective_components_and_constraints(tmp_path):
    pytest.importorskip("gymnasium")
    from naura_topopt.official_rl.train_runner import TrainConfig, run_training
    cfg = TrainConfig(root=tmp_path, run_id="raw_mon", device="cpu",
                      batch_size=2, warmup_steps=1, checkpoint_every=1000,
                      steps_per_stage={"A_geometry_capability": 2,
                                       "B_electric_topology": 0,
                                       "C_thermal_constraint": 0,
                                       "D_multi_physics": 0},
                      monitor_enabled=True, terminal_monitor=False,
                      tensorboard=False, eval_period=0,
                      record_history=False, history_stride=0,
                      official_eval_period=1000, thermal_period=1000,
                      # raw telemetry is a standard-level output by design.
                      output_level="standard",
                      resume=False)
    run_training(cfg)
    p = tmp_path / "official_rl_train" / "raw_mon" / "telemetry.jsonl"
    first = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
    for key in ("reward", "reward_components", "hard_constraints",
                "action_vector", "screen_meta", "solver_status",
                "best_screen_R", "formal_reward"):
        assert key in first, key
    assert first["formal_reward"] is None
    assert len(first["action_vector"]) == 12


def test_best_solution_keeps_state_action_and_objective(tmp_path):
    class _FakeGrid:
        mask = np.ones((4, 4, 4), bool)

    class _Env:
        _grid = _FakeGrid()

    m = _monitor(tmp_path)
    m.start(total_steps=2, start_step=0, episode_length=4, config={})
    m._record_best(2, _Env(), [0.1] * 12, 0.0123, "sha256:fake", 0,
                   None, 7)
    rec = json.loads(m.best_jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert rec["objective_R_Ohm"] == 0.0123
    assert rec["official_feasible"] is False
    assert len(rec["action"]) == 12
    assert np.load(rec["state_npy"]).shape == (4, 4, 4)
    m.close()


def test_monitor_algorithm_label_for_corrected_models(tmp_path):
    from naura_topopt.official_rl.monitoring import MonitorConfig, TrainingMonitor

    def label(method):
        m = TrainingMonitor(
            MonitorConfig(enabled=False, tensorboard=False), tmp_path / method,
            method=method, seed=0, run_id="m")
        return m.algorithm

    assert label("sac_full") == "SAC"
    assert label("sac_pbrs") == "SAC_PBRS"
    assert label("sac_physics") == "SAC_PHYSICS"
    assert label("random") == "NONE"
