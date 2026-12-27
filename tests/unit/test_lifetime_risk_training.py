from types import SimpleNamespace

import numpy as np
import pytest

from naura_topopt.official3d import coupled, design_eval
from naura_topopt.official3d import materials
from naura_topopt.official3d.voxel import VoxelGrid
from naura_topopt.official_rl.constraint_sac import CONSTRAINT_NAMES
from naura_topopt.official_rl.lifetime_risk import measure_lifetime_risk
from naura_topopt.official_rl.train_runner import TrainConfig, TrainingRunner


def risk(width_cells, temperature):
    grid = VoxelGrid(np.ones((4, 4, width_cells), bool), 0.1e-3)
    return measure_lifetime_risk(
        grid, np.full(grid.shape, temperature), grid.facets(area_model="raw"),
        ref_temperature_K=2000, ref_width_m=0.2e-3, cost_budget=0.5,
        mesh_hash="test_mesh", physics_hash="test_physics")


def test_two_retreating_faces_and_smaller_width_increase_risk():
    thin, thick = risk(1, 2000), risk(2, 2000)
    expected = (2 * materials.evaporation_rate_kg_m2_s(2000)
                / materials.DENSITY_KG_M3 / 0.1e-3)
    variants = thin["log10_fractional_loss_rate_by_variant"]
    assert variants["physical_sign"]["value"] == pytest.approx(np.log10(expected))
    assert variants["official_literal"]["value"] > variants["physical_sign"]["value"] + 40
    assert thin["limiting_chord"]["axis"] == 2
    assert thin["cost"]["value"] > thick["cost"]["value"]
    assert risk(2, 2400)["cost"]["value"] > thin["cost"]["value"]
    assert thin["official_lifetime_h"]["value"] is None
    assert thin["official_lifetime_ratio"] is None


def test_lifetime_reward_and_constraint_use_only_matching_geometry(tmp_path):
    cfg = TrainConfig(root=tmp_path, run_id="life", method="sac_engineering",
                      use_constraint_critic=True, lifetime_reward_enabled=True, v6_objective=True)
    runner = TrainingRunner(cfg)
    cold, hot = risk(2, 1800), risk(1, 2400)
    assert cold["screen_pass"] and not hot["screen_pass"]
    runner.official_evals = [
        dict(step=0, feasible=True, design_geometry_hash="cold", lifetime_risk=cold,
             P_rad_band1_W=240.0),
        dict(step=1, feasible=True, design_geometry_hash="hot", lifetime_risk=hot,
             P_rad_band1_W=430.0, safety_margin_K=800.0)]
    runner._v6_band1_ref = 240.0
    assert runner._v6_reward_adjustment(1, {}) < 0.1
    assert runner._best_feasible_record()["design_geometry_hash"] == "cold"
    env = SimpleNamespace(_evaluation=SimpleNamespace(geometry_hash="hot", hard_constraints={}),
                          _engineering_costs=None, _engineering_valid=None)
    info = {"learning_signal": {"components": {}, "basis": {}}}
    adj = runner._apply_lifetime_feedback(env, info)
    assert adj < 0 and info["learning_signal"]["components"]["lifetime_risk"] == adj
    costs, valid, config = runner._constraint_cost(env, None)
    idx = CONSTRAINT_NAMES.index("evaporation")
    assert valid[idx] == 1 and costs[idx] > 0 and config["d_evaporation"] == 0
    env._evaluation.geometry_hash = "unmeasured"
    env._engineering_costs, env._engineering_valid = None, None
    assert runner._apply_lifetime_feedback(env, {}) == 0
    assert runner._constraint_cost(env, None)[1][idx] == 0


def test_failed_recheck_masks_lifetime_and_preserves_provenance():
    r = measure_lifetime_risk(None, None, None, ref_temperature_K=2000, ref_width_m=0.2e-3,
                              cost_budget=0.5, mesh_hash="coarse", physics_hash="spec",
                              unmeasured_reason="outer_not_converged")
    assert r["cost"]["value"] is None and not r["cost"]["valid"]
    assert r["cost"]["mesh_hash"] == "coarse"
    assert r["screen_pass"] is None


def test_runner_uses_100v_candidate_only_after_outer_convergence(tmp_path, monkeypatch):
    cfg = TrainConfig(root=tmp_path, run_id="physical_hook", method="sac_engineering",
                      use_constraint_critic=True, lifetime_reward_enabled=True)
    runner = TrainingRunner(cfg)
    grid = VoxelGrid(np.ones((4, 4, 2), bool), 0.1e-3)
    env = SimpleNamespace(_grid=grid, _evaluation=SimpleNamespace(geometry_hash="candidate"))
    monkeypatch.setattr(design_eval, "official_cell_count", lambda _: grid.n_cells)
    monkeypatch.setattr(runner, "_coarse", lambda _: (grid, {"rankable_by_coarse_resistance": True}))
    monkeypatch.setattr(runner, "_radiation_for", lambda *args:
                        SimpleNamespace(facets=grid.facets(area_model="raw")))
    op = SimpleNamespace(status="OK", T=np.full(grid.shape, 1800.), T_max_K=1800.,
                         T_std_K=0., resistance_Ohm=30., power_W=333., P_rad_W=333.,
                         P_rad_band1_W=250., energy_imbalance=0.,
                         coupling_converged=False, coupling_delta_K=4.)

    def solve(*args, voltage, **kwargs):
        assert voltage == 100.0
        return op

    monkeypatch.setattr(coupled, "solve_operating_point", solve)
    pending = runner._official_eval(env, 0, "start")
    assert pending["T_max_K"] == 1800. and pending["lifetime_risk"]["cost"]["value"] is None
    assert runner._best_feasible_record() is None
    op.coupling_converged, op.coupling_delta_K = True, 0.1
    good = runner._official_eval(env, 1, "recheck")
    assert good["lifetime_risk"]["screen_pass"]
    assert good["lifetime_risk"]["cost"]["mesh_hash"] == good["coarse_mesh_hash"]
    assert runner._best_feasible_record()["step"] == 1


@pytest.mark.parametrize("dense, critic", [(False, False), (False, True), (True, False), (True, True)])
def test_ablation_switches_keep_the_same_ranker(tmp_path, dense, critic):
    cfg = TrainConfig(root=tmp_path, method="sac_engineering", use_constraint_critic=True,
                      lifetime_reward_enabled=True, lifetime_dense_feedback=dense,
                      lifetime_critic_feedback=critic, v6_objective=True)
    runner = TrainingRunner(cfg)
    runner.official_evals = [
        dict(step=0, feasible=True, design_geometry_hash="safe", lifetime_risk=risk(2, 1800),
             P_rad_band1_W=240.0),
        dict(step=1, feasible=True, design_geometry_hash="hot", lifetime_risk=risk(1, 2400),
             P_rad_band1_W=290.0)]
    runner._v6_band1_ref = 240.0
    env = SimpleNamespace(_evaluation=SimpleNamespace(geometry_hash="hot", hard_constraints={}),
                          _engineering_costs=None, _engineering_valid=None)
    assert (runner._apply_lifetime_feedback(env, {}) < 0) == dense
    assert (runner._v6_reward_adjustment(1, {}) == 0) == dense
    slot = CONSTRAINT_NAMES.index("evaporation")
    assert bool(runner._constraint_cost(env, None)[1][slot]) == critic
    assert runner._best_feasible_record()["design_geometry_hash"] == "safe"


@pytest.mark.parametrize("method", ["random", "cmaes"])
def test_nonlearning_baselines_recheck_after_actions(tmp_path, monkeypatch, method):
    cfg = TrainConfig(root=tmp_path, method=method, lifetime_reward_enabled=True,
                      lifetime_critic_feedback=False, official_eval_period=30, v6_objective=True,
                      solve_resolution_m=0.0002, fixed_electrode=True, init_strategy="feasible",
                      init_candidate_ids=("v6best_start",), record_history=False, monitor_enabled=False,
                      stages=("A_geometry_capability",), steps_per_stage={"A_geometry_capability": 2})
    runner = TrainingRunner(cfg)
    calls = []
    monkeypatch.setattr(runner, "_official_eval", lambda env, step, tag: calls.append(step))
    monkeypatch.setattr(runner, "_render_final_shape", lambda _: None)
    result = runner.run()
    assert result["steps_executed"] == 2 and result["status"] == "TRAINED"
    assert result["n_gradient_updates"] == 0 and calls == [0, 1]
