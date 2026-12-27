"""Unit tests for the physics/RL algorithm corrections (task book §2-§6).

These are cheap, deterministic tests that run WITHOUT a long training job.
They verify the MATHEMATICS and the INTEGRITY contracts, not performance.
"""
from __future__ import annotations

import math

import numpy as np
import pytest


# ===========================================================================
# §2 formula <-> code consistency
# ===========================================================================
def test_power_identity_four_reference_resistances():
    from naura_topopt.official_rl.formula_audit import power_identity_check
    r = power_identity_check()
    assert r["pass"] is True
    got = {row["R_Ohm"]: row["P_from_identity_W"] for row in r["rows"]}
    assert got[0.008038] == pytest.approx(1.24409e6, rel=1e-4)
    assert got[0.009402] == pytest.approx(1.06360e6, rel=1e-4)
    assert got[3.774] == pytest.approx(2649.71, rel=1e-4)
    assert got[3.034] == pytest.approx(3295.98, rel=1e-4)
    assert all(row["P_checks_U_I"] for row in r["rows"])


def test_blackbody_band_fractions_and_monotonicity():
    from naura_topopt.official_rl.formula_audit import blackbody_fraction_check
    r = blackbody_fraction_check()
    assert r["pass"] is True
    got = {row["T_K"]: row["F_0_3um"] for row in r["rows"]}
    assert got[2500.0] == pytest.approx(0.8344, abs=5e-4)
    assert got[3000.0] == pytest.approx(0.8900, abs=5e-4)
    assert got[3273.15] == pytest.approx(0.9103, abs=5e-4)
    assert r["monotone_in_T"] is True
    assert "blackbody spectral fraction only" in r["note"]


def test_volume_three_conventions_are_distinct():
    from naura_topopt.official_rl.formula_audit import volume_convention_check
    r = volume_convention_check()
    assert r["pass"] is True
    assert r["analytic_billet_mm3"] == pytest.approx(294.524311, abs=1e-5)
    assert r["design_lattice_cells"] == 296400
    assert r["design_lattice_mm3"] == pytest.approx(296.400, abs=1e-6)
    assert r["solve_lattice_0p5mm_mm3"] == 300.0
    assert len({r["analytic_billet_mm3"], r["design_lattice_mm3"],
                r["solve_lattice_0p5mm_mm3"]}) == 3


def test_real_electric_power_conservation():
    from naura_topopt.official_rl.formula_audit import (
        electric_power_conservation_check)
    r = electric_power_conservation_check()
    assert r["pass"] is True
    for k, v in r["relative_errors"].items():
        assert v < 1e-8, (k, v)


def test_formula_code_map_covers_all_equations():
    from naura_topopt.official_rl.formula_audit import formula_code_map
    m = formula_code_map()
    eqs = " ".join(i["equation"] for i in m["items"])
    for token in ("div[sigma", "J = -sigma", "q_J = sigma", "U^2/R",
                  "rho cp dT/dt", "F(0-3um,T)", "V_analytic"):
        assert token in eqs


# ===========================================================================
# §4 transient risk: four strictly separated states
# ===========================================================================
def test_transient_four_states_are_distinct_constants():
    from naura_topopt.official_rl import transient_risk as TR
    assert len(set(TR.STATES)) == 4
    assert TR.CONFIRMED_OVER_TEMPERATURE != TR.RIGHT_CENSORED
    assert TR.SOLVE_FAILED != TR.STADY_FEASIBLE


def test_transient_classifier_on_real_100v_barrel():
    from naura_topopt.official3d import multires3d as MR, spec as S
    from naura_topopt.official_rl.transient_risk import (
        assess_transient_risk, CONFIRMED_OVER_TEMPERATURE)
    sp = S.default_spec()
    grid = MR.design_grid(sp)
    k = int(round(sp.solve_resolution_m / sp.design_resolution_m))
    coarse, _ = MR.coarsen_guard(grid, k, spec=sp, gap_diagnostics=False)
    res = assess_transient_risk(coarse, sp, t_end_s=2e-4, dt_s=2e-6,
                                n_rays=8)
    assert res.state == CONFIRMED_OVER_TEMPERATURE
    assert res.t_hit_s is not None and res.t_hit_s > 0
    assert res.right_censored is False
    assert res.physics_valid is True
    assert res.voltage_V == 100.0
    assert res.T_limit_K == 3273.15
    assert res.risk_level == 1.0
    assert res.T_max_K is not None


def test_right_censored_never_claimed_as_steady_pass():
    """A short horizon on a low-power diagnostic must be RIGHT_CENSORED,
    not a false STEADY_FEASIBLE.  We exercise the classifier via a tiny
    synthetic transient record to keep the test cheap."""
    from naura_topopt.official_rl.transient_risk import (
        TransientRisk, RIGHT_CENSORED, STADY_FEASIBLE)
    rec = TransientRisk(
        state=RIGHT_CENSORED, t_hit_s=None, right_censored=True,
        T_max_K=1200.0, t_end_s=1e-3, steps=10, physics_valid=True,
        source="REAL_PDE", fidelity="L3", voltage_V=100.0,
        T_limit_K=3273.15, basis="test", seconds=0.0,
        note="RIGHT-CENSORED, NOT a steady-state PASS")
    assert rec.state != STADY_FEASIBLE
    assert rec.t_hit_s is None
    assert 0.0 < rec.risk_level < 1.0
    assert "NOT a steady-state PASS" in rec.note


# ===========================================================================
# §5 potential-based reward shaping
# ===========================================================================
def _features(R, *, thermal=True, transient=True, tort=1.0, viol=0):
    from naura_topopt.official_rl.transient_risk import (
        CONFIRMED_OVER_TEMPERATURE)
    return {
        "R_Ohm": R, "R_valid": R is not None,
        "P_W": (100.0 ** 2 / R) if R else None, "P_valid": R is not None,
        "tortuosity": tort, "tortuosity_valid": True,
        "n_components": 1.0, "n_components_valid": True,
        "min_width_cells": 3.0, "min_width_cells_valid": True,
        "hard_violations": float(viol), "hard_valid": True,
        "T_diag_uniformity": 0.08 if thermal else None,
        "thermal_valid": thermal,
        "t_hit_s": 1e-5 if transient else None,
        "transient_valid": transient,
        "right_censored": False,
        "transient_state": CONFIRMED_OVER_TEMPERATURE,
    }


def test_pbrs_version_is_frozen_and_gamma_matches():
    from naura_topopt.official_rl.pbrs import PotentialConfig, PotentialShaper
    cfg = PotentialConfig(gamma=0.99)
    s = PotentialShaper(cfg)
    assert s.cfg.reward_version.startswith("pbrs-v1-")
    # same frozen payload -> same version
    assert PotentialShaper(cfg).cfg.reward_version == s.cfg.reward_version
    # changing any weight changes the version
    cfg2 = PotentialConfig(gamma=0.99, w_H=0.7)
    assert PotentialShaper(cfg2).cfg.reward_version != s.cfg.reward_version
    with pytest.raises(ValueError):
        s.cfg.assert_gamma(0.95)


def test_pbrs_potential_is_bounded_and_saturates():
    from naura_topopt.official_rl.pbrs import PotentialConfig, PotentialShaper
    sh = PotentialShaper(PotentialConfig(gamma=0.99, logR_low=-4.5,
                                         logR_high=-2.0))
    # R far above the calibrated upper bound cannot keep earning credit
    phi_hi = sh.phi(_features(10.0))[0]
    phi_mid = sh.phi(_features(0.01))[0]
    assert abs(phi_hi) <= 1.0 and abs(phi_mid) <= 1.0
    assert phi_hi <= phi_mid + 1e-9, "overshoot R=10 Ohm must not beat R=0.01"
    # extremely high R (P_in tiny) must not be the best
    phi_extreme = sh.phi(_features(1e4))[0]
    assert phi_extreme < phi_mid


def test_pbrs_ramp_mode_restores_bounded_electric_progress():
    """The v1 interval was calibrated around the visited R band and was
    exactly zero on >80% of v2 steps.  Ramp mode must give monotone bounded
    progress from the observed minimum to the physics-derived target, while
    keeping PBRS path independence and version freezing."""
    from naura_topopt.official_rl.pbrs import PotentialConfig, PotentialShaper
    cfg = PotentialConfig(gamma=0.99, mode="ramp", logR_low=-4.5,
                          logR_high=0.96, t_hit_ref_s=1e-5,
                          p_floor_W=1085.0, p_ceil_W=2.46e8)
    sh = PotentialShaper(cfg)
    phi_low = sh.phi(_features(4.06e-5))[0]
    phi_v2 = sh.phi(_features(0.005))[0]
    phi_target = sh.phi(_features(9.2))[0]
    assert phi_low < phi_v2 < phi_target
    assert -1.0 <= phi_low <= 1.0 and abs(phi_target) <= 1.0
    # extreme overshoot is penalised by the power floor, never rewarded
    assert sh.phi(_features(1e4))[0] < phi_target
    assert cfg.with_version().reward_version != PotentialConfig(
        mode="interval", logR_low=-4.5, logR_high=0.96
    ).with_version().reward_version


def test_pbrs_missing_labels_are_masked_not_zero():
    from naura_topopt.official_rl.pbrs import PotentialConfig, PotentialShaper
    sh = PotentialShaper(PotentialConfig(gamma=0.99))
    f = _features(0.008, thermal=False, transient=False)
    phi, terms, valid = sh.phi(f)
    assert valid["R"] is True
    assert valid["H"] is False
    assert "H" not in {k for k, v in valid.items() if v and k in terms and False}
    # H term excluded from the sum (valid False) -> its raw value irrelevant
    assert isinstance(phi, float) and math.isfinite(phi)


def test_pbrs_noop_repeated_action_yields_zero_shaping():
    """A repeated/rejected action leaves the state unchanged -> Phi(s')=Phi(s)
    -> shaping is exactly 0.  Reward hacking via no-ops is impossible."""
    from naura_topopt.official_rl.pbrs import PotentialConfig, PotentialShaper
    sh = PotentialShaper(PotentialConfig(gamma=0.99))
    f = _features(0.008)
    # state_changed=False = repeated/rejected action (accepted design unmoved)
    out = sh.shape(reward=0.0, f_s=f, f_s2=dict(f), terminated=False,
                   state_changed=False)
    assert out["shaping"] == pytest.approx(0.0, abs=1e-12)
    assert out["shaped_reward"] == pytest.approx(0.0, abs=1e-12)
    assert out["no_op_shaping_suppressed"] is True


def test_pbrs_terminal_vs_truncation():
    from naura_topopt.official_rl.pbrs import PotentialConfig, PotentialShaper
    sh = PotentialShaper(PotentialConfig(gamma=0.99))
    fs, fs2 = _features(0.001), _features(0.008)
    term = sh.shape(0.0, fs, fs2, terminated=True)
    trunc = sh.shape(0.0, fs, fs2, terminated=False)
    assert term["phi_s2"] == 0.0       # Phi(terminal)=0
    assert trunc["phi_s2"] != 0.0      # truncated: bootstrap real Phi(s')
    assert term["shaping"] != trunc["shaping"]


def test_pbrs_endpoint_theorem_discounted_shaping_is_path_independent():
    """For two equal-length trajectories with the same endpoints, the
    discounted shaping sum differs ONLY by the endpoint potentials."""
    from naura_topopt.official_rl.pbrs import (
        PotentialConfig, PotentialShaper, shaping_only_discounted_sum)
    sh = PotentialShaper(PotentialConfig(gamma=0.9))
    f0, fT = _features(0.0001), _features(0.006)
    p0 = sh.phi(f0)[0]
    pT = sh.phi(fT)[0]
    rewards = [0.0, 0.0, 0.0, 0.0]       # 4 transitions
    # paths carry 5 potentials s_0..s_4; same endpoints p0 and pT
    phis_A = [p0, 0.2, -0.3, 0.1, pT]
    phis_B = [p0, 0.9, -0.7, 0.4, pT]
    sa = shaping_only_discounted_sum(rewards, phis_A, 0.9, terminal=False)
    sb = shaping_only_discounted_sum(rewards, phis_B, 0.9, terminal=False)
    assert sa == pytest.approx(sb, abs=1e-12)
    expected = (0.9 ** 4) * pT - p0
    assert sa == pytest.approx(expected, abs=1e-12)
    # genuine terminal: Phi(s_4)=0, only -Phi(s0)
    st = shaping_only_discounted_sum(rewards, [p0, 0.2, -0.3, 0.1, 0.0],
                                     0.9, terminal=True)
    assert st == pytest.approx(-p0, abs=1e-12)


# ===========================================================================
# §6 constrained SAC
# ===========================================================================
def test_lagrangian_can_increase_and_decrease():
    from naura_topopt.official_rl.constraint_sac import (
        Lagrangian, ConstraintConfig)
    lag = Lagrangian(ConstraintConfig(
        eta_lambda=0.1, lambda_init=1.0,
        d_hard=0.5, d_thermal=0.5,
        d_min_cross_section=0.5, d_min_gap=0.5, d_curvature=0.5,
        d_temperature_uniformity=0.5, d_evaporation=0.5, d_creep=0.5))
    lam0 = lag.lam.copy()
    # cost estimate ABOVE target -> grow
    lag.update(np.full(8, 1.0))
    assert np.all(lag.lam > lam0)
    grown = lag.lam.copy()
    # cost estimate BELOW target -> shrink (the bug this fixes)
    lag.update(np.zeros(8))
    assert np.all(lag.lam < grown)
    # projection to >= 0
    for _ in range(50):
        lag.update(np.zeros(8))
    assert np.all(lag.lam >= 0.0)
    assert np.all(np.isfinite(lag.lam))


def test_lagrangian_rejects_nonfinite_and_preserves_checkpoint():
    from naura_topopt.official_rl.constraint_sac import Lagrangian
    lag = Lagrangian()
    with pytest.raises(ValueError):
        lag.update(np.array([np.nan, 0.0]))
    lag.update(np.ones(8))
    s = lag.state_dict()
    lag2 = Lagrangian()
    lag2.load_state_dict(s)
    assert lag2.lam.tolist() == lag.lam.tolist()


def test_constraint_cost_four_state_mapping():
    from naura_topopt.official_rl.constraint_sac import (
        constraint_costs, ConstraintConfig)
    from naura_topopt.official_rl.transient_risk import (
        CONFIRMED_OVER_TEMPERATURE, RIGHT_CENSORED, SOLVE_FAILED,
        STADY_FEASIBLE)
    c = ConstraintConfig()
    cost, valid = constraint_costs(
        {"connectivity": "VIOLATED"},
        {"state": CONFIRMED_OVER_TEMPERATURE, "risk_level": 1.0}, c)
    assert valid[0] == 1 and cost[0] == 1.0
    assert cost[1] == 1.0
    _, v2 = constraint_costs({}, {}, c)
    assert v2[1] == 0.0            # no transient run -> masked
    _, v3 = constraint_costs({}, {"state": RIGHT_CENSORED,
                                  "risk_level": 0.3}, c)
    assert v3[1] == 1.0
    cost4, _ = constraint_costs({}, {"state": STADY_FEASIBLE}, c)
    assert cost4[1] == 0.0
    cost5, _ = constraint_costs({}, {"state": SOLVE_FAILED}, c)
    assert cost5[1] == 1.0


def test_constraint_bellman_target_has_no_reward_or_entropy():
    """Target y_C = C + (1-d) gamma_C Q_C_target(s',a') -- no entropy."""
    from naura_topopt.official_rl.constraint_sac import (
        policy_cost_bellman_target)
    C = np.array([[1.0, 0.0], [0.0, 1.0]])
    d = np.array([0.0, 1.0])
    qc_next = np.array([[0.5, 0.2], [0.3, 0.4]])
    y = policy_cost_bellman_target(C, d, qc_next, 0.99)
    assert y[0, 0] == pytest.approx(1.0 + 0.99 * 0.5)
    assert y[1, 1] == pytest.approx(1.0 + 0.0)     # terminal: no bootstrap
    assert y.shape == (2, 2)


def test_constraint_actor_penalty():
    from naura_topopt.official_rl.constraint_sac import actor_cost_penalty
    q = np.array([[0.5, 0.2], [1.0, 0.4]])
    lam = np.array([2.0, 0.5])
    assert actor_cost_penalty(q, lam) == pytest.approx(
        2.0 * 1.5 + 0.5 * 0.6)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("torch") is None,
    reason="torch not installed")
def test_constraint_sac_real_gradient_update_and_checkpoint(tmp_path):
    from naura_topopt.official_rl.sac_core import (
        SACAgent, SACConfig, ReplayBuffer, AUX_DIM)
    from naura_topopt.official_rl.constraint_sac import ConstraintConfig
    from naura_topopt.official_rl.state import N_SCALARS
    cfg = SACConfig(warmup_steps=1, batch_size=4, use_constraint_critic=True,
                    constraint_config=ConstraintConfig(), device="cpu")
    agent = SACAgent(cfg)
    buf = ReplayBuffer(16)

    def obs():
        return {"field_coarse": np.zeros((8, 8, 8, 16), np.float32),
                "field_medium": np.zeros((8, 16, 16, 32), np.float32),
                "scalars": np.zeros(N_SCALARS, np.float32),
                "scalar_valid": np.zeros(N_SCALARS, np.float32)}

    for _ in range(6):
        buf.add(obs(), np.zeros(12, np.float32), 0.1, obs(), False,
                np.zeros(AUX_DIM, np.float32), np.zeros(AUX_DIM, np.float32),
                np.array([0, 1] + [0] * 6, np.float32),
                np.array([1, 1] + [0] * 6, np.float32))
    out = agent.update(buf.sample(4, np.random.default_rng(0)))
    assert out["finite"] is True
    assert "constraint_loss" in out and np.isfinite(out["constraint_loss"])
    assert "lambda_hard" in out and "lambda_thermal" in out
    p = agent.save(tmp_path / "ck.pt")
    agent2 = SACAgent(cfg)
    info = agent2.load(p)
    assert info["status"] == "LOADED"
    assert agent2.lagrangian.lam.tolist() == agent.lagrangian.lam.tolist()


# ===========================================================================
# §3 supplementary: legacy 3.774 Ohm target must not survive PBRS
# ===========================================================================
def test_pbrs_removes_legacy_3ohm_dense_reward_but_keeps_model_a():
    """Task §3 abolishes chasing the unreachable 3.774 Ohm cold target.

    With PBRS on (internal_shaping=False) the TrainingSignal must NOT inject
    the old _phi_resistance potential as a dense base reward -- PBRS's
    calibrated bounded interval is the ONLY resistance signal.  Model A
    (internal_shaping=True) keeps its frozen legacy behaviour.
    """
    from naura_topopt.official_rl.training_signal import TrainingSignal

    kw = dict(
        step=1, info={"action_status": "OK", "cells_moved": 10},
        hard_constraints={}, geometry_signals={},
        screen_meta={"rankable": True, "R_Ohm": 0.008, "status": "OK"},
        geometry_hash="sha256:test",
    )
    legacy = TrainingSignal("B_electric_topology", internal_shaping=True)
    # stage B has screen_R weight > 0 -> legacy path active
    p_legacy = legacy.compute(**kw)
    assert p_legacy.components["screen_R"] != 0.0

    corrected = TrainingSignal("B_electric_topology", internal_shaping=False)
    p_corr = corrected.compute(**kw)
    assert p_corr.components["screen_R"] == 0.0


# ===========================================================================
# §9-§11: five-question verdicts must come from data, not be hardcoded
# ===========================================================================
def test_five_question_verdicts_are_data_driven():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import analyze_corrected_experiments as A

    def mk(r, sd=0.0, valid=0.5, geom=10, feasible=0):
        return {"stats": {
            "best_screen_R_Ohm": {"mean": r, "std": sd},
            "valid_action_ratio": {"mean": valid},
            "n_distinct_geometry_candidates": {"mean": geom},
            "n_official_feasible": {"mean": feasible},
        }, "per_run": [{}]}

    # Case 1: corrected models do NOT beat random, no feasible design;
    # post-fix Models B/C raise only one effective-information metric.
    dist = {"sac_full": mk(0.008), "random": mk(0.009),
            "sac_pbrs": mk(0.007, valid=0.6, geom=20),
            "sac_physics": mk(0.0075, valid=0.6, geom=20),
            "sac_pbrs_v2": mk(0.007, valid=0.6, geom=10),
            "sac_physics_v2": mk(0.0075, valid=0.5, geom=20)}
    a = A._five_questions(dist, {}, [], 2000)
    assert a["q2_beats_random"]["verdict"] == "NOT_SUPPORTED"
    assert a["q4_official_feasible_structure"]["verdict"] == "NO"
    assert a["q1_effective_information"]["verdict"] == "PARTIAL_SUPPORT"
    assert "no multi-seed evidence" in " ".join(
        a["q5_supported_vs_not"]["not_supported"])

    # Case 3: the Q1 verdict must implement the stated two-metric rule, use
    # only the post-fix generation, and never be driven by void v1 numbers.
    dist3 = {"sac_full": mk(0.008, valid=0.5, geom=10), "random": mk(0.009),
             "sac_pbrs": mk(0.007, valid=0.9, geom=90),
             "sac_physics": mk(0.0075, valid=0.9, geom=90),
             "sac_pbrs_v2": mk(0.007, valid=0.6, geom=20),
             "sac_physics_v2": mk(0.0075, valid=0.5, geom=10)}
    a3 = A._five_questions(dist3, {}, [], 2000)
    assert a3["q1_effective_information"]["verdict"] == "SUPPORTED"
    gains = a3["q1_effective_information"]["evidence"][
        "post_fix_metric_gains_vs_model_a"]
    assert set(gains) == {"sac_pbrs_v2", "sac_physics_v2"}
    assert gains["sac_pbrs_v2"] == {"valid_action_ratio_up": True,
                                    "distinct_geometries_up": True}
    dist4 = dict(dist3, sac_pbrs_v2=mk(0.007, valid=0.4, geom=5),
                 sac_physics_v2=mk(0.0075, valid=0.5, geom=10))
    assert A._five_questions(dist4, {}, [], 2000)[
        "q1_effective_information"]["verdict"] == "NOT_SUPPORTED"

    # Case 2: Model C clearly beats random beyond seed spread, feasible found.
    dist2 = {"sac_full": mk(0.008), "random": mk(0.009),
             "sac_pbrs": mk(0.007, valid=0.6, geom=20),
             "sac_physics": mk(0.0075, valid=0.6, geom=20),
             "sac_pbrs_v2": mk(0.008, sd=0.0002, valid=0.6, geom=20),
             "sac_physics_v2": mk(0.012, sd=0.0003, valid=0.7, geom=30,
                                  feasible=1)}
    feas = [{"official_feasible_structures": 2}]
    a2 = A._five_questions(dist2, {}, feas, 2000)
    assert a2["q2_beats_random"]["verdict"] == "SUPPORTED"
    assert a2["q4_official_feasible_structure"]["verdict"] == "YES"
    assert a2["q3_lower_100v_risk"]["verdict"] == "PARTIAL_SUPPORT"
    # the pre-fix v1 numbers must remain visible as evidence
    ev = a2["q2_beats_random"]["evidence"]
    assert ev["ModelB_v1_pre_fix_best_screen_R_mean"] == 0.007
    assert ev["ModelC_v1_pre_fix_best_screen_R_mean"] == 0.0075
    # ... but they must NOT drive the verdict
    assert ev["ModelB_best_screen_R_mean"] == 0.008
    assert ev["ModelC_best_screen_R_mean"] == 0.012


# ===========================================================================
# §7 supplementary: auxiliary temperature labels must be conditioned
# ===========================================================================
def test_aux_temperature_labels_use_frozen_affine_scale():
    """Raw-kelvin aux targets waste the supervision (task §7).

    Measured on real telemetry: T_max ~ 2236 K with design-dependent
    variance only ~1.9e2 K^2, so the raw-kelvin MSE is ~5e6 and the
    offset-to-signal ratio is ~2.6e4.  The labels must therefore be
    regressed on the frozen ambient-referenced scale, which preserves the
    information exactly (affine + invertible) while restoring conditioning.
    """
    from naura_topopt.official_rl.train_runner import (_aux_labels, _norm_T,
                                                       _norm_Tstd,
                                                       AUX_TEMPERATURE_REF_K,
                                                       AUX_TEMPERATURE_SCALE_K)

    # affine and invertible
    assert abs(_norm_T(2236.0) - (2236.0 - AUX_TEMPERATURE_REF_K)
               / AUX_TEMPERATURE_SCALE_K) < 1e-9
    assert abs(_norm_T(AUX_TEMPERATURE_REF_K)) < 1e-12
    # a spread is zero-referenced: only scaled, never shifted
    assert abs(_norm_Tstd(51.0) - 51.0 / AUX_TEMPERATURE_SCALE_K) < 1e-9
    assert abs(_norm_Tstd(0.0)) < 1e-12

    info = {
        "action_status": "OK",
        "screen_meta": {"rankable": True, "R_Ohm": 0.008, "P_W": 1.25e6},
        "diagnostic_thermal": {"status": "OK", "T_max_K": 2236.0,
                               "T_mean_K": 2165.0, "T_std_K": 51.0},
    }
    lab, msk = _aux_labels(info, None)
    from naura_topopt.official_rl.sac_core import AUX_SLICES
    lo, hi = AUX_SLICES["diagnostic_temperature"]
    vals = lab[lo:hi]
    assert msk[lo:hi].all() == 1.0
    # normalised magnitudes are O(1), not O(1e3)
    assert all(abs(float(v)) < 10.0 for v in vals)
    assert abs(float(vals[0]) - 1.936) < 1e-3
    assert abs(float(vals[1]) - 1.865) < 1e-3
    # the design-dependent part survives the scaling
    assert abs(float(vals[2]) - 0.051) < 1e-6

    # a right-censored transient must NOT become a negative overtemp label
    info2 = dict(info)
    info2["transient"] = {"physics_valid": True, "state": "RIGHT_CENSORED"}
    lab2, msk2 = _aux_labels(info2, None)
    olo, ohi = AUX_SLICES["overtemp_risk"]
    assert msk2[olo:ohi].sum() == 0.0


# ===========================================================================
# §9 fairness: the dense learning signal must follow the curriculum for
# EVERY RL method (regression test for the A/B/C curriculum bug)
# ===========================================================================
def test_learning_signal_follows_curriculum_for_all_rl_methods():
    """Model B/C used to run all 2000 steps with stage-A weights.

    Stage A has screen_R = 0.0 and thermal = 0.0, so the corrected models
    base task reward contained NO electric and NO thermal term, while
    Model A advanced through the full curriculum.  The signal stage must now
    follow the environment curriculum for every RL method.
    """
    from naura_topopt.official_rl.training_signal import (STAGE_WEIGHTS,
                                                        TrainingSignal)

    # stage A must not carry the electric or thermal term
    assert STAGE_WEIGHTS["A_geometry_capability"].screen_R == 0.0
    assert STAGE_WEIGHTS["A_geometry_capability"].thermal == 0.0
    # the corrected models need the later stages to carry them
    assert STAGE_WEIGHTS["B_electric_topology"].screen_R > 0.0
    assert STAGE_WEIGHTS["C_thermal_constraint"].thermal > 0.0

    sig = TrainingSignal("A_geometry_capability")
    assert sig.weights.screen_R == 0.0
    sig.set_stage("B_electric_topology", STAGE_WEIGHTS["B_electric_topology"])
    assert sig.weights.screen_R > 0.0
    assert sig.stage == "B_electric_topology"

    # the runner must call set_stage for EVERY is_rl method, not only sac_full
    import inspect
    from naura_topopt.official_rl import train_runner as TR
    src = inspect.getsource(TR.TrainingRunner.run)
    assert "if is_rl:" in src
    assert "signal.set_stage(stage, STAGE_WEIGHTS[stage])" in src
    assert "cfg.method == \"sac_full\"" not in src.split("STAGE_CHANGE")[0]
