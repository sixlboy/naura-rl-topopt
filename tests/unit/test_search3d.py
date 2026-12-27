"""Phase-9s tests: the first REAL three-dimensional search chain.

Nothing here trains anything.  These tests pin the four claims that matter:

1. the eight verdicts stay separate -- a converged 300 W diagnostic solve is
   never an official 100 V verdict, and UNVERIFIED radiation never enters a
   reward;
2. the generic moves keep the electrodes fixed, the solid connected and the
   cell count constant, without any target morphology;
3. the search records both accepted and rejected proposals and keeps the best;
4. a real history animates as ACTUAL OPTIMIZATION HISTORY, distinct from DEMO.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from naura_topopt.official3d import design_eval as DE
from naura_topopt.official3d import moves3d as MV
from naura_topopt.official3d import voxel as VX
from naura_topopt.official3d.search3d import TopologySearch, _initial_grid
from naura_topopt.official3d.spec import default_spec
from naura_topopt.visualization import phase9v as V9


class _Op:
    def __init__(self, status="OK", T=3000.0, R=1.0, P=100.0,
                 P1=90.0, note=""):
        self.status = status; self.T_max_K = T; self.T_max_C = T - 273.15
        self.T_mean_K = T * 0.9; self.resistance_Ohm = R
        self.power_W = P; self.P_rad_band1_W = P1; self.note = note


def _grid():
    spec = default_spec()
    return VX.solid_cylinder(spec.solve_resolution_m, spec.diameter_m,
                             spec.height_m, spec.envelope_diameter_m,
                             spec.electrode_radius_m)


# -- task 1: eight honest verdicts -----------------------------------------
def test_eight_verdicts_are_separate_and_none_is_a_single_word():
    g = _grid()
    ev = DE.decide(g, default_spec(), official_op=_Op("OVER_TEMPERATURE"),
                   diag_op=_Op("OK", T=2900.0), n_official_cells=g.n_cells)
    d = ev.as_dict()
    keys = ("solver_status", "electrode_status", "connectivity_status",
            "equal_volume_status", "steady_thermal_status",
            "transient_thermal_status", "radiation_validation_status",
            "lifetime_status", "overall_feasibility")
    assert all(k in d for k in keys)
    assert d["diag_status"] == "OK" and d["official_status"] == "OVER_TEMPERATURE"
    assert d["solver_status"] == "ABORTED_OVER_TEMPERATURE"
    assert d["steady_thermal_status"] == DE.VIOLATED
    assert d["overall_feasibility"] == DE.INFEASIBLE
    assert d["official_T_max_K"] is None       # a diverged iterate is not a T
    assert d["diag_T_max_K"] == 2900.0


def test_equal_volume_is_equality_not_an_upper_bound():
    g = _grid()
    ev = DE.decide(g, default_spec(), n_official_cells=g.n_cells + 1)
    assert ev.equal_volume_status == DE.VIOLATED
    ev2 = DE.decide(g, default_spec(), n_official_cells=g.n_cells)
    assert ev2.equal_volume_status == DE.PASS


def test_unverified_objectives_block_the_formal_reward():
    g = _grid()
    lim = default_spec().T_limit_K
    ev = DE.decide(g, default_spec(), official_op=_Op("OK", T=lim),
                   diag_op=_Op("OK"), n_official_cells=g.n_cells,
                   radiation_status=DE.UNVERIFIED)
    assert DE.reward(ev) is None
    ev.radiation_validation_status = DE.PASS
    ev.lifetime_status = DE.PASS
    assert DE.reward(ev) == pytest.approx(0.0)   # at the limit: zero margin


def test_a_passing_reward_uses_the_official_temperature_not_the_diagnostic():
    g = _grid()
    ev = DE.decide(g, default_spec(), official_op=_Op("OK", T=3200.0),
                   diag_op=_Op("OK", T=2900.0), n_official_cells=g.n_cells,
                   radiation_status=DE.PASS, lifetime_status=DE.PASS)
    assert DE.reward(ev) == pytest.approx(3200.0 - default_spec().T_limit_K)


def test_cold_screen_is_labelled_and_does_not_claim_a_verdict():
    s = DE.cold_screen(_grid())
    assert s["basis"].startswith("SCREEN_ONLY")
    assert s["R_cold_Ohm"] > 0 and s["connectivity_ok"] is True


# -- task 2: generic moves --------------------------------------------------
def test_initial_grid_has_the_full_design_envelope_and_fixed_pads():
    g = _initial_grid(default_spec())
    assert g.n_cells == 2400
    assert int(g.meta["fixed"].sum()) > 0
    assert int(g.meta["designable"].sum()) > g.n_cells


@pytest.mark.parametrize("kind", ["remove", "add", "swap", "redistribute"])
def test_moves_preserve_connectivity_and_fixed_electrodes(kind):
    g = _initial_grid(default_spec())
    rng = np.random.default_rng(11)
    mv = MV.propose_move(g, rng, kind=kind, group=2)
    if mv is None:
        pytest.skip(f"no legal {kind} move found for this seed")
    out = MV.apply_move(g, mv)
    fixed = np.asarray(g.meta["fixed"], bool)
    assert not np.any(fixed & ~out.mask)
    assert out.is_single_component()
    if kind in ("swap", "redistribute"):
        assert out.n_cells == g.n_cells


def test_no_move_parameter_encodes_a_target_shape():
    import inspect
    src = inspect.getsource(MV.propose_move) + inspect.getsource(MV._initial_grid) \
        if hasattr(MV, "_initial_grid") else inspect.getsource(MV.propose_move)
    for banned in ("helix", "spiral", "meander", "boustrophedon", "serpentine"):
        assert banned not in src.lower()


# -- task 3/5: the search loop ---------------------------------------------
def test_a_short_real_search_records_both_outcomes_and_keeps_best(tmp_path):
    res, paths = __import__(
        "naura_topopt.official3d.search3d", fromlist=["run_search"]).run_search(
            root=tmp_path, seed=2, n_steps=2, proposals=2, n_rays=8,
            verbose=False)
    assert res.totals["n_steps"] >= 2
    assert res.totals["n_pde_calls"] > 0
    assert res.totals["cumulative_cost_s"] > 0
    assert res.totals["n_feasible_found"] == 0    # no coarse-grid claim
    assert any(s.accepted for s in res.steps)
    assert res.best is not None and res.best["basis"].startswith("SCREEN_ONLY")
    assert res.best_feasible is None              # no feasible design exists
    h = json.loads((tmp_path / "search3d" / "history.json").read_text(
        encoding="utf-8"))
    assert h["schema"] == "naura.history/2"
    assert len(h["steps"]) == res.totals["n_steps"]
    assert all("action" in st and "n_pde" in st and "cumulative_cost_s" in st
               for st in h["steps"])
    assert len({st["geometry_hash"] for st in h["steps"]}) == len(h["steps"])


def test_every_history_step_has_numeric_r_and_p_for_the_animator(tmp_path):
    res, paths = __import__(
        "naura_topopt.official3d.search3d", fromlist=["run_search"]).run_search(
            root=tmp_path, seed=5, n_steps=1, proposals=2, n_rays=8,
            verbose=False)
    h = json.loads((tmp_path / "search3d" / "history.json").read_text(
        encoding="utf-8"))
    assert V9._validate_history(h) == []
    for st in h["steps"]:
        assert isinstance(st["R_Ohm"], (int, float))
        assert isinstance(st["P_W"], (int, float))
        assert st["reward"] is None    # UNVERIFIED objectives never become reward


# -- task 6: the animation --------------------------------------------------
def test_real_history_renders_as_actual_not_demo(tmp_path):
    from naura_topopt.official3d.search3d import run_search
    run_search(root=tmp_path, seed=6, n_steps=1, proposals=1, n_rays=8,
               verbose=False)
    d = V9.run_history(root=tmp_path,
                       history_path=tmp_path / "search3d" / "history.json")
    assert d["status"] == "OK" and d["generated_frames"] >= 1
    man = json.loads((tmp_path / "phase9v" / "history_manifest.json").read_text(
        encoding="utf-8"))
    assert man["label"] == "ACTUAL OPTIMIZATION HISTORY"
    assert man["is_demo_morph"] is False
    assert man["is_true_optimization_trajectory"] is True
    csv = (tmp_path / "phase9v" / "history_metrics.csv").read_text(
        encoding="utf-8")
    assert "n_pde" in csv and "cumulative_cost_s" in csv
