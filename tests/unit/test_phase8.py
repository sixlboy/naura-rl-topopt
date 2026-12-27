"""Phase-8 tests: v4 geometry and Robin boundaries, condition-family separation,
cross-case evaluation, multi-case aggregation, paired-difference uncertainty and
the scale-free RL admission gate.

Everything here is cheap: the largest solve is 121x81, no optimiser runs for
more than a few iterations, and nothing trains.  No SAC, no surrogate, no
COMSOL, no large sweep.
"""
from __future__ import annotations

import numpy as np
import pytest

from naura_topopt.config import load_config_for
from naura_topopt.geometry.demo_2d_v4 import (describe_v4, geometry_hash,
                                              mirror_check, wall_groups)
from naura_topopt.physics import model_v4 as M
from naura_topopt.physics.cases_v4 import (check_families, condition_hash,
                                           family_table, freeze_manifest,
                                           get_condition, load_conditions,
                                           load_splits)
from naura_topopt.topology import heuristics_v4 as H
from naura_topopt.topology.robust_v4 import aggregate, agg_weights
from naura_topopt.topology.topo_diff_v4 import iou


@pytest.fixture(scope="module")
def cfg():
    return load_config_for("v4-audit", "configs/demo_2d_v4.yaml")


@pytest.fixture(scope="module")
def conds(cfg):
    return load_conditions(cfg)


@pytest.fixture(scope="module")
def sym(cfg, conds):
    return get_condition(cfg, "A6-uniform")


# --------------------------------------------------------------- geometry
def test_masks_partition_the_grid(cfg, sym):
    g = M.make_case(cfg, 60, sym).geom
    assert int((g.design & g.fixed_solid).sum()) == 0
    assert int((g.design & g.fixed_void).sum()) == 0
    assert int((g.fixed_solid & g.fixed_void).sum()) == 0
    assert int(g.design.sum() + g.fixed_solid.sum() + g.fixed_void.sum()) == g.n_nodes


def test_no_heat_source_inside_the_design_domain(cfg, sym):
    g = M.make_case(cfg, 60, sym).geom
    assert int((g.source & g.design).sum()) == 0
    assert int((g.source & g.fixed_void).sum()) == 0


def test_isolation_gaps_are_void(cfg, sym):
    d = describe_v4(M.make_case(cfg, 30, sym).geom, cfg.p8)
    assert d["checks"]["isolation_gaps_are_void"] is True


def test_lattice_masks_are_mirror_symmetric(cfg, sym):
    """The 31x21 lattice must be exactly symmetric; finer grids need not be."""
    m = mirror_check(M.lattice_case(cfg, sym).geom)
    for name in ("design", "fixed_solid", "source", "cold", "eval_surface"):
        assert m[name]["differing_nodes"] == 0, name


def test_replication_is_aligned_to_the_lattice(cfg, sym):
    """Every fine node maps to a lattice node: the solid set is copied, not
    re-derived, so the design fill is grid-invariant."""
    fills = []
    for cells in (30, 60):
        case = M.make_case(cfg, cells, sym)
        f = np.zeros_like(np.asarray(case.geom.design, dtype=float))
        f[np.asarray(case.geom.design, dtype=bool)] = 1.0
        fills.append(float(M.design_fill_lattice(cfg, case.to_lattice(f))))
    assert abs(fills[0] - fills[1]) < 1e-12


# -------------------------------------------------------------- boundaries
def test_power_integral_is_grid_invariant(cfg, conds):
    for cond in conds[:4]:
        got = []
        for cells in (30, 60):
            case = M.make_case(cfg, cells, cond)
            got.append(float(np.sum(case.solver.source_q)))
        assert abs(got[0] - cond.total_power_W) < 1e-12
        assert abs(got[1] - got[0]) < 1e-12


def test_robin_conductance_is_grid_invariant(cfg, sym):
    totals = []
    for cells in (30, 60, 120):
        case = M.make_case(cfg, cells, sym)
        g = sum(float(x["g_total"]) for x in case.solver.robin)
        totals.append(g)
        # sum(g) must equal the declared h*A exactly, on every grid
        assert abs(g - 2 * cfg.p8.sink_nominal_h * cfg.p8.wall_area_m2) < 1e-12
        for grp in case.solver.robin:
            assert abs(float(np.sum(grp["g"])) - float(grp["g_total"])) < 1e-15
    assert (max(totals) - min(totals)) / max(totals) < 1e-12


def test_no_dirichlet_pin_anywhere(cfg, conds):
    for cond in conds[:3]:
        case = M.make_case(cfg, 60, cond)
        assert int(np.asarray(case.solver.dirichlet_idx).size) == 0
        assert case.solver.cfg.convection_enabled is False


def test_switched_off_sink_has_no_boundary(cfg, conds):
    c = get_condition(cfg, "C1-left-only")
    case = M.make_case(cfg, 60, c)
    names = {x["name"] for x in case.solver.robin}
    assert names == {"cold_left"}
    c2 = get_condition(cfg, "C2-right-only")
    case2 = M.make_case(cfg, 60, c2)
    assert {x["name"] for x in case2.solver.robin} == {"cold_right"}


def test_wall_groups_sit_on_the_outer_faces(cfg, sym):
    case = M.make_case(cfg, 60, sym)
    g = case.geom
    idx = np.arange(g.n_nodes).reshape(g.ny, g.nx)
    for grp in case.solver.robin:
        n = set(np.asarray(grp["idx"], dtype=int).tolist())
        assert n <= set(idx[:, 0].tolist()) or n <= set(idx[:, -1].tolist())


# --------------------------------------------------------------- families
def test_family_separation(cfg, conds):
    ok = check_families(conds)
    assert ok["ok"] is True


def test_family_a_keeps_total_power(cfg, conds):
    a = [c for c in conds if c.family == "source_position"]
    assert len(a) >= 6
    ref = a[0].total_power_W
    for c in a:
        assert abs(c.total_power_W - ref) < 1e-12
        assert sum(c.sources_W) > 0


def test_family_b_keeps_the_shape(cfg, conds):
    b = [c for c in conds if c.family == "total_power"]
    assert len(b) >= 3
    ref = np.array(b[0].sources_W) / b[0].total_power_W
    for c in b:
        v = np.array(c.sources_W) / c.total_power_W
        assert np.allclose(v, ref, atol=1e-12)


def test_family_c_keeps_the_load_and_sweeps_the_sinks(cfg, conds):
    c_fam = [c for c in conds if c.family == "sink_switch"]
    assert len(c_fam) >= 3
    ref = np.array(c_fam[0].sources_W)
    sinks = {(c.sink_left_h, c.sink_right_h) for c in c_fam}
    for c in c_fam:
        assert np.allclose(np.array(c.sources_W), ref, atol=1e-12)
    assert len(sinks) >= 3, "sink conditions must actually differ"


def test_splits_are_disjoint_and_complete(cfg, conds):
    sp = load_splits(cfg, conds)
    ids = [i for v in sp.values() for i in v]
    assert len(ids) == len(set(ids)), "an id appears twice -> leakage"
    assert set(ids) == {c.id for c in conds}


def test_condition_hash_is_stable(cfg, conds):
    c = conds[0]
    assert condition_hash(cfg, c) == condition_hash(cfg, c)
    assert len(freeze_manifest(cfg, conds, load_splits(cfg, conds))["hash"]) == 16


def test_family_table_covers_every_condition(cfg, conds):
    rows = family_table(cfg, conds)
    assert len(rows) == len(conds)
    assert all(r["split"] != "unassigned" for r in rows)


# ------------------------------------------------------------------ physics
def test_energy_balance_closes_per_condition(cfg, conds):
    full = M.full_design(cfg, conds[0])
    for cond in (get_condition(cfg, "A6-uniform"),
                 get_condition(cfg, "B1-low"),
                 get_condition(cfg, "C1-left-only")):
        rec = M.make_case(cfg, 60, cond).evaluate(full, state="binary")
        assert rec["energy_balance_rel_error"] < 1e-8, cond.id
        assert rec["heat_out_total_W"] > 0
        assert rec["temperature_max_K"] > cfg.p8.T_coolant_K


def test_thermal_resistance_is_the_objective_over_q(cfg, sym):
    full = M.full_design(cfg, sym)
    rec = M.make_case(cfg, 60, sym).evaluate(full, state="binary")
    r_def = rec["hotspot_rise_K"] / rec["heat_in_W"]
    assert abs(r_def - rec["thermal_resistance_max_K_W"]) \
        / abs(r_def) < 1e-9


def test_objective_is_the_hotspot_rise(cfg, sym):
    full = M.full_design(cfg, sym)
    case = M.make_case(cfg, 60, sym)
    met = case.metrics(full)
    assert abs(met["hotspot_rise_K"] - case.objective(full)) < 1e-9


# -------------------------------------------------------------- aggregation
def test_aggregate_modes():
    v = {"a": 1.0, "b": 3.0}
    ref = {"a": 1.0, "b": 3.0}
    assert aggregate(v, "mean") == pytest.approx(2.0)
    assert aggregate(v, "max") == pytest.approx(3.0)
    assert aggregate(v, "norm_mean", ref) == pytest.approx(1.0)
    assert aggregate(v, "norm_max", ref) == pytest.approx(1.0)
    # a case that is cheap in absolute terms but bad relative to its own
    # optimum must drive norm_max, while max is driven by the absolute worst
    v2 = {"a": 1.2, "b": 3.0}
    ref2 = {"a": 1.0, "b": 3.0}
    assert aggregate(v2, "max") == pytest.approx(3.0)
    assert aggregate(v2, "norm_max", ref2) == pytest.approx(1.2)


def test_agg_weights_use_the_normalised_values():
    v = {"a": 1.2, "b": 3.0}
    ref = {"a": 1.0, "b": 3.0}
    w = agg_weights(v, "norm_max", ref)
    assert w["a"] == 1.0 and w["b"] == 0.0
    w_raw = agg_weights(v, "max")
    assert w_raw["b"] == 1.0 and w_raw["a"] == 0.0


def test_aggregate_requires_references_for_norm_modes():
    with pytest.raises(ValueError):
        aggregate({"a": 1.0}, "norm_mean")


# ------------------------------------------------------- topology difference
def test_iou_of_identical_layouts_is_one(cfg, sym):
    lat = M.lattice_case(cfg, sym)
    f = H.heuristic_family(cfg, sym, cfg.p8.volume_cap_design)["H5-stepped-dominant"]
    assert iou(f, f, lat.geom.design) == pytest.approx(1.0)


def test_iou_is_symmetric_and_bounded(cfg, sym):
    lat = M.lattice_case(cfg, sym)
    mask = lat.geom.design
    fam = H.heuristic_family(cfg, sym, cfg.p8.volume_cap_design)
    a = fam["H5-stepped-dominant"]
    b = fam["H2-dual-trace"]
    v = iou(a, b, mask)
    assert 0.0 <= v <= 1.0
    assert v == pytest.approx(iou(b, a, mask))


# -------------------------------------------------------------- heuristics
def test_heuristics_are_zero_pde_and_leave_protected_regions_alone(cfg, sym):
    lat = M.lattice_case(cfg, sym)
    fam = H.heuristic_family(cfg, sym, cfg.p8.volume_cap_design)
    assert len(fam) >= 5
    for name, f in fam.items():
        f = np.asarray(f, dtype=float)
        assert f[lat.geom.fixed_void].sum() == 0, name
        assert f[lat.geom.fixed_solid].min() == 1, name
        assert set(np.unique(f)).issubset({0.0, 1.0}), name


def test_heuristic_fill_respects_the_cap(cfg, sym):
    cap = float(cfg.p8.volume_cap_design)
    fam = H.heuristic_family(cfg, sym, cap)
    for name, f in fam.items():
        if name == H.REFERENCE:
            continue
        lat = M.lattice_case(cfg, sym)
        fill = float(np.asarray(f, dtype=float)[lat.geom.design].mean())
        assert fill <= cap + 1e-9, (name, fill)


# ------------------------------------------------------------ robust search
def test_robust_search_never_worsens_the_aggregate(cfg, conds):
    from naura_topopt.topology.robust_v4 import multi_case_search
    sub = [get_condition(cfg, i) for i in ("A6-uniform", "C1-left-only")]
    start = H.heuristic_family(cfg, sub[0], cfg.p8.volume_cap_design)[
        "H5-stepped-dominant"]
    r = multi_case_search(cfg, sub, start, mode="mean", n_iter=3, per_iter=1)
    hist = r["history"]
    vals = [h["aggregate"] for h in hist]
    assert all(b <= a + 1e-9 for a, b in zip(vals, vals[1:]))
    assert r["aggregate"] == pytest.approx(min(vals))


def test_robust_search_keeps_the_cap_and_the_protected_regions(cfg, conds):
    from naura_topopt.topology.robust_v4 import multi_case_search
    sub = [get_condition(cfg, i) for i in ("A6-uniform", "A1-left")]
    start = H.heuristic_family(cfg, sub[0], cfg.p8.volume_cap_design)[
        "H5-stepped-dominant"]
    r = multi_case_search(cfg, sub, start, mode="max", n_iter=3, per_iter=1)
    lat = M.lattice_case(cfg, sub[0])
    f = np.asarray(r["design"], dtype=float)
    assert f[lat.geom.fixed_void].sum() == 0
    assert f[lat.geom.fixed_solid].min() == 1
    fill = float(f[lat.geom.design].mean())
    assert fill <= float(cfg.p8.volume_cap_design) + 1e-9


def test_constrained_mode_rejects_candidates_over_the_limit(cfg, conds):
    from naura_topopt.topology.robust_v4 import multi_case_search
    sub = [get_condition(cfg, i) for i in ("A6-uniform", "C1-left-only")]
    start = H.heuristic_family(cfg, sub[0], cfg.p8.volume_cap_design)[
        "H5-stepped-dominant"]
    # an impossibly tight limit must freeze the design: nothing may be accepted
    r = multi_case_search(cfg, sub, start, mode="mean", n_iter=3, per_iter=1,
                          limit=1e-6)
    assert all(h["accepted"] == 0 for h in r["history"][1:])
    assert np.array_equal(np.asarray(r["design"], dtype=float),
                          np.asarray(start, dtype=float))


# -------------------------------------------------------------- admission
def test_admission_criteria_are_scale_free():
    """No criterion may be decided by an absolute temperature."""
    from naura_topopt.rl.admission_v4 import CRITERIA
    allowed = ("ratio", "fraction", "mixed", "seconds")
    for k, c in CRITERIA.items():
        assert c["unit"] in allowed, k
        # the decision quantity is never a kelvin threshold: it is a quotient,
        # a fraction or a time
        assert ("/" in c["rule"] or "fraction" in c["rule"]
                or "seconds" in c["rule"]), k
    # the retired absolute rule is recorded next to the new one, not deleted,
    # so the revision is auditable rather than silent
    assert "old_rule" in CRITERIA["C2"]
    assert "old_rule" in CRITERIA["C4"]
    assert "5 K" in CRITERIA["C2"]["old_rule"]


def test_admission_does_not_authorise_training():
    """The gate is a gate: whatever it decides, it must never set sac=True."""
    import inspect

    from naura_topopt.rl import admission_v4
    src = inspect.getsource(admission_v4.run_v4_admission)
    assert "sac_authorised\": False" in src or "sac = False" in src
    assert "train_rl" not in src and "SAC(" not in src


# --------------------------------------------------------------- geometry hash
def test_geometry_hash_changes_with_the_condition(cfg, conds):
    a = M.make_case(cfg, 60, get_condition(cfg, "A1-left")).geom
    b = M.make_case(cfg, 60, get_condition(cfg, "A2-right")).geom
    assert geometry_hash(a, cfg.p8) != geometry_hash(b, cfg.p8)
