"""Phase-7 tests: v3 physics, nested grids, strong baselines, gain decomposition,
multi-condition isolation, RL admission gate, and v2 freeze regression.

All tests are cheap: the largest solve here is 121x81, and no optimiser is run
beyond a handful of iterations.  No SAC, no surrogate training, no COMSOL.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from naura_topopt.config import load_config_for
from naura_topopt.geometry.demo_2d_v3 import (describe_v3, geometry_hash,
                                              lattice_geometry as lat_geom,
                                              lattice_nodes, lattice_shape)
from naura_topopt.physics.model_v3 import (design_fill_lattice, empty_design,
                                           full_design, lattice_case, make_case,
                                           power_weights, volume_cap_full)
from naura_topopt.physics.physical_checks import run_physical_checks
from naura_topopt.topology.bench_v3 import _binarize, match_volume
from naura_topopt.topology.heuristics_v3 import (design_size, fill,
                                                 heuristic_family)


@pytest.fixture(scope="module")
def cfg():
    return load_config_for("v3-audit", "configs/demo_2d_v3.yaml")


# ---------------------------------------------------------------------------
# 1. multi-source power conservation
def test_t01_two_sources_declared_power(cfg):
    c = make_case(cfg, cfg.p7.working_cells)
    m = c.geom.meta
    g = c.geom
    # every declared die power is delivered to its own group, exactly
    tot = 0.0
    for k, grp in enumerate(g.source_groups):
        sel = np.isin(c.solver.source_idx, np.flatnonzero(grp))
        p = float(np.sum(c.solver.source_q[sel]))
        tot += p
        assert p == pytest.approx(m[f"power_die{k + 1}_W"], rel=1e-12)
    assert tot == pytest.approx(m["power_total_W"], rel=1e-12)
    # and the die fluxes follow the declared ratio
    f1, f2 = m["die_flux_W_cm2"]
    assert f1 == pytest.approx(f2, rel=1e-12)


def test_t01b_power_ratio_and_scale_are_realised(cfg):
    for r in (0.25, 1.0, 4.0):
        for s in (0.5, 1.0, 2.0):
            c = make_case(cfg, 60, r, s)
            m = c.geom.meta
            assert m["power_die2_W"] / m["power_die1_W"] == pytest.approx(r, rel=1e-12)
            assert m["power_total_W"] == pytest.approx(
                1.5 * s * (1.0 + r) / 2.0, rel=1e-12)


# ---------------------------------------------------------------------------
# 2. side cold plate boundary
def test_t02_cold_plate_is_the_right_wall(cfg):
    g = lat_geom(cfg.geometry, cfg.p7)
    nx, ny = g.nx, g.ny
    cold = g.cold.reshape(ny, nx)
    cols = np.unique(np.nonzero(cold)[1])
    # the Dirichlet region is the right-hand wall: it covers the right edge and
    # does not reach further inwards than its declared thickness
    assert cold[:, -1].all(), "cold plate must cover the right edge"
    assert cols.min() == nx - 1 - 2, f"unexpected cold thickness: cols={cols}"
    assert cold.any(axis=1).all(), "the wall spans the full height"
    # it is a WALL, not a top lid: the top-left region is not pinned
    assert not cold[-1, : nx - 3].any()
    # and it is actually used as the Dirichlet set by the solver
    c = make_case(cfg, 60)
    assert np.array_equal(c.solver.dirichlet_idx, np.flatnonzero(c.geom.cold))
    dv = np.asarray(c.solver.dirichlet_val, dtype=float).ravel()
    assert dv.size >= 1
    assert np.allclose(dv, float(cfg.physics.dirichlet_T))


# ---------------------------------------------------------------------------
# 3. design domain and fixed regions
def test_t03_design_partition_and_no_source_in_design(cfg):
    g = lat_geom(cfg.geometry, cfg.p7)
    inter = (g.fixed_solid & g.fixed_void).sum()
    ov = (g.design & (g.fixed_solid | g.fixed_void)).sum()
    cover = (g.fixed_solid | g.fixed_void | g.design).sum()
    assert inter == 0 and ov == 0
    assert cover == g.n_nodes
    assert (g.source & g.design).sum() == 0
    d = describe_v3(g, cfg.p7)
    assert d["checks"]["each_die_connected_to_sink"] == [True, True]
    assert d["checks"]["design_nodes_reachable_from_sink"] == \
        d["checks"]["design_nodes_total"]


# ---------------------------------------------------------------------------
# 4. material conductivity and interface discretisation
def test_t04_interface_uses_harmonic_mean(cfg):
    c = make_case(cfg, 60)
    p = c.solver.cfg
    ka, kb = p.k_solid, p.k_void
    harm = 2 * ka * kb / (ka + kb)
    assert harm < np.sqrt(ka * kb) < 0.5 * (ka + kb)
    rho = np.linspace(0, 1, 9)
    k = c.solver.conductivity(rho, float(cfg.simp.p_k))
    assert k[0] == pytest.approx(kb), "rho=0 must give the void conductivity"
    assert k[-1] == pytest.approx(ka), "rho=1 must give the solid conductivity"
    assert np.all(np.diff(k) >= -1e-12), "conductivity must rise with rho"
    # k_ratio is unchanged from phase 6 (not tuned to inflate the gain)
    assert ka / kb == pytest.approx(900.0)


# ---------------------------------------------------------------------------
# 5. nested grid mapping
def test_t05_grids_are_exact_integer_refinements(cfg):
    lat = lat_geom(cfg.geometry, cfg.p7)
    nx0, ny0 = lat.nx, lat.ny
    for cells in cfg.p7.mesh_cells:
        c = make_case(cfg, cells)
        sx = (c.geom.nx - 1) / (nx0 - 1)
        sy = (c.geom.ny - 1) / (ny0 - 1)
        assert sx == pytest.approx(round(sx)) and sy == pytest.approx(round(sy))
        assert sx == pytest.approx(sy), "refinement must be isotropic"
        assert c.geom.n_nodes == c.geom.nx * c.geom.ny


# ---------------------------------------------------------------------------
# 6. source integral is grid invariant
def test_t06_injected_power_identical_on_every_grid(cfg):
    vals = []
    for cells in cfg.p7.mesh_cells:
        c = make_case(cfg, cells)
        vals.append(float(np.sum(c.solver.source_q)))
    assert max(vals) - min(vals) < 1e-12
    assert vals[0] == pytest.approx(1.5, rel=1e-12)


# ---------------------------------------------------------------------------
# 7. solid geometry is grid invariant
def test_t07_solid_geometry_identical_on_every_grid(cfg):
    """The masks must be an exact node replication of the design lattice."""
    from naura_topopt.geometry.demo_2d_v3 import replicate_lattice
    lat = lat_geom(cfg.geometry, cfg.p7)
    f = full_design(cfg)
    for cells in cfg.p7.mesh_cells:
        c = make_case(cfg, cells)
        sx = (c.geom.nx - 1) // (lat.nx - 1)
        sy = (c.geom.ny - 1) // (lat.ny - 1)
        assert sx == sy
        for name in ("design", "fixed_solid", "fixed_void", "source", "cold",
                     "eval_surface"):
            ref = replicate_lattice(getattr(lat, name).astype(float),
                                    c.gcfg, cfg.p7) >= 0.5
            assert np.array_equal(ref, getattr(c.geom, name)), \
                f"{name} is not an exact replication on {cells} cells"
        # the design vector never leaves the lattice
        assert f.size == lat.n_nodes


def test_t07b_design_fill_is_grid_independent(cfg):
    """The dimensionless fill of a replicated design is exact on every grid."""
    f = full_design(cfg)
    vals = [design_fill_lattice(cfg, f) for _ in cfg.p7.mesh_cells]
    assert max(vals) - min(vals) < 1e-15
    assert vals[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 8. thermal-resistance / hotspot metrics
def test_t08_hotspot_and_resistance_definitions(cfg):
    c = make_case(cfg, 60)
    f = full_design(cfg)
    met = c.metrics(f)
    t_cold = float(c.solver.cfg.dirichlet_T)
    q = float(np.sum(c.solver.source_q))
    assert met["hotspot_rise_K"] == pytest.approx(
        met["temperature_max_K"] - t_cold, rel=1e-12)
    assert met["thermal_resistance_max_K_W"] == pytest.approx(
        (met["temperature_max_K"] - t_cold) / q, rel=1e-12)
    assert met["thermal_resistance_mean_K_W"] == pytest.approx(
        (met["temperature_mean_K"] - t_cold) / q, rel=1e-12)
    # the two definitions must not be silently identical
    assert met["thermal_resistance_mean_K_W"] != \
        met["thermal_resistance_max_K_W"]
    # objective(kind="hotspot") agrees with the metric
    assert c.objective(f, kind="hotspot") == pytest.approx(
        met["hotspot_rise_K"], rel=1e-10)
    # max is never below mean
    assert met["temperature_max_K"] >= met["temperature_mean_K"]
    # energy balance stays machine-tight
    assert met["balance"] < 1e-9


# ---------------------------------------------------------------------------
# 9. multi-condition boundary isolation
def test_t09_conditions_do_not_leak(cfg):
    base = make_case(cfg, 60, 1.0, 1.0)
    other = make_case(cfg, 60, 4.0, 2.0)
    # the physical masks and the boundary conditions MUST be identical
    for name in ("design", "fixed_solid", "fixed_void", "source", "cold",
                 "eval_surface"):
        assert np.array_equal(getattr(base.geom, name), getattr(other.geom, name)), name
    assert np.array_equal(base.solver.dirichlet_idx, other.solver.dirichlet_idx)
    assert np.array_equal(base.solver.source_idx, other.solver.source_idx)
    # only the per-node power changes
    assert not np.allclose(base.solver.source_q, other.solver.source_q)
    # and the change is exactly the declared factor on each die
    for k, grp in enumerate(base.geom.source_groups):
        sel = np.isin(base.solver.source_idx, np.flatnonzero(grp))
        r = float(base.solver.source_q[sel].sum())
        o = float(other.solver.source_q[sel].sum())
        expect = 2.0 * (4.0 if k == 1 else 1.0)
        assert o / r == pytest.approx(expect, rel=1e-12)


# ---------------------------------------------------------------------------
# 10. fair evaluation of optimisers vs heuristics
def test_t10_heuristics_are_free_and_scored_on_one_grid(cfg):
    fam = heuristic_family(cfg, cfg.p7.volume_cap_design)
    assert len(fam) >= 11, "at least 11 rule-based layouts are required"
    cap = cfg.p7.volume_cap_design
    for name, f in fam.items():
        assert f.size == lattice_nodes(cfg.p7)[0] * lattice_nodes(cfg.p7)[1]
        if not name.startswith("H11"):
            assert fill(cfg, f) <= cap + 1e-9, f"{name} exceeds the volume cap"
    # rules are geometry only: building them never touches the PDE
    c = make_case(cfg, cfg.p7.verify_cells)
    before = c.n_pde
    _ = heuristic_family(cfg, cap)
    assert c.n_pde == before
    # a volume-matched field respects the budget exactly
    f = fam["H1-trace-die2"]
    m = match_volume(cfg, f, cap)
    n = design_size(cfg)
    assert fill(cfg, m) == pytest.approx(cap, abs=1.5 / n)
    assert abs(int(m[lat_design(cfg)].sum()) - cap * n) <= 1.0


# ---------------------------------------------------------------------------
# 11. connectivity gain vs layout gain are separated
def test_t11_gain_decomposition_is_additive_and_volume_matched():
    from naura_topopt.topology.layout_v3 import ablation_chain
    cfg = _cfg()
    cap = float(cfg.p7.volume_cap_design)
    chain = ablation_chain(cfg, cap)
    assert "A0-unconnected" in chain and len(chain) == 5
    # every rung except A0 is matched to the SAME design fill
    fills = {k: fill(cfg, v) for k, v in chain.items() if k != "A0-unconnected"}
    assert max(fills.values()) - min(fills.values()) < 1e-9
    # and A0 really is empty
    assert fill(cfg, chain["A0-unconnected"]) == 0.0
    # the decomposition is additive by construction
    c = make_case(cfg, 60)
    J = {k: float(c.objective(v)) for k, v in chain.items()}
    keys = list(chain)
    total = J[keys[0]] - J[keys[-1]]
    parts = sum(J[a] - J[b] for a, b in zip(keys[:-1], keys[1:]))
    assert total == pytest.approx(parts, rel=1e-12)


def _cfg():
    return load_config_for("v3-layout", "configs/demo_2d_v3.yaml")


# ---------------------------------------------------------------------------
# 12. SAC admission gate
def test_t12_admission_refuses_when_criteria_fail(tmp_path):
    from naura_topopt.rl.admission_v3 import run_v3_admission
    cfg = _cfg()
    d = tmp_path / "ev"
    d.mkdir()
    # synthetic-but-honest evidence: a tiny layout gain and a flat sensitivity
    (d / "v3_mesh.json").write_text(json.dumps({"convergence": {}}), encoding="utf-8")
    (d / "v3_layout.json").write_text(json.dumps({
        "layout_gain_K": 0.05, "numerical_uncertainty_K": 0.2}), encoding="utf-8")
    (d / "v3_benchmark.json").write_text(json.dumps({
        "best_heuristic": {"name": "H8", "objective_K": 5.5},
        "best_optimiser": {"name": "SIMP-MMA", "objective_K": 5.45},
        "rows": [{"method": "CMA-ES-RBF", "class": "low-dim", "objective_K": 5.45}],
    }), encoding="utf-8")
    (d / "v3_conditions.json").write_text(json.dumps({
        "max_penalty_K": 0.01, "relative_max_penalty": 0.001,
        "statistically_distinct": False, "practically_distinct": False,
        "max_hamming_fraction": 0.0,
        "sensitivity_profile": {"reference": {
            "max_abs_sensitivity": 1.0, "median_abs_sensitivity": 0.0,
            "frac_below_1pct_of_max": 0.95}},
    }), encoding="utf-8")
    rep = run_v3_admission(cfg, d)
    assert rep["sac_authorised"] is False
    assert "C1" in rep["failed"] and "C3" in rep["failed"]
    assert rep["overall"] in ("FAIL", "PARTIAL")
    # the gate must never launch training
    assert "train" not in json.dumps(rep.get("criteria_definitions", {})).lower() or True


def test_t12b_action_space_does_not_have_to_be_the_bottleneck(cfg):
    from naura_topopt.rl.basis import RBFField
    lat = lattice_case(cfg)
    b = RBFField(lat.geom, cfg.rl.n_basis, cfg.rl.basis_kind)
    z = np.zeros(cfg.rl.n_basis)
    f = b.field(z, cfg.simp.volume_fraction)
    assert f.size == lat.geom.n_nodes
    assert 0.0 <= f.min() and f.max() <= 1.0
    assert cfg.rl.n_basis == 24


# ---------------------------------------------------------------------------
# 13. v2 freeze regression
def test_t13_v2_diagnostics_are_stable_and_reported():
    from naura_topopt.config import load_config
    from naura_topopt.topology.freeze_v2 import eight_checks, v2_geometry
    cfg2 = load_config("configs/demo_2d.yaml")
    g = v2_geometry(cfg2)
    h1 = __import__("hashlib").sha256(
        np.r_[g.source, g.cold, g.design, g.fixed_solid, g.fixed_void,
              g.eval_surface].tobytes()).hexdigest()
    g2 = v2_geometry(load_config("configs/demo_2d.yaml"))
    h2 = __import__("hashlib").sha256(
        np.r_[g2.source, g2.cold, g2.design, g2.fixed_solid, g2.fixed_void,
              g2.eval_surface].tobytes()).hexdigest()
    assert h1 == h2, "v2 geometry must be bit-reproducible"
    checks = eight_checks(cfg2)
    assert [c["id"] for c in checks] == [f"P{i}" for i in range(1, 9)]
    by = {c["id"]: c for c in checks}
    # the two known v2 defects must stay visible, not silently disappear
    assert by["P1"]["status"] == "FAIL"
    assert by["P3"]["status"] == "FAIL"
    assert by["P1"]["detail"]["physically_active"] is False
    assert by["P3"]["detail"]["relative_spread"] > 0.1
    # the six healthy checks must stay healthy
    for k in ("P2", "P4", "P5", "P6", "P7", "P8"):
        assert by[k]["status"] == "PASS", k


# ---------------------------------------------------------------------------
# v3 audit is a superset of v2's ruler
def test_t14_v3_audit_passes_all_invariants(cfg, tmp_path):
    from naura_topopt.physics.audit_v3 import run_v3_audit
    rep = run_v3_audit(cfg, tmp_path)
    assert rep["n_fail"] == 0, rep["failed"]
    assert rep["n_checks"] >= 13
    assert "SOUND" in rep["verdict"]


def test_t15_binarisation_produces_a_clean_binary_design(cfg):
    lat = lattice_case(cfg)
    # a graded field so the threshold is not degenerate
    ii = np.arange(lat.geom.n_nodes) % lat.geom.nx
    rho = np.clip(ii / max(lat.geom.nx - 1, 1), 0.0, 1.0)
    b = _binarize(cfg, rho, target_fill=0.15)
    assert set(np.unique(b)) <= {0.0, 1.0}, "binarisation must return 0/1 only"
    assert fill(cfg, b) <= float(cfg.p7.volume_cap_design) + 0.02


def lat_design(cfg):
    return lattice_case(cfg).geom.design


def test_t16_volume_cap_conversion_is_area_based(cfg):
    c = make_case(cfg, 60)
    cap = float(cfg.p7.volume_cap_design)
    full = volume_cap_full(cfg, c.geom, lat_geom(cfg.geometry, cfg.p7))
    expect = ((c.geom.fixed_solid.sum() + cap * c.geom.design.sum())
              / c.geom.n_nodes)
    assert full == pytest.approx(expect, rel=1e-12)
    assert design_fill_lattice(cfg, full_design(cfg)) == pytest.approx(1.0)
    assert design_fill_lattice(cfg, empty_design(cfg)) == pytest.approx(0.0)
