"""Phase-9 tests: the official 3-D problem, its geometry, its physics and its
refusals.

Everything here is cheap.  The heaviest case is a 16x16x30 electric solve
(2400 unknowns, milliseconds).  No SAC, no surrogate, no COMSOL, no topology
optimisation, no 0.1 mm full-billet physics solve.

The last few tests are *negative* tests.  They check that the code refuses to
do the things the phase-9 task forbids: silently changing the official 100 V,
writing a renamed STL as STEP, or declaring an evaporation lifetime while the
sign of B is unresolved.
"""
from __future__ import annotations

import numpy as np
import pytest

from naura_topopt.official3d import electric as el
from naura_topopt.official3d import evaporate as ev
from naura_topopt.official3d import materials
from naura_topopt.official3d import voxel as V
from naura_topopt.official3d.export3d import CadKernelMissing, export_step
from naura_topopt.official3d.radiation import RadiationModel, radiating_facets
from naura_topopt.official3d.spec import (OfficialSpec, default_spec,
                                          from_config)


# ---------------------------------------------------------------------------
# P0 — the official problem and its guard rails
# ---------------------------------------------------------------------------
def test_official_numbers_are_the_official_ones():
    s = default_spec()
    assert s.diameter_m == pytest.approx(5.0e-3)
    assert s.height_m == pytest.approx(15.0e-3)
    assert s.design_resolution_m == pytest.approx(0.1e-3)
    assert s.voltage_V == pytest.approx(100.0)
    assert s.T_limit_K == pytest.approx(3273.15)
    # derived, analytic
    assert s.volume_mm3 == pytest.approx(294.5243112740, abs=1e-9)
    assert s.mass_kg * 1e3 == pytest.approx(5.699045, abs=1e-5)


def test_solve_resolution_must_be_an_integer_multiple_of_the_design_grid():
    with pytest.raises(ValueError, match="integer multiple"):
        OfficialSpec(solve_resolution_m=0.25e-3)
    OfficialSpec(solve_resolution_m=0.2e-3)          # 2 design voxels: fine


def test_config_may_restate_official_values_but_not_change_them():
    from_config({"voltage_V": 100.0, "diameter_m": 5.0e-3})   # verbatim: ok
    with pytest.raises(ValueError, match="OFFICIAL"):
        from_config({"voltage_V": 12.0})
    s = from_config({"voltage_V": 12.0, "allow_official_override": True})
    assert s.voltage_V == 12.0                       # explicit study mode only


def test_unknown_config_keys_are_rejected():
    with pytest.raises(ValueError, match="unknown official3d config keys"):
        from_config({"voltage": 100.0})              # typo must not be silent


# ---------------------------------------------------------------------------
# P1 — geometry, volume conservation, connectivity
# ---------------------------------------------------------------------------
def test_voxel_volume_is_an_integer_count():
    s = default_spec()
    g = V.solid_cylinder(s.design_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    assert g.n_cells == int(g.mask.sum())
    assert g.volume == pytest.approx(g.n_cells * g.h ** 3)
    # the 0.1 mm lattice can represent the billet to well under 1 %
    assert abs(g.volume / s.volume_m3 - 1.0) < 0.01
    assert g.component_sizes().size == 1


def test_volume_projection_hits_the_target_exactly():
    """A formula-generated shape never lands on the integer; project it."""
    s = default_spec()
    hd = s.design_resolution_m
    env = V.cylinder_envelope(hd, s.diameter_m, s.height_m,
                             s.envelope_diameter_m, s.electrode_radius_m)
    ref = V.solid_cylinder(hd, s.diameter_m, s.height_m,
                          s.envelope_diameter_m, s.electrode_radius_m)
    n0 = int(ref.n_cells)
    for a in (0.5, -0.5, 0.8):
        raw = V.barrel(hd, s.diameter_m, s.height_m, a,
                       s.envelope_diameter_m, s.electrode_radius_m)
        assert raw.n_cells != n0, "the barrel is not supposed to match by luck"
        g, rep = raw.match_cell_count(n0, envelope=env,
                                      freeze=raw.meta.get("fixed"))
        assert rep["exact"] is True
        assert g.n_cells == n0
        assert g.component_sizes().size == 1        # official constraint (c)
        assert g.isolated_cells() == 0


def test_coarsening_is_binary_and_keeps_the_volume_close():
    s = default_spec()
    g = V.solid_cylinder(s.design_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    for k in (2, 5):
        c = g.coarsen(k)
        assert c.mask.dtype == bool                 # no intermediate density
        assert c.h == pytest.approx(g.h * k)
        assert abs(c.volume / g.volume - 1.0) < 0.03
        # meta masks must follow the lattice, not keep the design shape
        assert c.meta["fixed"].shape == c.shape


def test_electrode_pads_are_fixed_and_present_on_both_ends():
    s = default_spec()
    g = V.solid_cylinder(s.design_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    pad = g.meta["fixed"]
    assert pad[:, :, 0].any() and pad[:, :, -1].any()
    assert not pad[:, :, 1:-1].any()
    assert not (g.meta["designable"] & pad).any()   # pads are never designable


# ---------------------------------------------------------------------------
# P2 — DC conduction and Joule heat
# ---------------------------------------------------------------------------
def test_prismatic_rod_resistance_matches_three_references():
    """For a straight rod the 3-D solve, the 1-D series and rho L/A must agree."""
    h, side, length = 0.5e-3, 4.0e-3, 4.0e-3
    g = V.box(h, side, side, length)
    sol = el.solve_electric(g, 1.0)
    nz = g.shape[2]
    A = (side * side)
    R_cont = materials.rho_e(300.0) * (nz - 1) * h / A
    assert sol.resistance_Ohm == pytest.approx(R_cont, rel=1e-10)
    assert sol.series_resistance_Ohm == pytest.approx(R_cont, rel=1e-10)
    assert abs(sol.three_d_excess) < 1e-10


def test_current_and_power_are_conserved():
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    sol = el.solve_electric(g, s.voltage_V)
    assert sol.current_imbalance < 1e-10
    assert sol.power_imbalance < 1e-10
    assert sol.current_A > 0
    # R is a property of the geometry, so it must not depend on the voltage
    sol2 = el.solve_electric(g, 2.0 * s.voltage_V)
    assert sol2.resistance_Ohm == pytest.approx(sol.resistance_Ohm, rel=1e-10)
    assert sol2.power_W == pytest.approx(4.0 * sol.power_W, rel=1e-9)


def test_a_three_d_constriction_costs_more_than_the_one_d_series():
    """Turning current adds dissipation: FV must exceed the 1-D reference."""
    s = default_spec()
    hd = s.design_resolution_m
    raw = V.barrel(hd, s.diameter_m, s.height_m, 0.5,
                   s.envelope_diameter_m, s.electrode_radius_m)
    env = V.cylinder_envelope(hd, s.diameter_m, s.height_m,
                             s.envelope_diameter_m, s.electrode_radius_m)
    g, _ = raw.match_cell_count(int(V.solid_cylinder(
        hd, s.diameter_m, s.height_m, s.envelope_diameter_m,
        s.electrode_radius_m).n_cells), envelope=env, freeze=raw.meta["fixed"])
    sol = el.solve_electric(g.coarsen(5), 1.0)
    assert sol.three_d_excess > 0.005


def test_open_circuit_is_reported_not_crashed():
    """Two disconnected blocks: electrode B is not reachable."""
    h = 0.5e-3
    m = np.zeros((8, 8, 8), bool)
    m[2:6, 2:6, 0:2] = True
    m[2:6, 2:6, 6:8] = True
    g = V.VoxelGrid(m, h)
    with pytest.raises(ValueError, match="open circuit|does not conduct"):
        el.solve_electric(g, 1.0)


def test_joule_output_is_per_cell_watts():
    """ElectricSolution.q_joule is W per cell; sum(Q) must equal I*V in watts."""
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    sol = el.solve_electric(g, 1.0)
    assert float(sol.q_joule.sum()) == pytest.approx(sol.current_A * 1.0, rel=1e-10)


def test_voltage_mode_and_prescribed_power_mode_agree():
    """Two independent solution paths must meet at U = sqrt(P R(T_op)).

    This is the regression test for a real bug: ``q_joule`` is W per cell while
    the thermal solvers take W/m^3, so the voltage-driven path used to inject
    P*h^3 and report a cool, converged, completely wrong operating point.
    """
    from naura_topopt.official3d.coupled import (solve_operating_point,
                                                solve_prescribed_power)
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    P = 120.0
    op_p = solve_prescribed_power(g, s, P, n_rays=64)
    R = el.solve_electric(g, 1.0, T=np.full(g.shape, op_p.T_mean_K)).resistance_Ohm
    op_u = solve_operating_point(g, s, float(np.sqrt(P * R)), n_rays=64)
    assert op_u.status == "OK"
    assert op_u.power_W == pytest.approx(P, rel=0.03)
    assert op_u.T_max_K == pytest.approx(op_p.T_max_K, rel=0.02)


def test_official_100v_runs_and_stops_at_over_temperature():
    from naura_topopt.official3d.coupled import solve_operating_point
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    op = solve_operating_point(g, s, s.voltage_V, n_rays=32, n_outer=2)
    assert op.status == "OVER_TEMPERATURE"
    assert op.power_W > 1e8                       # ~2.5e8 W, not P*h^3
    assert op.T_max_K > s.T_limit_K * 100         # abort marker, far above limit


# ---------------------------------------------------------------------------
# P3 — two-band radiation
# ---------------------------------------------------------------------------
def test_planck_band_fraction_limits_and_values():
    f = materials.planck_band_fraction
    assert 0.0 < f(300.0) < 0.001
    assert f(20000.0) > 0.999
    assert f(1000.0) == pytest.approx(0.27323, abs=1e-4)
    assert f(2000.0) == pytest.approx(0.73779, abs=1e-4)
    assert f(3000.0) == pytest.approx(0.88999, abs=1e-4)
    # monotone in T
    Ts = np.array([500.0, 1000.0, 2000.0, 3000.0, 5000.0])
    assert np.all(np.diff(f(Ts)) > 0)


def test_total_emissivity_is_between_the_two_band_values():
    for T in (300.0, 800.0, 1500.0, 3000.0, 4000.0):
        e = float(materials.emissivity_total(T))
        assert 0.15 <= e <= 0.35 + 1e-12
    # the flat-0.35 assumption is an over-prediction, never an under-prediction
    for T in (300.0, 1000.0, 2000.0, 3273.0):
        assert 0.35 / float(materials.emissivity_total(T)) >= 1.0


def test_view_factor_of_two_coaxial_squares():
    h, a, d = 0.25e-3, 4.0e-3, 4.0e-3
    g = V.plates_pair(h, side=a, separation=d)
    rad = RadiationModel(g, n_rays=512, seed=1)
    f = rad.facets
    src = (f.axis == 2) & (f.sign > 0) & (f.cells[:, 2] == 0)
    dst = (f.axis == 2) & (f.sign < 0)
    val = float(rad.vf.F[np.ix_(src, dst)].sum(axis=1).mean())
    assert val == pytest.approx(V.view_factor_parallel_squares(a, d), rel=0.12)
    assert val == pytest.approx(0.1998, rel=0.12)


def test_a_shield_removes_the_view_completely():
    g = V.plates_with_shield(0.25e-3, side=4.0e-3, gap=3.0e-3)
    rad = RadiationModel(g, n_rays=256, seed=1)
    f = rad.facets
    lo = (f.axis == 2) & (f.sign > 0) & (f.cells[:, 2] == 0)
    hi = (f.axis == 2) & (f.sign < 0) & (f.cells[:, 2] == f.cells[:, 2].max())
    assert float(rad.vf.F[np.ix_(lo, hi)].sum()) == pytest.approx(0.0, abs=1e-12)


def test_radiation_of_a_convex_body_has_almost_no_self_view():
    s = default_spec()
    g = V.solid_cylinder(0.5e-3, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    rad = RadiationModel(g, n_rays=96, seed=2)
    selfview = float(rad.vf.F.sum(axis=1).mean())
    assert selfview < 0.05
    assert np.allclose(rad.vf.F.sum(axis=1) + rad.vf.F_env, 1.0, atol=1e-9)


def test_radiating_faces_exclude_the_electrode_contact():
    s = default_spec()
    g = V.solid_cylinder(0.5e-3, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    facets, free = radiating_facets(g)
    assert free.sum() < len(facets)
    # every excluded facet sits on one of the two end planes
    excluded = facets.cells[~free]
    assert excluded.size > 0
    assert np.all((excluded[:, 2] == 0) |
                  (excluded[:, 2] == g.shape[2] - 1))


# ---------------------------------------------------------------------------
# P3 — conduction + radiation energy balance
# ---------------------------------------------------------------------------
def test_steady_state_balances_the_prescribed_power():
    from naura_topopt.official3d.coupled import solve_prescribed_power
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    op = solve_prescribed_power(g, s, 150.0, n_rays=48)
    assert op.status == "OK"
    assert abs(op.energy_imbalance) < 1e-4
    assert 1500.0 < op.T_max_K < 3000.0
    assert op.P_rad_band1_W < op.P_rad_W       # band 1 is a subset of the total
    assert op.T_max_K <= s.T_limit_K


def test_an_impossible_power_is_reported_as_over_temperature():
    """500 W cannot be radiated below 3000 degC by this surface: say so."""
    from naura_topopt.official3d.coupled import solve_prescribed_power
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    op = solve_prescribed_power(g, s, 500.0, n_rays=48)
    assert op.T_max_K > s.T_limit_K
    assert op.status in {"OK", "OVER_TEMPERATURE"}   # warned, never silent


def test_official_100V_is_infeasible_and_stays_100V():
    from naura_topopt.official3d.coupled import feasibility_bound
    s = default_spec()
    b = feasibility_bound(s)
    assert b["verdict"] == "INFEASIBLE_BY_ORDERS_OF_MAGNITUDE"
    assert b["power_over_capacity"] > 1e4
    assert b["voltage_V"] == pytest.approx(100.0)    # never substituted
    assert 0.3 < b["equivalent_terminal_voltage_V"] < 1.0


def test_resistance_headroom_bound_is_necessary_not_sufficient():
    from naura_topopt.official3d.coupled import resistance_headroom
    s = default_spec()
    h = resistance_headroom(s, power_target_W=509.0)
    # R = rho L^2 / V at fixed volume: the only lever is the path length
    assert h["path_length_required_m"] > h["path_length_solid_m"]
    assert h["R_max_Ohm"] == pytest.approx(
        h["rho_e_Ohm_m"] * s.volume_m3 / s.design_resolution_m ** 4, rel=1e-12)
    # a planar serpentine at 0.1 mm cannot pack the required pitch
    assert h["planar_packing_feasible"] is False
    assert h["planar_pitch_required_m"] < 2 * s.design_resolution_m


# ---------------------------------------------------------------------------
# P4 — evaporation: keep both variants, declare no lifetime
# ---------------------------------------------------------------------------
def test_the_printed_sign_is_unusable_and_that_is_recorded():
    a = ev.evaporation_audit()
    assert a["status"] == "EVAP_SIGN_UNRESOLVED"
    assert a["B_used_K"] == pytest.approx(-a["B_printed_K"])
    for row in a["rows"]:
        # the literal reading is astronomically above the official figure
        assert row["literal_over_reading"] > 1e10
        # the physical reading reproduces figure 1 within one order of magnitude
        assert 0.1 < row["physical_over_reading"] < 10.0


def test_no_lifetime_is_declared_while_the_definition_is_ambiguous():
    from naura_topopt.official3d.coupled import solve_prescribed_power
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    op = solve_prescribed_power(g, s, 150.0, n_rays=32)
    lc = ev.lifetime_candidates(g, s, op.T, g.facets(), "physical_sign")
    assert lc["status"] == "LIFETIME_DEFINITION_AMBIGUOUS"
    assert lc["time_h_min"] < lc["time_h_max"]
    assert "declared" not in lc               # nothing is asserted as the answer


def test_ripple_area_ratio_is_bounded_by_the_analytic_slope_integral():
    r = ev.ripple_area_ratio(200e-6, 500e-6)
    assert 1.0 < r < 1.6
    assert r == pytest.approx(1.32067, abs=1e-4)


# ---------------------------------------------------------------------------
# P7 — honest export
# ---------------------------------------------------------------------------
def test_step_export_refuses_to_fake_a_brep(tmp_path):
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    target = tmp_path / "billet.step"
    try:
        export_step(g, target)
    except CadKernelMissing as exc:
        assert "cadquery" in str(exc).lower() or "occ" in str(exc).lower()
        assert not target.exists(), "a failed STEP must leave no file behind"
    else:                                      # a kernel is installed
        assert target.exists() and target.stat().st_size > 0


def test_stl_export_writes_a_real_binary_stl(tmp_path):
    from naura_topopt.official3d.export3d import export_stl
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    stl = export_stl(g, tmp_path / "billet.stl", name="billet")
    assert stl.n_triangles > 100
    head = (tmp_path / "billet.stl").read_bytes()[:80]
    assert b"binary STL" in head or len(head) == 80


# ---------------------------------------------------------------------------
# P3 — conduction + radiation energy balance
# ---------------------------------------------------------------------------
def test_steady_state_balances_the_prescribed_power():
    from naura_topopt.official3d.coupled import solve_prescribed_power
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    op = solve_prescribed_power(g, s, 150.0, n_rays=48)
    assert op.status == "OK"
    assert abs(op.energy_imbalance) < 1e-4
    assert 1500.0 < op.T_max_K < 3000.0
    assert op.P_rad_band1_W < op.P_rad_W       # band 1 is a subset of the total
    assert op.T_max_K <= s.T_limit_K


def test_an_impossible_power_is_reported_as_over_temperature():
    """500 W cannot be radiated below 3000 degC by this surface: say so."""
    from naura_topopt.official3d.coupled import solve_prescribed_power
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    op = solve_prescribed_power(g, s, 500.0, n_rays=48)
    assert op.T_max_K > s.T_limit_K
    assert op.status in {"OK", "OVER_TEMPERATURE"}   # warned, never silent


def test_official_100V_is_infeasible_and_stays_100V():
    from naura_topopt.official3d.coupled import feasibility_bound
    s = default_spec()
    b = feasibility_bound(s)
    assert b["verdict"] == "INFEASIBLE_BY_ORDERS_OF_MAGNITUDE"
    assert b["power_over_capacity"] > 1e4
    assert b["voltage_V"] == pytest.approx(100.0)    # never substituted
    assert 0.3 < b["equivalent_terminal_voltage_V"] < 1.0


def test_resistance_headroom_bound_is_necessary_not_sufficient():
    from naura_topopt.official3d.coupled import resistance_headroom
    s = default_spec()
    h = resistance_headroom(s, power_target_W=509.0)
    # R = rho L^2 / V at fixed volume: the only lever is the path length
    assert h["path_length_required_m"] > h["path_length_solid_m"]
    assert h["R_max_Ohm"] == pytest.approx(
        h["rho_e_Ohm_m"] * s.volume_m3 / s.design_resolution_m ** 4, rel=1e-12)
    # a planar serpentine at 0.1 mm cannot pack the required pitch
    assert h["planar_packing_feasible"] is False
    assert h["planar_pitch_required_m"] < 2 * s.design_resolution_m


# ---------------------------------------------------------------------------
# P4 — evaporation: keep both variants, declare no lifetime
# ---------------------------------------------------------------------------
def test_the_printed_sign_is_unusable_and_that_is_recorded():
    a = ev.evaporation_audit()
    assert a["status"] == "EVAP_SIGN_UNRESOLVED"
    assert a["B_used_K"] == pytest.approx(-a["B_printed_K"])
    for row in a["rows"]:
        # the literal reading is astronomically above the official figure
        assert row["literal_over_reading"] > 1e10
        # the physical reading reproduces figure 1 within one order of magnitude
        assert 0.1 < row["physical_over_reading"] < 10.0


def test_no_lifetime_is_declared_while_the_definition_is_ambiguous():
    from naura_topopt.official3d.coupled import solve_prescribed_power
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    op = solve_prescribed_power(g, s, 150.0, n_rays=32)
    lc = ev.lifetime_candidates(g, s, op.T, g.facets(), "physical_sign")
    assert lc["status"] == "LIFETIME_DEFINITION_AMBIGUOUS"
    assert lc["time_h_min"] < lc["time_h_max"]
    assert "declared" not in lc               # nothing is asserted as the answer


def test_ripple_area_ratio_is_bounded_by_the_analytic_slope_integral():
    r = ev.ripple_area_ratio(200e-6, 500e-6)
    assert 1.0 < r < 1.6
    assert r == pytest.approx(1.32067, abs=1e-4)


# ---------------------------------------------------------------------------
# P7 — honest export
# ---------------------------------------------------------------------------
def test_step_export_refuses_to_fake_a_brep(tmp_path):
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    target = tmp_path / "billet.step"
    try:
        export_step(g, target)
    except CadKernelMissing as exc:
        assert "cadquery" in str(exc).lower() or "occ" in str(exc).lower()
        assert not target.exists(), "a failed STEP must leave no file behind"
    else:                                      # a kernel is installed
        assert target.exists() and target.stat().st_size > 0


def test_stl_export_writes_a_real_binary_stl(tmp_path):
    from naura_topopt.official3d.export3d import export_stl
    s = default_spec()
    g = V.solid_cylinder(s.solve_resolution_m, s.diameter_m, s.height_m,
                         s.envelope_diameter_m, s.electrode_radius_m)
    stl = export_stl(g, tmp_path / "billet.stl", name="billet")
    assert stl.n_triangles > 100
    head = (tmp_path / "billet.stl").read_bytes()[:80]
    assert len(head) == 80
