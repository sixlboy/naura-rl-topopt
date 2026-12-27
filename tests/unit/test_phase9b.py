"""Phase-9b tests: the four audit questions, pinned so they cannot silently rot.

A4  units      -- q_joule is W per cell, q_volumetric is W/m^3, and the thermal
                  solvers refuse the wrong one.  Includes the *integrated*
                  conservation test that catches the historical "one extra h^3"
                  bug.
B   volume     -- the four volume layers agree to their stated tolerances, and
                  the exported STL is watertight with a positive signature volume.
C   radiation  -- view-factor reciprocity, a convex body escaping almost freely,
                  and the far-field cutoff being inert when it exceeds the box.
P1  feasibility-- the resistance identity, its convergence, the meander bound,
                  and the critical length's eta dependence.

Everything here runs in a few seconds.  No training, no COMSOL, and no 0.1 mm
full-billet physics solve.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from naura_topopt.official3d import audit
from naura_topopt.official3d import electric as el
from naura_topopt.official3d import feasibility as fe
from naura_topopt.official3d import materials
from naura_topopt.official3d import thermal as th
from naura_topopt.official3d import voxel as V
from naura_topopt.official3d.electric import W_PER_CELL, W_PER_M3
from naura_topopt.official3d.export3d import export_stl
from naura_topopt.official3d.radiation import RadiationModel
from naura_topopt.official3d.spec import default_spec


def _billet(h=0.5e-3):
    s = default_spec()
    return V.solid_cylinder(h, s.diameter_m, s.height_m,
                            s.envelope_diameter_m, s.electrode_radius_m)


def _triangles(path):
    tri, _ = audit.read_binary_stl(path)
    return tri


def _signed_volume(tri) -> float:
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


# ---------------------------------------------------------------------------
# A4 -- the unit contract
# ---------------------------------------------------------------------------
def test_joule_unit_audit_passes_every_check():
    s = default_spec()
    d = audit.joule_unit_audit(_billet(), s, voltage=1.0, T_K=300.0)
    assert d["all_pass"] is True
    assert len(d["checks"]) == 6
    assert all(c["status"] == "PASS" for c in d["checks"])


def test_per_cell_energy_integral_is_the_total_power():
    """sum(q_joule) is a power; multiplying it by h^3 must therefore break it.

    This is the exact arithmetic that used to slip through: q_cell -> *h^3
    gives a number that is still "a power" but is 1/h^3 of the answer (8e9 at
    0.5 mm).
    """
    s = default_spec()
    g = _billet()
    es = el.solve_electric(g, 100.0, T=np.full(g.shape, 300.0))
    q_cell = es.q_per_cell()
    q_vol = es.q_volumetric(g)

    assert es.q_unit == W_PER_CELL
    assert q_cell.sum() == pytest.approx(es.power_W, rel=1e-12)
    assert (q_vol * g.h ** 3).sum() == pytest.approx(es.power_W, rel=1e-12)
    # the wrong integral is off by exactly 1/h^3
    wrong = float((q_vol * 1.0).sum())
    assert wrong / es.power_W == pytest.approx(1.0 / g.h ** 3, rel=1e-9)
    # and the pointwise conversion is exact, not approximately exact
    assert np.array_equal(q_vol, q_cell / g.h ** 3)


def test_joule_integral_helper_matches_the_solution_power():
    s = default_spec()
    g = _billet()
    es = el.solve_electric(g, 37.0, T=np.full(g.shape, 300.0))
    assert es.joule_integral_W(g) == pytest.approx(es.power_W, rel=1e-12)


def test_thermal_solver_refuses_per_cell_input():
    s = default_spec()
    g = _billet()
    # 0.1 V on the solid billet is ~240 W, i.e. a case that has a steady state
    es = el.solve_electric(g, 0.1, T=np.full(g.shape, 300.0))
    rad = RadiationModel(g, n_rays=8)
    with pytest.raises(ValueError, match="q_unit"):
        th.solve_steady(g, es.q_per_cell(), rad, q_unit=W_PER_CELL)
    sol = th.solve_steady(g, es.q_volumetric(g), rad, q_unit=W_PER_M3)
    assert sol.status == "OK"
    assert sol.q_in_W == pytest.approx(es.power_W, rel=1e-10)


def test_transient_solver_refuses_per_cell_input_too():
    s = default_spec()
    g = _billet()
    es = el.solve_electric(g, 0.1, T=np.full(g.shape, 300.0))
    rad = RadiationModel(g, n_rays=8)
    with pytest.raises(ValueError, match="q_unit"):
        th.solve_transient(g, es.q_per_cell(), rad, dt=1e-3, max_steps=2,
                           q_unit=W_PER_CELL)


# ---------------------------------------------------------------------------
# B -- volume consistency
# ---------------------------------------------------------------------------
def test_volume_ledger_layers_are_within_their_stated_bands():
    s = default_spec()
    d = audit.volume_ledger(s, _billet(s.design_resolution_m), _billet())
    rows = {r["name"]: r for r in d["rows"]}
    assert d["reference_volume_m3"] == pytest.approx(s.volume_m3, rel=1e-12)

    design = next(r for k, r in rows.items() if "design" in k)
    solve = next(r for k, r in rows.items() if "solve" in k)
    # the design lattice may only *overshoot* the analytic cylinder, and by a
    # fraction of a percent
    assert 0.0 < design["relative_to_reference"] < 0.01
    # the solve lattice is coarser, so it overshoots more -- but bounded
    assert design["relative_to_reference"] < solve["relative_to_reference"] < 0.05
    # both voxel volumes are integer cell counts, so they must be exact
    assert design["volume_m3"] == pytest.approx(
        round(design["volume_m3"] / s.design_resolution_m ** 3)
        * s.design_resolution_m ** 3, rel=1e-12)


def test_exported_stl_is_watertight_and_has_the_voxel_volume(tmp_path):
    s = default_spec()
    g = _billet(s.solve_resolution_m)
    stl = export_stl(g, tmp_path / "billet.stl", name="billet")
    d = audit.stl_solid_volume(stl.path)
    assert d["n_triangles"] == stl.n_triangles
    assert d["watertight"] is True
    assert d["edges_not_shared_by_2"] == 0
    # orientation: an outward-facing surface gives a POSITIVE signature volume
    assert d["volume_m3"] > 0
    assert d["volume_m3"] == pytest.approx(g.volume, rel=1e-9)


def test_stl_flipped_winding_gives_a_negative_volume(tmp_path):
    """Guard the orientation bug that made the exported volume negative."""
    s = default_spec()
    g = _billet(s.solve_resolution_m)
    stl = export_stl(g, tmp_path / "flip.stl", name="flip")
    tri = _triangles(stl.path)
    assert _signed_volume(tri) == pytest.approx(g.volume, rel=1e-9)
    flipped = _signed_volume(tri[:, ::-1, :])
    assert flipped == pytest.approx(-g.volume, rel=1e-9)


def test_a_missing_stl_face_breaks_watertightness(tmp_path):
    """The signature volume is only meaningful for a closed surface."""
    s = default_spec()
    g = _billet(s.solve_resolution_m)
    stl = export_stl(g, tmp_path / "holed.stl", name="holed")
    tri = _triangles(stl.path)
    holed = tri[:-1]                       # drop one triangle
    key = np.round(holed.reshape(-1, 3), 9)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    f = inv.reshape(-1, 3)
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert (counts != 2).sum() > 0


# ---------------------------------------------------------------------------
# C -- radiation bookkeeping
# ---------------------------------------------------------------------------
def test_view_factors_are_reciprocal():
    g = _billet(1.0e-3)
    rad = RadiationModel(g, n_rays=32)
    err = audit.reciprocity_error(g, rad.vf)
    assert err["relative"] < 1e-12
    assert err["row_sum_error"] < 1e-12


def test_a_convex_body_mostly_sees_free_space():
    """A cylinder is convex: its surface should almost all escape directly.

    The residual self-view is the staircase's concave corners, and it is a
    property of the discretisation, not of the solid.
    """
    s = default_spec()
    for h in (1.0e-3, 0.5e-3):
        e = audit.escape_efficiency(s, h, n_rays=48)
        # the subcell area estimator can be a fraction of a percent high, so
        # the ratio is allowed to touch 1.01 -- it may not be 1.1
        assert 0.97 < e["escape_efficiency"] < 1.01
        assert 0.0 <= e["self_view_mean"] < 0.05
    # at 1 mm the 2-cell near field is 2 mm, which covers the whole part, so the
    # staircase corners are invisible; at 0.5 mm they appear
    assert audit.escape_efficiency(s, 1.0e-3, n_rays=48)["self_view_mean"] == 0.0
    assert audit.escape_efficiency(s, 0.5e-3, n_rays=48)["self_view_mean"] > 0.0


def test_isothermal_convex_body_loses_only_the_staircase_share():
    """Net band-1 power must undershoot the analytic convex value, slightly."""
    g = _billet(1.0e-3)
    d = audit.isothermal_escape_error(g, n_rays=32, T_K=2000.0)
    assert abs(d["relative_error"]) < 0.02
    assert 0.0 <= d["occlusion_loss_fraction"] < 0.05


def test_far_field_cutoff_is_inert_when_it_exceeds_the_domain():
    s = default_spec()
    d = audit.check_truncation(s, h=1.0e-3, far_field_list=(200.0,),
                               T_K=2000.0, n_rays=16)
    row = next(r for r in d["rows"] if r["case"].startswith("cylinder"))
    # 200 cells at 1 mm is 200 mm, far larger than a 15 mm part: no cut at all
    assert abs(row["relative_error"]) < 1e-9
    assert row["n_facets"] > 0


# ---------------------------------------------------------------------------
# P1 -- feasibility arithmetic
# ---------------------------------------------------------------------------
def test_resistance_identity_converges_from_below():
    """For a uniform prism R = rho L / A = rho L^2 / V.

    The finite-volume value is *slightly* lower because the discrete length is
    the centre-to-centre distance, (N-1)h instead of Nh; the error is O(h/L) and
    must shrink as the grid is refined.
    """
    s = default_spec()
    ratios = []
    for h in (1.0e-3, 0.5e-3, 0.25e-3):
        g = V.solid_cylinder(h, s.diameter_m, s.height_m,
                             s.envelope_diameter_m, s.diameter_m / 2)
        es = el.solve_electric(g, 1.0, T=np.full(g.shape, 300.0))
        ratios.append(es.resistance_Ohm / (materials.rho_e(300.0)
                                           * s.height_m ** 2 / g.volume))
    assert all(0.90 < r <= 1.0 + 1e-9 for r in ratios)
    assert ratios[0] < ratios[1] < ratios[2]


def test_a_meander_never_exceeds_its_ideal_formula():
    """rho L^2 / V is an upper bound for any folding of the same volume."""
    g = fe.boustrophedon(0.5e-3, 6.0e-3, 3.0e-3, 15e-3, 0.5e-3, 1.0e-3,
                         envelope="box")
    L = float(g.meta["path_length_m"])
    assert L == pytest.approx(g.volume / 0.5e-3 ** 2, rel=0.05)
    R_an = materials.rho_e(300.0) * L ** 2 / g.volume
    es = el.solve_electric(g, 1.0, T=np.full(g.shape, 300.0))
    assert 0.5 < es.resistance_Ohm / R_an <= 1.0 + 1e-6


def test_the_meander_is_a_single_series_path():
    """Two terminals only: no parallel shunt may exist inside the trace."""
    g = fe.boustrophedon(0.5e-3, 6.0e-3, 3.0e-3, 15e-3, 0.5e-3, 1.0e-3,
                         envelope="box")
    es = el.solve_electric(g, 1.0, T=np.full(g.shape, 300.0))
    assert g.component_sizes().size == 1
    assert es.n_floating_cells == 0
    assert es.current_A > 0


def test_critical_length_is_longer_when_less_heat_escapes():
    s = default_spec()
    l1 = fe.critical_length(s, eta=1.0)["L_min_m"]
    l3 = fe.critical_length(s, eta=0.3)["L_min_m"]
    assert l3 > l1
    # P_el ~ L^-2 and P_rad ~ eta * L^0.5  =>  L_min ~ eta^-0.4
    assert l3 / l1 == pytest.approx((0.3 / 1.0) ** -0.4, rel=0.02)


def test_critical_length_sits_on_the_energy_balance():
    s = default_spec()
    c = fe.critical_length(s, eta=1.0)
    assert c["P_over_capacity"] == pytest.approx(1.0, rel=1e-6)
    assert 4.0 < c["wire_side_voxels"] < 12.0


def test_wire_state_equilibrium_closes_the_balance():
    """At L_min the 0-D balance must sit exactly on the limit temperature."""
    s = default_spec()
    c = fe.critical_length(s, eta=0.9)
    st = fe.wire_state(s, c["L_min_m"], eta=0.9, fold=1.0)
    assert st["T_equilibrium_K"] == pytest.approx(s.T_limit_K, rel=1e-3)
    assert st["P_over_capacity"] == pytest.approx(1.0, rel=1e-2)
    # a shorter path carries more power than it can radiate
    hot = fe.wire_state(s, 0.8 * c["L_min_m"], eta=0.9, fold=1.0)
    assert hot["P_over_capacity"] > 1.0
    assert hot["feasible_by_energy_balance"] is False


def test_fold_factor_lowers_resistance_and_raises_power():
    s = default_spec()
    ideal = fe.wire_state(s, 1.178, eta=0.9, fold=1.0)
    real = fe.wire_state(s, 1.178, eta=0.9, fold=0.889)
    assert real["R_Ohm"] < ideal["R_Ohm"]
    assert real["P_at_100V_W"] > ideal["P_at_100V_W"]


def test_an_envelope_that_cannot_hold_a_gap_is_reported_as_unpackable():
    s = default_spec()
    # below ~0.15 mm the pitch falls under one design voxel: the gap between
    # two passes no longer exists on the 0.1 mm lattice
    pk = fe.max_path_in_envelope(s, "cylinder", w=0.1e-3)
    assert pk["packable"] is False
    assert pk["gap_voxels"] < 1.0
    ok = fe.max_path_in_envelope(s, "cylinder", w=0.5e-3)
    assert ok["packable"] is True
    assert ok["gap_voxels"] >= 1.0


def test_the_feasibility_window_is_a_band_not_a_monotone_win():
    """Thicker wire: lower R, more power, hotter.  Thinner: cooler but weaker.

    Both ends exist, which is why "just make the wire fatter/thinner" is not a
    design rule and why the 300 W result cannot be read as "geometry is useless".
    """
    s = default_spec()
    temps = []
    for w in (0.3e-3, 0.4e-3, 0.6e-3):
        pk = fe.max_path_in_envelope(s, "box", w=w)
        if not pk["packable"]:
            continue
        st = fe.wire_state(s, pk["path_length_m"], eta=0.9, fold=0.889)
        temps.append((w, st["T_equilibrium_K"]))
    assert len(temps) >= 2
    temps.sort()
    assert all(b[1] > a[1] for a, b in zip(temps, temps[1:]))
