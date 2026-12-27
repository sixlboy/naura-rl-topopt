"""Regression tests for the independent 3-D feasibility benchmark.

These cover two real bugs found while building it:
  1. the serpentine grid stopped one half-wire short of the upper electrode;
  2. electrode pads marked every pass on the end face, creating 13 parallel
     contacts and halving the measured resistance.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from naura_topopt.official3d import electric as EL
from naura_topopt.official3d import feasibility as FE
from naura_topopt.official3d import multires3d as MR
from naura_topopt.official3d.spec import default_spec
from naura_topopt.official3d.multires3d import design_grid


def _series_path():
    spec = default_spec()
    target = int(design_grid(spec).n_cells)
    g = FE.boustrophedon(spec.design_resolution_m, 8e-3, 8e-3,
                         spec.height_m, 0.2e-3, 0.4e-3, envelope="box",
                         envelope_diameter=8e-3)
    gp, rep = g.match_cell_count(target, freeze=g.meta["fixed"])
    return spec, gp, rep


def _pad_blobs(grid) -> tuple[int, int]:
    fx = np.asarray(grid.meta["fixed"], bool)
    out = []
    for z in (0, grid.shape[2] - 1):
        pad = grid.mask[:, :, z] & fx[:, :, z]
        assert pad.any(), "electrode contact layer must not be empty"
        _, n = ndimage.label(pad, structure=np.ones((3, 3), bool))
        out.append(int(n))
    return out[0], out[1]


def test_series_path_reaches_both_electrodes_without_parallel_contact():
    _, grid, rep = _series_path()
    assert rep["exact"] is True
    assert rep["n_components"] == 1
    assert _pad_blobs(grid) == (1, 1)
    # The pad must sit on the *actual* path endpoint.  A swapped ogrid axis
    # once moved it to (cy, cx), which still looked like one contact blob but
    # was no longer the end of the series trace.
    fixed = np.asarray(grid.meta["fixed"], bool)
    (sx, sy), (ex, ey) = grid.meta["electrode_endpoints_xy_cells"]
    assert fixed[sx, sy, 0]
    assert fixed[ex, ey, grid.shape[2] - 1]


def test_series_path_resistance_is_in_the_theory_band():
    spec, grid, _ = _series_path()
    es = EL.solve_electric(grid, spec.voltage_V)
    assert es.resistance_Ohm > 1.0, "series path must beat the billet by >1e4x"
    # The face-wise Joule assembly is exactly conservative up to floating
    # point accumulation.  For a 296400-cell path the accumulated sum of
    # positive face powers gives O(n_active * eps) relative rounding error;
    # keep a scale-aware bound here instead of silently relaxing a fixed
    # tolerance, while the current identity remains strictly checked.
    power_tol = 1e-12 * max(es.n_active, 1)
    assert es.power_imbalance < power_tol, (
        f"power imbalance {es.power_imbalance:.3e} exceeds "
        f"O(n*eps) bound {power_tol:.3e}")
    assert es.current_imbalance < 1e-10
    assert es.n_floating_cells == 0


def test_series_path_topology_survives_0p2mm_but_not_0p5mm():
    spec, grid, _ = _series_path()
    coarse2, g2 = MR.coarsen_guard(grid, 2, spec=spec)
    assert g2["phantom_edges"] == 0
    assert g2["topology_preserved"] is True
    assert EL.solve_electric(coarse2, spec.voltage_V).resistance_Ohm > 1.0
    _, g5 = MR.coarsen_guard(grid, 5, spec=spec)
    assert g5["topology_preserved"] is False


def test_pbrs_ramp_and_interval_versions_are_distinct():
    from naura_topopt.official_rl.pbrs import PotentialConfig
    interval = PotentialConfig(logR_low=-4.5, logR_high=-2.0).with_version()
    ramp = PotentialConfig(mode="ramp", logR_low=-4.5,
                           logR_high=0.96).with_version()
    assert interval.mode == "interval"
    assert ramp.mode == "ramp"
    assert interval.reward_version != ramp.reward_version
    with pytest.raises(ValueError):
        PotentialConfig(mode="nonsense").with_version()
