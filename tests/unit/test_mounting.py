"""The mounting gauge takes the full voxel size and fixed axis into account."""
import numpy as np
import pytest

from naura_topopt.official3d.mounting import round_bore_check, round_bore_design_mask
from naura_topopt.official3d.voxel import VoxelGrid


def test_corners_gauge_the_bore_with_radial_allowance():
    g = VoxelGrid(np.ones((2, 2, 3), dtype=bool), 1e-3, (-1e-3, -1e-3, 0))
    result = round_bore_check(g, 2.8, 0.0)
    assert result["required_bore_mm"] == pytest.approx(2 * np.sqrt(2))
    assert result["outside_cells"] == 12
    assert round_bore_check(g, 2.9, 0.0)["fits_geometrically"]
    assert not round_bore_check(g, 2.9, 0.1)["fits_geometrically"]


def test_axis_and_envelope_are_explicit():
    g = VoxelGrid(np.ones((1, 1, 1), dtype=bool), 1e-3, (0, 0, 0))
    assert not round_bore_check(g, 1.5, 0)["fits_geometrically"]
    assert round_bore_check(g, 1.5, 0, (0.0005, 0.0005))["fits_geometrically"]
    with pytest.raises(ValueError):
        round_bore_design_mask(g.shape, g.h, g.origin, 1.5, 0.8)
