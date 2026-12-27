from pathlib import Path

import numpy as np
import pytest

from naura_topopt.official3d import fixed_electrodes as fe
from naura_topopt.official3d.voxel import VoxelGrid
from naura_topopt.official_rl.actions import HierarchicalActionSpace


@pytest.mark.parametrize("edit_cells", (1, 2))
def test_fixed_edit_lattice_uses_whole_blocks_in_both_directions(edit_cells):
    root = Path(__file__).resolve().parents[2]
    mask = np.load(root / "data/feasible_library/v6best_start/mask.npy")
    start = fe.install_fixed_electrode(VoxelGrid(mask, fe.H_DESIGN_M, fe.CANONICAL_ORIGIN_M))
    space = HierarchicalActionSpace(action_mode="v9", edit_voxel_cells=edit_cells,
                                    allow_topology_change=True, bridge_thresh=400)
    action = np.zeros(12)
    action[0], action[3] = 0.8, -1.0
    trial, record = space.act(start, action)
    assert record.status == "OK"
    assert record.action_params["edit_voxel_cells"] == edit_cells
    assert record.action_params["volume_cap_design_cells"] == 8
    assert trial.n_cells == start.n_cells == 296400
    assert trial.mask[start.meta["fixed"]].all()
    for changed in (trial.mask & ~start.mask, start.mask & ~trial.mask):
        shape = tuple(length for axis in start.shape for length in (axis // edit_cells, edit_cells))
        per_block = changed.reshape(shape).sum(axis=(1, 3, 5))
        assert changed.sum() == 8
        assert np.all((per_block == 0) | (per_block == edit_cells ** 3))


def test_study_edit_scale_cannot_silently_fall_back():
    with pytest.raises(ValueError, match="edit_voxel_cells"):
        HierarchicalActionSpace(action_mode="v9", edit_voxel_cells=4)
