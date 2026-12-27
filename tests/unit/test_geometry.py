import numpy as np
from naura_topopt.geometry.demo_2d import build_geometry


def test_masks(cfg):
    g = build_geometry(cfg.geometry)
    assert g.n_nodes == cfg.geometry.nx * cfg.geometry.ny
    assert g.n_design > 0
    assert not np.any(g.design & g.fixed_void)
    assert g.eval_surface.sum() > 0
    assert g.source.sum() > 0


def test_design_map_roundtrip(small_cfg):
    g = build_geometry(small_cfg.geometry)
    x = np.linspace(0.2, 0.8, g.n_design)
    field = g.design_to_field(x)
    assert np.allclose(g.field_to_design(field), x)
    assert np.all(field[g.fixed_solid] == 1.0)
    assert np.all(field[g.fixed_void] == 0.0)
