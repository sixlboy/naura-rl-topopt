import numpy as np
from naura_topopt.geometry.demo_2d import build_geometry
from naura_topopt.export.geometry import binary_structure, export_geometry


def test_binary_structure(cfg, tmp_path):
    g = build_geometry(cfg.geometry)
    rho = np.where(g.design, 0.8, 0.1)
    b, q = binary_structure(rho, 0.5, 1)
    assert b.sum() > 0
    assert q.n_components >= 1


def test_export_stl(cfg, tmp_path):
    g = build_geometry(cfg.geometry)
    rho = np.where(g.design, 0.9, 0.05)
    out = tmp_path / "ex"
    rep = export_geometry(rho, g, out, 0.5, 1)
    assert (out / "structure_demo_2d_extruded.stl").exists()
    assert "BLOCKED_CAD_EXPORT" in rep["step_status"]
    assert (out / "density_field.npz").exists()
