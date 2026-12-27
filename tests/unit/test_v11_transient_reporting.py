from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from naura_topopt.official3d import high_fidelity as hf
from naura_topopt.official3d.radiation import RadiationModel
from naura_topopt.official3d.spec import default_spec
from naura_topopt.official3d.voxel import VoxelGrid


def small_conductor():
    mask = np.ones((2, 2, 3), dtype=bool)
    fixed = np.zeros_like(mask)
    fixed[:, :, [0, -1]] = True
    return VoxelGrid(mask, 0.1e-3, meta={"fixed": fixed})


def test_fractional_last_step_and_restart_keep_checkpoint_time_and_energy():
    grid = small_conductor()
    rad = RadiationModel(grid, n_rays=4, area_model="raw")
    args = (grid, default_spec(), 0.001, rad)
    full = hf.solve_coupled_transient(*args, dt=0.002, t_end=0.007, record_every=4)
    first = hf.solve_coupled_transient(*args, dt=0.002, t_end=0.004, record_every=4)
    resumed = hf.solve_coupled_transient(
        *args, dt=0.002, t_start=first["t_end_s"], t_end=0.007,
        T_init=first["T"][grid.mask], history_init=first["history"],
        peak_init=(first["temperature_peak_over_time_K"], first["t_at_peak_s"]),
        record_every=4,
    )
    assert full["steps"] == 4
    assert full["t_end_s"] == full["history"]["t"][-1] == 0.007
    assert resumed["history"]["t"] == pytest.approx([0.002, 0.004, 0.006, 0.007])
    np.testing.assert_allclose(resumed["T"], full["T"], atol=1e-8, rtol=0)
    assert full["dU_dt_W"] > 0
    assert full["energy_residual_with_storage"] < 1e-3


def test_peak_is_kept_when_unsampled_and_in_resumed_segment(monkeypatch):
    grid = small_conductor()
    rad = RadiationModel(grid, n_rays=4, area_model="raw")
    corrections = iter([5.0, 10.0, -7.0, -2.0, -1.0])
    monkeypatch.setattr(hf, "cg", lambda matrix, rhs, **kwargs:
                        (np.full_like(rhs, next(corrections)), 0))
    args = (grid, default_spec(), 0.001, rad)
    first = hf.solve_coupled_transient(*args, dt=0.01, t_end=0.03,
                                       record_every=4, inner_max=1, linear_solver="cg")
    assert first["history"]["T_max"] == [305.0, 308.0]
    assert first["temperature_peak_over_time_K"] == 315.0
    assert first["t_at_peak_s"] == 0.02
    continued = hf.solve_coupled_transient(
        *args, dt=0.01, t_start=0.03, t_end=0.05, T_init=first["T"][grid.mask],
        history_init=first["history"], peak_init=(315.0, 0.02),
        record_every=4, inner_max=1, linear_solver="cg",
    )
    assert continued["temperature_peak_over_time_K"] == 315.0
    assert continued["t_at_peak_s"] == 0.02


def test_later_cool_run_cannot_hide_an_earlier_limit_violation(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts" / "build_v11_final_report.py"
    assess = runpy.run_path(str(script))["assess_transients"]
    paths = []
    for name, h, end, peak in (("coarse", 0.0002, 20, 3500),
                               ("early", 0.0001, 2, 3273.15),
                               ("later", 0.0001, 7, 3140)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"candidate": "v9_sac_s2", "fine_transient": {
            "solve_h_m": h, "final_t_s": end, "peak_T_K": peak, "t_at_peak_s": 0.76,
        }}), encoding="utf-8")
        paths.append(path)
    result = assess(paths, 0.0001, 3273.15)
    assert result["longest"]["source"] == "later.json"
    assert result["peak_evidence"]["source"] == "early.json"
    assert result["status"] == "FAIL_IN_CURRENT_MODEL"


def test_legacy_resume_uses_snapshot_time_and_keeps_sampled_provenance(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[2] / "scripts" / "v11_engineering.py"
    driver = runpy.run_path(str(script))
    grid = small_conductor()
    monkeypatch.setattr(driver["FE"], "install_fixed_electrode", lambda g: g)
    monkeypatch.setattr(driver["MR"], "coarsen_guard", lambda g, *args, **kwargs: (g, None))
    spec = driver["official_problem_spec"]()
    rad = RadiationModel(grid, n_rays=4, area_model="raw")
    first = hf.solve_coupled_transient(grid, spec, 0.001, rad, dt=0.002, t_end=0.006)
    snapshot = tmp_path / "T.npy"
    np.save(snapshot, first["T"])
    history = tmp_path / "history.json"
    history.write_text(json.dumps({k: v[:-1] for k, v in first["history"].items()}))
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"candidate": "v9_sac_s2", "fine_transient": {
        "solve_h_m": grid.h, "dt_s": 0.002, "n_steps": 3,
        "final_t_s": 0.006, "final_T_max_K": first["T_max_K"],
        "peak_T_K": first["temperature_peak_over_time_K"], "t_at_peak_s": first["t_at_peak_s"],
    }}))
    solve = hf.solve_coupled_transient

    def tiny_solve(grid, spec, voltage, rad, **kwargs):
        return solve(grid, spec, 0.001, rad, **kwargs)

    monkeypatch.setattr(hf, "solve_coupled_transient", tiny_solve)
    new_T, new_history = tmp_path / "new.npy", tmp_path / "new.json"
    result = driver["fine_mesh_transient"](
        grid, spec, dt=0.002, t_end=0.008, resume_T_path=snapshot,
        resume_history_path=history, resume_summary_path=summary,
        save_T_path=new_T, save_history_path=new_history,
    )
    assert result["t_start_s"] == 0.006
    assert result["final_t_s"] == 0.008
    assert result["n_steps"] == 4
    assert result["peak_basis"] == "SAMPLED_LEGACY_PREFIX"
    state = json.loads(new_history.read_text())
    assert state["history"]["t"] == [0.002, 0.004, 0.008]
    np.save(new_T, np.load(new_T) + 1)
    with pytest.raises(ValueError, match="digest"):
        driver["fine_mesh_transient"](grid, spec, t_end=0.01, resume_T_path=new_T,
                                       resume_history_path=new_history)
