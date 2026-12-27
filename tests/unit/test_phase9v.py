"""Phase-9v tests: the visualisation module's honesty contract, pinned.

What is worth testing here is not "does matplotlib draw something" -- it is
"can this module produce a picture that claims more than the data supports".
Every test below guards one of those claims:

R  renderer    -- the voxel surface is watertight and its signature volume is
                  bit-for-bit the cell volume.  If this breaks, the colour table
                  paints interior faces as if they were surface.
S  slicing     -- a cut plane picks the middle of a tied run, not plane 0 (the
                  clamp face), so a field panel shows the structure.
M  morph       -- every interpolated frame stays connected and the two ends are
                  exactly A and B; the sequence is labelled a DEMO.
H  history     -- no history file -> BLOCKED_NO_REAL_HISTORY and *no video*; a
                  malformed file -> BLOCKED_INVALID_HISTORY; a valid one ->
                  frames + mp4 + csv + manifest, with no interpolation.
P  placeholder -- a missing field becomes a labelled placeholder, never a field.
C  cli         -- every new flag parses and lands on the argument namespace.
W  web page    -- review.html references only relative paths that exist.

Runtime is a few seconds: h = 1.0 mm fixtures, 4-6 frames, no 0.1 mm solves and
no training.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from naura_topopt.official3d import voxel as V
from naura_topopt.official3d.spec import default_spec
from naura_topopt.visualization import constraint_status as CS
from naura_topopt.visualization import field_views as FV
from naura_topopt.visualization import history as H
from naura_topopt.visualization import morph as MP
from naura_topopt.visualization import phase9v as V9
from naura_topopt.visualization import phase9v_audit as A
from naura_topopt.visualization import render_3d as R


def _billet(h=1.0e-3):
    s = default_spec()
    return V.solid_cylinder(h, s.diameter_m, s.height_m,
                            s.envelope_diameter_m, s.electrode_radius_m)


def _blob(h=1.0e-3):
    """Two overlapping boxes: a shape with a real surface, cheap to render."""
    m = np.zeros((8, 8, 12), bool)
    m[1:7, 1:7, 1:6] = True
    m[2:6, 2:6, 5:10] = True
    return V.VoxelGrid(m, h)


# ---------------------------------------------------------------------------
# R -- the renderer's two invariants
# ---------------------------------------------------------------------------
def test_the_voxel_surface_is_watertight():
    g = _billet()
    s = R.surface(g.mask, g.h, g.origin)
    ok, bad = R.watertight(s)
    assert ok is True
    assert bad == 0


def test_the_signature_volume_equals_the_cell_volume():
    for g in (_billet(), _blob()):
        s = R.surface(g.mask, g.h, g.origin)
        assert R.signature_volume(s) == pytest.approx(g.n_cells * g.h ** 3,
                                                      rel=0, abs=1e-18)


def test_a_single_voxel_has_six_faces_and_a_flipped_face_loses_watertightness():
    m = np.zeros((3, 3, 3), bool)
    m[1, 1, 1] = True
    s = R.surface(m, 1.0e-3)
    assert s.n_faces == 6
    assert R.watertight(s) == (True, 0)

    broken = R.Surface(quads=s.quads[:-1], normals=s.normals[:-1],
                       cells=s.cells[:-1])
    ok, bad = R.watertight(broken)
    assert ok is False               # a face went missing, so 4 edges are free
    assert bad != 0


def test_surface_area_of_one_voxel_is_its_six_faces():
    m = np.zeros((3, 3, 3), bool)
    m[1, 1, 1] = True
    s = R.surface(m, 2.0e-3)
    assert s.area_m2 == pytest.approx(6 * (2.0e-3) ** 2, rel=1e-12)


def test_draw_solid_converts_metres_to_millimetres(monkeypatch):
    """The historical bug: metres handed to an axis measured in millimetres."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    g = _blob()
    R.setup_axes(ax, g.shape, g.h, g.origin)
    R.draw_solid(ax, g.mask, g.h, g.origin)
    # the data limits must span the object in mm, not its metre size
    x0, x1 = ax.get_xlim()
    assert (x1 - x0) > 1.0            # ~8 mm wide, not 0.008
    plt.close(fig)


# ---------------------------------------------------------------------------
# S -- the cut plane
# ---------------------------------------------------------------------------
def test_a_tied_slice_run_returns_the_middle_plane():
    m = np.zeros((6, 10, 6), bool)
    m[:, 2:7, :] = True                 # five tied planes: 2..6
    j = FV.pick_slice(m, axis=1)
    assert j == 4                       # the middle, not the clamp face


def test_the_slice_is_the_plane_with_the_most_material():
    m = np.zeros((6, 10, 6), bool)
    m[:, 7, :] = True
    m[:, 3, 0:2] = True
    assert FV.pick_slice(m, axis=1) == 7


# ---------------------------------------------------------------------------
# M -- the morph is a demo, and says so
# ---------------------------------------------------------------------------
def _pair(h=1.0e-3):
    a = _blob(h)
    b = a.mask.copy()
    b[2:6, 2:6, 8:10] = False           # a chunk removed
    b[0:2, 0:2, 0:2] = True             # and a chunk added
    return a, V.VoxelGrid(b, h)


def test_every_morph_frame_is_a_single_connected_body():
    a, b = _pair()
    seq = MP.occupancy_sequence(a.mask, b.mask, a.h, n_frames=6)
    assert len(seq) == 6
    for f in seq:
        m = f["mask"]
        assert m.any()
        # 6-neighbourhood connectivity, the same rule the solver assumes
        lab = _n_components(m)
        assert lab == 1, f"frame t={f['t']} broke into {lab} pieces"


def _n_components(mask) -> int:
    seen = np.zeros(mask.shape, bool)
    n = 0
    for start in map(tuple, np.argwhere(mask)):
        if seen[start]:
            continue
        n += 1
        stack = [start]
        seen[start] = True
        while stack:
            i, j, k = stack.pop()
            for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                               (0, 0, 1), (0, 0, -1)):
                p = (i + di, j + dj, k + dk)
                if (0 <= p[0] < mask.shape[0] and 0 <= p[1] < mask.shape[1]
                        and 0 <= p[2] < mask.shape[2]
                        and mask[p] and not seen[p]):
                    seen[p] = True
                    stack.append(p)
    return n


def test_the_morph_endpoints_are_exactly_the_two_structures():
    a, b = _pair()
    seq = MP.occupancy_sequence(a.mask, b.mask, a.h, n_frames=5)
    assert np.array_equal(seq[0]["mask"], a.mask)
    assert np.array_equal(seq[-1]["mask"], b.mask)


def test_the_morph_manifest_declares_itself_a_demo(tmp_path):
    man = V9.run_morph(root=tmp_path, n_frames=5, fps=2, verbose=False)
    on_disk = json.loads((tmp_path / "phase9v" / "morph_manifest.json")
                         .read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(man, default=str))
    assert man["label"] == V9.LABEL_MORPH
    assert man["is_true_optimization_trajectory"] is False
    assert "NOT TRUE OPTIMIZATION TRAJECTORY" in man["label"]
    assert man["n_frames"] == 5
    assert len(man["frames"]) == 5
    assert man["temperature_variant"] == "NOT_AVAILABLE"   # no invented field
    assert man["outputs"]["gif"]["status"] == "OK"


def test_morph_writes_every_declared_artefact(tmp_path):
    V9.run_morph(root=tmp_path, n_frames=5, fps=2, verbose=False)
    base = tmp_path / "phase9v"
    frames = sorted((base / "morph_frames").glob("*.png"))
    assert [f.name for f in frames] == [f"frame_{i:04d}.png" for i in range(5)]
    assert (base / "morph.gif").stat().st_size > 0
    man = json.loads((base / "morph_manifest.json").read_text(encoding="utf-8"))
    for i, f in enumerate(man["frames"]):
        assert f["index"] == i
        assert (base / "morph_frames" / f"frame_{i:04d}.png").exists()


# ---------------------------------------------------------------------------
# H -- history: blocked, invalid, and real
# ---------------------------------------------------------------------------
def _history_fixture(tmp: Path, *, mask_a="a.npy", status="OK"):
    """A schema-valid history.  It is a *fixture* and says so in provenance."""
    a, b = _pair()
    np.save(tmp / "a.npy", a.mask)
    np.save(tmp / "b.npy", b.mask)
    return {
        "schema": V9.HISTORY_SCHEMA,
        "provenance": {"optimiser": "TEST FIXTURE (pytest)",
                       "run_id": "not-a-real-run"},
        "h_mm": 1.0,
        "steps": [
            {"step": 0, "accepted": 0, "name": "init", "mask_npy": mask_a,
             "volume_mm3": float(a.n_cells * a.h ** 3 * 1e9),
             "R_Ohm": 5e-5, "P_W": 2.0e5, "T_max_K": None,
             "status": "OVER_TEMPERATURE"},
            {"step": 4, "accepted": 2, "name": "iter_4", "mask_npy": "b.npy",
             "volume_mm3": float(b.n_cells * b.h ** 3 * 1e9),
             "R_Ohm": 6e-5, "P_W": 1.7e5, "T_max_K": 3400.0, "status": status},
        ],
    }


def test_no_history_file_is_blocked_and_produces_no_video(tmp_path):
    st = V9.run_history(root=tmp_path)
    assert st["status"] == "BLOCKED_NO_REAL_HISTORY"
    assert st["generated_frames"] == 0
    assert st["artefacts"] == {"mp4": None, "gif": None, "metrics_csv": None}
    base = tmp_path / "phase9v"
    assert (base / "history_status.json").exists()
    assert (base / "history_BLOCKED.md").exists()
    assert not (base / "history.mp4").exists()
    assert not (base / "history_metrics.csv").exists()
    assert not (base / "history_frames").exists()


def test_a_missing_history_path_is_blocked_too(tmp_path):
    st = V9.run_history(root=tmp_path, history_path=tmp_path / "nope.json")
    assert st["status"] == "BLOCKED_NO_REAL_HISTORY"


def test_an_invalid_schema_is_refused_not_animated(tmp_path):
    h = _history_fixture(tmp_path)
    h["schema"] = "someone.elses/9"
    p = tmp_path / "h.json"
    p.write_text(json.dumps(h), encoding="utf-8")
    st = V9.run_history(root=tmp_path, history_path=p)
    assert st["status"] == "BLOCKED_INVALID_HISTORY"
    assert any("schema" in e for e in st["errors"])
    assert st["generated_frames"] == 0
    assert not (tmp_path / "phase9v" / "history.mp4").exists()


def test_an_unvalidated_step_is_refused(tmp_path):
    h = _history_fixture(tmp_path)
    del h["steps"][1]["status"]                 # a step with no verdict
    h["steps"][0]["step"] = 9                   # and out-of-order indices
    p = tmp_path / "h.json"
    p.write_text(json.dumps(h), encoding="utf-8")
    st = V9.run_history(root=tmp_path, history_path=p)
    assert st["status"] == "BLOCKED_INVALID_HISTORY"
    assert len(st["errors"]) >= 2


def test_a_blocked_run_purges_the_previous_videos(tmp_path):
    h = _history_fixture(tmp_path)
    p = tmp_path / "h.json"
    p.write_text(json.dumps(h), encoding="utf-8")
    assert V9.run_history(root=tmp_path, history_path=p, fps=2)["status"] == "OK"
    base = tmp_path / "phase9v"
    assert (base / "history.mp4").exists()

    st = V9.run_history(root=tmp_path)          # now blocked
    assert st["status"] == "BLOCKED_NO_REAL_HISTORY"
    assert "history.mp4" in st["purged_from_previous_run"]
    assert not (base / "history.mp4").exists()
    assert not (base / "history_metrics.csv").exists()


def test_a_valid_history_yields_frames_metrics_and_a_manifest(tmp_path):
    h = _history_fixture(tmp_path)
    p = tmp_path / "h.json"
    p.write_text(json.dumps(h), encoding="utf-8")
    st = V9.run_history(root=tmp_path, history_path=p, fps=2)
    assert st["status"] == "OK"
    assert st["generated_frames"] == 2

    base = tmp_path / "phase9v"
    frames = sorted((base / "history_frames").glob("*.png"))
    assert [f.name for f in frames] == ["step_0000.png", "step_0004.png"]
    assert (base / "history.mp4").stat().st_size > 0

    csv = (base / "history_metrics.csv").read_text(encoding="utf-8")
    lines = csv.strip().splitlines()
    assert lines[0].startswith("step,accepted,name")
    assert len(lines) == 3                      # header + two accepted designs
    assert "OVER_TEMPERATURE" in csv and "OK" in csv

    man = json.loads((base / "history_manifest.json").read_text(encoding="utf-8"))
    assert man["label"] == "ACTUAL OPTIMIZATION HISTORY"
    assert man["is_demo_morph"] is False
    assert "none" in man["interpolation"]
    assert [f["step"] for f in man["frames"]] == [0, 4]
    assert man["provenance"]["optimiser"].startswith("TEST FIXTURE")
    # the note flips from "why there is no animation" to a provenance card
    assert not (base / "history_BLOCKED.md").exists()
    assert (base / "history_README.md").exists()


# ---------------------------------------------------------------------------
# P -- placeholders, never invented fields
# ---------------------------------------------------------------------------
def test_a_missing_field_becomes_a_labelled_placeholder(tmp_path):
    g = _blob()
    p = tmp_path / "t.png"
    panel = FV.render_temperature_surface(g, None, p, name="blob")
    assert panel.status == "NO STEADY STATE SOLUTION"
    assert panel.key == "temperature_surface"       # keeps the slot it fills
    assert p.stat().st_size > 0


def test_a_placeholder_keeps_the_key_of_the_panel_it_replaces(tmp_path):
    g = _blob()
    p = tmp_path / "j.png"
    panel = FV.render_field_cut(g, None, p, name="blob", field_label="q",
                                cmap=FV.CMAP_Q, key="joule_heat_cut")
    assert panel.key == "joule_heat_cut"
    assert panel.status == "NO STEADY STATE SOLUTION"


def test_no_radiation_rows_becomes_data_unavailable(tmp_path):
    p = tmp_path / "r.png"
    panel = FV.render_radiation_metrics([], p, title_text="nothing")
    assert panel.status == "DATA UNAVAILABLE"
    assert panel.key == "radiation_metric"


def test_a_diverged_operating_point_does_not_publish_a_power():
    """A solve that aborts at 8000 K still carries P = 2.5e8 W.  Drop it."""
    class Op:
        status = "OVER_TEMPERATURE"
        voltage_V = 100.0
        power_W = 2.46e8
        resistance_Ohm = 4.06e-5
        T_max_K = 1e7
        T_max_C = 1e7
        T_mean_K = 1e7
        P_rad_W = 1e8
        P_rad_band1_W = 9e7
        occlusion_loss_W = 1e6
        occlusion_loss_fraction = 0.01

    st = V9.Structure("s", "TEST", _blob(), np.zeros((8, 8, 12), bool), "test",
                      op_official=Op())
    row = st.record()
    assert row["official_status"] == "OVER_TEMPERATURE"
    assert row["official_power_W"] is None
    assert row["official_R_Ohm"] is None
    assert row["official_T_max_K"] is None
    assert row["official_P_band1_W"] is None
    assert row["official_voltage_V"] == 100.0       # the problem, not the answer


# ---------------------------------------------------------------------------
# C -- the CLI surface
# ---------------------------------------------------------------------------
def _parser():
    from naura_topopt.cli import build_parser
    return build_parser()


def test_every_new_command_is_registered():
    from naura_topopt.cli import COMMANDS
    names = {c[0] for c in COMMANDS}
    assert {"p9v-morph", "p9v-history", "p9v-fields", "p9v-html",
            "p9v-all"} <= names


@pytest.mark.parametrize("cmd", ["p9v-morph", "p9v-history", "p9v-fields",
                                "p9v-html", "p9v-all"])
def test_each_new_command_parses_and_has_help(cmd):
    p = _parser()
    a = p.parse_args([cmd])
    assert a.command == cmd
    assert a.output == "runs"
    with pytest.raises(SystemExit):
        p.parse_args([cmd, "--help"])


def test_morph_flags_land_on_the_namespace():
    a = _parser().parse_args([
        "p9v-morph", "--frames", "12", "--fps", "6",
        "--source", "initial_barrel", "--target", "candidate_compare_1",
        "--camera-elev", "22", "--camera-azim", "-40", "--output", "runs/x"])
    assert (a.frames, a.fps) == (12, 6)
    assert a.source == "initial_barrel"
    assert a.target == "candidate_compare_1"
    assert (a.camera_elev, a.camera_azim) == (22.0, -40.0)
    assert a.output == "runs/x"


def test_field_and_html_flags_land_on_the_namespace():
    p = _parser()
    a = p.parse_args(["p9v-fields", "--names", "initial_barrel",
                      "candidate_feasible", "--no-turntable"])
    assert a.names == ["initial_barrel", "candidate_feasible"]
    assert a.no_turntable is True

    b = p.parse_args(["p9v-html", "--html-out", "runs/phase9v/x.html"])
    assert b.html_out.endswith("x.html")

    c = p.parse_args(["p9v-history", "--history", "runs/hist.json"])
    assert c.history == "runs/hist.json"


def test_the_morph_defaults_are_the_documented_ones():
    a = _parser().parse_args(["p9v-morph"])
    assert a.frames == 48 and a.fps == 12
    assert a.source == "initial_barrel"
    assert a.target == "candidate_meander"


# ---------------------------------------------------------------------------
# W -- the offline page
# ---------------------------------------------------------------------------
def test_the_page_uses_only_relative_paths_that_exist(tmp_path):
    V9.run_morph(root=tmp_path, n_frames=4, fps=2, verbose=False)
    V9.run_history(root=tmp_path)
    page = V9.run_html(root=tmp_path)
    html = page.read_text(encoding="utf-8")

    refs = re.findall(r"(?:src|href)='([^']+)'", html)
    assert refs, "the page must reference at least the morph video"
    for r in refs:
        assert not r.startswith(("http://", "https://", "file:", "/")), r
        assert "\\" not in r, f"windows separator in a URL: {r}"
        assert (page.parent / r).exists(), f"{r} does not resolve next to the page"


def test_the_page_states_the_demo_and_the_block_in_plain_words(tmp_path):
    V9.run_morph(root=tmp_path, n_frames=4, fps=2, verbose=False)
    V9.run_history(root=tmp_path)
    html = V9.run_html(root=tmp_path).read_text(encoding="utf-8")
    assert V9.LABEL_MORPH in html
    assert "BLOCKED_NO_REAL_HISTORY" in html
    assert "NOT TRUE OPTIMIZATION TRAJECTORY" in html


def test_the_page_writes_to_the_requested_path(tmp_path):
    V9.run_morph(root=tmp_path, n_frames=4, fps=2, verbose=False)
    out = tmp_path / "phase9v" / "custom.html"
    page = V9.run_html(root=tmp_path, out=out)
    assert page == out and out.exists()
    # still relative to its own directory
    html = out.read_text(encoding="utf-8")
    for r in re.findall(r"src='([^']+)'", html):
        assert (out.parent / r).exists()


# ---------------------------------------------------------------------------
# K -- the seven verdicts (the phase-9v physics-consistency fix)
#      The rule under test: a converged solve is NOT a feasible design.
# ---------------------------------------------------------------------------
_SPEC = default_spec()          # one instance: official_cells() caches by id


class _Op:
    """Only the attributes ``constraint_status.evaluate`` actually reads."""

    def __init__(self, status="OK", T_max_K=3554.0):
        self.status = status
        self.T_max_K = float(T_max_K)
        self.note = ""


def _through(h=1.0e-3):
    """A bar that spans both terminal faces: one body, both electrodes met."""
    m = np.zeros((6, 6, 8), bool)
    m[1:5, 1:5, :] = True
    return V.VoxelGrid(m, h)


def test_a_converged_but_overheated_solve_is_infeasible():
    """The regression that started this work: ``status=OK`` != feasible."""
    g = _through()
    st = CS.evaluate(g, spec=_SPEC, op=_Op("OK", 3554.0),
                     electrode_mask=g.mask, design_cells=1000)
    assert st.solver_status == CS.CONVERGED
    assert st.thermal_constraint_status == CS.VIOLATED
    assert st.overall_feasibility == CS.INFEASIBLE
    assert st.is_feasible is False
    assert st.detail["T_max_K"] == 3554.0
    assert st.detail["T_margin_K"] > 280
    assert "INFEASIBLE" in st.row()


def test_a_diverged_thermal_solve_is_a_violation_not_an_unknown():
    """An 8000 K abort *proves* no steady state below the 3273.15 K limit."""
    g = _through()
    st = CS.evaluate(g, spec=_SPEC, op=_Op("OVER_TEMPERATURE", 1e7),
                     electrode_mask=g.mask, design_cells=1000)
    assert st.solver_status == "ABORTED_OVER_TEMPERATURE"
    assert st.thermal_constraint_status == CS.VIOLATED
    assert st.overall_feasibility == CS.INFEASIBLE
    # a diverging iterate is not a temperature and must not be published as one
    assert st.detail["T_max_K"] is None
    assert st.detail["last_iterate_T_K"] == 1e7


def test_an_unsolved_structure_is_undetermined_not_feasible():
    g = _through()
    st = CS.evaluate(g, spec=_SPEC, op=None, electrode_mask=g.mask,
                     design_cells=1000)
    assert st.solver_status == CS.NOT_SOLVED
    assert st.thermal_constraint_status == CS.UNVERIFIED
    assert st.overall_feasibility == CS.UNDETERMINED


def test_the_volume_gate_counts_design_cells_not_solve_cells():
    g = _through()
    n = CS.official_cells(_SPEC)
    assert n == 296400                      # rasterised billet, not V_analytic/h^3
    good = CS.evaluate(g, spec=_SPEC, op=_Op("OK", 3000.0),
                       electrode_mask=g.mask, design_cells=n)
    bad = CS.evaluate(g, spec=_SPEC, op=_Op("OK", 3000.0),
                      electrode_mask=g.mask, design_cells=n + 1)
    assert good.volume_constraint_status == CS.PASS
    assert bad.volume_constraint_status == CS.VIOLATED
    assert bad.overall_feasibility == CS.INFEASIBLE
    assert good.overall_feasibility == CS.FEASIBLE


def test_radiation_is_reported_but_never_a_feasibility_gate():
    g = _through()
    st = CS.evaluate(g, spec=_SPEC, op=_Op("OK", 3000.0),
                     electrode_mask=g.mask,
                     design_cells=CS.official_cells(_SPEC),
                     radiation_status=CS.UNVERIFIED,
                     radiation_reason="no independent benchmark")
    assert st.radiation_validation_status == CS.UNVERIFIED
    assert "radiation_validation_status" not in CS.Status.GATES
    assert st.overall_feasibility == CS.FEASIBLE


def test_a_missing_radiation_audit_stays_unverified(tmp_path):
    st, reason = CS.radiation_status_from_phase9b(tmp_path)
    assert st == CS.UNVERIFIED and "not found" in reason
    (tmp_path / "phase9b").mkdir()
    (tmp_path / "phase9b" / "radiation_audit.json").write_text(
        json.dumps({"verdict": "BLOCKED_RADIATION_GEOMETRY",
                    "verdict_reason": "staircase artefact"}),
        encoding="utf-8")
    st, reason = CS.radiation_status_from_phase9b(tmp_path)
    assert st == "BLOCKED_RADIATION_GEOMETRY"
    assert reason == "staircase artefact"


def test_the_geometry_hash_pins_pitch_and_origin():
    m = np.zeros((4, 4, 4), bool)
    m[1:3, 1:3, 1:3] = True
    a = CS.geometry_hash(V.VoxelGrid(m, 1e-3))
    b = CS.geometry_hash(V.VoxelGrid(m.copy(), 1e-3))
    c = CS.geometry_hash(V.VoxelGrid(m, 2e-3))
    d = CS.geometry_hash(V.VoxelGrid(np.asfortranarray(m), 1e-3))
    e = CS.geometry_hash(V.VoxelGrid(m, 1e-3, (1e-3, 0.0, 0.0)))
    assert a.startswith("sha256:") and a == b == d   # strides do not matter
    assert a != c and a != e                          # pitch and origin do


def test_block_expanded_count_requires_an_integer_pitch_ratio():
    m = np.zeros((2, 2, 2), bool)
    m[0, 0, 0] = True
    assert CS.block_expanded_count(m, 5e-4, spec=_SPEC) == 125   # 5^3
    with pytest.raises(ValueError, match="integer multiple"):
        CS.block_expanded_count(m, 3.3e-4, spec=_SPEC)   # not a pitch ratio


# ---------------------------------------------------------------------------
# H2 -- the real-history interface for SAC / BESO (schema v2)
# ---------------------------------------------------------------------------
def _recorder(tmp_path):
    return H.DesignHistoryRecorder(tmp_path / "history.json",
                                   optimiser="BESO", run_id="unit-1", h_mm=1.0)


def _tiny(extra=False):
    m = np.zeros((4, 4, 4), bool)
    m[1, 1, 1] = True
    if extra:
        m[2, 2, 2] = True
    return m


def test_the_recorder_links_each_step_to_the_previous_geometry(tmp_path):
    rec = _recorder(tmp_path)
    r0 = rec.record(step=0, mask=_tiny(), reward=0.0, accepted=True,
                    solver_status="OK")
    r1 = rec.record(step=1, mask=_tiny(True), reward=1.0, accepted=True,
                    solver_status="OK")
    assert r0["geometry_before_hash"] is None
    assert r1["geometry_before_hash"] == r0["geometry_hash"]
    assert r1["mask_before_npy"] == r0["mask_npy"]
    assert r1["geometry_hash"] != r0["geometry_hash"]


def test_an_explicit_before_geometry_overrides_the_previous_step(tmp_path):
    rec = _recorder(tmp_path)
    r0 = rec.record(step=0, mask=_tiny(), reward=0.0, accepted=True,
                    solver_status="OK")
    before = _tiny(True)
    r1 = rec.record(step=1, mask=_tiny(), reward=1.0, accepted=True,
                    solver_status="OK", mask_before=before)
    assert r1["geometry_before_hash"] == H.geometry_hash(before, 1e-3)
    assert r1["mask_before_npy"] != r0["mask_npy"]


def test_the_recorder_refuses_out_of_order_steps(tmp_path):
    rec = _recorder(tmp_path)
    rec.record(step=3, mask=_tiny(), reward=0.0, accepted=True,
               solver_status="OK")
    with pytest.raises(ValueError, match="greater than"):
        rec.record(step=2, mask=_tiny(), reward=0.0, accepted=True,
                   solver_status="OK")


def test_best_feasible_never_promotes_an_infeasible_design(tmp_path):
    rec = _recorder(tmp_path)
    rec.record(step=0, mask=_tiny(), reward=99.0, accepted=True,
               solver_status="OK",
               feasibility={"overall_feasibility": CS.INFEASIBLE})
    assert rec.best_feasible() is None
    rec.record(step=1, mask=_tiny(), reward=1.0, accepted=True,
               solver_status="OK",
               feasibility={"overall_feasibility": CS.FEASIBLE})
    rec.record(step=2, mask=_tiny(), reward=0.5, accepted=False,
               solver_status="OK",
               feasibility={"overall_feasibility": CS.FEASIBLE})
    assert rec.best_feasible()["step"] == 1
    assert rec.as_dict()["n_accepted"] == 2


def test_an_empty_history_is_refused_not_written(tmp_path):
    rec = _recorder(tmp_path)
    with pytest.raises(ValueError, match="empty"):
        rec.save()
    assert not (tmp_path / "history.json").exists()


def test_the_written_schema_is_v2_and_keeps_v1_readable(tmp_path):
    rec = _recorder(tmp_path)
    rec.record(step=0, mask=_tiny(), reward=0.0, accepted=True,
               solver_status="OK",
               feasibility={"overall_feasibility": CS.UNDETERMINED},
               metrics={"R_Ohm": 3.0, "P_W": 3300.0, "T_max_K": 3554.0})
    d = json.loads(rec.save().read_text(encoding="utf-8"))
    assert d["schema"] == "naura.history/2" == H.SCHEMA
    assert "phase9v.history/1" in H.SUPPORTED       # old fixtures still readable
    assert d["provenance"]["optimiser"] == "BESO"
    assert d["steps"][0]["R_Ohm"] == 3.0
    assert d["steps"][0]["geometry_hash"].startswith("sha256:")


# ---------------------------------------------------------------------------
# M2 -- morph endpoints, per-frame volumes and the DEMO label
# ---------------------------------------------------------------------------
def test_every_morph_frame_declares_its_volume_and_deviation(tmp_path):
    V9.run_morph(root=tmp_path, n_frames=4, fps=2, verbose=False)
    man = json.loads((tmp_path / "phase9v" / "morph_manifest.json")
                     .read_text(encoding="utf-8"))
    assert man["source_structure"] == "initial_barrel"
    assert man["target_structure"] == "candidate_meander"
    assert man["endpoints"]["endpoint_check"] == "PASS"
    for side in ("source", "target"):
        assert man["endpoints"][side]["geometry_hash"].startswith("sha256:")
    assert man["endpoints"]["source"]["first_frame_matches_input"] is True
    assert man["endpoints"]["target"]["last_frame_matches_input"] is True
    assert man["official_volume_mm3"] == V9.V_OFFICIAL_MM3
    assert man["volume_overshoot_vs_endpoints_pct"] > 0
    assert man["frames"][0]["is_endpoint"] and man["frames"][-1]["is_endpoint"]
    for fr in man["frames"]:
        assert fr["volume_mm3"] > 0
        assert "volume_deviation_vs_official_pct" in fr
        assert fr["label"] == V9.LABEL_UNCONSTRAINED
        assert "UNCONSTRAINED INTERPOLATION" in fr["label"]


# ---------------------------------------------------------------------------
# A -- the 9b/9v consistency audit
# ---------------------------------------------------------------------------
def _solved_row():
    """One solved record, as ``p9v-fields`` writes it (trimmed to what is used)."""
    return {
        "name": "candidate_meander", "display_name": "meander w=0.5 mm",
        "geometry_hash": "sha256:test", "h_mm": 0.5, "n_cells": 2175,
        "volume_mm3": 271.875, "design_cells": 246225,
        "design_volume_mm3": 246.225, "R_cold_Ohm": 0.2186,
        "wire_mm": 0.5, "path_length_m": 1.087,
        "official_status": "OK", "official_R_Ohm": 3.0344,
        "official_power_W": 3295.5, "official_T_max_K": 3553.6,
        "official_T_mean_K": 3256.9, "official_P_rad_all_W": 3295.6,
        "official_P_band1_W": 3152.8,
        "solver_status": "CONVERGED",
        "thermal_constraint_status": "VIOLATED",
        "volume_constraint_status": "PASS",
        "connectivity_status": "PASS", "electrode_status": "PASS",
        "radiation_validation_status": "UNVERIFIED",
        "overall_feasibility": "INFEASIBLE",
        "detail": {"thermal": "T_max 3553.6 K exceeds 3273.15 K"},
    }


def _feasibility_fixture():
    return {"design_points": [{
        "wire_m": 5e-4, "envelope": "box", "pitch_m": 1e-3,
        "path_length_m": 0.026, "R_Ohm": 3.774,
        "P_100V_W": 2650.0, "T_equilibrium_K": 2900.0}]}


def test_the_resistance_chain_attributes_the_whole_gap():
    g = _blob()
    g.meta["path_length_m"] = 0.028
    out = A.r_chain(_solved_row(), _feasibility_fixture(), g, _SPEC)
    assert out["phase9b_design_point_found"] is True
    assert set(out["factors"]) == {"path_length_sq", "volume_inverse",
                                   "resistivity_choice", "fold_factor_9b"}
    assert out["ratio"]["R_9b_over_R_9v"] == pytest.approx(3.774 / 3.0344)
    assert abs(out["ratio"]["identity_residual"]) < 1e-9
    assert out["phase9b"]["T_basis"].startswith("0-D lumped")
    assert out["phase9v"]["T_basis"].startswith("3-D field")


def test_the_endpoint_audit_passes_on_a_fresh_morph(tmp_path):
    V9.run_morph(root=tmp_path, n_frames=4, fps=2, verbose=False)
    man = json.loads((tmp_path / "phase9v" / "morph_manifest.json")
                     .read_text(encoding="utf-8"))
    structs = V9.build_structures(_SPEC, solve=False, verbose=False,
                                  root=tmp_path)
    res = A.endpoint_audit(man, structs, _SPEC)
    assert res["status"] == "PASS"
    assert res["source"]["roundtrip_identical"]
    assert res["target"]["roundtrip_identical"]
    assert res["source"]["first_frame_equals_source"]
    assert res["target"]["last_frame_equals_target"]
    assert all(r["declared_matches_count"] for r in res["frames"])
    assert res["labels"]["geometric_interpolation"] == V9.LABEL_UNCONSTRAINED
    assert res["labels"]["rl_action_history"].startswith("BLOCKED_NO_REAL_HISTORY")


def test_the_endpoint_audit_detects_a_forged_frame_volume(tmp_path):
    V9.run_morph(root=tmp_path, n_frames=4, fps=2, verbose=False)
    man = json.loads((tmp_path / "phase9v" / "morph_manifest.json")
                     .read_text(encoding="utf-8"))
    structs = V9.build_structures(_SPEC, solve=False, verbose=False,
                                  root=tmp_path)
    man["frames"][1]["volume_mm3"] += 1.0
    res = A.endpoint_audit(man, structs, _SPEC)
    assert res["status"] == "FAIL"
    assert res["frames"][1]["declared_matches_count"] is False


def test_run_audit_quotes_the_solved_verdict_not_a_recomputed_one(tmp_path):
    V9.run_morph(root=tmp_path, n_frames=4, fps=2, verbose=False)
    base = tmp_path / "phase9v"
    (base / "structures.json").write_text(json.dumps({
        "structures": [_solved_row()],
        "official_cells_design_lattice": 296400,
        "official_volume_mm3": 296.4}), encoding="utf-8")
    (tmp_path / "phase9b").mkdir(exist_ok=True)
    (tmp_path / "phase9b" / "feasibility.json").write_text(
        json.dumps(_feasibility_fixture()), encoding="utf-8")
    data = A.run_audit(root=tmp_path, spec=_SPEC, verbose=False)
    assert (base / "consistency_audit.json").exists()
    v = data["verdicts"]["candidate_meander"]
    assert v["overall_feasibility"] == CS.INFEASIBLE
    assert v["solver_status"] == "CONVERGED"      # from the solved record
    assert "solved" in v["source"]
    assert data["summary"]["n_feasible"] == 0
    assert data["summary"]["n_infeasible"] >= 1
    assert data["endpoint_audit"]["status"] == "PASS"
    assert data["resistance_chain"]["phase9b_design_point_found"] is True


# ---------------------------------------------------------------------------
# W2 -- every candidate carries its seven verdicts and its own numbers
# ---------------------------------------------------------------------------
def test_the_page_prints_seven_verdicts_and_numbers_per_candidate(tmp_path):
    V9.run_morph(root=tmp_path, n_frames=4, fps=2, verbose=False)
    base = tmp_path / "phase9v"
    (base / "structures.json").write_text(json.dumps({
        "structures": [_solved_row()],
        "official_cells_design_lattice": 296400,
        "official_volume_mm3": 296.4}), encoding="utf-8")
    (base / "history_status.json").write_text(
        json.dumps({"status": "BLOCKED_NO_REAL_HISTORY",
                    "reason": "no accepted design sequence exists in this "
                              "repository yet"}), encoding="utf-8")
    html = V9.run_html(root=tmp_path).read_text(encoding="utf-8")
    for key in ("solver_status", "thermal_constraint_status",
                "volume_constraint_status", "connectivity_status",
                "electrode_status", "radiation_validation_status",
                "overall_feasibility", "INFEASIBLE", "UNVERIFIED",
                "V solve", "V design", "R@100 V", "P@100 V", "T_max"):
        assert key in html, key
    assert "3.034" in html and "3553.6" in html
    assert V9.LABEL_UNCONSTRAINED in html
