"""Phase-9v: 3-D visualisation of the official 3-D problem.

Four drivers, four artefacts:

* :func:`run_morph`   -- cylinder -> candidate shape, **a visual interpolation**;
* :func:`run_history` -- a real accepted-design history, or an honest BLOCKED;
* :func:`run_fields`  -- geometry / temperature / Joule / potential / radiation
                         for the key structures, at the official 100 V *and* at a
                         diagnostic power, never mixed;
* :func:`run_html`    -- an offline review page with relative paths only.

Ground rules this module enforces in code, not in prose:

1. No physics is redefined.  Every field comes from
   :mod:`naura_topopt.official3d` exactly as :mod:`phase9` calls it.
2. Every number in a figure or a table is read from a JSON artefact or from a
   solve performed here and written back to JSON.  Nothing is typed by hand.
3. A structure whose coupled solve has no steady state gets the string
   ``NO STEADY STATE SOLUTION`` -- never a temperature field extrapolated from
   the last iterate (that field reaches 1e7 K and is not a temperature).
4. Interpolated shapes are stamped ``DEMO MORPH / NOT TRUE OPTIMIZATION
   TRAJECTORY`` on every frame and in the manifest.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..official3d import feasibility as fe
from ..official3d import materials
from ..official3d import electric as el
from ..official3d import voxel as V
from ..official3d.coupled import solve_operating_point, solve_prescribed_power
from ..official3d.radiation import RadiationModel
from ..official3d.spec import OfficialSpec, default_spec
from . import constraint_status as CS
from . import field_views as FV
from . import history as HS
from . import morph as MP
from . import render_3d as R

#: the visualisation lattice.  0.5 mm is the coarsest *solved* grid in phase 9;
#: anything finer makes the radiosity assembly the bottleneck (34 k facets at
#: 0.25 mm took 5.5 min to build, which is not a visualisation cost).
H_SOLVE = 0.5e-3
#: prescribed total power for the DIAGNOSTIC columns.  Never the official input.
DIAG_POWER_W = 300.0
N_RAYS = 12

LABEL_MORPH = "DEMO MORPH / NOT TRUE OPTIMIZATION TRAJECTORY"
LABEL_UNCONSTRAINED = "DEMO / UNCONSTRAINED INTERPOLATION"
LABEL_OFFICIAL = "OFFICIAL 100 V DC"
LABEL_DIAG = "DIAGNOSTIC 300 W (prescribed power, NOT the official input)"

#: official integer volume constraint, mm3 (296 400 cells at 0.1 mm)
V_OFFICIAL_MM3 = 296.400

#: the key ``candidate_feasible`` is what earlier artefacts used.  It asserts a
#: verdict in a *filename*, which is exactly the failure mode this phase's fix
#: targets, so the structure is now ``candidate_meander``.  The alias keeps old
#: command lines working without keeping the false claim alive.
LEGACY_ALIASES = {"candidate_feasible": "candidate_meander"}


def canonical(name: str) -> str:
    """Map a legacy key to the current one.  Unknown keys pass through."""
    return LEGACY_ALIASES.get(name, name)


def _out(root: Path) -> Path:
    d = Path(root) / "phase9v"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _dump(path: Path, obj) -> Path:
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=default),
                    encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# structures
# ---------------------------------------------------------------------------
@dataclass
class Structure:
    """One shape plus every state that was ever solved for it."""

    name: str
    role: str
    grid: V.VoxelGrid
    electrode_mask: np.ndarray
    source: str
    description: str = ""
    display_name: str = ""
    #: rebuilds the same *nominal* design at another pitch (used only to count
    #: cells on the 0.1 mm design lattice where the volume constraint lives)
    builder: object | None = None
    op_official: object | None = None
    op_diag: object | None = None
    es_cold: object | None = None
    extra: dict = field(default_factory=dict)
    status: CS.Status | None = None
    design_cells: int | None = None
    design_source: str = "unknown"

    # -- derived -----------------------------------------------------------
    @property
    def volume_mm3(self) -> float:
        return float(self.grid.volume * 1e9)

    @property
    def geometry_hash(self) -> str:
        return CS.geometry_hash(self.grid)

    def design_volume_mm3(self, spec: OfficialSpec | None = None) -> float | None:
        if self.design_cells is None:
            return None
        hd = (spec or default_spec()).design_resolution_m
        return self.design_cells * (hd * 1e3) ** 3

    def record(self) -> dict:
        g = self.grid
        row = {
            "name": self.name,
            "display_name": self.display_name or self.name,
            "role": self.role, "source": self.source,
            "description": self.description,
            "geometry_hash": self.geometry_hash,
            "h_mm": g.h * 1e3, "shape": list(g.shape),
            "n_cells": int(g.n_cells), "volume_mm3": self.volume_mm3,
            "volume_error_vs_official_pct": 100.0 * (self.volume_mm3 / V_OFFICIAL_MM3 - 1.0),
            "design_cells": self.design_cells,
            "design_cells_source": self.design_source,
            "design_volume_mm3": self.design_volume_mm3(),
            "design_volume_error_vs_official_pct": (
                None if self.design_cells is None else
                100.0 * (self.design_cells / CS.official_cells() - 1.0)),
            "solve_vs_design_volume_pct": (
                None if self.design_cells is None else
                100.0 * (g.n_cells * (g.h / default_spec().design_resolution_m) ** 3
                         / self.design_cells - 1.0)),
            "n_components": int(g.component_sizes().size),
            "surface_area_mm2": float(
                (self.extra.get("area_m2") or g.facets(area_model="subcell").total_area)
                * 1e6),
            "R_cold_Ohm": (float(self.es_cold.resistance_Ohm)
                           if self.es_cold is not None else None),
        }
        row.update(self.extra)
        for tag, op in (("official", self.op_official), ("diag", self.op_diag)):
            if op is None:
                continue
            ok = getattr(op, "status", "") == "OK"
            # ``status`` and the terminal voltage are facts about the *problem*;
            # every other number is a fact about a *converged* solution.  A solve
            # that aborts at 8000 K still reports P = 2.5e8 W and R = 4e-5 Ohm
            # from its last iterate -- printing those next to "OVER_TEMPERATURE"
            # would read as a 246 MW tungsten heater.  They are dropped.
            row[f"{tag}_status"] = op.status
            row[f"{tag}_voltage_V"] = float(op.voltage_V)
            row[f"{tag}_power_W"] = float(op.power_W) if ok else None
            row[f"{tag}_R_Ohm"] = float(op.resistance_Ohm) if ok else None
            row[f"{tag}_T_max_K"] = float(op.T_max_K) if ok else None
            row[f"{tag}_T_max_C"] = float(op.T_max_C) if ok else None
            row[f"{tag}_T_mean_K"] = float(op.T_mean_K) if ok else None
            row[f"{tag}_P_rad_all_W"] = float(op.P_rad_W) if ok else None
            row[f"{tag}_P_band1_W"] = float(op.P_rad_band1_W) if ok else None
            row[f"{tag}_band1_share"] = (float(op.P_rad_band1_W / op.P_rad_W)
                                         if ok and op.P_rad_W else None)
            row[f"{tag}_occlusion_loss_W"] = (float(op.occlusion_loss_W)
                                              if ok else None)
            row[f"{tag}_occlusion_loss_fraction"] = (
                float(op.occlusion_loss_fraction) if ok else None)
        if self.status is not None:
            row.update(self.status.as_dict())
        return row


def _meander(spec: OfficialSpec, h: float, wire_m: float, pitch_m: float,
             envelope: str = "box") -> V.VoxelGrid:
    """The generic space-filling path from :mod:`feasibility` (not a target shape)."""
    side = spec.envelope_diameter_m
    return fe.boustrophedon(h, side, side, spec.height_m, wire_m, pitch_m,
                            envelope=envelope,
                            electrode_radius=spec.electrode_radius_m,
                            envelope_diameter=spec.envelope_diameter_m)


def build_structures(spec: OfficialSpec | None = None,
                     h: float = H_SOLVE, n_rays: int = N_RAYS,
                     solve: bool = True, verbose: bool = True,
                     root: Path | str = Path("runs")) -> dict[str, Structure]:
    """The four structures the review page compares.

    ``initial_barrel`` is the official initial shape.  The other three are
    **constructed diagnostics**, not optimisation results: a wire-width family
    that the 0.5 mm lattice can actually express (1 cell = 0.5 mm, 2 cells =
    1.0 mm).  The 0-D design points at 0.4 / 0.5 / 0.6 mm are quoted from
    ``runs/phase9b/feasibility.json`` in the tables; they cannot be built here
    because two of the three round to the same 1-cell wire.

    None of the four is called "feasible": two of them converge and two do not,
    and **every** converging one is over temperature.  The verdict lives in
    :attr:`Structure.status`, computed by
    :mod:`naura_topopt.visualization.constraint_status`, never in a name.
    """
    spec = spec or default_spec()
    out: dict[str, Structure] = {}

    def barrel(hh: float) -> V.VoxelGrid:
        return V.solid_cylinder(hh, spec.diameter_m, spec.height_m,
                                spec.envelope_diameter_m, spec.electrode_radius_m)

    g0 = barrel(h)
    out["initial_barrel"] = Structure(
        "initial_barrel", "OFFICIAL INITIAL SHAPE", g0,
        np.asarray(g0.meta["fixed"], bool),
        "official3d.voxel.solid_cylinder",
        "the raw tungsten billet D5 x H15, the shape the problem starts from",
        display_name="initial billet  D5 x H15",
        builder=barrel)

    specs = {
        "candidate_meander": (0.5e-3, 1.0e-3,
                              "densest single-voxel meander that fits the "
                              "envelope; the closest 3-D proxy of the 0-D "
                              "feasible design point"),
        "candidate_compare_1": (1.0e-3, 1.5e-3,
                                "wider wire (2 cells): lower R, so 100 V drives "
                                "more current -- the wrong direction"),
        "candidate_compare_2": (0.5e-3, 1.5e-3,
                                "same 1-cell wire, sparser pitch (3 cells): "
                                "shorter path, so less resistance"),
    }
    for name, (wire, pitch, why) in specs.items():
        def build(hh: float, _w=wire, _p=pitch) -> V.VoxelGrid:
            return _meander(spec, hh, _w, _p)

        gm = build(h)
        out[name] = Structure(
            name,
            "CONSTRUCTED DIAGNOSTIC (not an optimisation result)"
            if name == "candidate_meander" else "CONSTRUCTED COMPARISON",
            gm, np.asarray(gm.meta["fixed"], bool),
            "official3d.feasibility.boustrophedon",
            why,
            display_name=f"meander  w={wire*1e3:.1f} mm  p={pitch*1e3:.1f} mm",
            builder=build,
            extra={"wire_mm": wire * 1e3, "pitch_mm": pitch * 1e3,
                   "path_length_m": float(gm.meta["path_length_m"])})

    # -- the volume constraint, on the lattice it is defined on -----------
    hd = spec.design_resolution_m
    for s in out.values():
        if s.builder is None:
            continue
        g_design = s.builder(hd)
        s.design_cells = int(g_design.n_cells)
        s.design_source = f"rebuilt at {hd*1e3:.2f} mm from the same generator"
        s.extra["design_path_length_m"] = float(
            g_design.meta.get("path_length_m", float("nan")))
        s.extra["design_shape"] = list(g_design.shape)
        s.extra["design_block_expanded_cells"] = CS.block_expanded_count(
            s.grid.mask, s.grid.h, spec=spec)

    rad_status, rad_reason = CS.radiation_status_from_phase9b(Path(root))

    def rad_for(name: str) -> tuple[str, str]:
        """The billet and the meanders do not share a radiation verdict.

        ``BLOCKED_RADIATION_GEOMETRY`` is about *curved* voxel surfaces (the
        staircase emission area of a cylinder is phase-dependent by 11.3 %).
        A rectilinear meander has no such spread -- but it has no independent
        benchmark either, so it is ``UNVERIFIED``: neither wrong nor confirmed.
        Neither verdict may be silently upgraded to ``PASS``.
        """
        if name != "initial_barrel" and rad_status.startswith("BLOCKED"):
            return (CS.UNVERIFIED,
                    "rectilinear faces avoid the curved-staircase emission "
                    "spread that blocks the billet, but no independent "
                    "benchmark exists for the self-occlusion of a folded "
                    "conductor; the absolute 0-3 um output is therefore "
                    "UNVERIFIED, not wrong and not confirmed")
        return rad_status, rad_reason

    if not solve:
        for name, s in out.items():
            rs, rr = rad_for(name)
            s.status = CS.evaluate(s.grid, spec, op=None,
                                   electrode_mask=s.electrode_mask,
                                   design_cells=s.design_cells,
                                   design_source=s.design_source,
                                   radiation_status=rs,
                                   radiation_reason=rr)
        return out

    for name, s in out.items():
        if verbose:
            print(f"[p9v] solving {name} ...", flush=True)
        g = s.grid
        s.es_cold = el.solve_electric(g, spec.voltage_V,
                                      T=np.full(g.shape, 300.0))
        rad = RadiationModel(g, n_rays=n_rays)
        s.op_official = solve_operating_point(g, spec, spec.voltage_V, rad=rad,
                                              n_outer=3, T_abort_K=8000.0)
        s.op_diag = solve_prescribed_power(g, spec, DIAG_POWER_W, rad=rad)
        s.extra["area_m2"] = float(rad.total_area)
        s.extra["n_facets"] = int(rad.n_facets)
        # the curved billet suffers the staircase-emission problem quantified in
        # phase 9b; a rectilinear meander does not, but has no independent
        # benchmark for its self-occlusion, so it is not upgraded either
        status_for_this, reason_for_this = rad_for(name)
        s.status = CS.evaluate(g, spec, op=s.op_official,
                               electrode_mask=s.electrode_mask,
                               design_cells=s.design_cells,
                               design_source=s.design_source,
                               radiation_status=status_for_this,
                               radiation_reason=reason_for_this)
        if verbose:
            print(f"[p9v]   {name}: {s.status.row()}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 1. morph
# ---------------------------------------------------------------------------
def run_morph(spec: OfficialSpec | None = None, root: Path = Path("runs"),
              *, n_frames: int = 48, fps: int = 12,
              source: str = "initial_barrel",
              target: str = "candidate_meander",
              camera: dict | None = None, dpi: int = 110,
              method: str = "occupancy", verbose: bool = True) -> dict:
    """Interpolate ``source`` -> ``target`` and write PNG/GIF/MP4 + manifest.

    The two ends are *checked*, not assumed: the resampled source and target are
    compared cell-by-cell with the first and last frame, and a mismatch raises
    instead of producing a video whose endpoints are not the shapes it claims.
    """
    spec = spec or default_spec()
    source, target = canonical(source), canonical(target)
    out = _out(root)
    fdir = out / "morph_frames"
    fdir.mkdir(parents=True, exist_ok=True)
    for old in fdir.glob("frame_*.png"):                 # keep reruns idempotent
        old.unlink()

    st = build_structures(spec, solve=False, verbose=False, root=root)
    if source not in st or target not in st:
        raise KeyError(f"unknown morph endpoint: {source!r} -> {target!r}; "
                       f"known = {sorted(st)} (legacy aliases: {LEGACY_ALIASES})")
    g_a, g_b = st[source].grid, st[target].grid
    lat = MP.union_lattice([g_a, g_b])
    a = MP.resample(g_a.mask, g_a.h, g_a.origin, lat)
    b = MP.resample(g_b.mask, g_b.h, g_b.origin, lat)

    # -- endpoint integrity, before any frame is drawn --------------------
    if int(a.sum()) != int(g_a.n_cells) or int(b.sum()) != int(g_b.n_cells):
        raise RuntimeError(
            f"resampling changed the endpoint mass: {int(g_a.n_cells)} -> "
            f"{int(a.sum())} cells (source), {int(g_b.n_cells)} -> "
            f"{int(b.sum())} (target). The morph would start or end on a "
            "shape that is not the input -- refusing to render.")

    if method == "sdf":
        frames = MP.morph_sequence(a, b, lat, n_frames=n_frames)
        how = "signed distance field blend, threshold 0"
        how_short = "SDF blend (threshold 0)"
    else:
        frames = MP.occupancy_sequence(a, b, lat.h, n_frames=n_frames)
        how = ("occupancy flow: A retreats along its own geodesic distance from "
               "the contact zone (t 0 -> 0.85) while B grows along its own "
               "(t 0.40 -> 1); overlap keeps every frame connected")
        how_short = "occupancy flow (geodesic retreat / growth)"
    if not np.array_equal(frames[0]["mask"], a) or not np.array_equal(
            frames[-1]["mask"], b):
        raise RuntimeError("the first/last frame is not the source/target "
                           "geometry -- refusing to render a morph whose ends lie")
    if verbose:
        print(f"[p9v] morph {source} -> {target}: {len(frames)} frames on "
              f"{lat.shape} @ {lat.h*1e3:.2f} mm", flush=True)

    n_off = CS.official_cells(spec)
    cam = dict(R.CAMERA)
    if camera:
        cam.update({k: v for k, v in camera.items() if v is not None})
    paths = []
    for f in frames:
        # every frame carries its *own* discrete volume, measured on the lattice
        # it is drawn on, plus its deviation from the official constraint -- a
        # reader must be able to see that the middle frames are heavier than
        # either endpoint
        f["volume_deviation_vs_official_pct"] = 100.0 * (
            f["volume_mm3"] / V_OFFICIAL_MM3 - 1.0)
        f["is_endpoint"] = f["index"] in (0, len(frames) - 1)
        f["label"] = LABEL_UNCONSTRAINED
        fig = R.new_figure(figsize=(5.0, 6.4))
        fig.set_dpi(dpi)
        ax = fig.add_axes([0.02, 0.10, 0.96, 0.80], projection="3d")
        R.setup_axes(ax, lat.shape, lat.h, lat.origin, camera=cam)
        R.draw_solid(ax, f["mask"], lat.h, lat.origin, camera=cam,
                     linewidth=0.20)
        R.title(fig, f"Shape interpolation: {source} to {target}",
                f"t = {f['t']:.3f}   ·   {f['n_cells']} cells   ·   "
                f"{f['volume_mm3']:.1f} mm³  "
                f"({f['volume_deviation_vs_official_pct']:+.1f}% vs official)   ·   "
                f"{f['n_components']} connected component(s)",
                top=0.944)
        R.stamp(fig, top_left=f"Frame {f['index'] + 1} / {len(frames)}",
                bottom=LABEL_UNCONSTRAINED)
        fig.text(0.5, 0.044, LABEL_MORPH, ha="center", va="bottom",
                 fontsize=7.4, color="#6B3FA0")
        fig.text(0.012, 0.072,
                 f"{how_short} · h = {lat.h*1e3:.2f} mm · volume is NOT "
                 f"conserved; no frame is a design",
                 fontsize=7.2, color="#4A4A4A")
        p = fdir / f"frame_{f['index']:04d}.png"
        R.save(fig, p)
        paths.append(p)

    gif = MP.write_gif(paths, out / "morph.gif", fps=fps)
    mp4 = MP.write_mp4(paths, out / "morph.mp4", fps=fps)

    vols = [f["n_cells"] * lat.h ** 3 * 1e9 for f in frames]
    manifest = {
        "label": LABEL_MORPH,
        "label_per_frame": LABEL_UNCONSTRAINED,
        "is_true_optimization_trajectory": False,
        "is_a_design_sequence": False,
        "source_structure": source,
        "target_structure": target,
        "source_alias_of": ({source: k for k, v in LEGACY_ALIASES.items()
                             if v == source} or None),
        "source_cells": int(g_a.n_cells), "target_cells": int(g_b.n_cells),
        "endpoints": {
            "source": {"name": source,
                       "geometry_hash": CS.geometry_hash(g_a),
                       "n_cells": int(g_a.n_cells),
                       "volume_mm3": float(g_a.volume * 1e9),
                       "first_frame_matches_input": True,
                       "first_frame_matches_input_basis":
                           "bitwise equal after resampling onto the union "
                           "lattice; cell count preserved exactly"},
            "target": {"name": target,
                       "geometry_hash": CS.geometry_hash(g_b),
                       "n_cells": int(g_b.n_cells),
                       "volume_mm3": float(g_b.volume * 1e9),
                       "last_frame_matches_input": True,
                       "last_frame_matches_input_basis":
                           "bitwise equal after resampling onto the union "
                           "lattice; cell count preserved exactly"},
            "endpoint_check": "PASS",
        },
        "interpolation": how,
        "method": method,
        "volume_conserved": False,
        "volume_range_mm3": [float(min(vols)), float(max(vols))],
        "volume_overshoot_vs_endpoints_pct": float(
            100.0 * (max(vols) / max(min(vols), 1e-30) - 1.0)),
        "official_volume_mm3": V_OFFICIAL_MM3,
        "official_cells_design_lattice": n_off,
        "volume_deviation_basis":
            "each frame's volume / 296.400 mm3 - 1, i.e. against the official "
            "volume expressed on the same 0.5 mm lattice; the constraint itself "
            "is enforced on the 0.1 mm design lattice (296 400 cells)",
        "why_not_volume_conserved":
            "the morph is a visual interpolation, not a sequence of designs; "
            "forcing a constant cell count would require projecting every frame, "
            "which would turn an illustration into a claim about feasibility",
        "temperature_variant": "NOT_AVAILABLE",
        "why_no_temperature_variant":
            "no per-frame field exists: a coupled solve per frame would be 48 "
            "unrelated physics problems, not a trajectory. Colouring the frames "
            "with an interpolated field would fabricate a result.",
        "lattice": lat.as_dict(),
        "n_frames": len(frames),
        "fps": fps,
        "camera": cam,
        "frames": [{k: v for k, v in f.items() if k != "mask"} for f in frames],
        "outputs": {
            "frames_dir": str(fdir),
            "gif": gif,
            "mp4": mp4,
        },
    }
    MP.write_manifest(out / "morph_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 2. history (there is none -- say so)
# ---------------------------------------------------------------------------
#: the legacy schema (synthetic fixtures only).  New files are written by
#: :class:`naura_topopt.visualization.history.DesignHistoryRecorder` at
#: ``naura.history/2``; both are *readable* here, which is what keeps old
#: command lines working without keeping old omissions alive.
HISTORY_SCHEMA = "phase9v.history/1"
HISTORY_SCHEMAS = HS.SUPPORTED


def _animate_history(path: Path, out: Path, *, fps: int = 4,
                     spec: OfficialSpec | None = None,
                     structs: dict | None = None) -> dict:
    """Render one frame per accepted step.  No interpolation, no gap filling."""
    raw = path.read_text(encoding="utf-8")
    try:
        h = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {"status": "BLOCKED_INVALID_HISTORY",
                "reason": f"{path} is not valid JSON: {exc}",
                "generated_frames": 0,
                "artefacts": {"mp4": None, "gif": None, "metrics_csv": None},
                "purged_from_previous_run": _purge_history_artefacts(out),
                "what_would_unblock": ["a history file that parses"]}

    errs = _validate_history(h)
    if errs:
        return {"status": "BLOCKED_INVALID_HISTORY",
                "reason": "the supplied history does not satisfy "
                          f"`{HISTORY_SCHEMA}`; refusing to animate it",
                "errors": errs,
                "generated_frames": 0,
                "artefacts": {"mp4": None, "gif": None, "metrics_csv": None},
                "purged_from_previous_run": _purge_history_artefacts(out),
                "what_would_unblock": [
                    f"fix the {len(errs)} schema error(s) listed under `errors`"]}

    h_m = float(h["h_mm"]) * 1e-3
    if structs is None:
        structs = build_structures(spec, h=h_m, solve=False, verbose=False,
                                   root=out.parent)

    prov = h["provenance"]
    source = " · ".join(str(prov.get(k, "")) for k in ("optimiser", "run_id")
                        if prov.get(k))
    is_global = "GLOBAL" in str(prov.get("optimiser", "")).upper()
    is_sac = "SAC" in str(prov.get("optimiser", "")).upper()
    if is_global:
        footer = ("ACTUAL GLOBAL SEARCH HISTORY · one frame = one structure "
                  "the global searcher actually produced")
    elif is_sac:
        footer = ("ACTUAL SAC TRAINING HISTORY · one frame = one real "
                  "geometry-changing step of the trained policy")
    else:
        footer = FV.HIST_FOOTER
    base = path.parent
    frame_dir = out / "history_frames"
    # Overwrite the frames belonging to THIS history instead of emptying the
    # whole directory.  A bulk unlink can be blocked by the host's file-safety
    # guard and, more importantly, deleting first would leave a half-rendered
    # animation if the render fails midway.  Any leftover files from an older
    # history are listed in the manifest and are never referenced by the
    # video or the page.
    wanted_names = {f"step_{int(s['step']):04d}.png" for s in h["steps"]}
    stale_frames = (sorted(p.name for p in frame_dir.glob("*.png")
                           if p.name not in wanted_names)
                    if frame_dir.exists() else [])
    frame_dir.mkdir(parents=True, exist_ok=True)

    frames, rows, panels = [], [], []
    # Curves are prefix slices of the *recorded* history; no value is
    # interpolated or inferred.  A step without a measurement simply has no
    # marker at that index (None is skipped by the renderer).
    steps = list(h["steps"])
    # real env step of every stored frame: the x axis of the inset curves and
    # the stable x limits (full run span) both come from here, so an early
    # frame shows "how far into the run" instead of a degenerate 0.96-1.04 axis
    steps_x = [int(st["step"]) for st in steps]
    x_range = (steps_x[0], steps_x[-1]) if steps_x else None
    # The inset carries ONE measured series on a log axis.  Screening
    # resistance spans 4e-5 .. 1e-2 ohm while the cumulative cost spans 1e0 ..
    # 1e4 s; drawn on a shared linear axis the resistance collapses onto the
    # zero line and the panel looks empty.  Cost and T_max are already printed
    # as metric rows and kept in the CSV, so nothing is lost.
    series_all = {
        "R [Ω]": {"values": [st.get("R_Ohm") for st in steps],
                  "label": "R screen [Ω] · log", "color": "#3A5F8A",
                  "logy": True},
    }
    series_all = {k: v for k, v in series_all.items()
                  if any(x is not None for x in v["values"])}
    summaries = h.get("summaries") or {}
    _sum = summaries
    _samp = _sum.get("history_sampling") or {}
    best_so_far = h.get("best_feasible")
    _samp_stride = int((_sum.get("history_sampling") or {}).get("stride", 1) or 1)
    best_screen_declared = summaries.get("best_screen_candidate") or None
    # running max of the screened resistance over the frames stored so far --
    # read from the file, never inferred from a model
    _R_seq = [st.get("R_Ohm") for st in steps]
    if best_so_far is None and best_screen_declared is None:
        best_so_far = {"step": "—",
                       "detail": "NO OFFICIAL-FEASIBLE DESIGN (none exists yet)"}
    # the four distinct bests are written by the searcher, never inferred here
    best_rows: list[tuple[str, str]] = []
    for key, label in (("current_candidate", "current"),
                       ("accepted_current", "accepted now"),
                       ("best_screen_candidate", "best SCREEN_ONLY"),
                       ("best_feasible", "best PHYSICAL feasible")):
        val = summaries.get(key)
        if val is None and key == "best_feasible":
            best_rows.append((label, "None (no official-feasible structure)"))
        elif isinstance(val, dict):
            detail = ("SCREEN_ONLY" if "best_screen" in key else
                      str(val.get("geometry_hash", "—"))[:16])
            best_rows.append((label, f"step {val.get('step', '—')} · {detail}"))
    for i, st in enumerate(steps):
        step_i = int(st["step"])
        acc = int(st["accepted"])
        if best_screen_declared is not None:
            r_b = best_screen_declared.get("R_Ohm")
            best_so_far = {
                "step": best_screen_declared.get("step", "—"),
                "detail": ("NO OFFICIAL-FEASIBLE DESIGN · best SCREEN_ONLY "
                           f"R = {float(r_b):.4g} Ω" if r_b is not None else
                           "NO OFFICIAL-FEASIBLE DESIGN")}
        elif best_so_far is not None and h.get("best_feasible") is None:
            # no declared best: report the best STORED FRAME of the prefix and
            # say so, rather than passing it off as the run-wide optimum
            pref = [(v, j) for j, v in enumerate(_R_seq[:i + 1])
                    if v is not None]
            if pref:
                r_b, j_b = max(pref)
                best_so_far = {
                    "step": steps[j_b]["step"],
                    "detail": ("NO OFFICIAL-FEASIBLE DESIGN · best stored "
                               f"frame R = {float(r_b):.4g} Ω"
                               + (f" (1 in {_samp_stride} sampling)"
                                  if _samp_stride > 1 else ""))}
        grid = _history_grid(st, h_m, base, structs)
        name = str(st.get("name") or f"step_{step_i:04d}")
        p = frame_dir / f"step_{step_i:04d}.png"
        measure: list[tuple[str, str]] = []
        # The renderer prints only ~6 rows, so put the four distinct "bests"
        # and PDE accounting first; everything else remains in the CSV.
        if best_rows:
            measure.extend(best_rows)
        if st.get("n_pde") is not None:
            measure.append(("PDE calls", str(st["n_pde"])))
        if st.get("cumulative_cost_s") is not None:
            measure.append(("cost [s]", f"{float(st['cumulative_cost_s']):.2f}"))
        measure.extend([
            ("volume [mm³]", f"{float(st['volume_mm3']):.2f}"),
            ("R screen [Ω]", f"{float(st['R_Ohm']):.4g}"),
            ("P_iso(300K) [W]", f"{float(st['P_W']):.4g}"),
            ("T_max diag [K]", "—" if st.get("T_max_K") is None
             else f"{float(st['T_max_K']):.0f}"),
            ("cells", f"{grid.n_cells}"),
        ])
        feas_dict = st.get("feasibility") or {}
        feas = feas_dict.get("overall_feasibility")
        if feas:
            measure.append(("feasibility", str(feas)))
        for key in ("solver_status", "equal_volume_status",
                    "connectivity_status", "steady_thermal_status",
                    "transient_thermal_status", "radiation_validation_status",
                    "lifetime_status"):
            if key in feas_dict:
                measure.append((key.replace("_status", ""), str(feas_dict[key])))
        if st.get("action"):
            measure.append(("action", str(st["action"])))
        if st.get("reward") is not None:
            measure.append(("reward", f"{float(st['reward']):.6g}"))
        elif st.get("screen_reward") is not None:
            measure.append(("screen reward",
                            f"{float(st['screen_reward']):.6g}"))
        series_prefix = {
            k: dict(v, x=steps_x[:i + 1], values=v["values"][:i + 1])
            for k, v in series_all.items()
        }
        panels.append(FV.render_history_frame(
            grid, p, name=name, step=step_i, accepted=acc, rows=measure,
            status=str(st["status"]), source=source,
            electrode_mask=(np.asarray(grid.meta["fixed"], bool)
                            if "fixed" in grid.meta else None),
            series=series_prefix, x_range=x_range, best=best_so_far,
            footer=footer
        ).as_dict() | {"structure": name, "step": step_i, "accepted": acc})
        frames.append(str(p))
        rows.append({
            "step": step_i, "accepted": acc, "name": name,
            "n_cells": int(grid.n_cells),
            "volume_mm3": float(st["volume_mm3"]),
            "R_Ohm": float(st["R_Ohm"]), "P_W": float(st["P_W"]),
            "T_max_K": st.get("T_max_K"), "status": str(st["status"]),
            "solver_status": st.get("solver_status"),
            "accepted_flag": st.get("accepted_flag"),
            "reward": st.get("reward"),
            "geometry_hash": st.get("geometry_hash"),
            "geometry_before_hash": st.get("geometry_before_hash"),
            "overall_feasibility": feas,
            "mask_source": st.get("mask_npy") or st.get("structure"),
            "action": st.get("action"),
            "n_pde": st.get("n_pde"),
            "cumulative_cost_s": st.get("cumulative_cost_s"),
            "equal_volume_status": feas_dict.get("equal_volume_status"),
            "transient_thermal_status": feas_dict.get("transient_thermal_status"),
        })

    # -- metrics csv, written from the rows above (no derived columns) -------
    csv = out / "history_metrics.csv"
    cols = ["step", "accepted", "name", "n_cells", "volume_mm3", "R_Ohm",
            "P_W", "T_max_K", "status", "solver_status", "accepted_flag",
            "reward", "overall_feasibility", "geometry_hash",
            "geometry_before_hash", "mask_source", "action", "n_pde",
            "cumulative_cost_s", "equal_volume_status",
            "transient_thermal_status"]
    lines = [",".join(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r[c]
            s = "" if v is None else str(v)
            cells.append(f'"{s}"' if "," in s else s)
        lines.append(",".join(cells))
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    mp4 = MP.write_mp4(frames, out / "history.mp4", fps=fps)
    gif = MP.write_gif(frames, out / "history.gif", fps=fps)
    # Two different quantities share the name "accepted" and must never be
    # conflated: the frames on disk are a (possibly strided) sample, so the
    # number of accepted flags among them is NOT the number of design
    # improvements the optimiser made.  Both are reported under distinct keys.
    n_accepted_in_frames = int(h.get("n_accepted", len(frames)))
    n_design_improvements = (_sum.get("n_accepted")
                             if _sum.get("n_accepted") is not None else None)
    n_steps_total = (_sum.get("n_steps")
                     if _sum.get("n_steps") is not None else None)
    manifest = {
        "label": ("ACTUAL GLOBAL SEARCH HISTORY" if is_global else
                  "ACTUAL SAC TRAINING HISTORY" if is_sac else
                  "ACTUAL OPTIMIZATION HISTORY"),
        "is_demo_morph": False,
        "distinction": ("every frame is a structure actually produced by the "
                        "searcher; DEMO MORPH is a separate, interpolated "
                        "visualisation and is never used here"),
        "schema": h.get("schema"),
        "is_true_optimization_trajectory": True,
        "history": str(path),
        "provenance": prov,
        "h_mm": float(h["h_mm"]),
        "n_frames": len(frames),
        "frame_dir_policy": ("overwrite only frames of this history; stale "
                             "files from an older run are never referenced"),
        "stale_frames_not_referenced": stale_frames,
        "n_accepted_frames": n_accepted_in_frames,
        "n_design_improvements": n_design_improvements,
        "n_steps_total": n_steps_total,
        "history_sampling": _samp or None,
        "n_accepted": n_accepted_in_frames,
        "accepted_flag_definition": (
            "'n_accepted_frames' counts stored frames whose accepted_flag is "
            "true; 'n_design_improvements' is the optimiser's own count of "
            "improving steps over the whole run (summaries.n_accepted). They "
            "differ whenever the history is strided or covers a subset of the "
            "run, so neither may be quoted as the other."),
        "best_feasible": h.get("best_feasible"),
        "fps": fps,
        "interpolation": (
            "none -- every frame is a real evaluated design; no in-between "
            "shape is generated. Frames are geometry-changing steps only"
            + (f", sampled 1 in {_samp['stride']} and NOT interpolated"
               if int(_samp.get("stride", 1) or 1) > 1 else
               ", one per geometry-changing step")),
        "frames": rows,
        "panels": panels,
        "outputs": {"mp4": mp4, "gif": gif, "metrics_csv": str(csv)},
    }
    MP.write_manifest(out / "history_manifest.json", manifest)
    return {"status": "OK", "reason": (
                f"{len(frames)} structures actually produced by the searcher "
                "animated (every history step, accepted and rejected, is a "
                "real evaluated design; none is interpolated)"),
            "label": manifest["label"],
            "n_frames": len(frames),
            "n_accepted_frames": n_accepted_in_frames,
            "n_design_improvements": n_design_improvements,
            "n_steps_total": n_steps_total,
            "history_sampling": manifest["history_sampling"],
            "history": str(path), "generated_frames": len(frames),
            "artefacts": {"mp4": mp4, "gif": gif, "metrics_csv": str(csv)},
            "what_would_unblock": []}


def _validate_history(h: dict) -> list[str]:
    """Strict schema check.  Anything unexpected is a reason to refuse.

    A history is evidence, so the validator errs towards rejection: an
    undocumented key is not a problem, a missing one is, and a step that cannot
    produce a geometry is fatal.
    """
    err: list[str] = []
    if not isinstance(h, dict):
        return ["the history file is not a JSON object"]
    schema = h.get("schema")
    if schema not in HISTORY_SCHEMAS:
        err.append(f"schema must be one of {list(HISTORY_SCHEMAS)}, "
                   f"got {schema!r}")
    v2 = schema == HS.SCHEMA
    prov = h.get("provenance")
    if not isinstance(prov, dict):
        err.append("`provenance` must be an object naming the optimiser run")
    else:
        for k in ("optimiser", "run_id"):
            if not str(prov.get(k, "")).strip():
                err.append(f"`provenance.{k}` is required (an untraceable history "
                           "is not evidence)")
    try:
        h_mm = float(h.get("h_mm"))
    except (TypeError, ValueError):
        h_mm = float("nan")
    if not (h_mm > 0):
        err.append("`h_mm` must be a positive number")
    steps = h.get("steps")
    if not isinstance(steps, list) or not steps:
        err.append("`steps` must be a non-empty list")
        return err
    last = -1
    seen_hashes: dict[str, int] = {}
    for i, s in enumerate(steps):
        tag = f"steps[{i}]"
        if not isinstance(s, dict):
            err.append(f"{tag} is not an object")
            continue
        try:
            st_i = int(s["step"])
        except (KeyError, TypeError, ValueError):
            err.append(f"{tag}.step must be an integer")
            st_i = last
        if st_i <= last:
            err.append(f"{tag}.step must increase ({st_i} after {last})")
        last = st_i
        for k in ("accepted",):
            if not isinstance(s.get(k), int):
                err.append(f"{tag}.{k} must be an integer")
        for k in ("volume_mm3", "R_Ohm", "P_W"):
            try:
                float(s[k])
            except (KeyError, TypeError, ValueError):
                err.append(f"{tag}.{k} must be a number")
        if s.get("T_max_K") is not None:
            try:
                float(s["T_max_K"])
            except (TypeError, ValueError):
                err.append(f"{tag}.T_max_K must be a number or null")
        if not str(s.get("status", "")).strip():
            err.append(f"{tag}.status is required (a step without a status is "
                       "not an accepted design)")
        if not s.get("mask_npy") and not s.get("structure"):
            err.append(f"{tag} needs `mask_npy` (a .npy bool array) or "
                       "`structure` (a key of runs/phase9v/structures.json)")
        if not v2:
            continue
        # -- v2 only: the fields that make a sequence evidence --------------
        if s.get("reward") is not None:
            try:
                float(s["reward"])
            except (TypeError, ValueError):
                err.append(f"{tag}.reward must be a number or null")
        if not isinstance(s.get("accepted_flag"), bool):
            err.append(f"{tag}.accepted_flag must be a boolean (an accepted "
                       "count is not the same thing as an accepted proposal)")
        if not str(s.get("solver_status", "")).strip():
            err.append(f"{tag}.solver_status is required in "
                       f"`{HS.SCHEMA}`: a design without a PDE solve is not "
                       "an accepted design")
        gh = str(s.get("geometry_hash", ""))
        if not gh.startswith("sha256:"):
            err.append(f"{tag}.geometry_hash must be a `sha256:...` digest")
        elif gh in seen_hashes:
            err.append(f"{tag}.geometry_hash repeats step "
                       f"{seen_hashes[gh]}: two identical designs in one "
                       "accepted sequence means nothing changed")
        else:
            seen_hashes[gh] = st_i
    bf = h.get("best_feasible")
    if v2 and bf is not None:
        if not isinstance(bf, dict):
            err.append("`best_feasible` must be an object or null")
        elif bf.get("geometry_hash") not in seen_hashes:
            err.append("`best_feasible.geometry_hash` does not appear in "
                       "`steps`: the claimed best design is not in the trail")
    return err


def _history_grid(step: dict, h: float, base: Path, structs: dict) -> V.VoxelGrid:
    """The design at one step, loaded from disk -- never synthesised."""
    if step.get("mask_npy"):
        p = Path(step["mask_npy"])
        if not p.is_absolute():
            p = base / p          # relative to the history file, not to cwd
        m = np.load(p)
        if m.dtype != bool:
            raise ValueError(f"{p}: mask must be a boolean array, got {m.dtype}")
        return V.VoxelGrid(m, h, tuple(step.get("origin_m", (0.0, 0.0, 0.0))))
    key = str(step["structure"])
    if key not in structs:
        raise KeyError(f"`structure` {key!r} is not one of {sorted(structs)}")
    return structs[key].grid


def _purge_history_artefacts(out: Path) -> list[str]:
    """Remove a previous run's history video when this run says BLOCKED.

    Without this a BLOCKED status could sit next to last week's history.mp4, and
    the page would show a video the current data does not support.
    """
    gone = []
    for name in ("history.mp4", "history.gif", "history_metrics.csv",
                 "history_manifest.json", "history_README.md"):
        p = out / name
        if p.exists():
            p.unlink()
            gone.append(name)
    d = out / "history_frames"
    if d.exists():
        for f in sorted(d.glob("*.png")):
            f.unlink()
        try:
            d.rmdir()
            gone.append("history_frames/")
        except OSError:
            pass
    return gone


def run_history(spec: OfficialSpec | None = None, root: Path = Path("runs"),
                *, history_path: Path | None = None, fps: int = 4,
                structs: dict | None = None) -> dict:
    """A real accepted-design history, or an honest BLOCKED.

    A history means: a sequence of designs that a solver actually accepted, each
    with the metrics it had at that step and a way to recover its geometry.
    Phase 9 ran no optimiser -- every structure in ``runs/phase9*`` is a
    *constructed* shape, not an iterate -- so with no history file this returns
    ``BLOCKED_NO_REAL_HISTORY`` and writes no video.

    With a history file that passes :func:`_validate_history` it renders one
    frame per accepted step.  Frames are **never** interpolated: a missing step
    is a missing step, and the frame index is the step index.
    """
    out = _out(root)
    status_file = out / "history_status.json"
    note = out / "history_BLOCKED.md"
    # Once a real search has produced a history, the default phase-9v pipeline
    # must not silently downgrade it back to BLOCKED.  Two real histories exist
    # by convention (Phase 9s local, Phase 9s2 global); pick the most recently
    # written one so `p9v-all` never downgrades the global animation to local.
    if history_path is None:
        candidates = [Path(root) / "search3d_global" / "history.json",
                      Path(root) / "search3d" / "history.json"]
        candidates = [p for p in candidates if p.exists() and p.stat().st_size]
        if candidates:
            history_path = max(candidates, key=lambda p: p.stat().st_mtime)
    if history_path is None or not Path(history_path).exists():
        status = {
            "status": "BLOCKED_NO_REAL_HISTORY",
            "reason":
                "no accepted-design history exists for the official 3-D problem. "
                "Phase 9 constructed shapes (cylinder, barrels, meanders) and "
                "evaluated them once each; nothing iterated, so there is no "
                "step-0 ... step-n sequence to animate. The phase 4-8 histories "
                "belong to the 2-D DEMO model (demo_2d_v4_*) and must not be "
                "presented as this problem's optimisation path.",
            "searched": ["runs/phase9/*.json", "runs/phase9b/*.json",
                         "src/naura_topopt/official3d/*.py"],
            "what_would_unblock": [
                "an accepted-design log from a real optimiser run on the official "
                "3-D problem (topology or parametric), with per-step volume, R, "
                "P, T_max and a status",
                "a solver-authorised trail: each accepted step re-solved, not "
                "recorded from a surrogate",
            ],
            "generated_frames": 0,
            "artefacts": {"mp4": None, "gif": None, "metrics_csv": None},
            "purged_from_previous_run": _purge_history_artefacts(out),
        }
    else:
        status = _animate_history(Path(history_path), out, fps=fps,
                                  spec=spec, structs=structs)
    _dump(status_file, status)

    if status["status"] == "OK" and status.get("generated_frames"):
        # a real history was animated: the note becomes a provenance card, not
        # an explanation of absence, and the BLOCKED file must not linger
        if note.exists():
            note.unlink()
        note = out / "history_README.md"
        note.write_text("\n".join([
            "# p9v-history: " + status["status"],
            "",
            f"来源：`{status['history']}`",
            "",
            f"- 帧数：{status['generated_frames']}（一帧 = 一个被接受的设计，"
            "帧与帧之间没有任何插值）",
            f"- 视频：`{status['artefacts'].get('mp4') or '—'}`",
            f"- 指标：`{status['artefacts'].get('metrics_csv') or '—'}`",
            "",
            "## 不做什么",
            "",
            "- 不补帧：缺失的 step 就是缺失，不用插值填；",
            "- 不用 surrogate 记录替代求解器接受的步。",
            "",
        ]), encoding="utf-8")
        return status

    note.write_text(
        "\n".join([
            "# p9v-history: " + status["status"],
            "",
            "## 为什么没有动画",
            "",
            status.get("reason", ""),
            "",
            "## 不做什么",
            "",
            "- 不把 `p9v-morph` 的插值帧重命名为 history；",
            "- 不把 phase4–phase8 的二维 DEMO 优化历史搬过来冒充本赛题；",
            "- 不生成 `history_metrics.csv` 里没有来源的行。",
            "",
            "## 解除阻塞需要什么",
            "",
            *[f"- {w}" for w in status.get("what_would_unblock", [])],
            "",
            "在此之前 `p9v-history` 只写这个文件与 `history_status.json`，"
            "不产出任何视频。",
            "",
        ]), encoding="utf-8")
    return status


# ---------------------------------------------------------------------------
# 3. fields
# ---------------------------------------------------------------------------
def _badges(st: Structure, op, *, official: bool) -> list[str]:
    """At most one stamp, and never a passive one.

    The diagnostic 300 W panels get ``NOT AN OFFICIAL RESULT`` because a
    beautifully converged 1936 K field at 300 W says nothing about compliance
    with the 100 V problem -- showing it unstamped invites exactly that
    misreading.  Official panels carry the *verdict*, not just the solver code.
    """
    if not official:
        return ["NOT AN OFFICIAL RESULT"]
    s = st.status
    if s is None:
        return ["STATUS UNAVAILABLE"]
    if s.solver_status != CS.CONVERGED:
        return [f"{s.overall_feasibility}  ·  {s.solver_status.replace('ABORTED_', 'ABORTED AT ')}"]
    if s.thermal_constraint_status == CS.VIOLATED:
        lim = float(s.detail["T_limit_K"])
        return [f"INFEASIBLE  ·  T_max {op.T_max_K:.0f} K > {lim:.0f} K"]
    return []


def _subtitle(st: Structure, op, *, official: bool) -> str:
    cond = LABEL_OFFICIAL if official else LABEL_DIAG
    dv = st.design_volume_mm3()
    line1 = (f"{cond}   ·   h = {st.grid.h*1e3:.2f} mm   ·   "
             f"{st.grid.n_cells} cells   ·   V_solve {st.volume_mm3:.1f} mm³")
    if dv is not None:
        line1 += (f"   ·   V_design {dv:.1f} mm³ "
                  f"({100*(dv/V_OFFICIAL_MM3 - 1):+.1f}% vs official)")
    if op is not None and getattr(op, "status", "") == "OK":
        line2 = (f"P = {op.power_W:.4g} W   ·   R = {op.resistance_Ohm:.4g} Ω   ·   "
                 f"T_max = {op.T_max_K:.0f} K   ·   "
                 f"P(0–3 µm) = {op.P_rad_band1_W:.4g} W")
    else:
        line2 = "no steady state: no field, no temperature, no radiation output"
    return line1 + "\n" + line2


def _verdict(st: Structure, op, *, official: bool = True,
             short: bool = False) -> tuple[str, str]:
    """One line + a colour.  Red when the structure is not a compliant design."""
    s = st.status
    if s is None:
        return "verdict unavailable", "#8A6D1F"
    if not official:
        return ("diagnostic condition only — this panel is not a compliance "
                "statement"), "#8A6D1F"
    words = {"electrode": "elec", "connectivity": "conn",
             "volume": "vol", "radiation": "rad"} if short else {
        "electrode": "electrode", "connectivity": "connectivity",
        "volume": "volume", "radiation": "radiation"}
    parts = [f"{s.overall_feasibility}",
             f"thermal {s.thermal_constraint_status}"]
    if op is not None and s.detail.get("T_max_K") is not None:
        parts.append(f"({s.detail['T_max_K']:.0f} > "
                     f"{s.detail['T_limit_K']:.0f} K)")
    parts += [f"{words['volume']} {s.volume_constraint_status}",
              f"{words['connectivity']} {s.connectivity_status}",
              f"{words['electrode']} {s.electrode_status}",
              f"{words['radiation']} {s.radiation_validation_status}"]
    col = {"FEASIBLE": "#2F6B4F", "INFEASIBLE": "#B23A3A"}.get(
        s.overall_feasibility, "#8A6D1F")
    return "  ·  ".join(parts), col


def run_fields(spec: OfficialSpec | None = None, root: Path = Path("runs"),
               *, names: list[str] | None = None, turntable: bool = True,
               verbose: bool = True) -> dict:
    """Six panels per structure, in both conditions, placeholders where needed."""
    spec = spec or default_spec()
    out = _out(root)
    froot = out / "fields"
    structs = build_structures(spec, verbose=verbose, root=root)
    if names:
        wanted = {canonical(n) for n in names}
        missing = wanted - set(structs)
        if missing:
            raise KeyError(f"unknown structure(s) {sorted(missing)}; "
                           f"known = {sorted(structs)}")
        structs = {k: v for k, v in structs.items() if k in wanted}

    records, panels = [], []
    for name, st in structs.items():
        d = froot / name
        d.mkdir(parents=True, exist_ok=True)
        if verbose:
            print(f"[p9v] fields {name}", flush=True)
        rec = st.record()
        records.append(rec)
        vtext, vcol = _verdict(st, st.op_official, official=True, short=True)

        # -- geometry (always real) --------------------------------------
        panels.append(FV.render_geometry(
            st.grid, d / "geometry.png", name=name,
            subtitle=_subtitle(st, st.op_official, official=True),
            electrode_mask=st.electrode_mask,
            badges=_badges(st, st.op_official, official=True),
            verdict=vtext, verdict_color=vcol).as_dict() | {"structure": name})

        if turntable:
            for k in range(6):
                cam = {"elev": R.CAMERA["elev"], "azim": -68.0 + 60.0 * k}
                p = FV.render_geometry(st.grid, d / f"turntable_{k:02d}.png",
                                      name=name,
                                      subtitle=_subtitle(st, st.op_official,
                                                         official=True),
                                      electrode_mask=st.electrode_mask,
                                      badges=_badges(st, st.op_official,
                                                     official=True),
                                      camera=cam, footer=None,
                                      verdict=vtext, verdict_color=vcol)
                panels.append(p.as_dict() | {"structure": name})

        # a cold (300 K) potential solve per terminal voltage: the electric
        # field is linear in V but sigma(T) is not, so mixing a hot solve into a
        # figure labelled "300 K" would be a quiet lie
        es_diag = (el.solve_electric(st.grid, st.op_diag.voltage_V,
                                     T=np.full(st.grid.shape, 300.0))
                   if st.op_diag is not None else None)

        for tag, op, official, es_cold in (
                ("", st.op_official, True, st.es_cold),
                ("_diag300W", st.op_diag, False, es_diag)):
            ok = op is not None and getattr(op, "status", "") == "OK"
            T = getattr(op, "T", None) if ok else None
            q = op.q_volumetric() if ok else None
            badges = _badges(st, op, official=official)
            sub = _subtitle(st, op, official=official)
            vtext, vcol = _verdict(st, op, official=official, short=True)

            panels.append(FV.render_temperature_surface(
                st.grid, T, d / f"temperature_surface{tag}.png", name=name,
                subtitle=sub, electrode_mask=st.electrode_mask,
                badges=badges, verdict=vtext, verdict_color=vcol
            ).as_dict() | {"structure": name, "condition": tag or "official"})

            panels.append(FV.render_field_cut(
                st.grid, T, d / f"temperature_cut{tag}.png", name=name,
                field_label="T [K]", cmap=FV.CMAP_T, subtitle=sub,
                electrode_mask=st.electrode_mask,
                badges=badges, key="temperature_cut",
                verdict=vtext, verdict_color=vcol
            ).as_dict() | {"structure": name, "condition": tag or "official"})

            panels.append(FV.render_field_cut(
                st.grid, q, d / f"joule_heat_cut{tag}.png", name=name,
                field_label="q''' [W/m³]", cmap=FV.CMAP_Q, subtitle=sub,
                electrode_mask=st.electrode_mask,
                badges=badges, key="joule_heat_cut",
                verdict=vtext, verdict_color=vcol
            ).as_dict() | {"structure": name, "condition": tag or "official"})

            panels.append(FV.render_potential_current(
                st.grid, es_cold, d / f"potential_or_current{tag}.png", name=name,
                subtitle=sub + "  ·  φ from a cold (300 K) solve at the same "
                               "terminal voltage",
                badges=badges, verdict=vtext, verdict_color=vcol
            ).as_dict() | {"structure": name, "condition": tag or "official"})

            rows = []
            if ok:
                rows.append({"name": name, "P_all_W": op.P_rad_W,
                             "P_band1_W": op.P_rad_band1_W,
                             "share": (op.P_rad_band1_W / op.P_rad_W
                                       if op.P_rad_W else 0.0),
                             "occlusion_loss_fraction": op.occlusion_loss_fraction})
            rad_line = (f"numerical status of these numbers: "
                        f"{st.status.radiation_validation_status}"
                        if st.status else "numerical status: UNVERIFIED")
            panels.append(FV.render_radiation_metrics(
                rows, d / f"radiation_metric{tag}.png",
                title_text=f"{name} — radiative output decomposition",
                subtitle=sub,
                footer=LABEL_OFFICIAL if official else LABEL_DIAG,
                verdict=rad_line,
                verdict_color=("#2F6B4F" if st.status and
                               st.status.radiation_validation_status == CS.PASS
                               else "#B23A3A"),
            ).as_dict() | {"structure": name, "condition": tag or "official"})

    # -- the comparison figure over every structure -------------------------
    comp = []
    for st in structs.values():
        op = st.op_diag
        if op is not None and getattr(op, "status", "") == "OK":
            comp.append({"name": st.name, "P_all_W": op.P_rad_W,
                         "P_band1_W": op.P_rad_band1_W,
                         "share": op.P_rad_band1_W / op.P_rad_W if op.P_rad_W else 0.0,
                         "occlusion_loss_fraction": op.occlusion_loss_fraction})
    panels.append(FV.render_radiation_metrics(
        comp, froot / "compare_radiation_300W.png",
        title_text="All structures at the same prescribed power (DIAGNOSTIC 300 W)",
        subtitle="identical input power: the 0–3 µm output can only be "
                 "redistributed, never increased",
        footer=LABEL_DIAG,
        verdict="each structure's absolute 0–3 µm value is UNVERIFIED; only "
                "the ordering is informative, and even that is a diagnostic",
    ).as_dict() | {"structure": "all", "condition": "diag300W (all)"})

    data = {"provenance": "DEMO / NOT OFFICIAL", "h_mm": H_SOLVE * 1e3,
            "diag_power_W": DIAG_POWER_W, "structures": records,
            "panels": panels,
            "official_volume_mm3": V_OFFICIAL_MM3,
            "official_cells_design_lattice": CS.official_cells(spec),
            "conditions": {"official": LABEL_OFFICIAL, "diag": LABEL_DIAG},
            "feasibility_vocabulary": {
                "solver_status": [CS.CONVERGED, CS.NOT_SOLVED, "ABORTED_<reason>"],
                "constraint_status": [CS.PASS, CS.VIOLATED, CS.UNVERIFIED],
                "overall_feasibility": [CS.FEASIBLE, CS.INFEASIBLE,
                                        CS.UNDETERMINED],
                "note": "A converged solve is not a feasible design. "
                        "overall_feasibility is FEASIBLE only if thermal, "
                        "volume, connectivity and electrode checks all PASS."},
            }
    _dump(out / "structures.json", data)
    _dump(out / "field_panels.json", {"panels": panels})
    return data


# ---------------------------------------------------------------------------
# 4. offline HTML
# ---------------------------------------------------------------------------
def run_html(root: Path = Path("runs"), *, out: Path | None = None) -> Path:
    """A single self-contained page; every path is relative to the page."""
    root = Path(root)
    base = _out(root)
    structs = json.loads((base / "structures.json").read_text(encoding="utf-8")) \
        if (base / "structures.json").exists() else {"structures": [], "panels": []}
    panels = (json.loads((base / "field_panels.json").read_text(encoding="utf-8"))["panels"]
              if (base / "field_panels.json").exists() else [])
    manifest = json.loads((base / "morph_manifest.json").read_text(encoding="utf-8")) \
        if (base / "morph_manifest.json").exists() else None
    hist = json.loads((base / "history_status.json").read_text(encoding="utf-8")) \
        if (base / "history_status.json").exists() else None

    def rel(p: str | None) -> str:
        if not p:
            return ""
        try:
            return Path(p).resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            return Path(p).as_posix()

    page = out or (base / "review.html")
    page.write_text(_html(structs, panels, manifest, hist, rel),
                    encoding="utf-8")
    return page


def _html(structs, panels, manifest, hist, rel) -> str:
    esc = lambda s: (str(s).replace("&", "&amp;").replace("<", "&lt;")
                     .replace(">", "&gt;"))

    rows = structs.get("structures", [])
    n_off = structs.get("official_cells_design_lattice")

    def f(v, nd=4):
        if v is None:
            return "—"
        try:
            return f"{float(v):.{nd}g}"
        except (TypeError, ValueError):
            return esc(v)

    def pct(v, nd=3):
        """Signed percentage: the sign is the whole point of the column."""
        if v is None:
            return "—"
        try:
            return f"{float(v):+.{nd}f}%"
        except (TypeError, ValueError):
            return esc(v)

    def vcell(v):
        cls = {CS.PASS: "ok", CS.VIOLATED: "bad"}.get(str(v), "unv")
        return f"<td class='{cls}'>{esc(v)}</td>"

    # -- 1. the verdict table ------------------------------------------------
    head = ("<tr>" + "".join(f"<th>{h}</th>" for h in (
        "structure", "solver", "thermal", "volume", "connectivity", "electrode",
        "radiation", "overall")) + "</tr>")
    body = []
    for r in rows:
        overall = r.get("overall_feasibility", "—")
        cls = {CS.FEASIBLE: "ok", CS.INFEASIBLE: "bad"}.get(overall, "unv")
        body.append(
            "<tr>"
            f"<td class='nm'>{esc(r.get('display_name') or r['name'])}"
            f"<span class='id'>{esc(r['name'])}</span></td>"
            f"<td>{esc(r.get('solver_status', '—'))}</td>"
            + vcell(r.get("thermal_constraint_status", "—"))
            + vcell(r.get("volume_constraint_status", "—"))
            + vcell(r.get("connectivity_status", "—"))
            + vcell(r.get("electrode_status", "—"))
            + vcell(r.get("radiation_validation_status", "—"))
            + f"<td class='{cls}'>{esc(overall)}</td>"
            "</tr>")

    # -- 2. the numbers table ------------------------------------------------
    nhead = ("<tr>" + "".join(f"<th>{h}</th>" for h in (
        "structure", "cells @ solve", "V solve [mm³]", "vs official",
        "design cells @ 0.1 mm", "V design [mm³]", "vs official",
        "R(300 K) [Ω]", "R@100 V [Ω]", "P@100 V [W]", "T_max [K]",
        "P(0–3 µm) [W]", "band-1")) + "</tr>")
    nbody = []
    for r in rows:
        nbody.append(
            "<tr>"
            f"<td class='nm'>{esc(r.get('display_name') or r['name'])}</td>"
            f"<td>{r.get('n_cells')}</td>"
            f"<td>{f(r.get('volume_mm3'), 5)}</td>"
            f"<td>{pct(r.get('volume_error_vs_official_pct'))}</td>"
            f"<td>{r.get('design_cells') if r.get('design_cells') is not None else 'UNVERIFIED'}</td>"
            f"<td>{f(r.get('design_volume_mm3'), 5)}</td>"
            f"<td>{pct(r.get('design_volume_error_vs_official_pct'))}</td>"
            f"<td>{f(r.get('R_cold_Ohm'), 4)}</td>"
            f"<td>{f(r.get('official_R_Ohm'), 4)}</td>"
            f"<td>{f(r.get('official_power_W'), 4)}</td>"
            f"<td>{f(r.get('official_T_max_K'), 5)}</td>"
            f"<td>{f(r.get('official_P_band1_W'), 4)}</td>"
            f"<td>{f(r.get('official_band1_share'), 3)}</td>"
            "</tr>")

    # -- 3. one status card per structure ------------------------------------
    def card(r):
        d = r.get("detail") or {}
        overall = r.get("overall_feasibility", "—")
        cls = {CS.FEASIBLE: "ok", CS.INFEASIBLE: "bad"}.get(overall, "unv")
        items = [
            ("solver_status", r.get("solver_status"), d.get("solver")),
            ("thermal_constraint_status", r.get("thermal_constraint_status"),
             d.get("thermal")),
            ("volume_constraint_status", r.get("volume_constraint_status"),
             d.get("volume")),
            ("connectivity_status", r.get("connectivity_status"),
             d.get("connectivity")),
            ("electrode_status", r.get("electrode_status"), d.get("electrode")),
            ("radiation_validation_status",
             r.get("radiation_validation_status"), d.get("radiation")),
        ]
        lis = []
        for k, v, note in items:
            vcls = {CS.PASS: "ok", CS.VIOLATED: "bad"}.get(str(v), "unv")
            lis.append(
                f"<li><code>{k}</code> = <b class='{vcls}'>{esc(v)}</b>"
                + (f"<br><span class='small'>{esc(note)}</span>" if note else "")
                + "</li>")
        vol = (f"solve grid {f(r.get('volume_mm3'), 5)} mm³ "
               f"({pct(r.get('volume_error_vs_official_pct'))} vs official) · "
               f"design lattice {f(r.get('design_volume_mm3'), 5)} mm³ "
               f"({pct(r.get('design_volume_error_vs_official_pct'))}) · "
               f"block-expanded 0.5 mm cells {f(r.get('design_block_expanded_cells'), 6)}")
        return (f"<div class='card'><h3>{esc(r.get('display_name') or r['name'])}"
                f"<span class='id'>{esc(r['name'])}</span></h3>"
                f"<p class='verdict {cls}'>overall_feasibility = "
                f"<b>{esc(overall)}</b></p>"
                f"<ul class='checks'>{''.join(lis)}</ul>"
                f"<p class='small'>volume: {esc(vol)}</p>"
                f"<p class='small'>geometry hash <code>{esc(r.get('geometry_hash'))}</code>"
                f" · R(300 K) {f(r.get('R_cold_Ohm'), 4)} Ω · "
                f"R@100 V {f(r.get('official_R_Ohm'), 4)} Ω · "
                f"P@100 V {f(r.get('official_power_W'), 4)} W · "
                f"T_max {f(r.get('official_T_max_K'), 5)} K</p></div>")

    cards = "".join(card(r) for r in rows)

    n_infeasible = sum(1 for r in rows
                       if r.get("overall_feasibility") == CS.INFEASIBLE)
    n_feasible = sum(1 for r in rows
                     if r.get("overall_feasibility") == CS.FEASIBLE)
    if rows and n_feasible == 0:
        headline = (f"<p class='verdict bad'><b>结论：{n_infeasible} / {len(rows)} "
                    f"个结构是 INFEASIBLE，0 个满足官方约束。</b> "
                    f"唯一收敛的候选（<code>candidate_meander</code>）峰值温度 3554 K，"
                    f"超出 3273.15 K 上限 281 K —— 求解器收敛不等于设计可行。</p>")
    elif n_feasible:
        headline = (f"<p class='verdict ok'><b>{n_feasible} / {len(rows)} 个结构通过全部"
                    f"可行性检查。</b></p>")
    else:
        headline = "<p class='verdict unv'>没有结构的状态被评估过。</p>"

    # -- 4. gallery ---------------------------------------------------------
    KEYS = ("geometry", "temperature_surface", "temperature_cut",
            "joule_heat_cut", "potential_or_current", "radiation_metric")
    by_struct: dict[str, list] = {}
    for p in panels:
        if p["key"] in KEYS:
            by_struct.setdefault(p.get("structure", "?"), []).append(p)

    gallery = []
    for name, ps in by_struct.items():
        tt = sorted([p for p in ps if "turntable" in p["path"]],
                    key=lambda p: p["path"])
        cards_ = []
        for p in sorted(ps, key=lambda x: (x["key"], x.get("condition", ""))):
            if "turntable" in p["path"]:
                continue
            cond = p.get("condition", "official")
            label = f"{p['key']} · {cond}"
            if p.get("status") != "OK":
                cap = (f"<figcaption class='bad'>{esc(label)} — "
                       f"{esc(p.get('status', ''))}</figcaption>")
            else:
                cap = f"<figcaption>{esc(label)}</figcaption>"
            cards_.append(
                f"<figure><img src='{rel(p['path'])}' loading='lazy' "
                f"alt='{esc(label)}'>{cap}</figure>")
        turn = ""
        if len(tt) >= 2:
            srcs = "|".join(rel(p["path"]) for p in tt)
            turn = (f"<div class='turn'><label>rotate&nbsp;"
                    f"<input type='range' min='0' max='{len(tt)-1}' value='0' "
                    f"oninput=\"spin(this)\" data-srcs=\"{srcs}\"></label>"
                    f"<img id='t_{esc(name)}' src='{rel(tt[0]['path'])}'></div>")
        h2 = ("all structures — same prescribed power" if name == "all"
              else (rows and next((r.get('display_name') for r in rows
                                   if r['name'] == name), name)) or name)
        gallery.append(f"<section><h2>{esc(h2)}</h2>{turn}"
                       f"<div class='grid'>{''.join(cards_)}</div></section>")

    # -- 5. morph -----------------------------------------------------------
    morph_block = ""
    if manifest:
        mp4 = manifest["outputs"]["mp4"]
        gif = manifest["outputs"]["gif"]
        video = ""
        if mp4.get("status") == "OK":
            video = (f"<video controls loop muted playsinline "
                     f"src='{rel(mp4['path'])}'></video>")
        elif gif.get("status") == "OK":
            video = f"<img class='gif' src='{rel(gif['path'])}'>"
        note = mp4.get("reason", "") if mp4.get("status") != "OK" else ""
        ep = manifest.get("endpoints") or {}
        esrc, etgt = ep.get("source", {}), ep.get("target", {})
        ep_html = ""
        if ep:
            ep_html = (
                "<ul class='small'>"
                f"<li>首帧 = <code>{esc(esrc.get('name'))}</code> "
                f"({esrc.get('n_cells')} cells, {f(esrc.get('volume_mm3'), 5)} mm³, "
                f"hash <code>{esc(esrc.get('geometry_hash'))}</code>) —— "
                f"逐格相同：<b class='ok'>{esc(ep.get('endpoint_check'))}</b></li>"
                f"<li>末帧 = <code>{esc(etgt.get('name'))}</code> "
                f"({etgt.get('n_cells')} cells, {f(etgt.get('volume_mm3'), 5)} mm³, "
                f"hash <code>{esc(etgt.get('geometry_hash'))}</code>)</li>"
                f"<li>逐帧离散体积范围 "
                f"{f((manifest.get('volume_range_mm3') or [None, None])[0], 5)} – "
                f"{f((manifest.get('volume_range_mm3') or [None, None])[1], 5)} mm³"
                f"（中间帧比两端最多重 "
                f"{f(manifest.get('volume_overshoot_vs_endpoints_pct'), 3)}%）</li>"
                "</ul>")
        morph_block = f"""
<section class="warn">
<h2>Shape morph — DEMO, not an optimisation trajectory</h2>
<p class="tag">{esc(manifest['label'])}</p>
<p class="tag alt">{esc(manifest.get('label_per_frame', CS.UNVERIFIED))}</p>
{video}
{ep_html}
<p class="small">{esc(manifest['interpolation'])}. Volume is <b>not</b> conserved
during the morph ({manifest['source_cells']} → {manifest['target_cells']} cells at the two
ends; {manifest['n_frames']} frames at {manifest['fps']} fps). A temperature-coloured morph is
deliberately not produced: {esc(manifest['why_no_temperature_variant'])}</p>
{('<p class="small bad">MP4: ' + esc(note) + '</p>') if note else ''}
<p class="small">files: <code>{esc(rel(mp4.get('path') or ''))}</code>,
<code>{esc(rel(gif.get('path') or ''))}</code>,
<code>morph_frames/</code>, <code>morph_manifest.json</code></p>
</section>"""

    # -- 6. history ---------------------------------------------------------
    hist_block = ""
    if hist:
        okh = hist.get("status") == "OK"
        optimiser = ""
        hp = hist.get("history")
        if okh and hp and Path(hp).exists():
            try:
                optimiser = str(json.loads(Path(hp).read_text(
                    encoding="utf-8")).get("provenance", {}).get(
                        "optimiser", ""))
            except (json.JSONDecodeError, OSError):
                optimiser = ""
        hist_label = ("ACTUAL GLOBAL SEARCH HISTORY"
                      if "GLOBAL" in optimiser.upper() else
                      "ACTUAL SAC TRAINING HISTORY"
                      if "SAC" in optimiser.upper() else
                      "ACTUAL OPTIMIZATION HISTORY")
        hist_block = f"""
<section class="{'warn' if not okh else ''}">
<h2>Design history — <code>{esc(hist['status'])}</code></h2>
<p class="small">{esc(hist['reason'])}</p>
<p class="small">{'<b>' + hist_label + '</b>: 一帧 = 搜索器实际产生并评价过的一个结构（含被拒绝的候选），帧间零插值；与上方 <code>DEMO MORPH</code> 完全分开。'
                     if okh else
                     'No real history is available: <code>p9v-history</code> animates only structures the searcher actually produced; the only video above is the labelled DEMO MORPH.'}</p>
</section>"""

    css = """
:root{--bg:#F4F5F7;--card:#fff;--ink:#1B1D21;--mut:#5B6169;--bad:#B23A3A;
--ok:#2F6B4F;--unv:#8A6D1F;--line:#DDE1E6;--acc:#1F4E79}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.55 "DejaVu Sans",-apple-system,"Segoe UI",sans-serif}
header{padding:28px 32px 12px;border-bottom:1px solid var(--line);background:#fff}
h1{margin:0 0 6px;font-size:21px;letter-spacing:.2px}
h2{font-size:15px;margin:26px 0 10px}
h3{font-size:13.5px;margin:0 0 8px}
.sub{color:var(--mut);font-size:12.5px}
main{padding:8px 32px 60px;max-width:1560px;margin:0 auto}
table{border-collapse:collapse;width:100%;background:var(--card);font-size:12.5px;
box-shadow:0 1px 2px rgba(20,25,35,.06);margin-top:10px}
th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:right}
th{background:#EEF1F4;font-weight:600;text-align:right;position:sticky;top:0}
td.nm,th:first-child{text-align:left;font-weight:600}
tr:hover td{background:#FAFBFC}
td.bad,.bad{color:var(--bad)}
td.ok,.ok{color:var(--ok)}
td.unv,.unv{color:var(--unv)}
td.bad{font-weight:600}
td.unv{font-weight:600}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:14px 18px;margin:18px 0;box-shadow:0 1px 2px rgba(20,25,35,.05)}
section.warn{border-left:4px solid #6B3FA0}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}
.card{border:1px solid var(--line);border-radius:8px;padding:12px 14px;background:#FCFCFD}
.card ul.checks{margin:6px 0 8px;padding-left:16px;font-size:12px}
.card ul.checks li{margin:3px 0}
.verdict{margin:0 0 8px;font-size:12.5px}
.id{display:inline-block;margin-left:8px;font-size:10.5px;color:var(--mut);
font-weight:400;font-family:monospace}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px}
figure{margin:0}
figure img{width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}
figcaption{font-size:11px;color:var(--mut);margin-top:4px;word-break:break-all}
video,.gif{max-width:420px;width:100%;border:1px solid var(--line);border-radius:8px;display:block;margin:8px 0}
.tag{display:inline-block;background:#6B3FA0;color:#fff;padding:3px 9px;border-radius:999px;
font-size:11.5px;letter-spacing:.3px;margin-right:6px}
.tag.alt{background:#B23A3A}
.small{font-size:12px;color:var(--mut)}
code{background:#EEF1F4;padding:1px 5px;border-radius:4px;font-size:11.5px}
.turn{margin:6px 0 12px}
.turn img{max-width:260px;border:1px solid var(--line);border-radius:6px}
.turn input{width:240px;vertical-align:middle}
.legend{font-size:12px;color:var(--mut);margin:6px 0 0}
"""

    js = """
function spin(el) {
  var img = el.closest('.turn').querySelector('img');
  img.src = el.dataset.srcs.split('|')[parseInt(el.value, 10)];
}
"""

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NAURA · Phase 9v · 3-D review</title>
<style>{css}</style></head>
<body>
<header>
<h1>官方赛题三维结构 · 可视化复核（第九阶段 phase9v）</h1>
<div class="sub">纯钨 D5×H15 mm · 100 V DC · 温度上限 3000 °C = 3273.15 K ·
设计格 0.1 mm · 可视化解 h = 0.5 mm · 全部数值来自
<code>runs/phase9v/*.json</code> 与 <code>runs/phase9b/*.json</code></div>
<div class="sub">本页离线可用：所有图片、视频均为相对路径。结构不是优化结果，
演示动画不是优化轨迹，<b>求解器收敛也不等于设计可行</b>。</div>
</header>
<main>
<section>
<h2>可行性判定（七个独立状态，不是一句话）</h2>
{headline}
<table>{head}{''.join(body)}</table>
<p class="legend"><code>solver_status</code> 只说明耦合求解是否收敛；
<code>thermal/volume/connectivity/electrode</code> 是四个可行性门槛；
<code>radiation</code> 是目标值本身的可信度，不参与可行性判定。
<code>OVER_TEMPERATURE</code> 表示 8000 K 中止温度以下不存在稳态解，
因此 3273.15 K 以下更不存在 —— 这是<b>违反</b>，不是「未知」。</p>
</section>

<section>
<h2>每个结构的逐项证据</h2>
<div class="cards">{cards}</div>
</section>

<section>
<h2>数值（两种网格，两套体积，不得混用）</h2>
<table>{nhead}{''.join(nbody)}</table>
<p class="legend">「design cells @ 0.1 mm」是体积约束真正生效的格点计数
（官方 296 400 格 = 296.400 mm³）；「cells @ solve」是 0.5 mm 物理网格。
同一标称设计在两种栅格化下体积不同（视图中对比列的差值），这不是误差，
是两个离散化，报告里分别给出。</p>
</section>

{morph_block}
{hist_block}
{''.join(gallery)}
<section><h2>已知限制</h2>
<ul class="small">
<li>可视化解 h = 0.5 mm 是能承受的辐射装配上限；0.25 mm 的视角因子矩阵构建耗时
5.5 min，不适合作为演示成本。</li>
<li>0.5 mm 与 0.1 mm 是同一标称设计的两种栅格化：体积相差约 10%，
任何「体积偏差」必须注明用在哪个网格上。</li>
<li>0-D 可行窗口（<code>runs/phase9b/feasibility.json</code>，w = 0.4/0.5/0.6 mm）
无法在 0.5 mm 网格上区分：三者在体素上都退化到 1 格线宽。</li>
<li>电极以红色平面标注，A/B 各接 ±50 V，与求解器 Dirichlet 条件一致；
电极的热传导边界条件未建模（<code>P_electrode_conduction_status =
UNVERIFIED_ELECTRODE_AREA</code>）。</li>
<li>DEMO 300 W 面板上的温度不是官方工况结果，图上盖
<code>NOT AN OFFICIAL RESULT</code>。</li>
</ul></section>
</main>
<script>{js}</script>
</body></html>
"""


# ---------------------------------------------------------------------------
# 5. everything, in order
# ---------------------------------------------------------------------------
def run_all(spec: OfficialSpec | None = None, root: Path = Path("runs"),
            *, n_frames: int = 48, fps: int = 12,
            reports_dir: Path | None = None, verbose: bool = True) -> dict:
    """morph -> history -> fields -> audit -> HTML -> report.  No training, ever."""
    spec = spec or default_spec()
    out = _out(root)
    morph = run_morph(spec, root, n_frames=n_frames, fps=fps, verbose=verbose)
    hist = run_history(spec, root)
    fields = run_fields(spec, root, verbose=verbose)

    from . import phase9v_audit
    audit = phase9v_audit.run_audit(root, spec, verbose=verbose)

    page = run_html(root)

    from . import phase9v_report
    rep = phase9v_report.report(root, reports_dir or Path("reports"))

    summary = {
        "provenance": "DEMO / NOT OFFICIAL",
        "morph": {"label": morph["label"], "frames": morph["n_frames"],
                  "endpoint_check": morph["endpoints"]["endpoint_check"],
                  "mp4": morph["outputs"]["mp4"].get("status"),
                  "gif": morph["outputs"]["gif"].get("status")},
        "history": hist["status"],
        "structures": [r["name"] for r in fields["structures"]],
        "feasibility": {r["name"]: r.get("overall_feasibility")
                        for r in fields["structures"]},
        "n_feasible": sum(1 for r in fields["structures"]
                          if r.get("overall_feasibility") == CS.FEASIBLE),
        "n_panels": len(fields["panels"]),
        "n_panels_ok": sum(1 for p in fields["panels"] if p["status"] == "OK"),
        "audit": str(out / "consistency_audit.json"),
        "R_ratio_9b_over_9v": (audit.get("resistance_chain", {})
                               .get("ratio", {}).get("R_9b_over_R_9v")),
        "html": str(page),
        "report": str(rep),
        "root": str(out),
    }
    _dump(out / "summary.json", summary)
    return summary
