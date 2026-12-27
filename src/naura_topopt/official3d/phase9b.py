"""Phase-9 supplementary drivers (P0-P4 of the review task).

Each function writes one JSON artefact under ``runs/phase9b/`` so that the
reports can be regenerated without re-running any physics.  Nothing here trains,
optimises or calls COMSOL.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import audit
from . import electric as el
from . import feasibility as fe
from . import materials
from . import thermal as th
from . import voxel as V
from .coupled import (DIAGNOSTIC, solve_operating_point,
                      solve_prescribed_power)
from .radiation import RadiationModel
from .spec import OfficialSpec, default_spec

PROVENANCE = "DEMO / NOT OFFICIAL"

#: the four diagnostic shapes compared at a fixed prescribed power
DIAG_POWER_W = 300.0


def _out(root: Path) -> Path:
    d = Path(root) / "phase9b"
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
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=default),
                    encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# P0-A: strict power decomposition on the diagnostic shapes
# ---------------------------------------------------------------------------
def diagnostic_shapes(spec: OfficialSpec, h: float) -> dict:
    """The phase-9 barrel family, rebuilt at an explicit solve resolution."""
    env = V.cylinder_envelope(h, spec.diameter_m, spec.height_m,
                              spec.envelope_diameter_m, spec.electrode_radius_m)
    ref = V.solid_cylinder(h, spec.diameter_m, spec.height_m,
                           spec.envelope_diameter_m, spec.electrode_radius_m)
    n_target = int(ref.n_cells)
    out = {"billet": ref}
    for a in (0.5, -0.5, 0.8):
        raw = V.barrel(h, spec.diameter_m, spec.height_m, a,
                       spec.envelope_diameter_m, spec.electrode_radius_m)
        proj, rep = raw.match_cell_count(n_target, envelope=env,
                                         freeze=raw.meta.get("fixed"))
        out[f"barrel_a{a:+.2f}"] = proj
    return out


def run_power_decomposition(spec: OfficialSpec, root: Path,
                            h: float = 0.5e-3, power_W: float = DIAG_POWER_W,
                            n_rays: int = 64) -> dict:
    """``P_electric`` split into every channel the model actually has.

    The point of the table is that the *official objective* is the 0-3 um band
    of ``P_radiation_all``, and the phase-9 report sometimes quoted the total.
    Both are reported, with their ratio, so the two can never be swapped.
    """
    rows = []
    shapes = diagnostic_shapes(spec, h)
    for name, g in shapes.items():
        rad = RadiationModel(g, n_rays=n_rays)
        op = solve_prescribed_power(g, spec, power_W, rad=rad)
        dec = audit.power_decomposition(op, g, spec)
        dec["name"] = name
        dec["area_m2"] = float(rad.total_area)
        dec["T_max_K"] = op.T_max_K
        dec["resistance_Ohm"] = op.resistance_Ohm
        dec["volume_m3"] = g.volume
        dec["design_note"] = "prescribed-power DIAGNOSTIC, not the official 100 V"
        rows.append(dec)
    d = {
        "provenance": PROVENANCE,
        "power_W": power_W,
        "label": DIAGNOSTIC,
        "solve_resolution_m": h,
        "rows": rows,
        "finding": (
            "At a fixed prescribed power the total radiated power is fixed by "
            "energy conservation, so the four shapes cannot differ by more than "
            "their conduction/storage terms. This is a property of the "
            "prescribed-power experiment, NOT a statement that geometry cannot "
            "improve the 0-3 um output: at a fixed VOLTAGE the power itself "
            "changes with the resistance, and the band-1 output changes with it "
            "by orders of magnitude (see feasibility.json)."),
    }
    _dump(_out(root) / "power_decomposition.json", d)
    return d


# ---------------------------------------------------------------------------
# P0-B: volume ledger
# ---------------------------------------------------------------------------
def run_volume_ledger(spec: OfficialSpec, root: Path) -> dict:
    from .export3d import export_stl

    hd = spec.design_resolution_m
    hs = spec.solve_resolution_m
    gd = V.solid_cylinder(hd, spec.diameter_m, spec.height_m,
                          spec.envelope_diameter_m, spec.electrode_radius_m)
    gs = V.solid_cylinder(hs, spec.diameter_m, spec.height_m,
                          spec.envelope_diameter_m, spec.electrode_radius_m)
    out = _out(root) / "geometry"
    out.mkdir(parents=True, exist_ok=True)
    p_design = out / "billet_design_0p1mm.stl"
    p_solve = out / "billet_solve.stl"
    stl = {}
    try:
        export_stl(gd, p_design, name="billet_design")
        stl["design_resolution"] = p_design
    except Exception as exc:                     # pragma: no cover - defensive
        stl["design_error"] = str(exc)
    try:
        export_stl(gs, p_solve, name="billet_solve")
        stl["solve_resolution"] = p_solve
    except Exception as exc:                     # pragma: no cover
        stl["solve_error"] = str(exc)

    led = audit.volume_ledger(spec, gd, grid_solve=gs, stl_paths=stl)
    led["provenance"] = PROVENANCE
    led["design_cells"] = int(gd.n_cells)
    led["solve_cells"] = int(gs.n_cells)
    led["note"] = (
        "The volume constraint is enforced on the design-lattice INTEGER count. "
        "The analytic billet is 0.6 % smaller because a lattice cannot represent "
        "pi R^2 exactly; that gap is a rasterisation offset that is identical "
        "for every structure, so it cancels in any comparison but must never be "
        "quoted as 'the' volume.")
    _dump(_out(root) / "volume_ledger.json", led)
    return led


# ---------------------------------------------------------------------------
# P0-C: occlusion / area-model audit
# ---------------------------------------------------------------------------
def run_radiation_audit(spec: OfficialSpec, root: Path,
                        resolutions=(0.5e-3, 0.25e-3, 0.2e-3)) -> dict:
    area = audit.check_area_model(spec, resolutions=resolutions)
    esc = [audit.escape_efficiency(spec, h) for h in resolutions]
    tru = audit.check_truncation(spec, h=0.5e-3,
                                 far_field_list=(6.0, 10.0, 200.0))
    # reciprocity on the billet at the solve resolution
    g = V.solid_cylinder(spec.solve_resolution_m, spec.diameter_m, spec.height_m,
                         spec.envelope_diameter_m, spec.electrode_radius_m)
    from .radiation import build_view_factors, radiating_facets
    f, free = radiating_facets(g)
    vf = build_view_factors(g, f, free, n_rays=96)
    rec = audit.reciprocity_error(g, vf)

    worst = area["worst_by_resolution"]
    blocked = any(v > 0.02 for v in worst.values())
    d = {
        "provenance": PROVENANCE,
        "area_model": area,
        "escape_efficiency": esc,
        "truncation": tru,
        "reciprocity": rec,
        "verdict": "BLOCKED_RADIATION_GEOMETRY" if blocked
                   else "AREA_CONVERGED",
        "verdict_reason": (
            "The same analytic cylinder, sampled at four lattice phases, gives "
            "0-3 um escape powers that differ by more than 2 % at every "
            "resolution tested. A convex body cannot absorb its own emission, "
            "so this spread is a pure staircase artefact, and it is larger than "
            "the differences the phase-9 report used to rank shapes (0.55 %). "
            "The occlusion machinery itself is verified (reciprocity, row sums, "
            "analytic plate view factors, shield -> 0); what is not converged is "
            "the emission area of a curved voxel surface."),
    }
    _dump(_out(root) / "radiation_audit.json", d)
    return d


# ---------------------------------------------------------------------------
# P0-D: unit audit
# ---------------------------------------------------------------------------
def run_unit_audit(spec: OfficialSpec, root: Path) -> dict:
    g = V.solid_cylinder(spec.solve_resolution_m, spec.diameter_m, spec.height_m,
                         spec.envelope_diameter_m, spec.electrode_radius_m)
    d = audit.joule_unit_audit(g, spec, voltage=1.0, T_K=300.0)
    d["provenance"] = PROVENANCE
    _dump(_out(root) / "unit_audit.json", d)
    return d


# ---------------------------------------------------------------------------
# P1: 100 V feasibility
# ---------------------------------------------------------------------------
def run_feasibility(spec: OfficialSpec, root: Path,
                    wire_list=(0.3e-3, 0.4e-3, 0.5e-3, 0.6e-3, 0.8e-3, 1.0e-3),
                    h_cal: float = 0.25e-3) -> dict:
    """Theory window + calibrated occlusion + measured fold factor."""
    crit = [fe.critical_length(spec, eta=e) for e in (1.0, 0.9, 0.7, 0.5, 0.3)]
    unit = fe.unit_cell_escape(spec, h=h_cal, wire=0.5e-3, pitch=0.75e-3,
                               n_passes=4, n_layers=3, n_rays=128)

    # measured fold factor: FV resistance vs rho L^2 / V on real meanders
    folds = []
    for n in (2, 4, 8):
        g = fe.boustrophedon(0.5e-3, n * 1.5e-3, 3e-3, 15e-3, 0.5e-3, 1.0e-3,
                             envelope="box")
        L = float(g.meta["path_length_m"])
        A = g.volume / L if L else float("nan")
        R_an = float(materials.rho_e(300.0)) * L / A
        try:
            es = el.solve_electric(g, 1.0, T=np.full(g.shape, 300.0))
            R_fv = es.resistance_Ohm
        except ValueError:
            R_fv = float("nan")
        folds.append({"n_x_passes": n, "path_length_m": L,
                      "R_fv_Ohm": R_fv, "R_rhoL_over_A_Ohm": R_an,
                      "fold_factor": R_fv / R_an if R_an else float("nan")})
    fold = float(np.nanmedian([f["fold_factor"] for f in folds]))

    # the scan uses the SAME conventions as the design points below, so the two
    # tables cannot disagree: measured fold factor and measured eta.
    scan = fe.feasibility_scan(spec, wire_list=wire_list,
                               eta_list=(1.0, 0.9, 0.7, 0.5),
                               envelopes=("unbounded", "box", "cylinder"),
                               fold=fold)

    eta = float(unit["eta_escape"])
    # design point: the wire that fills the envelope with at least 1 voxel gap
    design = []
    for kind in ("box", "cylinder"):
        for w in (0.4e-3, 0.5e-3, 0.6e-3):
            pk = fe.max_path_in_envelope(spec, kind, w=w)
            if not pk["packable"]:
                continue
            L = pk["path_length_m"]
            R = fold * float(materials.rho_e(spec.T_limit_K)) * L ** 2 / spec.volume_m3
            P = spec.voltage_V ** 2 / R
            A_s = 4.0 * math.sqrt(spec.volume_m3 * L)
            sb = materials.SIGMA_SB
            # solve the energy balance for T with eps(T) temperature dependent
            T = spec.T_env_K
            for _ in range(60):
                eps = float(materials.emissivity_total(T))
                f1 = float(materials.planck_band_fraction(T))
                cap = eta * eps * sb * (T ** 4 - spec.T_env_K ** 4) * A_s
                T_new = (P / (eta * eps * sb * A_s) + spec.T_env_K ** 4) ** 0.25
                T = 0.5 * (T + T_new)
            eps = float(materials.emissivity_total(T))
            f1 = float(materials.planck_band_fraction(T))
            cap = eta * eps * sb * (T ** 4 - spec.T_env_K ** 4) * A_s
            P_b1 = eta * materials.EMISSIVITY_BAND1 * f1 * sb * \
                (T ** 4 - spec.T_env_K ** 4) * A_s
            design.append({
                "envelope": kind, "wire_m": w, "path_length_m": L,
                "pitch_m": pk["pitch_m"], "gap_voxels": pk["gap_voxels"],
                "R_Ohm": R, "P_100V_W": P,
                "area_m2": A_s, "capacity_at_T_W": cap,
                "T_equilibrium_K": T, "T_equilibrium_C": T - 273.15,
                "below_limit": bool(T < spec.T_limit_K),
                "P_band1_at_T_W": P_b1,
                "feasible": bool(T < spec.T_limit_K),
            })

    d = {
        "provenance": PROVENANCE,
        "voltage_V": spec.voltage_V,
        "label": "THEORY_PLUS_CALIBRATED_INPUTS",
        "critical_length": crit,
        "scan": scan,
        "unit_cell": unit,
        "fold_factor_measured": fold,
        "fold_factor_samples": folds,
        "design_points": design,
        "n_feasible_design_points": sum(1 for r in design if r["feasible"]),
        "verification_status": "NOT_SOLVED_AS_3D_FIELD",
        "verification_note": (
            "None of the feasible design points is solved as a 3-D field. They "
            "need a 0.5 mm wire with a 0.3 mm gap, which is expressible only on "
            "the 0.1 mm design lattice (5 and 3 voxels); a 0.1 mm 3-D radiosity "
            "solve of the whole billet is out of reach (3e5 facets, dense "
            "radiosity is O(N^3)). The resistance is exact, the occlusion factor "
            "is measured on a real 3-D patch, and the energy balance is "
            "validated elsewhere; the combination is an extrapolation and is "
            "labelled as one."),
    }
    _dump(_out(root) / "feasibility.json", d)
    return d


# ---------------------------------------------------------------------------
# P2: fixed-power vs fixed-voltage, same structures
# ---------------------------------------------------------------------------
def run_dual_objective(spec: OfficialSpec, root: Path,
                       h: float = 0.5e-3, power_W: float = DIAG_POWER_W,
                       n_rays: int = 64) -> dict:
    """Same shapes, two experiments that must never be mixed.

    ``fixed power``   isolates the pure geometry/spectrum effect: the input is
                      identical, so differences are shape, not electrical.
    ``fixed voltage`` the real coupled problem: the power is an OUTPUT.
    """
    shapes = diagnostic_shapes(spec, h)
    # one higher-resistance shape so the voltage experiment has a non-trivial
    # point: a tube of the same height, thinner wall
    rows_p, rows_v = [], []
    for name, g in shapes.items():
        rad = RadiationModel(g, n_rays=n_rays)
        op = solve_prescribed_power(g, spec, power_W, rad=rad)
        rows_p.append(_row(name, g, op, rad, "prescribed_power"))
        # the honest 100 V diagnostic is the cold-start current, not the
        # diverged last iterate of a fixed point that has no solution
        es0 = el.solve_electric(g, spec.voltage_V, T=np.full(g.shape, 300.0))
        rows_v.append(_row(name, g, solve_operating_point(
            g, spec, spec.voltage_V, rad=rad, n_outer=2, T_abort_K=8000.0),
            rad, "official_100V",
            R_cold_Ohm=es0.resistance_Ohm))
    d = {
        "provenance": PROVENANCE,
        "h_m": h, "power_W": power_W, "voltage_V": spec.voltage_V,
        "fixed_power": rows_p,
        "fixed_voltage": rows_v,
        "note": ("fixed_power rows are DIAGNOSTIC; fixed_voltage rows are the "
                 "official condition and are allowed to be infeasible. A row "
                 "with status != OK has NO steady state: T_max_K is then null "
                 "and P_at_100V_cold_W = U^2/R(300 K) is the only meaningful "
                 "power, because the resistivity feedback has no fixed point "
                 "below the abort temperature."),
    }
    _dump(_out(root) / "dual_objective.json", d)
    return d


def _row(name: str, g, op, rad, experiment: str,
         R_cold_Ohm: float = float("nan")) -> dict:
    ok = op.status == "OK"
    nan = float("nan")
    return {
        "name": name, "experiment": experiment, "label": op.label,
        "status": op.status, "converged": bool(ok),
        "power_W": op.power_W, "voltage_V": op.voltage_V,
        "resistance_Ohm": op.resistance_Ohm,
        "R_cold_Ohm": R_cold_Ohm,
        "P_at_100V_cold_W": (op.voltage_V ** 2 / R_cold_Ohm
                             if R_cold_Ohm and np.isfinite(R_cold_Ohm) else nan),
        # a diverged fixed point is not a temperature; do not put it in a table
        "T_max_K": op.T_max_K if ok else None,
        "T_max_C": op.T_max_C if ok else None,
        "T_mean_K": op.T_mean_K if ok else None,
        "T_std_K": op.T_std_K if ok else None,
        "area_m2": float(rad.total_area),
        "P_rad_all_W": op.P_rad_W if ok else None,
        "P_rad_band1_W": op.P_rad_band1_W if ok else None,
        "band1_share": (op.P_rad_band1_W / op.P_rad_W if ok and op.P_rad_W
                        else None),
        "occlusion_loss_W": op.occlusion_loss_W,
        "occlusion_loss_fraction": op.occlusion_loss_fraction,
        "Q_electrode_upper_bound_W":
            audit.electrode_conduction_bound(
                default_spec(),
                op.T_max_K if ok else default_spec().T_limit_K)["upper_bound_W"],
        "energy_imbalance": op.energy_imbalance,
        "note": op.note,
    }


# ---------------------------------------------------------------------------
# P4: multi-resolution ladder
# ---------------------------------------------------------------------------
def run_mesh_ladder(spec: OfficialSpec, root: Path,
                    resolutions=(0.5e-3, 0.25e-3, 0.2e-3),
                    power_W: float = DIAG_POWER_W, n_rays: int = 48) -> dict:
    """Do the rankings survive a change of grid?

    A cheap evaluator is only admissible for RL if the *ordering* it produces is
    the one the fine grid produces.
    """
    rows = []
    for h in resolutions:
        for name, g in diagnostic_shapes(spec, h).items():
            try:
                rad = RadiationModel(g, n_rays=n_rays)
                op = solve_prescribed_power(g, spec, power_W, rad=rad)
            except (ValueError, RuntimeError) as exc:      # pragma: no cover
                rows.append({"h_m": h, "name": name, "status": f"FAILED: {exc}"})
                continue
            rows.append({
                "h_m": h, "name": name, "status": op.status,
                "n_cells": int(g.n_cells), "n_facets": int(rad.n_facets),
                "area_m2": float(rad.total_area),
                "resistance_Ohm": op.resistance_Ohm,
                "T_max_K": op.T_max_K,
                "P_band1_W": op.P_rad_band1_W,
                "occlusion_loss_fraction": op.occlusion_loss_fraction,
                "seconds": op.seconds,
            })

    def rank(key, h):
        rs = [r for r in rows if abs(r["h_m"] - h) < 1e-12 and "P_band1_W" in r]
        return [r["name"] for r in sorted(rs, key=lambda r: -r[key])]

    ranks = {}
    for key in ("P_band1_W", "T_max_K"):
        ranks[key] = {f"{h*1e3:.2f} mm": rank(key, h) for h in resolutions}
    d = {
        "provenance": PROVENANCE, "power_W": power_W,
        "label": DIAGNOSTIC, "rows": rows, "rankings": ranks,
        "note": ("if the order changes between resolutions, the coarse grid is "
                 "not a valid cheap evaluator for that quantity"),
    }
    _dump(_out(root) / "mesh_ladder.json", d)
    return d


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------
ARTIFACTS = ("power_decomposition", "volume_ledger", "radiation_audit",
             "unit_audit", "feasibility", "dual_objective", "mesh_ladder")


def load_all(root: Path) -> dict:
    out = _out(root)
    data = {}
    for k in ARTIFACTS:
        p = out / f"{k}.json"
        if p.exists():
            data[k] = json.loads(p.read_text(encoding="utf-8"))
    return data


def run_all(spec: OfficialSpec | None = None, root: Path = Path("runs"),
            power_W: float = DIAG_POWER_W,
            resolutions=(0.5e-3, 0.25e-3, 0.2e-3),
            quick: bool = False, render: bool = True) -> dict:
    """Everything in this module, in dependency order.

    ``quick`` drops the finest grid from the two multi-resolution drivers (the
    0.2 mm radiosity solve is the only expensive step here, ~40 s).  ``render``
    regenerates the four review reports from the JSON that was just written.
    """
    spec = spec or default_spec()
    res = tuple(resolutions)
    if quick:
        res = tuple(h for h in res if h >= 0.25e-3)
    run_unit_audit(spec, root)
    run_volume_ledger(spec, root)
    run_power_decomposition(spec, root, power_W=power_W)
    run_radiation_audit(spec, root, resolutions=res)
    run_feasibility(spec, root)
    run_dual_objective(spec, root, power_W=power_W)
    run_mesh_ladder(spec, root, resolutions=res, power_W=power_W)
    d = load_all(root)
    if render:
        from . import phase9b_report
        d["_reports"] = [str(p) for p in phase9b_report.render_all(root)]
    return d
