"""Phase-9 command bodies: one function per CLI entry, each writing artifacts.

All numbers land in ``runs/phase9/*.json`` so the reports can be regenerated
without re-running any physics.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import electric as el
from . import evaporate as ev
from . import materials
from . import thermal as th
from . import verify as vf
from . import voxel as V
from .coupled import (DIAGNOSTIC, feasibility_bound, resistance_headroom,
                      solve_operating_point, solve_prescribed_power)
from .evaluate import canonical_structures, evaluate_structure
from .export3d import CadKernelMissing, export_step, export_stl, surface_summary
from .radiation import RadiationModel, radiating_facets
from .spec import UNVERIFIED, OfficialSpec, default_spec
from .voxel import barrel_resistance_factor

PROVENANCE = "DEMO / NOT OFFICIAL"

#: prescribed powers used for the thermal diagnostics (W)
DIAG_POWERS = (50.0, 150.0, 300.0)


def _out(root: Path) -> Path:
    d = Path(root) / "phase9"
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


def _billet(spec: OfficialSpec, h: float | None = None) -> VoxelGrid:
    return V.solid_cylinder(spec.solve_resolution_m if h is None else h,
                            spec.diameter_m, spec.height_m,
                            spec.envelope_diameter_m, spec.electrode_radius_m)


# ---------------------------------------------------------------------------
# P0 freeze
# ---------------------------------------------------------------------------
def run_freeze(spec: OfficialSpec, root: Path) -> dict:
    out = _out(root)
    d = spec.to_dict()
    d["provenance"] = PROVENANCE
    d["material_properties"] = materials.property_table()
    _dump(out / "spec.json", d)
    return d


# ---------------------------------------------------------------------------
# P1 geometry
# ---------------------------------------------------------------------------
def run_geom(spec: OfficialSpec, root: Path, resolutions=(0.1e-3, 0.2e-3, 0.5e-3)) -> dict:
    out = _out(root)
    rows = []
    for h in resolutions:
        g = _billet(spec, h)
        f_sub, free = radiating_facets(g)
        f_raw = g.facets(area_model="raw")
        lateral = f_sub.axis != 2
        rows.append({
            "h_m": h,
            "shape": list(g.shape),
            "n_cells": g.n_cells,
            "volume_m3": g.volume,
            "volume_error": g.volume / spec.volume_m3 - 1.0,
            "facets_all": len(f_sub),
            "facets_radiating": int(free.sum()),
            "area_raw_m2": float(f_raw.areas.sum()),
            "area_subcell_m2": float(f_sub.areas.sum()),
            "lateral_area_subcell_m2": float(f_sub.areas[lateral].sum()),
            "lateral_area_analytic_m2": spec.lateral_area_m2,
            "lateral_area_error": float(f_sub.areas[lateral].sum()) / spec.lateral_area_m2 - 1.0,
            "n_components": int(g.component_sizes().size),
            "thin_fraction_r1": g.thin_fraction(1),
            "isolated_cells": g.isolated_cells(),
        })
    g01 = _billet(spec, spec.design_resolution_m)
    env_vol = math.pi * (0.5 * spec.envelope_diameter_m) ** 2 * spec.height_m
    d = {
        "provenance": PROVENANCE,
        "spec_fingerprint": spec.fingerprint(),
        "rows": rows,
        "design_resolution_m": spec.design_resolution_m,
        "official_voxel_count": g01.n_cells,
        "official_voxel_volume_m3": g01.volume,
        "envelope_volume_m3": env_vol,
        "envelope_fill_fraction": spec.volume_m3 / env_vol,
        "electrode_pad_cells": int(g01.meta["fixed"].sum()),
        "envelope_unverified": True,
        "volume_constraint": ("the constraint is enforced on the integer voxel "
                              f"count {g01.n_cells} at h = "
                              f"{spec.design_resolution_m*1e3:.2f} mm; the "
                              "solver mesh is a coarsening and its volume "
                              "differs by the voxelisation error above"),
    }
    _dump(out / "geometry.json", d)
    return d


# ---------------------------------------------------------------------------
# P2 electric / Joule
# ---------------------------------------------------------------------------
def run_electric(spec: OfficialSpec, root: Path,
                 resolutions=(1.0e-3, 0.5e-3, 0.2e-3)) -> dict:
    out = _out(root)
    rows = []
    for h in resolutions:
        g = _billet(spec, h)
        sol = el.solve_electric(g, 1.0)
        nz = g.shape[2]
        n_layer = int(g.mask[:, :, nz // 2].sum())
        R_disc = materials.rho_e(300.0) * (nz - 1) * h / (n_layer * h ** 2)
        rows.append({
            "h_m": h, "n_cells": int(g.n_cells),
            "R_Ohm": sol.resistance_Ohm,
            "R_discrete_analytic_Ohm": R_disc,
            "R_error": sol.resistance_Ohm / R_disc - 1.0,
            "R_series_Ohm": sol.series_resistance_Ohm,
            "R_continuum_Ohm": el.analytic_resistance(spec, 300.0),
            "R_continuum_error": sol.resistance_Ohm / el.analytic_resistance(spec, 300.0) - 1.0,
            "current_imbalance": sol.current_imbalance,
            "power_imbalance": sol.power_imbalance,
        })

    # isothermal 100 V: purely electrical, no thermal feedback yet
    g = _billet(spec)
    sol100 = el.solve_electric(g, spec.voltage_V, T=np.full(g.shape, 300.0))
    bound = feasibility_bound(spec)

    # what would actually balance radiation at the temperature limit
    T_lim = spec.T_limit_K
    R_lim = materials.rho_e(T_lim) * spec.height_m / spec.end_area_m2
    eps_lim = float(materials.emissivity_total(T_lim))
    P_rad_lim = eps_lim * materials.SIGMA_SB * (T_lim ** 4 - spec.T_env_K ** 4) * spec.free_area_m2
    head = resistance_headroom(spec, power_target_W=P_rad_lim)

    # a diagnostic operating point well inside the safe range
    V_diag = float(np.sqrt(50.0 * sol100.resistance_Ohm))

    # actually RUN the official voltage through the coupled solver.  The
    # closed-form bound above predicts the outcome; this records that the
    # coupled code agrees, and that it stops honestly instead of returning a
    # made-up temperature.
    op100 = solve_operating_point(g, spec, spec.voltage_V, n_rays=64, n_outer=2,
                                  T_abort_K=8000.0)

    d = {
        "provenance": PROVENANCE,
        "resistance_rows": rows,
        "isothermal_100V": {
            "R_Ohm": sol100.resistance_Ohm,
            "I_A": sol100.current_A,
            "P_W": sol100.power_W,
            "current_imbalance": sol100.current_imbalance,
            "power_imbalance": sol100.power_imbalance,
            "label": "electrical solve only, T = 300 K isothermal",
        },
        "feasibility_bound": bound,
        "official_100V_coupled": {
            "status": op100.status,
            "P_W": op100.power_W,
            "T_abort_marker_K": op100.T_max_K,
            "outer_iterations": op100.outer_iterations,
            "P_over_capacity": (op100.power_W /
                                max(P_rad_lim, 1e-30)),
            "note": ("The reported peak is the abort marker above which the "
                     "iteration was stopped, NOT a prediction of the real "
                     "temperature: no steady state exists below 8000 K at this "
                     "power, so the solver refuses to invent one."),
        },
        "radiative_capacity_at_limit_W": P_rad_lim,
        "eps_at_limit": eps_lim,
        "R_at_limit_Ohm": R_lim,
        "power_at_limit_W": spec.voltage_V ** 2 / R_lim,
        "headroom": head,
        "diagnostic_voltage_for_50W_V": V_diag,
        "verdict": bound["verdict"],
        "note": ("The official 100 V is never modified. The diagnostic voltage "
                 "below is used only to obtain a well-conditioned verification "
                 "case and is labelled DIAGNOSTIC_NOT_OFFICIAL."),
    }
    _dump(out / "electric.json", d)
    return d


# ---------------------------------------------------------------------------
# P3 radiation
# ---------------------------------------------------------------------------
def run_radiation(spec: OfficialSpec, root: Path, resolutions=(0.5e-3, 0.25e-3)) -> dict:
    out = _out(root)
    # view-factor benchmarks
    vf_rows = []
    for (a, dsep) in ((4e-3, 4e-3), (4e-3, 8e-3)):
        g = V.plates_pair(0.25e-3, side=a, separation=dsep)
        rad = RadiationModel(g, n_rays=512, seed=1)
        f = rad.facets
        src = (f.axis == 2) & (f.sign > 0) & (f.cells[:, 2] == 0)
        dst = (f.axis == 2) & (f.sign < 0)
        val = float(rad.vf.F[np.ix_(src, dst)].sum(axis=1).mean())
        vf_rows.append({
            "label": f"a={a*1e3:.0f} d={dsep*1e3:.0f} mm",
            "F_numeric": val,
            "F_analytic": V.view_factor_parallel_squares(a, dsep),
            "F_env_mean": float(rad.vf.F_env.mean()),
        })
    # shield test
    g = V.plates_with_shield(0.25e-3, side=4e-3, gap=3e-3)
    rad = RadiationModel(g, n_rays=256, seed=1)
    f = rad.facets
    lo = (f.axis == 2) & (f.sign > 0) & (f.cells[:, 2] == 0)
    hi = (f.axis == 2) & (f.sign < 0) & (f.cells[:, 2] == f.cells[:, 2].max())
    shielded = float(rad.vf.F[np.ix_(lo, hi)].sum(axis=1).mean())
    g0 = V.plates_pair(0.25e-3, side=4e-3, separation=6e-3)
    rad0 = RadiationModel(g0, n_rays=256, seed=1)
    f0 = rad0.facets
    l0 = (f0.axis == 2) & (f0.sign > 0) & (f0.cells[:, 2] == 0)
    u0 = (f0.axis == 2) & (f0.sign < 0) & (f0.cells[:, 2] == f0.cells[:, 2].max())
    unshielded = float(rad0.vf.F[np.ix_(l0, u0)].sum(axis=1).mean())
    vf_rows.append({"label": "shielded", "F_numeric": shielded, "F_analytic": 0.0,
                    "F_env_mean": float(rad.vf.F_env.mean())})
    vf_rows.append({"label": "unshielded", "F_numeric": unshielded,
                    "F_analytic": float("nan"),
                    "F_env_mean": float(rad0.vf.F_env.mean())})

    # cylinder self-view and band-1 power at a uniform temperature
    occ = []
    for h in resolutions:
        g = _billet(spec, h)
        rad = RadiationModel(g, n_rays=128, seed=2)
        s = rad.solve(np.where(g.mask, 2800.0, 300.0), 300.0)
        occ.append({
            "h_m": h, "facets": rad.n_facets,
            "self_view_mean": float(rad.vf.F.sum(axis=1).mean()),
            "occlusion_loss_W": s.occlusion_loss_W,
            "occlusion_loss_fraction": s.occlusion_loss_fraction,
            "P_band1_W": s.P_net_band1_W,
            "P_total_W": s.P_net_W,
            "area_m2": rad.total_area,
        })

    band = []
    for T in (500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0):
        band.append({
            "T_K": T,
            "F_0_3um": float(materials.planck_band_fraction(T)),
            "eps_total": float(materials.emissivity_total(T)),
            "eps_if_flat_035": 0.35,
            "overprediction_if_flat": 0.35 / float(materials.emissivity_total(T)),
        })

    d = {
        "provenance": PROVENANCE,
        "view_factor_benchmarks": vf_rows,
        "shielded_over_unshielded": shielded / unshielded if unshielded else None,
        "cylinder_occlusion": occ,
        "band_table": band,
        "near_field_cutoff_cells": 2.0,
        "note": ("The near-field cutoff removes mutual view between facets that "
                 "are less than two voxels apart, which is a staircase artefact "
                 "and does not converge under refinement. It is verified not to "
                 "change the 4 mm plate view factor and not to weaken the "
                 "shield test."),
    }
    _dump(out / "radiation.json", d)
    return d


# ---------------------------------------------------------------------------
# P3 thermal (diagnostic powers only)
# ---------------------------------------------------------------------------
def run_thermal(spec: OfficialSpec, root: Path, powers=DIAG_POWERS) -> dict:
    out = _out(root)
    g = _billet(spec)
    rad = RadiationModel(g, n_rays=96, seed=3)
    ops = []
    for P in powers:
        op = solve_prescribed_power(g, spec, P, rad=rad)
        ops.append(op.to_dict())
    # a cold-start transient at the highest diagnostic power: this is the run
    # that shows whether the transient peak can exceed the steady peak
    op = solve_prescribed_power(g, spec, max(powers), rad=rad)
    tr = th.solve_transient(g, op.q_joule, rad, T_env=spec.T_env_K,
                            t_end=180.0, dt=2.0, T_init=spec.T_env_K,
                            T_cap_K=spec.T_limit_K, max_steps=200,
                            q_unit=op.q_unit)
    C_tot = float(materials.DENSITY_KG_M3 * materials.cp(300.0) * g.volume)
    d = {
        "provenance": PROVENANCE,
        "diagnostic_powers_W": list(powers),
        "operating_points": ops,
        "transient": {
            "history": tr["history"],
            "steady_reached": tr["steady_reached"],
            "t_end_s": tr["t_end_s"],
            "T_max_K": tr["T_max_K"],
            "t_cap_s": tr.get("t_cap_s"),
            "initial_temperature_K": spec.T_env_K,
            "heat_capacity_J_per_K": C_tot,
            "adiabatic_heating_rate_K_per_s": max(powers) / C_tot,
            "note": ("cold start from the environment: the adiabatic rate is the "
                     "upper bound, the radiative loss makes the real rise slower "
                     "and decelerating, and no overshoot above the steady value "
                     "is possible for a passive body with a monotone source"),
        },
        "label": DIAGNOSTIC,
        "note": ("Prescribed total power, thermal solve only. The equivalent "
                 "voltage reported with each point is derived, not official."),
    }
    _dump(out / "thermal.json", d)
    return d


# ---------------------------------------------------------------------------
# P4 evaporation
# ---------------------------------------------------------------------------
def run_evaporation(spec: OfficialSpec, root: Path) -> dict:
    out = _out(root)
    audit = ev.evaporation_audit()
    g = _billet(spec)
    rad = RadiationModel(g, n_rays=96, seed=4)
    op = solve_prescribed_power(g, spec, 300.0, rad=rad)
    facets = g.facets()
    life = ev.lifetime_candidates(g, spec, op.T, facets, "physical_sign")
    life_lit = ev.lifetime_candidates(g, spec, op.T, facets, "official_literal")
    ml = ev.mass_loss_rate(g, op.T, facets)
    rip = ev.ripple_study(h=50e-6, n_rays=128)
    d = {
        "provenance": PROVENANCE,
        "audit": audit,
        "operating_point_T_max_K": op.T_max_K,
        "mass_loss": {
            "rate_kg_s": ml.rate_kg_s, "rate_g_s": ml.rate_g_s,
            "mean_flux_kg_m2_s": ml.mean_flux_kg_m2_s,
            "area_m2": ml.area_m2,
            "temperature_stats": ml.temperature_stats,
        },
        "lifetime_physical_sign": life,
        "lifetime_official_literal": {
            "status": life_lit.get("status"),
            "rate_kg_s": life_lit.get("rate_kg_s"),
            "time_h_min": life_lit.get("time_h_min"),
            "time_h_max": life_lit.get("time_h_max"),
        },
        "ripple_unit_cell": rip,
        "declared_lifetime": None,
        "reason": ("EVAP_SIGN unresolved and L_i undefined: no design life is "
                   "declared. Only the ratio between variants and the range "
                   "across candidate scales are reported."),
    }
    _dump(out / "evaporation.json", d)
    return d


# ---------------------------------------------------------------------------
# P5 verification
# ---------------------------------------------------------------------------
def run_verify(spec: OfficialSpec, root: Path, quick: bool = False) -> dict:
    out = _out(root)
    res = vf.run_all(spec, quick=quick)
    res["provenance"] = PROVENANCE
    _dump(out / "verify.json", res)
    return res


# ---------------------------------------------------------------------------
# P6 evaluation of the volume-preserving shape family
# ---------------------------------------------------------------------------
def run_eval(spec: OfficialSpec, root: Path, power_W: float = 300.0,
             mesh_amplitudes=(0.5, 0.8)) -> dict:
    out = _out(root)
    rows = []
    for name, g in canonical_structures(spec):
        m = evaluate_structure(g, spec, name, power_W=power_W, n_rays=96)
        d = m.to_dict()
        # the 1-D reference must be taken at the SAME temperature as the
        # operating point, otherwise the two resistances are not comparable
        s_el = el.solve_electric(g, 1.0, T=np.full(g.shape, float(m.T_mean_K)))
        d["design_cells"] = int(g.meta.get("design_cells", -1))
        d["solve_cells"] = int(g.n_cells)
        d["volume_projection"] = g.meta.get("volume_projection")
        d["R_series_Ohm"] = s_el.series_resistance_Ohm
        d["three_d_excess"] = s_el.three_d_excess
        if name.startswith("barrel_a"):
            a = float(name.split("a")[-1])
            d["R_analytic_factor"] = barrel_resistance_factor(a)
            d["R_model_over_reference"] = (
                m.resistance_Ohm / rows[0]["resistance_Ohm"] if rows else None)
            d["R_series_over_reference"] = (
                s_el.series_resistance_Ohm / rows[0]["R_series_Ohm"] if rows else None)
            d["R_analytic_over_reference"] = (
                barrel_resistance_factor(a) / barrel_resistance_factor(0.0))
        rows.append(d)

    # resistance convergence: the closed form is a 1-D statement, the solver is
    # 3-D, so both have to be shown to converge before either is quoted.
    mesh_rows = []
    amps = list(mesh_amplitudes)
    per_res = {}
    for hs in (0.5e-3, 0.2e-3):
        for name, g in canonical_structures(spec, solve_resolution_m=hs, amplitudes=amps):
            s_el = el.solve_electric(g, 1.0)
            per_res.setdefault(name, []).append((hs, g, s_el))
    ref_by_h = {hs: s.resistance_Ohm
                for hs, _g, s in per_res.get("billet_a0.00", [])}
    ref_series_by_h = {hs: s.series_resistance_Ohm
                       for hs, _g, s in per_res.get("billet_a0.00", [])}
    for name, lst in per_res.items():
        if name == "billet_a0.00":
            continue
        a = float(name.split("a")[-1])
        ana = barrel_resistance_factor(a)
        for hs, g, s in lst:
            rr = s.resistance_Ohm / ref_by_h[hs]
            rs = s.series_resistance_Ohm / ref_series_by_h[hs]
            mesh_rows.append({
                "structure": name, "amplitude": a, "h_m": hs,
                "solve_cells": int(g.n_cells),
                "R_Ohm": s.resistance_Ohm,
                "R_over_billet": rr,
                "R_series_over_billet": rs,
                "three_d_excess": s.three_d_excess,
                "R_analytic_over_billet": ana,
                "series_error": rs / ana - 1.0,
                "model_error_vs_analytic": rr / ana - 1.0,
            })

    d = {
        "provenance": PROVENANCE,
        "power_W": power_W,
        "label": DIAGNOSTIC,
        "structures": rows,
        "resistance_mesh_table": mesh_rows,
        "volume_constraint": (
            "every structure is rasterised on the 0.1 mm design lattice and "
            "projected onto the exact integer cell count of the billet, so "
            "design_cells is identical for all of them; volume_error is measured "
            "against the analytic billet and contains the rasterisation error of "
            "the reference plus the coarsening error"),
        "two_resistance_references": (
            "R_series is the 1-D 'series of discs' value sum dz/(sigma A); it "
            "needs no linear solve and matches the closed form 1/sqrt(1-a^2) as "
            "h -> 0. The 3-D finite-volume resistance is systematically ABOVE it "
            "because current has to turn into a constriction, and that excess is "
            "a property of the shape, not of the mesh. Quoting the closed form as "
            "the modelled resistance would therefore be wrong by 3-8% here."),
        "note": ("The barrel family is volume-preserving by construction "
                 "(int r^2 dz = R^2 H for any amplitude) and its DC resistance "
                 "has a closed form, so every entry can be checked. A prescribed "
                 "power of the same value is applied to all shapes, so the table "
                 "compares how each shape distributes that power, not which shape "
                 "is best. No shape here is a target."),
    }
    _dump(out / "eval.json", d)
    return d


# ---------------------------------------------------------------------------
# P7 export
# ---------------------------------------------------------------------------
def run_export(spec: OfficialSpec, root: Path) -> dict:
    out = _out(root)
    g = _billet(spec)
    stl = export_stl(g, out / "geometry" / "initial_billet.stl", name="initial_billet")
    step_path = out / "geometry" / "initial_billet.step"
    step_status, step_note = "STEP_BLOCKED", ""
    try:
        export_step(g, step_path)
        step_status = "STEP_OK"
    except CadKernelMissing as exc:
        step_note = str(exc)
    d = {
        "provenance": PROVENANCE,
        "stl": {"path": str(stl.path), "triangles": stl.n_triangles,
                "bytes": stl.bytes, "status": stl.status, "note": stl.note},
        "step": {"path": str(step_path), "status": step_status,
                 "note": step_note},
        "surface": surface_summary(g),
        "mesh_resolution_m": g.h,
        "note": ("The STL is generated at the solver resolution. A "
                 "manufacturing STL must be produced from the 0.1 mm design "
                 "voxels; use --resolution 0.0001 for that."),
    }
    _dump(out / "export.json", d)
    return d


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------
ARTIFACTS = ("spec", "geometry", "electric", "radiation", "thermal",
             "evaporation", "verify", "eval", "export")


def load_all(root: Path) -> dict:
    out = _out(root)
    data = {}
    for k in ARTIFACTS:
        p = out / f"{k}.json"
        if p.exists():
            data[k] = json.loads(p.read_text(encoding="utf-8"))
    return data


def run_all(spec: OfficialSpec | None = None, root: Path = Path("runs"),
            quick: bool = False) -> dict:
    spec = spec or default_spec()
    run_freeze(spec, root)
    run_geom(spec, root)
    run_electric(spec, root)
    run_radiation(spec, root)
    run_thermal(spec, root)
    run_evaporation(spec, root)
    run_verify(spec, root, quick=quick)
    run_eval(spec, root)
    run_export(spec, root)
    return load_all(root)
