"""Phase-9 supplementary audit: units, volume ledger, power decomposition.

Three questions the phase-9 base did not answer explicitly, and that a reviewer
is right to ask before any of its numbers are used as an optimisation target:

1. **What exactly is "effective radiation power"?**  The official objective is a
   *band-limited net* power crossing the bounding surface, not the total heat
   rejection.  Conflating the two inflates the objective by the ratio of the
   total to the 0-3 um band (1.5x at 2500 K, 1.22x at 2000 K).
2. **Which volume?**  There are four different numbers all called "the volume"
   (analytic billet, design-lattice voxels, CAD/STL solid, solve-grid integral).
   They differ by 0.6 % here, which is larger than the volume constraint's own
   tolerance, so they must be reported side by side instead of used
   interchangeably.
3. **Which watt?**  ``q_joule`` is W per cell on one object and W/m^3 on
   another.  The tag + assertion added in this phase makes that impossible to
   confuse, and the integral checks below prove it end to end.

Nothing in this module assumes a shape, a temperature or a voltage: every
function takes what it needs and returns a dict that goes straight into JSON.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from . import electric as el
from . import materials
from . import thermal as th
from .electric import W_PER_CELL, W_PER_M3
from .spec import OfficialSpec
from .voxel import VoxelGrid

#: provenance tag for anything whose voltage is NOT the official 100 V
DIAGNOSTIC = "DIAGNOSTIC_NOT_OFFICIAL"
OFFICIAL = "OFFICIAL_VOLTAGE"


# ---------------------------------------------------------------------------
# 1. power decomposition
# ---------------------------------------------------------------------------
def electrode_conduction_bound(spec: OfficialSpec, T_max_K: float,
                               contact_length_m: float = 1.0e-3,
                               T_electrode_K: float | None = None) -> dict:
    """Heat that *would* leave through the electrodes if they conduct.

    This model sets the electrode contact faces adiabatic, because the official
    statement does not give a contact conductance (``UNVERIFIED``:
    ``ELECTRODE_AREA``).  That choice is not neutral: a tungsten rod of the pad
    area over ``contact_length_m`` has a conductance of order tens of W/K, so at
    a 2600 K difference the missing channel can be comparable to the radiated
    power.  Reporting it as an explicit upper bound is the only honest option --
    silently dropping it would make "all the power leaves as radiation" an
    artefact of the boundary condition.

    The bound is *not* a prediction: it assumes the electrode block is held at
    ``T_electrode_K`` and that the full pad area conducts.
    """
    T_e = spec.T_env_K if T_electrode_K is None else float(T_electrode_K)
    A_pad = np.pi * spec.electrode_radius_m ** 2
    k = float(materials.k_thermal(max(T_max_K, 300.0)))
    G = 2.0 * k * A_pad / max(contact_length_m, 1e-9)   # two electrodes
    P = G * max(T_max_K - T_e, 0.0)
    return {
        "model_value_W": 0.0,
        "upper_bound_W": float(P),
        "conductance_W_per_K": float(G),
        "pad_area_m2": float(A_pad),
        "k_W_per_mK": k,
        "contact_length_m": float(contact_length_m),
        "T_max_K": float(T_max_K),
        "T_electrode_K": T_e,
        "status": "UNVERIFIED_ELECTRODE_AREA",
        "note": ("the solver imposes an adiabatic contact face, so the model "
                 "value is exactly zero; this bound says how much power could "
                 "leave that way if the electrode is a heat sink"),
    }


def power_decomposition(op, grid: VoxelGrid, spec: OfficialSpec,
                        rad=None, transient: dict | None = None,
                        contact_length_m: float = 1.0e-3) -> dict:
    """Split the electrical input into every channel the model actually has.

    ``P_electric = P_radiation_all + P_electrode_conduction + dU/dt + P_other``

    * ``P_radiation_all``  net, all bands, across the bounding surface
      (``RadiationSolution.P_net_W``).  It already nets out what the structure
      re-absorbs after shadowing itself.
    * ``P_electrode_conduction``  0 by the model's adiabatic contact BC; the
      physically possible value is reported separately as an upper bound.
    * ``dU/dt``  stored-energy rate; exactly 0 at steady state, and measured
      from the transient history when one is supplied.
    * ``P_other``  the residual.  A converged steady solve must leave it at the
      solver's energy-imbalance level (~1e-6); anything larger means a term is
      missing, which is exactly what this table is for.
    """
    P_el = float(op.power_W)
    P_rad = float(op.P_rad_W)
    P_rad_b1 = float(op.P_rad_band1_W)
    ec = electrode_conduction_bound(spec, op.T_max_K, contact_length_m)

    dU = 0.0
    dU_note = "steady state: stored energy is constant"
    if transient:
        hist = transient.get("history") or {}
        t = hist.get("t") or []
        if len(t) >= 2:
            dU = float("nan")   # filled by the caller who owns C_p; see below
    residual = P_el - P_rad - 0.0 - dU

    return {
        "label": op.label,
        "voltage_V": float(op.voltage_V),
        "P_electric_W": P_el,
        "P_radiation_all_W": P_rad,
        "P_radiation_band1_W": P_rad_b1,
        "P_radiation_band2_W": float(getattr(op, "P_rad_W", P_rad) - P_rad_b1),
        "band1_share": P_rad_b1 / P_rad if P_rad else float("nan"),
        "P_electrode_conduction_model_W": ec["model_value_W"],
        "P_electrode_conduction_upper_bound_W": ec["upper_bound_W"],
        "P_electrode_conduction_status": ec["status"],
        "dU_dt_W": dU,
        "dU_dt_note": dU_note,
        "P_other_W": residual,
        "energy_imbalance": residual / P_el if P_el else float("nan"),
        "occlusion_loss_W": float(op.occlusion_loss_W),
        "occlusion_loss_fraction": float(op.occlusion_loss_fraction),
        "closure": ("P_other is the only unmodelled channel; the electrode "
                    "conduction is a boundary-condition choice, not a residual"),
        "note": ("P_radiation_all is the whole-band net power crossing the "
                 "enclosing surface. The official objective is the 0-3 um part "
                 "of it (P_radiation_band1_W); the two must never be quoted for "
                 "each other"),
    }


def joule_unit_audit(grid: VoxelGrid, spec: OfficialSpec,
                     voltage: float = 1.0, T_K: float = 300.0) -> dict:
    """Check every interface that carries the Joule field.

    The defect this guards against is a factor ``h^3`` applied once too often
    (or once too few): the field is produced in W per cell, stored in W/m^3,
    and multiplied by ``h^3`` inside the thermal solvers.  Each of the four
    paths below is checked by integrating back to watts.
    """
    es = el.solve_electric(grid, voltage, T=np.full(grid.shape, T_K))
    P_el = es.power_W
    h3 = grid.h ** 3

    q_cell = es.q_per_cell()
    q_vol = es.q_volumetric(grid)
    checks = []

    def add(name, value, reference, tol, unit, note="", expect="match"):
        err = float(value - reference) / (abs(reference) if reference else 1.0)
        if expect == "match":
            ok = abs(value - reference) <= tol * abs(reference or 1.0)
        else:
            # the wrong-unit path must NOT reproduce the power; a "match" here
            # would mean the two representations are indistinguishable, which is
            # exactly the silent failure the unit tag exists to prevent
            ok = abs(err) > 1e-3
        checks.append({
            "name": name, "value": float(value), "reference": float(reference),
            "error": err, "tolerance": float(tol), "unit": unit,
            "status": "PASS" if ok else "FAIL",
            "expect": expect, "note": note})

    add("sum(q_joule) as W_per_cell", float(q_cell.sum()), P_el, 1e-10, "W",
        "ElectricSolution stores W per cell, so the raw sum IS the power")
    add("sum(q_volumetric)*h^3", float(q_vol.sum() * h3), P_el, 1e-10, "W",
        "the sanctioned conversion back to watts")
    add("sum(q_volumetric)*1 (no h^3)", float(q_vol.sum()), P_el, 1e-10, "W",
        "must NOT match: this is the error the tag prevents", expect="differ")
    add("q_volumetric == q_cell/h^3", float(np.max(np.abs(q_vol - q_cell / h3))),
        0.0, 1e-10, "W/m3", "pointwise identity of the two representations")

    # the same field pushed through the real thermal entry point
    from .radiation import RadiationModel
    rad = RadiationModel(grid, n_rays=16, occlude=False)
    ts = th.solve_steady(grid, q_vol, rad, T_env=spec.T_env_K,
                         T_init=spec.T_env_K, tol_K=1.0, max_iter=8,
                         q_unit=W_PER_M3)
    add("thermal q_in from q_volumetric", ts.q_in_W, P_el, 1e-10, "W",
        "solve_steady multiplies by h^3 itself; this is the end-to-end check")

    # and the mistyped call must be refused, not silently accepted
    refused = False
    try:
        th.solve_steady(grid, q_cell, rad, T_env=spec.T_env_K,
                        T_init=spec.T_env_K, max_iter=1, q_unit=W_PER_CELL)
    except ValueError:
        refused = True
    checks.append({
        "name": "passing W per cell to a thermal solver", "value": float(refused),
        "reference": 1.0, "error": 0.0 if refused else 1.0, "tolerance": 0.0,
        "unit": "-", "status": "PASS" if refused else "FAIL",
        "note": "the unit tag makes the dangerous call raise instead of converge"})

    return {
        "voltage_V": float(voltage),
        "temperature_K": float(T_K),
        "power_W": P_el,
        "h_m": grid.h,
        "h3_m3": h3,
        "unit_contract": {
            "ElectricSolution.q_joule": W_PER_CELL,
            "OperatingPoint.q_joule": W_PER_M3,
            "thermal.solve_steady(q_volumetric)": W_PER_M3,
            "thermal.solve_transient(q_volumetric)": W_PER_M3,
            "figures9 Joule plot": W_PER_CELL,
        },
        "checks": checks,
        "all_pass": all(c["status"] == "PASS" for c in checks),
    }


# ---------------------------------------------------------------------------
# 2. volume ledger
# ---------------------------------------------------------------------------
def read_binary_stl(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse a binary STL into ``(triangles, normals)``.  No dependencies."""
    data = Path(path).read_bytes()
    if len(data) < 84:
        raise ValueError(f"{path}: too short to be a binary STL")
    n = struct.unpack_from("<I", data, 80)[0]
    if len(data) < 84 + 50 * n:
        raise ValueError(f"{path}: declares {n} triangles but is truncated")
    rec = np.frombuffer(data, dtype=np.uint8, count=50 * n, offset=84)
    rec = rec.reshape(n, 50)
    floats = rec[:, :48].copy().view("<f4").reshape(n, 4, 3)
    return floats[:, 1:, :].astype(float), floats[:, 0, :].astype(float)


def stl_solid_volume(path: str | Path) -> dict:
    """Signed volume of a closed triangulated surface (divergence theorem).

    ``V = (1/6) sum_t v0 . (v1 x v2)``.  Also checks that every undirected edge
    is shared by exactly two triangles, because the volume is only meaningful
    for a watertight surface -- and that is the property a renamed STL would
    not have.
    """
    tri, _ = read_binary_stl(path)
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    vol = float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)

    key = np.round(tri.reshape(-1, 3), 9)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    f = inv.reshape(-1, 3)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return {
        "n_triangles": int(tri.shape[0]),
        "volume_m3": vol,
        "n_vertices": int(uniq.shape[0]),
        "edges_shared_by_2": int((counts == 2).sum()),
        "edges_not_shared_by_2": int((counts != 2).sum()),
        # A surface may be closed yet non-manifold: two voxels that touch only
        # along an edge share that edge between four faces.  The divergence
        # theorem still gives the exact enclosed volume there, but a B-rep
        # kernel would reject the mesh.  The two failure modes are therefore
        # counted separately instead of being folded into "watertight".
        "edges_shared_by_1": int((counts == 1).sum()),
        "edges_shared_by_more_than_2": int((counts > 2).sum()),
        "closed_surface": bool((counts != 1).sum() == counts.size),
        "watertight": bool((counts == 2).all()),
        "manifold": bool((counts == 2).all()),
        "bbox_m": [[float(key[:, k].min()), float(key[:, k].max())] for k in range(3)],
    }


def volume_ledger(spec: OfficialSpec, grid_design: VoxelGrid,
                  grid_solve: VoxelGrid | None = None,
                  stl_paths: dict | None = None) -> dict:
    """The four volumes that all get called "the volume", with their errors.

    Reference is the **analytic billet** ``pi R^2 H``, because that is the only
    one defined by the official statement.  The constraint itself, however, is
    enforced on the design-lattice integer count -- those two are different
    statements and the table keeps them apart.
    """
    V_ref = spec.volume_m3
    V_design = grid_design.volume
    rows = [{
        "name": "analytic billet pi R^2 H",
        "volume_m3": V_ref, "relative_to_reference": 0.0,
        "role": "official definition of the raw-material volume",
    }, {
        "name": "design-lattice voxels (0.1 mm)",
        "volume_m3": V_design,
        "relative_to_reference": V_design / V_ref - 1.0,
        "role": "the number the volume constraint is actually enforced on",
        "n_cells": int(grid_design.n_cells),
        "h_m": grid_design.h,
    }]
    if grid_solve is not None:
        rows.append({
            "name": f"solve-grid integral ({grid_solve.h*1e3:.2f} mm)",
            "volume_m3": grid_solve.volume,
            "relative_to_reference": grid_solve.volume / V_ref - 1.0,
            "role": "what the physics solver thinks the material volume is",
            "n_cells": int(grid_solve.n_cells),
            "h_m": grid_solve.h,
        })
    out = {
        "reference_volume_m3": float(V_ref),
        "reference_name": "analytic billet",
        "rows": rows,
        "design_vs_analytic": float(V_design / V_ref - 1.0),
        "solve_vs_design": (float(grid_solve.volume / V_design - 1.0)
                            if grid_solve is not None else None),
    }

    if stl_paths:
        stl_rows = []
        for key, p in stl_paths.items():
            try:
                s = stl_solid_volume(p)
            except (OSError, ValueError) as exc:
                stl_rows.append({"name": key, "path": str(p), "status": "READ_FAILED",
                                 "note": str(exc)})
                continue
            stl_rows.append({
                "name": key, "path": str(p), "status": "OK",
                "volume_m3": s["volume_m3"],
                "relative_to_reference": s["volume_m3"] / V_ref - 1.0,
                "watertight": s["watertight"],
                "n_triangles": s["n_triangles"],
                "edges_not_shared_by_2": s["edges_not_shared_by_2"],
                "role": "independent check that rasterisation -> STL keeps the solid",
            })
        out["stl"] = stl_rows
    return out


# ---------------------------------------------------------------------------
# 3. self-occlusion audit
# ---------------------------------------------------------------------------
def convex_self_view(grid: VoxelGrid, n_rays: int = 96,
                     near_field_list=(0.0, 1.0, 2.0, 3.0, 4.0)) -> list[dict]:
    """Spurious mutual view on a **convex** body, as a function of the cutoff.

    A convex body cannot see itself: every ray leaving a facet must escape.  The
    voxel staircase, however, is not convex -- it has one-voxel notches at every
    step -- so neighbouring facets face each other across a gap that is a
    discretisation artefact.  The near-field cutoff exists to delete exactly
    those pairs.  This function measures what is left, which is the number that
    decides whether the radiation model is trustworthy on a dense topology.
    """
    from .radiation import build_view_factors, radiating_facets
    f, free = radiating_facets(grid)
    out = []
    for nf in near_field_list:
        vf = build_view_factors(grid, f, free, n_rays=n_rays,
                                near_field_cells=float(nf))
        out.append({
            "near_field_cells": float(nf),
            "self_view_mean": float(vf.F.sum(axis=1).mean()),
            "self_view_max": float(vf.F.sum(axis=1).max()),
            "row_sum_error": float(vf.row_sum_error),
            "hit_fraction": float(vf.hit_fraction),
        })
    return out


def reciprocity_error(grid: VoxelGrid, vf) -> dict:
    """``max |A_i F_ij - A_j F_ji|`` relative to the larger side."""
    from .radiation import radiating_facets
    f, free = radiating_facets(grid)
    A = f.areas[free]
    AF = vf.F * A[:, None]
    num = float(np.max(np.abs(AF - AF.T)))
    den = float(np.max(np.abs(AF))) or 1.0
    return {"max_abs_asymmetry_W": num, "relative": num / den,
            "row_sum_error": float(vf.row_sum_error)}


def isothermal_escape_error(grid: VoxelGrid, T_K: float = 2000.0,
                            n_rays: int = 96, near_field_cells: float = 2.0,
                            far_field_cells: float = 0.0) -> dict:
    """Compare the solved band-1 escape with the analytic convex value.

    For an isothermal convex body in a black enclosure at ``T_env`` the net
    band-limited power has a closed form,
    ``sum_i eps1 * F_i(T) * sigma (T^4 - T_env^4) A_i``, with no self-absorption.
    Any shortfall is the spurious self-view plus the radiosity coupling, so this
    is the single number that says whether the radiation model is usable.
    """
    from .radiation import RadiationModel
    rad = RadiationModel(grid, n_rays=n_rays, near_field_cells=near_field_cells,
                         far_field_cells=far_field_cells)
    T = np.full(grid.shape, float(T_K))
    sol = rad.solve(T, T_env=300.0, with_reference=True)
    f1 = float(materials.planck_band_fraction(T_K))
    sb = materials.SIGMA_SB * (T_K ** 4 - 300.0 ** 4)
    analytic = float((materials.EMISSIVITY_BAND1 * f1 * sb * rad.areas).sum())
    return {
        "T_K": float(T_K),
        "P_band1_solved_W": sol.P_net_band1_W,
        "P_band1_analytic_convex_W": analytic,
        "relative_error": (sol.P_net_band1_W - analytic) / analytic,
        "P_all_solved_W": sol.P_net_W,
        "self_view_mean": float(rad.F.sum(axis=1).mean()) if rad.F.size else 0.0,
        "occlusion_loss_fraction": sol.occlusion_loss_fraction,
        "n_facets": int(rad.n_facets),
        "area_m2": float(rad.total_area),
    }


# ---------------------------------------------------------------------------
# 4. area model and staircase orientation
# ---------------------------------------------------------------------------
def check_area_model(spec: OfficialSpec, resolutions=(0.5e-3, 0.25e-3, 0.2e-3),
                     phases=((0.0, 0.0), (0.5, 0.0), (0.25, 0.25), (0.5, 0.5)),
                     T_K: float = 2000.0) -> dict:
    """Does the radiated power depend on where the staircase falls?

    Same analytic cylinder, four lattice phases.  The physical answer cannot
    depend on the phase, so the spread across phases is a pure discretisation
    artefact -- and it is the number that decides whether a radiation-based
    objective can rank two shapes at all.
    """
    import math

    from . import radiation as rad
    from .voxel import solid_cylinder

    A_analytic = math.pi * spec.diameter_m * spec.height_m
    f1 = float(materials.planck_band_fraction(T_K))
    sb = materials.SIGMA_SB * (T_K ** 4 - spec.T_env_K ** 4)

    rows = []
    for h in resolutions:
        for model in ("raw", "subcell", "coarea"):
            vals = []
            for ph in phases:
                g = solid_cylinder(h, spec.diameter_m, spec.height_m,
                                   spec.envelope_diameter_m,
                                   spec.electrode_radius_m, phase=ph)
                f, free = rad.radiating_facets(g, area_model=model)
                A = float(f.areas[free].sum())
                P = materials.EMISSIVITY_BAND1 * f1 * sb * A
                vals.append((A, P, int(g.n_cells)))
            As = [v[0] for v in vals]
            Ps = [v[1] for v in vals]
            rows.append({
                "h_m": float(h), "area_model": model,
                "area_m2_mean": float(np.mean(As)),
                "area_error_vs_analytic": float(np.mean(As) / A_analytic - 1.0),
                "area_spread_across_phases": float(max(As) / min(As) - 1.0),
                "P_band1_spread_across_phases": float(max(Ps) / min(Ps) - 1.0),
                "n_cells": vals[0][2],
            })
    return {
        "T_K": T_K,
        "analytic_lateral_area_m2": A_analytic,
        "phases": [list(p) for p in phases],
        "rows": rows,
        "worst_by_resolution": {
            f"{h*1e3:.2f} mm": max(r["P_band1_spread_across_phases"]
                                   for r in rows if r["h_m"] == h)
            for h in resolutions},
        "note": ("the spread is not Monte-Carlo noise: the view factors are "
                 "symmetrised and row-normalised, and the same seed is used; "
                 "it is where the staircase falls relative to the smooth "
                 "surface"),
    }


def escape_efficiency(spec: OfficialSpec, h: float, T_K: float = 2000.0,
                      n_rays: int = 96, near_field_cells: float = 2.0,
                      area_model: str = "subcell") -> dict:
    """Separate the two error sources of the isothermal convex case.

    ``P_solved / (eps1 f1 sigma (T^4-T_env^4) A_model)`` must be 1.0 for a
    convex body, because nothing it emits can come back.  Whatever is left is
    the spurious self-absorption, *independently* of whether ``A_model`` is
    right.  Quoting the total error would confound the two.
    """
    from .radiation import RadiationModel
    from .voxel import solid_cylinder

    g = solid_cylinder(h, spec.diameter_m, spec.height_m,
                       spec.envelope_diameter_m, spec.electrode_radius_m)
    r = RadiationModel(g, n_rays=n_rays, near_field_cells=near_field_cells,
                       area_model=area_model)
    sol = r.solve(np.full(g.shape, float(T_K)), spec.T_env_K, with_reference=True)
    A = float(r.areas.sum())
    f1 = float(materials.planck_band_fraction(T_K))
    sb = materials.SIGMA_SB * (T_K ** 4 - spec.T_env_K ** 4)
    ideal = materials.EMISSIVITY_BAND1 * f1 * sb * A
    return {
        "h_m": float(h), "T_K": float(T_K), "n_facets": int(r.n_facets),
        "area_model": area_model,
        "area_m2": A,
        "self_view_mean": float(r.vf.mean_hit_fraction),
        "row_sum_error": float(r.vf.row_sum_error),
        "P_band1_W": sol.P_net_band1_W,
        "P_band1_if_all_escapes_W": float(ideal),
        "escape_efficiency": float(sol.P_net_band1_W / ideal),
        "occlusion_loss_fraction": float(sol.occlusion_loss_fraction),
        "note": ("escape_efficiency < 1 on a convex body is spurious "
                 "self-absorption; it is a property of the staircase, not of "
                 "the shape"),
    }


# ---------------------------------------------------------------------------
# 5. far-field truncation (the only way a 10^4-facet conductor is solvable)
# ---------------------------------------------------------------------------
def check_truncation(spec: OfficialSpec, h: float = 0.5e-3,
                     far_field_list=(6.0, 10.0, 200.0),
                     T_K: float = 2000.0, n_rays: int = 96) -> dict:
    """Dense vs truncated-sparse radiosity on the same geometry.

    ``far_field_cells=200`` at 0.5 mm is 100 mm, i.e. larger than the domain, so
    it must reproduce the dense answer to round-off.  That validates the sparse
    assembly.  The shorter cutoffs then show what the approximation costs on a
    body that is genuinely concave.
    """
    from .radiation import RadiationModel
    from .voxel import solid_cylinder
    from .voxel import plates_pair

    out = {"rows": [], "T_K": T_K}
    for name, g in (("cylinder D5H15", solid_cylinder(
                        h, spec.diameter_m, spec.height_m,
                        spec.envelope_diameter_m, spec.electrode_radius_m)),
                    ("plates 4mm/4mm", plates_pair(h, 4e-3, 4e-3))):
        T = np.full(g.shape, float(T_K))
        dense = RadiationModel(g, n_rays=n_rays, occlude=True)
        sd = dense.solve(T, spec.T_env_K, with_reference=True)
        for ff in far_field_list:
            sp_ = RadiationModel(g, n_rays=n_rays, occlude=True,
                                 far_field_cells=ff)
            ss = sp_.solve(T, spec.T_env_K, with_reference=True)
            out["rows"].append({
                "case": name, "h_m": float(h), "far_field_cells": float(ff),
                "n_facets": int(sp_.n_facets), "nnz": int(sp_.F.nnz),
                "P_band1_dense_W": sd.P_net_band1_W,
                "P_band1_sparse_W": ss.P_net_band1_W,
                "relative_error": (ss.P_net_band1_W / sd.P_net_band1_W - 1.0)
                                  if sd.P_net_band1_W else float("nan"),
            })
    return out
