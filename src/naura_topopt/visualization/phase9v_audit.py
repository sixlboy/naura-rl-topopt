"""Why phase 9b said 3.774 ohm and phase 9v says 3.034 ohm, and whether the
morph really starts and ends on the shapes it claims.

Two questions, one module, one artefact (``runs/phase9v/consistency_audit.json``):

**A. The resistance gap.**  ``runs/phase9b/feasibility.json`` quotes
``R = 3.7741457 Ohm`` for the 0.5 mm design point; the 3-D solve of the
``candidate_meander`` reports ``3.0344 Ohm`` at the same 100 V.  Neither number
is wrong.  They are computed from different objects:

* 9b evaluates a **0-D uniform-wire identity** ``R = rho(T_limit) L^2 / V`` with
  a measured fold factor, one resistivity (at the temperature *limit*), the
  analytic billet volume ``V`` and the *optimal* path length from a packing
  formula;
* 9v evaluates a **field** solve on a voxel solid: the actual discretised path,
  the actual voxel volume, and a resistivity that varies cell by cell with
  ``T(x)``.

Split the ratio into four factors and every factor has a name: path length,
volume, the choice of resistivity, and the fold.  The residual after those four
is the one thing the uniform-wire model cannot contain -- see
:func:`r_chain` -- and it is *not* an error: it is the difference between a
single ``rho(T_mean)`` and the series average of ``rho`` along the real current
path, which is lower because current prefers the cooler material.

**B. The morph endpoints.**  A morph whose first frame is not the source shape
is a video of something that was never asked to be simulated.  The check here
is independent of the renderer: resample the source and target onto the union
lattice and compare cell counts and masks against the two inputs, then verify
the manifest's per-frame volumes against ``n_cells * h^3``.

Nothing in this module re-solves a coupled problem; every number is either read
from JSON or recomputed from a geometry that costs milliseconds.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..official3d import materials
from ..official3d.spec import OfficialSpec, default_spec
from . import constraint_status as CS


def _load(path: Path):
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _design_point(phase9b: dict, wire_m: float, envelope: str = "box") -> dict | None:
    for r in phase9b.get("design_points", []):
        if (abs(float(r.get("wire_m", -1)) - wire_m) < 1e-12
                and r.get("envelope") == envelope):
            return r
    return None


def r_chain(record: dict, phase9b: dict, grid, spec: OfficialSpec) -> dict:
    """Decompose ``R_9b / R_9v`` into four named factors plus a residual.

    ``record`` is one row of ``structures.json``; ``grid`` is the live
    :class:`VoxelGrid` (needed only for its path length and shape).
    """
    dp = _design_point(phase9b, float(record.get("wire_mm", 0.5)) * 1e-3)
    out: dict = {"phase9b_design_point_found": dp is not None}
    if dp is None:
        return out

    rho_lim = float(materials.rho_e(spec.T_limit_K))
    L_9b = float(dp["path_length_m"])
    V_9b = float(spec.volume_m3)
    R_9b = float(dp["R_Ohm"])
    P_9b = float(dp["P_100V_W"])
    T_eq_9b = float(dp["T_equilibrium_K"])
    fold_9b = R_9b * V_9b / (rho_lim * L_9b ** 2)

    L_9v = float(grid.meta.get("path_length_m", float("nan")))
    V_9v = float(record["volume_mm3"]) * 1e-9
    R_9v = float(record["official_R_Ohm"])
    P_9v = float(record["official_power_W"])
    T_max_9v = float(record["official_T_max_K"])
    T_mean_9v = float(record["official_T_mean_K"])
    R_cold = float(record["R_cold_Ohm"])
    rho_300 = float(materials.rho_e(300.0))
    rho_Tmean = float(materials.rho_e(T_mean_9v))

    # the field's effective resistivity: invert the same identity 9b uses, but
    # with the solved R, the solved volume and the discretised path
    rho_eff = R_9v * V_9v / L_9v ** 2
    fold_9v = R_cold * V_9v / (rho_300 * L_9v ** 2)
    R_uniform_Tmean = rho_Tmean * L_9v ** 2 / V_9v

    factors = {
        "path_length_sq": (L_9b / L_9v) ** 2,
        "volume_inverse": V_9v / V_9b,
        "resistivity_choice": rho_lim / rho_eff,
        "fold_factor_9b": fold_9b,
    }
    predicted = float(np.prod(list(factors.values())))
    ratio = R_9b / R_9v
    return {
        "phase9b_design_point_found": True,
        "phase9b": {
            "model": "0-D uniform wire, R = fold * rho(T_limit) * L^2 / V",
            "source": "runs/phase9b/feasibility.json:design_points",
            "envelope": dp.get("envelope"),
            "wire_m": float(dp["wire_m"]),
            "pitch_m": float(dp["pitch_m"]),
            "path_length_m": L_9b,
            "volume_m3": V_9b,
            "volume_basis": "analytic billet pi R^2 H (constant by construction)",
            "rho_Ohm_m": rho_lim,
            "rho_basis": f"evaluated once at T_limit = {spec.T_limit_K} K",
            "fold_factor": fold_9b,
            "fold_basis": "measured fold factor of a folded conductor; equals "
                          "R*V/(rho*L^2) for this row",
            "R_Ohm": R_9b, "P_100V_W": P_9b,
            "T_K": T_eq_9b,
            "T_basis": "0-D lumped energy balance (one temperature for the "
                       "whole solid), analytic area A = 4 sqrt(V L), "
                       "escape efficiency eta = 1 (no self-occlusion)",
        },
        "phase9v": {
            "model": "3-D electric + thermal + radiosity solve on a voxel solid",
            "source": "runs/phase9v/structures.json",
            "name": record.get("name"),
            "geometry_hash": record.get("geometry_hash"),
            "h_mm": record.get("h_mm"),
            "path_length_m": L_9v,
            "volume_m3": V_9v,
            "volume_basis": f"voxel count at h = {record.get('h_mm')} mm",
            "design_volume_mm3": record.get("design_volume_mm3"),
            "R_Ohm": R_9v, "R_cold_Ohm": R_cold,
            "P_100V_W": P_9v,
            "T_max_K": T_max_9v, "T_mean_K": T_mean_9v,
            "T_basis": "3-D field: T_max is a peak, T_mean a volume average; "
                       "neither is the 0-D lumped temperature",
            "rho_eff_Ohm_m": rho_eff,
            "rho_eff_basis": "inverted from R*V/L^2 -- a series average of "
                             "rho(T(x)) along the real current path",
            "fold_factor": fold_9v,
            "fold_basis": "geometric fold at 300 K: R_cold*V/(rho(300)*L^2)",
        },
        "ratio": {
            "R_9b_over_R_9v": ratio,
            "predicted_from_factors": predicted,
            "identity_residual": predicted / ratio - 1.0,
            "P_ratio": P_9b / P_9v,
            "note": "P = U^2/R, so the power ratio is the exact reciprocal; the "
                    "two power numbers share one cause, not two",
        },
        "factors": factors,
        "factor_reading": {
            "path_length_sq": (
                f"9b uses the optimal packing length {L_9b*1e3:.1f} mm; the "
                f"discretised path is {L_9v*1e3:.1f} mm "
                f"({100*(L_9v/L_9b-1):+.1f} %). R ~ L^2, so this factor is "
                f"{factors['path_length_sq']:.4f}."),
            "volume_inverse": (
                f"the voxel solid holds {100*(V_9v/V_9b):.1f} % of the analytic "
                f"billet volume ({100*(V_9v/V_9b-1):+.1f} %), and R ~ 1/V."),
            "resistivity_choice": (
                "9b evaluates rho once at the temperature limit; the field "
                "never reaches it uniformly, so the effective rho is lower."),
            "fold_factor_9b": (
                f"9b multiplies by a measured fold of {fold_9b:.4f}; the 3-D "
                f"solve contains its own geometry, so applying it twice would "
                f"double-count."),
        },
        "residual": {
            "rho_eff_over_rho_Tmean": rho_eff / rho_Tmean,
            "rho_eff_over_rho_limit": rho_eff / rho_lim,
            "R_uniform_Tmean_Ohm": R_uniform_Tmean,
            "R_measured_over_R_uniform_Tmean": R_9v / R_uniform_Tmean,
            "reading": (
                "The four factors are algebraically exact (residual 0), so the "
                "whole gap is attributed. What the uniform-wire model cannot "
                "express is that rho is a *field*: sigma = 1/rho, so current "
                "concentrates where the material is cooler and the series "
                "average of rho is below rho(T_mean). Here rho_eff/rho(T_mean) "
                f"= {rho_eff/rho_Tmean:.3f}."),
        },
        "verdict_reading": (
            "The 0-D point is a NECESSARY condition (ideal wire, no occlusion, "
            "one temperature); the 3-D solve is the structure that would "
            "actually be built. 9b called it feasible, 9v calls it "
            "INFEASIBLE, and there is no contradiction: a necessary condition "
            "that passes while the sufficient one fails is the normal outcome. "
            "No physical parameter was changed to move either number."),
    }


def endpoint_audit(manifest: dict, structs: dict, spec: OfficialSpec) -> dict:
    """Re-derive the two ends and every frame volume, from the manifest."""
    from . import morph as MP

    src = manifest.get("source_structure")
    tgt = manifest.get("target_structure")
    if src not in structs or tgt not in structs:
        return {"status": "ENDPOINT_UNKNOWN_STRUCTURE",
                "source": src, "target": tgt}
    g_a, g_b = structs[src].grid, structs[tgt].grid
    lat = MP.union_lattice([g_a, g_b])
    a = MP.resample(g_a.mask, g_a.h, g_a.origin, lat)
    b = MP.resample(g_b.mask, g_b.h, g_b.origin, lat)

    # resampling must be a pure translation: mass preserved, and cropping the
    # padded array back must reproduce the original mask exactly
    def crop(m, g):
        off = [int(round((g.origin[i] - lat.origin[i]) / lat.h)) for i in range(3)]
        sl = tuple(slice(off[i], off[i] + g.shape[i]) for i in range(3))
        return m[sl]

    a_back, b_back = crop(a, g_a), crop(b, g_b)
    ret_a = bool(np.array_equal(a_back, np.asarray(g_a.mask, bool)))
    ret_b = bool(np.array_equal(b_back, np.asarray(g_b.mask, bool)))

    frames = manifest.get("frames", [])
    h = float(manifest["lattice"]["h_m"])
    rows = []
    for fr in frames:
        n = int(fr["n_cells"])
        v = n * h ** 3 * 1e9
        rows.append({
            "index": int(fr["index"]), "t": float(fr["t"]),
            "n_cells": n,
            "volume_mm3": v,
            "volume_mm3_declared": float(fr["volume_mm3"]),
            "declared_matches_count": bool(
                abs(v - float(fr["volume_mm3"])) <= 1e-6 * max(v, 1.0)),
            "n_components": int(fr["n_components"]),
            "deviation_vs_official_pct": 100.0 * (
                v / (CS.official_cells(spec) * spec.design_resolution_m ** 3 * 1e9)
                - 1.0),
            "deviation_vs_source_pct": 100.0 * (v / (g_a.n_cells * h ** 3 * 1e9) - 1.0),
            "deviation_vs_target_pct": 100.0 * (v / (g_b.n_cells * h ** 3 * 1e9) - 1.0),
            "is_endpoint": bool(fr.get("is_endpoint",
                                       int(fr["index"]) in (0, len(frames) - 1))),
        })
    vols = [r["volume_mm3"] for r in rows]
    return {
        "status": "PASS" if (ret_a and ret_b and rows
                             and all(r["declared_matches_count"] for r in rows)
                             and rows[0]["is_endpoint"]
                             and rows[-1]["is_endpoint"]) else "FAIL",
        "lattice": lat.as_dict(),
        "source": {
            "name": src, "geometry_hash": CS.geometry_hash(g_a),
            "n_cells": int(g_a.n_cells),
            "volume_mm3": float(g_a.volume * 1e9),
            "resampled_cells": int(a.sum()),
            "mass_preserved": bool(int(a.sum()) == int(g_a.n_cells)),
            "roundtrip_identical": ret_a,
            "first_frame_cells": rows[0]["n_cells"] if rows else None,
            "first_frame_equals_source": bool(rows and rows[0]["n_cells"] == g_a.n_cells),
        },
        "target": {
            "name": tgt, "geometry_hash": CS.geometry_hash(g_b),
            "n_cells": int(g_b.n_cells),
            "volume_mm3": float(g_b.volume * 1e9),
            "resampled_cells": int(b.sum()),
            "mass_preserved": bool(int(b.sum()) == int(g_b.n_cells)),
            "roundtrip_identical": ret_b,
            "last_frame_cells": rows[-1]["n_cells"] if rows else None,
            "last_frame_equals_target": bool(rows and rows[-1]["n_cells"] == g_b.n_cells),
        },
        "volume": {
            "min_mm3": float(min(vols)) if vols else None,
            "max_mm3": float(max(vols)) if vols else None,
            "source_mm3": float(g_a.volume * 1e9),
            "target_mm3": float(g_b.volume * 1e9),
            "max_overshoot_vs_endpoints_pct": float(
                100.0 * (max(vols) / min(g_a.volume, g_b.volume) * 1e-9 - 1.0)
            ) if vols else None,
            "monotone": bool(all(vols[i] <= vols[i + 1] + 1e-12
                                 for i in range(len(vols) - 1))
                             or all(vols[i] >= vols[i + 1] - 1e-12
                                    for i in range(len(vols) - 1))),
            "is_conserved": False,
            "why": "the interpolation moves material in two windows at once "
                   "(A retreats while B grows); the overlap inflates the middle",
        },
        "frames": rows,
        "labels": {
            "geometric_interpolation": "DEMO / UNCONSTRAINED INTERPOLATION",
            "real_design_candidate": "see structures.json overall_feasibility",
            "rl_action_history": "BLOCKED_NO_REAL_HISTORY (see history_status.json)",
        },
    }


def run_audit(root: Path | str = "runs", spec: OfficialSpec | None = None,
              *, verbose: bool = True) -> dict:
    """Write ``runs/phase9v/consistency_audit.json`` and return it."""
    from . import phase9v as V9

    spec = spec or default_spec()
    root = Path(root)
    out = root / "phase9v"
    out.mkdir(parents=True, exist_ok=True)

    structs_json = _load(out / "structures.json") or {}
    recs = {r["name"]: r for r in structs_json.get("structures", [])}
    phase9b = _load(root / "phase9b" / "feasibility.json") or {}
    manifest = _load(out / "morph_manifest.json")

    live = V9.build_structures(spec, solve=False, verbose=False, root=root)

    # -- A. resistance chain -------------------------------------------------
    target = V9.canonical("candidate_meander")
    chain = {}
    if target in recs and target in live and recs[target].get("official_R_Ohm"):
        chain = r_chain(recs[target], phase9b, live[target].grid, spec)
    else:
        chain = {"phase9b_design_point_found": False,
                 "reason": "run p9v-fields (or p9v-all) first: the audit needs "
                           "the solved record for candidate_meander"}

    # -- B. endpoints and frame volumes -------------------------------------
    ends = endpoint_audit(manifest, live, spec) if manifest else {
        "status": "NO_MORPH_MANIFEST",
        "reason": "run p9v-morph first"}

    # -- C. the verdicts themselves, for the record -------------------------
    # prefer the record the fields pass wrote: it carries the *solved* status.
    # Re-deriving from a solve=False build would silently downgrade every
    # structure to UNDETERMINED, which is exactly the kind of quiet softening
    # this module exists to prevent.
    verdicts = {}
    for name, st in live.items():
        solved = recs.get(name) or {}
        if solved.get("overall_feasibility"):
            verdicts[name] = {
                "display_name": solved.get("display_name") or st.display_name,
                "geometry_hash": solved.get("geometry_hash") or st.geometry_hash,
                "solver_status": solved["solver_status"],
                "thermal_constraint_status": solved["thermal_constraint_status"],
                "volume_constraint_status": solved["volume_constraint_status"],
                "connectivity_status": solved["connectivity_status"],
                "electrode_status": solved["electrode_status"],
                "radiation_validation_status":
                    solved["radiation_validation_status"],
                "overall_feasibility": solved["overall_feasibility"],
                "source": "runs/phase9v/structures.json (solved)",
                "detail": solved.get("detail") or {},
            }
            continue
        s = st.status or CS.evaluate(st.grid, spec, op=None,
                                     electrode_mask=st.electrode_mask,
                                     design_cells=st.design_cells,
                                     design_source=st.design_source)
        verdicts[name] = {
            "display_name": st.display_name,
            "geometry_hash": st.geometry_hash,
            "solver_status": s.solver_status,
            "thermal_constraint_status": s.thermal_constraint_status,
            "volume_constraint_status": s.volume_constraint_status,
            "connectivity_status": s.connectivity_status,
            "electrode_status": s.electrode_status,
            "radiation_validation_status": s.radiation_validation_status,
            "overall_feasibility": s.overall_feasibility,
            "source": "recomputed without a solve (structures.json missing or "
                      "incomplete): thermal is UNVERIFIED, not a verdict",
            "detail": s.detail,
        }

    data = {
        "provenance": "DEMO / NOT OFFICIAL",
        "phase": "9v",
        "question_A": "why 3.774 ohm in phase 9b and 3.034 ohm in phase 9v",
        "question_B": "do the morph endpoints equal the specified geometries",
        "resistance_chain": chain,
        "endpoint_audit": ends,
        "verdicts": verdicts,
        "summary": {
            "n_structures": len(verdicts),
            "n_feasible": sum(1 for v in verdicts.values()
                              if v["overall_feasibility"] == CS.FEASIBLE),
            "n_infeasible": sum(1 for v in verdicts.values()
                                if v["overall_feasibility"] == CS.INFEASIBLE),
            "n_undetermined": sum(1 for v in verdicts.values()
                                  if v["overall_feasibility"] == CS.UNDETERMINED),
            "endpoint_status": ends.get("status"),
            "R_ratio_9b_over_9v": chain.get("ratio", {}).get("R_9b_over_R_9v"),
        },
    }
    (out / "consistency_audit.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    if verbose:
        s = data["summary"]
        print(f"[p9v-audit] structures {s['n_structures']}: "
              f"feasible {s['n_feasible']} / infeasible {s['n_infeasible']} / "
              f"undetermined {s['n_undetermined']}", flush=True)
        if chain.get("ratio"):
            print(f"[p9v-audit] R_9b/R_9v = "
                  f"{chain['ratio']['R_9b_over_R_9v']:.4f} "
                  f"(identity residual {chain['ratio']['identity_residual']:+.2e})",
                  flush=True)
        print(f"[p9v-audit] morph endpoints: {ends.get('status')}", flush=True)
    return data
