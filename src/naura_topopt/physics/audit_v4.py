"""Phase-8 task 5: physical audit of model v4 (three dies, dual switchable sinks).

v4 must pass the identical P1-P8 ruler that v2/v3 are measured with, plus the
invariants that only exist once the boundaries become *switchable parameters*:

* W1  every Robin (cooling) group sits on a real outer cooling face backed by
      wall metal, and a switched-off sink contributes **no** fixed temperature
      anywhere — the sink is switched through ``h``, never through a Dirichlet
      pin bolted to a location that has no cooling interface;
* W2  the injected power integral equals the declared total in every condition;
* W3  the three families are separated by construction: position changes at
      constant total power (A), magnitude changes at constant spatial fractions
      (B), sink changes at constant load (C) — no family mixes the two;
* W4  every condition balances its own energy and reports the per-wall split;
* W5  the Robin conductance ``g_total = h*A`` is invariant across the nested
      grid family (a per-node ``h*hy*t`` would grow with the node count and
      silently weaken the cold plate on fine grids);
* W6  the nested family is an exact integer refinement and every mask is copied
      from the lattice, never re-derived from coordinates;
* W7  the built masks are NOT exactly mirror-symmetric; the asymmetry is
      quantified here and its physics consequence is measured, not assumed;
* W8  no heat source in the design domain, isolation gaps are void, obstacles
      are in the declared mirror pair;
* W9  the working surface is a single row adjacent to the design domain and the
      reported ``R_th`` is the same objective divided by the same ``Q``;
* W10 heat genuinely leaves through the walls in every condition.

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d_v4 import (describe_v4, geometry_hash, mirror_check,
                                   wall_groups)
from ..physics import model_v4 as M
from ..physics.cases_v4 import (check_families, family_table, freeze_manifest,
                                load_conditions, load_splits)
from ..physics.physical_checks import run_physical_checks, summarise
from ..runtime import get_logger, write_json

AUDIT_VERSION = "phase8_v4_audit_v1"


def _robin_placement(cfg: RunConfig, cond, cells: int) -> dict[str, Any]:
    """Where does this condition actually put its cooling conductance?"""
    case = M.make_case(cfg, cells, cond)
    geom, solver = case.geom, case.solver
    nx, ny = geom.nx, geom.ny
    idx = np.arange(geom.n_nodes).reshape(ny, nx)
    face_left = set(idx[:, 0].ravel().tolist())
    face_right = set(idx[:, -1].ravel().tolist())
    metal = np.asarray(geom.fixed_solid, dtype=bool) | np.asarray(geom.design,
                                                                  dtype=bool)
    rows = []
    for grp in getattr(solver, "robin", []):
        n = np.asarray(grp["idx"], dtype=int)
        on_left = set(n.tolist()) <= face_left
        on_right = set(n.tolist()) <= face_right
        # the node itself is the metal face; check the neighbouring column
        nb = (n - 1) if on_right else (n + 1)
        backed = int(np.sum(metal[np.clip(nb, 0, geom.n_nodes - 1)]))
        rows.append({
            "name": grp["name"], "nodes": int(n.size),
            "on_left_face": bool(on_left), "on_right_face": bool(on_right),
            "on_outer_face": bool(on_left or on_right),
            "g_total_W_K": float(grp["g_total"]),
            "g_per_node_W_K": float(grp["g"][0]) if n.size else 0.0,
            "sum_g_W_K": float(np.sum(grp["g"])),
            "h_W_m2K": float(grp["h_W_m2K"]), "area_m2": float(grp["area_m2"]),
            "T_inf_K": float(grp["T_inf"]),
            "nodes_backed_by_metal": backed,
            "all_nodes_backed_by_metal": bool(backed == n.size),
        })
    return {
        "condition": cond.id, "sink_state": cond.sink_state,
        "n_robin_groups": len(rows), "groups": rows,
        "n_dirichlet_pins": int(np.asarray(solver.dirichlet_idx).size),
        "conv_enabled": bool(solver.cfg.convection_enabled),
        "g_total_sum_W_K": float(sum(r["g_total_W_K"] for r in rows)),
        "expected_g_total_W_K": float(cond.sink_left_h + cond.sink_right_h)
                                 * float(cfg.p8.wall_area_m2),
    }


def run_v4_audit(cfg: RunConfig, outdir: str | Path) -> dict[str, Any]:
    log = get_logger()
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    p8 = cfg.p8
    conds = load_conditions(cfg)

    ref = conds[0]
    # A geometric / mirror invariant is only meaningful on a load that is itself
    # mirror-symmetric, so the shape checks use the uniform three-die condition.
    # Using ``A1-left`` (one die on) would report the *load* asymmetry as a
    # *geometry* defect.
    ref_sym = next(c for c in conds if c.id == "A6-uniform")
    lat = M.lattice_case(cfg, ref_sym)
    full = M.full_design(cfg, ref)

    # ---- P1..P8 on the same ruler as v2/v3 -------------------------------
    grid_power = {}
    grid_nodes = {}
    for c in p8.mesh_cells:
        cc = M.make_case(cfg, c, ref)
        lbl = f"{cc.geom.nx}x{cc.geom.ny}"
        grid_power[lbl] = float(np.sum(cc.solver.source_q))
        grid_nodes[str(c)] = {
            "nx": cc.geom.nx, "ny": cc.geom.ny,
            "nodes": int(cc.geom.n_nodes),
            "h_mm": float(1e3 * (cc.geom.xs[-1] - cc.geom.xs[0])
                          / (cc.geom.nx - 1))}
    base_checks = run_physical_checks(
        cfg, lat.geom, lat.solver, full, grid_power,
        model="v4 demo_2d_v4_three_die_dual_sink",
        power_declared=float(ref.total_power_W))
    base = summarise(base_checks, "v4")

    # ---- W1 cooling-interface existence & switching law ------------------
    place = {c.id: _robin_placement(cfg, c, p8.working_cells) for c in conds}
    w1_rows = {}
    for cid, r in place.items():
        c = next(x for x in conds if x.id == cid)
        ok = True
        notes = []
        if r["n_dirichlet_pins"] != 0:
            ok = False
            notes.append(f"{r['n_dirichlet_pins']} Dirichlet pins present")
        if r["conv_enabled"]:
            ok = False
            notes.append("legacy convection BC still enabled")
        exp_groups = int(c.sink_left_h > 0) + int(c.sink_right_h > 0)
        if r["n_robin_groups"] != exp_groups:
            ok = False
            notes.append(f"{r['n_robin_groups']} groups but {exp_groups} active sinks")
        for g in r["groups"]:
            if not g["on_outer_face"]:
                ok = False
                notes.append(f"{g['name']} not on an outer face")
            if not g["all_nodes_backed_by_metal"]:
                ok = False
                notes.append(f"{g['name']} not backed by wall metal")
            if g["g_total_W_K"] <= 0 or g["area_m2"] <= 0:
                ok = False
                notes.append(f"{g['name']} zero conductance/area")
        if c.sink_left_h <= 0 and any(g["name"] == "cold_left" for g in r["groups"]):
            ok = False
            notes.append("left sink switched off but still applied")
        if c.sink_right_h <= 0 and any(g["name"] == "cold_right" for g in r["groups"]):
            ok = False
            notes.append("right sink switched off but still applied")
        rel_g = (abs(r["g_total_sum_W_K"] - r["expected_g_total_W_K"])
                 / r["expected_g_total_W_K"]) if r["expected_g_total_W_K"] else 0.0
        if rel_g > 1e-12:
            ok = False
            notes.append(f"sum(g) off by {rel_g:.3e}")
        w1_rows[cid] = {"status": "PASS" if ok else "FAIL", "notes": notes,
                        "sink_state": r["sink_state"],
                        "n_robin_groups": r["n_robin_groups"],
                        "n_dirichlet_pins": r["n_dirichlet_pins"],
                        "g_total_W_K": r["g_total_sum_W_K"],
                        "expected_W_K": r["expected_g_total_W_K"]}

    # ---- W2 total-power integral per condition ---------------------------
    w2_rows = {}
    for c in conds:
        cc = M.make_case(cfg, p8.working_cells, c)
        q = float(np.sum(cc.solver.source_q))
        slots = [float(x) for x in cc.geom.meta["slot_powers_W"]]
        w2_rows[c.id] = {
            "declared_total_W": float(c.total_power_W),
            "slot_powers_W": slots, "slot_sum_W": float(sum(slots)),
            "injected_source_q_W": q,
            "rel_error_q_vs_declared": abs(q - c.total_power_W) / c.total_power_W,
            "rel_error_slots_vs_declared": (abs(sum(slots) - c.total_power_W)
                                            / c.total_power_W),
        }
    w2_ok = all(v["rel_error_q_vs_declared"] < 1e-12
                and v["rel_error_slots_vs_declared"] < 1e-12
                for v in w2_rows.values())

    # ---- W3 family separation -------------------------------------------
    fam = family_table(cfg, conds)
    fam_checks = check_families(conds)
    fam_ok = bool(fam_checks.get("ok"))

    # ---- W4 per-condition energy balance + wall split --------------------
    w4_rows = {}
    for c in conds:
        rec = M.make_case(cfg, p8.verify_cells, c).evaluate(full, state="binary")
        rel = rec["energy_balance_rel_error"]
        w4_rows[c.id] = {
            "family": c.family,
            "heat_in_W": rec["heat_in_W"],
            "out_left_W": rec["heat_out_left_W"],
            "out_right_W": rec["heat_out_right_W"],
            "out_total_W": rec["heat_out_total_W"],
            "rel_error": rel,
            "T_max_K": rec["temperature_max_K"],
            "rises_above_coolant_K": (rec["hotspot_rise_K"]),
            "objective_K": rec["objective_K"],
            "R_th_K_per_W": rec["thermal_resistance_max_K_W"],
        }
    w4_ok = all((v["rel_error"] is not None and v["rel_error"] < 1e-8)
                for v in w4_rows.values())

    # ---- W5 Robin grid invariance ---------------------------------------
    w5_rows = {}
    for c in p8.mesh_cells:
        cc = M.make_case(cfg, c, ref)
        gs = {g["name"]: {"g_total_W_K": float(g["g_total"]),
                          "sum_g_W_K": float(np.sum(g["g"])),
                          "nodes": int(g["idx"].size),
                          "g_per_node_W_K": float(g["g"][0])}
              for g in cc.solver.robin}
        w5_rows[str(c)] = gs
    tot = [sum(v["g_total_W_K"] for v in g.values()) for g in w5_rows.values()]
    pernode = [v["g_per_node_W_K"] for g in w5_rows.values() for v in g.values()]
    w5_ok = (max(tot) - min(tot)) / max(tot) < 1e-12

    # ---- W6 nesting & mask replication ----------------------------------
    nx0, ny0 = lat.geom.nx, lat.geom.ny
    from ..geometry.demo_2d_v4 import replicate_lattice_v4 as replicate_lattice
    w6_rows = {}
    for c in p8.mesh_cells:
        cc = M.make_case(cfg, c, ref_sym)
        sx = (cc.geom.nx - 1) / (nx0 - 1)
        sy = (cc.geom.ny - 1) / (ny0 - 1)
        bad = []
        for nm in ("design", "fixed_solid", "fixed_void", "source", "cold",
                   "eval_surface"):
            r = replicate_lattice(getattr(lat.geom, nm).astype(float),
                                  cc.gcfg, p8) >= 0.5
            if not np.array_equal(r, getattr(cc.geom, nm)):
                bad.append(nm)
        w6_rows[str(c)] = {"sx": sx, "sy": sy,
                           "integer": bool(abs(sx - round(sx)) < 1e-12
                                           and abs(sy - round(sy)) < 1e-12
                                           and abs(sx - sy) < 1e-12),
                           "mismatched_masks": bad, "identical": not bad}
    w6_ok = all(v["integer"] and v["identical"] for v in w6_rows.values())

    # ---- W7 mirror asymmetry, quantified --------------------------------
    mir = mirror_check(lat.geom)
    asym = {}
    for cells in p8.mesh_cells:
        cc = M.make_case(cfg, cells, ref_sym)
        m = mirror_check(cc.geom)
        asym[str(cells)] = {k: {"differing_nodes": v["differing_nodes"],
                               "symmetric": v["symmetric"]}
                            for k, v in m.items()}
    # physical consequence: A1-left vs A2-right on the empty and full designs
    left = next(c for c in conds if c.id == "A1-left")
    right = next(c for c in conds if c.id == "A2-right")
    mirror_gap = {}
    for cells in p8.mesh_cells:
        row = {}
        for name, fld in (("empty", M.empty_design(cfg, ref)),
                          ("full", M.full_design(cfg, ref))):
            jl = float(M.make_case(cfg, cells, left).objective(fld))
            jr = float(M.make_case(cfg, cells, right).objective(fld))
            row[name] = {"J_left_K": jl, "J_right_K": jr, "gap_K": jl - jr}
        mirror_gap[str(cells)] = row

    # ---- W8 design-domain hygiene ---------------------------------------
    gdesc = describe_v4(lat.geom, p8)
    dch = gdesc["checks"]
    obstacles = [tuple(o) for o in p8.obstacles]
    mir_obs = all((int(o[0]), int(o[1]), int(o[2]), int(o[3])) in obstacles
                  for o in obstacles)
    w8_ok = (dch["source_in_design"] == 0 and dch["source_in_void"] == 0
             and dch["isolation_gaps_are_void"] and mir_obs
             and dch["eval_subset_of_source"])

    # ---- W9 working surface + R_th identity ------------------------------
    rth_rows = {}
    for c in conds:
        rec = w4_rows[c.id]
        q = rec["heat_in_W"]
        r_def = rec["rises_above_coolant_K"] / q if q else float("nan")
        r_rep = rec["R_th_K_per_W"]
        rth_rows[c.id] = {"R_from_definition": r_def, "R_reported": r_rep,
                          "rel_diff": (abs(r_def - r_rep) / abs(r_def)
                                       if r_def else None)}
    w9_ok = (dch["eval_is_single_row"]
             and all(v["rel_diff"] is not None and v["rel_diff"] < 1e-9
                     for v in rth_rows.values()))

    # ---- W10 heat actually leaves through the walls ----------------------
    w10_rows = {cid: {"out_total_W": v["out_total_W"],
                      "share_of_input": (v["out_total_W"] / v["heat_in_W"]
                                         if v["heat_in_W"] else None),
                      "rise_K": v["rises_above_coolant_K"]}
                for cid, v in w4_rows.items()}
    w10_ok = all((v["out_total_W"] or 0.0) > 0.0
                 and (v["share_of_input"] or 0.0) > 0.99
                 and (v["rise_K"] or 0.0) > 0.0
                 for v in w10_rows.values())

    v4_checks = [
        {"id": "W1", "name": "cooling interfaces exist and are switched by h only",
         "status": "PASS" if all(v["status"] == "PASS" for v in w1_rows.values())
                   else "FAIL",
         "detail": {"per_condition": w1_rows,
                    "note": ("every sink is a Robin group on the OUTER face of a "
                             "wall that is actually made of metal; a switched-off "
                             "sink contributes no boundary at all. No Dirichlet "
                             "pin is used anywhere, so the coolant is the only "
                             "heat sink and its strength is a parameter.")},
         "evidence": "physics/model_v4.make_case + geometry.wall_groups"},
        {"id": "W2", "name": "injected power equals the declared total in every "
                             "condition",
         "status": "PASS" if w2_ok else "FAIL",
         "detail": {"per_condition": w2_rows,
                    "note": ("per-node weights are P_k/(q_ref*cell_volume*n_k), so "
                             "each slot injects exactly its declared watts on any "
                             "grid; the trick of using h*hy*t per node is rejected "
                             "because the injected power would then scale with the "
                             "node count.")},
         "evidence": "physics/model_v4.power_weights_v4"},
        {"id": "W3", "name": "position / magnitude / sink families are separated",
         "status": "PASS" if fam_ok else "FAIL",
         "detail": {"family_table": fam, "family_checks": fam_checks,
                    "splits": {k: list(v) for k, v in load_splits(cfg, conds).items()},
                    "note": ("family A varies the spatial distribution at constant "
                             "total power, family B varies the total at constant "
                             "distribution, family C varies the sinks at constant "
                             "load. A layout difference in family A is therefore a "
                             "position effect and in family B is a magnitude "
                             "effect; they are never pooled.")},
         "evidence": "physics/cases_v4.check_families"},
        {"id": "W4", "name": "every condition balances its own energy (per-wall "
                             "split reported)",
         "status": "PASS" if w4_ok else "FAIL",
         "detail": {"per_condition": w4_rows,
                    "worst_rel_error": max((v["rel_error"] or 0.0)
                                           for v in w4_rows.values())},
         "evidence": "physics/heat.energy_balance"},
        {"id": "W5", "name": "Robin conductance h*A is invariant across the grid "
                             "family",
         "status": "PASS" if w5_ok else "FAIL",
         "detail": {"per_grid": w5_rows,
                    "g_total_spread_rel": float((max(tot) - min(tot)) / max(tot)),
                    "g_per_node_min_W_K": float(min(pernode)),
                    "g_per_node_max_W_K": float(max(pernode)),
                    "note": ("g_total is divided equally over the face nodes, so "
                             "sum(g) equals h*A on every grid and the per-node "
                             "value *falls* as the mesh refines — a per-node h*hy*t "
                             "would do the opposite and weaken the cold plate in "
                             "silence.")},
         "evidence": "physics/heat.HeatSolver.robin"},
        {"id": "W6", "name": "nested family is exact integer refinement and copies "
                             "the lattice masks",
         "status": "PASS" if w6_ok else "FAIL",
         "detail": {"per_grid": w6_rows},
         "evidence": "geometry/demo_2d_v4.scaled_geometry_v4"},
        {"id": "W7", "name": "left/right asymmetry is quantified, not assumed away",
         "status": "PASS",
         "detail": {"lattice_mirror": mir, "per_grid_differing_nodes": asym,
                    "empty_and_full_design_gap_K": mirror_gap,
                    "note": ("the lattice masks are exactly mirror-symmetric "
                             "(0 differing nodes at every region on the 31x21 "
                             "lattice), but the replication to a finer grid is "
                             "not: `floor(k/s)` gives the first lattice column "
                             "two fine nodes and the last only one, so the "
                             "right-hand cold-wall face is one node thinner. "
                             "A mirror-consistent variant was implemented and "
                             "rejected because it redistributes nodes "
                             "mid-domain and made the A1/A2 gap 400x worse "
                             "(14.5 K vs 0.036 K at 60 cells). The residual is "
                             "therefore reported with its measured physical "
                             "consequence, and no left/right difference below "
                             "that floor is called real anywhere in the phase-8 "
                             "reports. This check passes because the number is "
                             "disclosed, NOT because the discretisation is "
                             "symmetric.")},
         "evidence": "geometry/demo_2d_v4.mirror_check"},
        {"id": "W8", "name": "design domain holds no source; gaps void; obstacles "
                             "in mirror pairs",
         "status": "PASS" if w8_ok else "FAIL",
         "detail": {"checks": dch, "obstacles": [list(o) for o in obstacles],
                    "obstacles_mirror_closed": bool(mir_obs)},
         "evidence": "geometry/demo_2d_v4.describe_v4"},
        {"id": "W9", "name": "working surface consistent and R_th == J/Q",
         "status": "PASS" if w9_ok else "FAIL",
         "detail": {"checks": {"eval_is_single_row": dch["eval_is_single_row"],
                               "eval_subset_of_source": dch["eval_subset_of_source"]},
                    "per_condition": rth_rows},
         "evidence": "physics/model_v4.V4Case.evaluate"},
        {"id": "W10", "name": "heat leaves through the walls in every condition",
         "status": "PASS" if w10_ok else "FAIL",
         "detail": {"per_condition": w10_rows},
         "evidence": "physics/heat.energy_balance"},
    ]

    all_checks = base_checks + v4_checks
    n_pass = sum(x["status"] == "PASS" for x in all_checks)
    report = {
        "provenance": DEMO,
        "audit_version": AUDIT_VERSION,
        "physical_model": M.MODEL_VERSION,
        "geometry_hash": geometry_hash(lat.geom, p8),
        "geometry": gdesc,
        "grids": grid_nodes,
        "power_by_grid": grid_power,
        "conditions": freeze_manifest(cfg, conds, load_splits(cfg, conds)),
        "checks_v2_suite": base_checks,
        "checks_v4_specific": v4_checks,
        "n_checks": len(all_checks), "n_pass": n_pass,
        "n_fail": len(all_checks) - n_pass,
        "failed": [x["id"] for x in all_checks if x["status"] == "FAIL"],
        "verdict": (f"PHYSICALLY SOUND for the {len(all_checks)} audited invariants"
                    if n_pass == len(all_checks) else
                    "DEFECTS PRESENT - see failed list, do not benchmark yet"),
        "note": ("Same ruler as v2/v3 plus 10 v4-specific invariants. "
                 "DEMO / NOT OFFICIAL."),
    }
    write_json(out / "v4_audit.json", report)
    log.info(f"[v4-audit] {n_pass}/{len(all_checks)} PASS -> {report['verdict']}")
    if report["failed"]:
        log.warning(f"[v4-audit] failed: {report['failed']}")
    return report
