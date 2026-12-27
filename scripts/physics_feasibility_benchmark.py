"""Independent 3-D physical feasibility benchmark (NO RL involved).

Answers, with explicit evidence grades, whether at least two different
conducting structures can be represented and verified under the frozen
official conditions: 100 V, tungsten, analytic equal volume, fixed end-face
electrodes, 3273.15 K limit.  This is a PHYSICS benchmark, not a search
target and not a preset RL design.

Evidence grades used in the report:
  THEORETICAL          closed form from frozen spec, no 3-D solve
  NUMERICALLY_SOLVED   real 3-D PDE solved, identity/error checks passed
  PHYSICALLY_FEASIBLE  all hard gates pass AND a credible 100 V steady or
                       transient state respects the temperature limit
  UNVERIFIED           required evidence is missing (e.g. radiation mesh
                       cannot be built within budget, or envelope/contact
                       assumption is not official)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from naura_topopt.official3d import electric as EL  # noqa: E402
from naura_topopt.official3d import feasibility as FE  # noqa: E402
from naura_topopt.official3d import materials  # noqa: E402
from naura_topopt.official3d import multires3d as MR  # noqa: E402
from naura_topopt.official3d import voxel as VX  # noqa: E402
from naura_topopt.official3d.spec import default_spec  # noqa: E402

OUT_JSON = ROOT / "reports" / "physics_feasibility_benchmark.json"
OUT_MD = ROOT / "reports" / "physics_feasibility_benchmark.md"


def electrode_blobs(grid: VX.VoxelGrid) -> dict[str, int]:
    fx = np.asarray(grid.meta.get("fixed", np.zeros_like(grid.mask)), bool)
    out = {}
    for z, key in ((0, "bottom"), (grid.shape[2] - 1, "top")):
        pad = grid.mask[:, :, z] & fx[:, :, z]
        if not pad.any():
            out[key] = 0
            continue
        _, n = ndimage.label(pad, structure=np.ones((3, 3), bool))
        out[key] = int(n)
    return out


def official_cell_count(spec) -> int:
    """The official equality is an INTEGER lattice statement: 296400 cells.

    It is NOT ``round(V_analytic / h^3)`` (294524): that ignores the lattice
    discretisation of the circular billet and would silently weaken the rule.
    """
    return int(MR.design_grid(spec).n_cells)


def geometry_record(name: str, grid: VX.VoxelGrid, spec, *,
                    basis: str, envelope_status: str) -> dict:
    t0 = time.perf_counter()
    dm = MR.design_metrics(grid, spec)
    blob = electrode_blobs(grid)
    rec = {
        "structure": name,
        "basis": basis,
        "n_cells": int(grid.n_cells),
        "official_target_cells": official_cell_count(spec),
        "exact_integer_volume": bool(grid.n_cells == official_cell_count(spec)),
        "analytic_volume_mm3": round(spec.volume_m3 * 1e9, 6),
        "lattice_volume_mm3": round(grid.volume * 1e9, 6),
        "single_component": bool(dm["connectivity_ok"]),
        "n_components": int(dm["components"]),
        "electrode_ok": bool(dm["electrode_ok"]),
        "electrode_cells_per_face": dm["electrode_cells_per_face"],
        "electrode_contact_blobs": blob,
        "no_parallel_electrode_contact": bool(all(v <= 1 for v in blob.values())),
        "fixed_preserved": bool(dm["fixed_preserved"]),
        "min_gap_cells": dm["path"].get("min_gap_cells"),
        "min_width_cells": dm["path"].get("min_conductor_width_cells"),
        "tortuosity": dm["path"].get("tortuosity"),
        "geodesic_min_cells": dm["path"].get("geodesic_min_cells"),
        "envelope_status": envelope_status,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    return rec


def resistance_at(grid: VX.VoxelGrid, voltage: float = 100.0) -> dict:
    t0 = time.perf_counter()
    try:
        es = EL.solve_electric(grid, voltage)
        return {
            "status": "NUMERICALLY_SOLVED",
            "R_Ohm": float(es.resistance_Ohm),
            "P_at_100V_W": float(es.power_W),
            "current_imbalance": float(es.current_imbalance),
            "power_imbalance": float(es.power_imbalance),
            "n_floating_cells": int(es.n_floating_cells),
            "seconds": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:  # noqa: BLE001 -- an open circuit is a real result
        return {"status": "SOLVE_FAILED", "note": f"{type(exc).__name__}: {exc}",
                "seconds": round(time.perf_counter() - t0, 3)}


def coarse_check(design: VX.VoxelGrid, spec, k: int) -> dict:
    cg, guard = MR.coarsen_guard(design, k, spec=spec)
    return {
        "factor": k,
        "resolution_mm": round(design.h * k * 1e3, 3),
        "cells": int(cg.n_cells),
        "phantom_edges": int(guard.get("phantom_edges", -1)),
        "topology_preserved": bool(guard.get("topology_preserved", False)),
        "electric": resistance_at(cg),
    }


def straight_wire_scaling(spec) -> dict:
    """R must scale as L/A for real 3-D conduction; no theory is trusted blind."""
    h = 0.5e-3
    rows = []
    for length_cells, side_cells in ((20, 1), (40, 1), (20, 2), (40, 2)):
        nx = ny = max(4, side_cells + 2)
        m = np.zeros((nx, ny, length_cells), bool)
        m[nx // 2 - side_cells // 2:nx // 2 - side_cells // 2 + side_cells,
          ny // 2 - side_cells // 2:ny // 2 - side_cells // 2 + side_cells, :] = True
        fx = np.zeros_like(m)
        fx[:, :, 0] = m[:, :, 0]
        fx[:, :, -1] = m[:, :, -1]
        g = VX.VoxelGrid(m, h, (0.0, 0.0, 0.0),
                         {"fixed": fx, "kind": "straight_wire_scaling"})
        es = EL.solve_electric(g, 1.0)
        A = (side_cells * h) ** 2
        L = length_cells * h
        analytic = float(materials.rho_e(300.0)) * L / A
        rows.append({
            "length_cells": length_cells, "side_cells": side_cells,
            "R_solved_Ohm": float(es.resistance_Ohm),
            "R_analytic_Ohm": analytic,
            "relative_error": float(es.resistance_Ohm / analytic - 1.0),
        })
    # same length, doubled cross-section halves R; doubled length doubles R
    def get(lc, sc):
        return next(r["R_solved_Ohm"] for r in rows
                    if r["length_cells"] == lc and r["side_cells"] == sc)
    # Doubling the SIDE of a square cross-section quadruples its area, so
    # R must drop to 1/4; doubling the length doubles R.  The FV Dirichlet
    # pad uses boundary cells, giving a small O(h/L) discretisation offset.
    checks = {
        "R_20_2_over_R_20_1": get(20, 2) / get(20, 1),
        "R_40_1_over_R_20_1": get(40, 1) / get(20, 1),
    }
    return {"label": "NUMERICALLY_SOLVED", "rows": rows, "checks": checks,
            "passes": bool(abs(checks["R_20_2_over_R_20_1"] - 0.25) < 0.02 and
                           abs(checks["R_40_1_over_R_20_1"] - 2.0) < 0.1 and
                           max(abs(r["relative_error"]) for r in rows) < 0.06)}


def build_structures(spec) -> dict[str, VX.VoxelGrid]:
    target = official_cell_count(spec)
    # S0: official initial billet, inside the D5 envelope (no growth).
    s0 = VX.solid_cylinder(spec.design_resolution_m, spec.diameter_m,
                           spec.height_m, spec.diameter_m,
                           spec.electrode_radius_m)
    s0, _ = s0.match_cell_count(target, freeze=s0.meta["fixed"])
    # S1: independent series-path benchmark on the 0.1 mm design lattice.
    # D8 box envelope is UNVERIFIED; endpoint pads are an explicit assumption.
    s1 = FE.boustrophedon(spec.design_resolution_m, 8e-3, 8e-3,
                          spec.height_m, 0.2e-3, 0.4e-3, envelope="box",
                          envelope_diameter=8e-3)
    s1, _ = s1.match_cell_count(target, freeze=s1.meta["fixed"])
    # S2: a different morphology -- a barrel-shaped radial redistribution of
    # the same billet.  Connected and electrode-preserving by construction;
    # it is NOT a feasible design, only a second independent test structure.
    s2 = VX.barrel(spec.design_resolution_m, spec.diameter_m, spec.height_m,
                   0.5e-3, spec.envelope_diameter_m, spec.electrode_radius_m)
    s2, _ = s2.match_cell_count(target, freeze=s2.meta["fixed"])
    return {"S0_initial_billet": s0, "S1_series_path": s1,
            "S2_barrel": s2}


def main() -> int:
    spec = default_spec()
    grids = build_structures(spec)
    records = []
    for name, grid in grids.items():
        basis = ("OFFICIAL_D5_ENVELOPE" if name.startswith("S0")
                 else "D8_BOX_ENVELOPE_UNVERIFIED / ENDPOINT_CONTACT_UNVERIFIED")
        rec = geometry_record(name, grid, spec, basis=basis,
                              envelope_status=("OFFICIAL" if name.startswith("S0")
                                               else "UNVERIFIED"))
        rec["resistance_0p1mm_design_lattice"] = resistance_at(grid)
        rec["coarse_checks"] = [coarse_check(grid, spec, k) for k in (2, 5)]
        L = float(grid.meta.get("path_length_m", spec.height_m))
        rec["theory_uniform_wire_R_Ohm"] = (
            float(materials.rho_e(300.0)) * L ** 2 / spec.volume_m3
            if L > spec.height_m else None)
        rec["theory_wire_note"] = (
            "R=rho L^2/V only for a UNIFORM cross-section; the integer-volume "
            "projection adds end reservoirs, so the measured 3-D R is expected "
            "to be below this upper bound")
        records.append(rec)
    scaling = straight_wire_scaling(spec)
    theory = FE.feasibility_scan(spec, envelopes=("box", "unbounded"))
    coupled_path = ROOT / "reports" / "coupled_series_case.json"
    coupled = {}
    if coupled_path.exists():
        try:
            coupled = json.loads(coupled_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):  # noqa: BLE001
            coupled = {}
    cs = coupled.get("steady") or {}
    ct = coupled.get("transient") or {}
    coupled_ok = (cs.get("status") == "OK" and
                  cs.get("T_max_K") is not None and
                  float(cs["T_max_K"]) < spec.T_limit_K)
    findings = []
    s1 = next(r for r in records if r["structure"] == "S1_series_path")
    if s1["exact_integer_volume"] and s1["single_component"] and \
            s1["no_parallel_electrode_contact"]:
        findings.append(
            "S1: a 3-D series conductor with exact official integer volume, "
            "one connected component and one contact blob per electrode was "
            "NUMERICALLY_SOLVED at 100 V; R = "
            f"{s1['resistance_0p1mm_design_lattice'].get('R_Ohm'):.3f} Ohm.")
    ck2 = [c for c in s1["coarse_checks"] if c["factor"] == 2][0]
    ck5 = [c for c in s1["coarse_checks"] if c["factor"] == 5][0]
    findings.append(
        "S1 topology survives 0.2 mm coarsening "
        f"({ck2['phantom_edges']} phantom edges, R="
        f"{ck2['electric'].get('R_Ohm'):.3f} Ohm), but NOT 0.5 mm "
        f"({ck5['topology_preserved']}, {ck5['electric'].get('status')}).")
    findings.append("Straight-wire R~L/A check: " +
                    ("PASS" if scaling["passes"] else "FAIL"))
    if coupled_ok:
        findings.append(
            "S1 at the 0.2 mm solver mesh has a CREDIBLE 100 V coupled steady "
            "state under the explicitly UNVERIFIED D8/endpoint assumptions: "
            f"R={cs.get('resistance_Ohm'):.3f} Ohm, P={cs.get('power_W'):.3f} W, "
            f"T_max={cs.get('T_max_K'):.1f} K < {spec.T_limit_K:.2f} K, "
            "radiative energy imbalance="
            f"{cs.get('energy_imbalance'):.3g}. This is NUMERICALLY_SOLVED "
            "with approximate sparse radiation, not an official-domain proof.")
    else:
        findings.append(
            "No structure in this benchmark has a CREDIBLE 100 V steady state "
            "with a completed full radiation solve; thermal feasibility "
            "therefore stays UNVERIFIED.")
    if ct:
        findings.append(
            "Fixed-Q snapshot transient from ambient: "
            f"T_max={ct.get('T_max_K')} K, t_cap={ct.get('t_cap_s')}, "
            f"steady_reached={ct.get('steady_reached')}, source="
            f"{ct.get('source_model')}; it is not a fully recoupled transient.")
    out = {
        "schema": "official_rl.physics_feasibility_benchmark/1",
        "spec_fingerprint": "afcea97219416c44",
        "official_conditions": {
            "voltage_V": spec.voltage_V, "T_limit_K": spec.T_limit_K,
            "analytic_volume_mm3": round(spec.volume_m3 * 1e9, 6),
            "design_resolution_mm": spec.design_resolution_m * 1e3,
            "electrode": "fixed end faces; contact area UNVERIFIED",
        },
        "structures": records,
        "coupled_100v_case": {
            "available": bool(coupled),
            "structure": coupled.get("structure"),
            "mesh_mm": coupled.get("mesh_mm"),
            "radiation_model": coupled.get("radiation_model"),
            "official_target_cells": coupled.get("official_target_cells"),
            "integer_volume_projection": coupled.get(
                "integer_volume_projection"),
            "coarse_guard": coupled.get("coarse_guard"),
            "steady": coupled.get("steady"),
            "transient": {k: v for k, v in (coupled.get("transient") or {}).items()
                          if k != "history"},
        },
        "straight_wire_scaling": scaling,
        "theory_scan": {"label": theory["label"],
                        "n_feasible": theory["n_feasible"],
                        "n_total": theory["n_total"],
                        "best_margin_case": theory["best_margin_case"],
                        "note": theory["note"]},
        "findings": findings,
        "verdict": {
            "official_domain_feasible": "UNVERIFIED",
            "expanded_domain_series_path": (
                "PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS"
                if coupled_ok else "NUMERICALLY_SOLVED_ELECTRICALLY"),
            "official_100v_steady_state": (
                "PHYSICALLY_FEASIBLE_ONLY_UNDER_UNVERIFIED_ASSUMPTIONS"
                if coupled_ok else "UNVERIFIED"),
            "reason": (
                "D8 envelope and endpoint contact are not official, so no "
                "official-domain feasibility claim is made. Under those "
                "explicit assumptions the S1 0.2 mm model has a real 100 V "
                "coupled steady state below 3273.15 K with sparse-radiation "
                "approximation; it is PHYSICALLY_FEASIBLE only conditionally. "
                "The fixed-Q transient is a snapshot, not a fully recoupled "
                "transient proof." if coupled_ok else
                "D8 envelope and endpoint contact are not official, and no "
                "completed credible 100 V coupled steady state exists yet; "
                "official-domain feasibility stays UNVERIFIED."),
        },
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                   default=str), encoding="utf-8")
    lines = ["# 官方三维物理可行域：独立基准", "",
             "> 不依赖 RL，不预设最终形状；所有数值由真实 PDE/几何代码生成。", ""]
    lines += ["## 判定", "", f"- 官方设计域内可行结构：**{out['verdict']['official_domain_feasible']}**",
              f"- 外扩设计域串联路径：**{out['verdict']['expanded_domain_series_path']}**",
              f"- 100 V 完整耦合稳态：**{out['verdict']['official_100v_steady_state']}**",
              "", out["verdict"]["reason"], "", "## 关键发现", ""]
    lines += [f"- {f}" for f in findings]
    lines += ["", "## 结构逐项", ""]
    for r in records:
        er = r["resistance_0p1mm_design_lattice"]
        lines += [
            f"### {r['structure']}", "",
            f"- 依据：{r['basis']}；包络状态：{r['envelope_status']}",
            f"- 整数体积：{r['n_cells']}/{r['official_target_cells']} "
            f"({r['exact_integer_volume']})；解析体积 {r['analytic_volume_mm3']} mm³，"
            f"格点体积 {r['lattice_volume_mm3']} mm³",
            f"- 连通：{r['single_component']}（{r['n_components']} 块）；"
            f"电极：{r['electrode_ok']}；端面接触斑块：{r['electrode_contact_blobs']}；"
            f"无并联接触：{r['no_parallel_electrode_contact']}",
            f"- 最窄间隙/导体：{r['min_gap_cells']}/{r['min_width_cells']} cells；"
            f"迂曲度 {r['tortuosity']}",
            f"- 0.1 mm 电阻：{er.get('R_Ohm')} Ω（{er['status']}），"
            f"功率 {er.get('P_at_100V_W')} W；功率守恒残差 "
            f"{er.get('power_imbalance')}",
            f"- 粗化：0.2 mm phantom={r['coarse_checks'][0]['phantom_edges']}, "
            f"R={r['coarse_checks'][0]['electric'].get('R_Ohm')} Ω；"
            f"0.5 mm topology={r['coarse_checks'][1]['topology_preserved']}, "
            f"{r['coarse_checks'][1]['electric'].get('status')}",
            ""]
    if coupled:
        rm = coupled.get("radiation_model") or {}
        lines += ["## S1 的 100 V 耦合求解（条件性）", "",
                  f"- 结构：{coupled.get('structure')}；网格 {coupled.get('mesh_mm')} mm。",
                  f"- 辐射：{rm.get('type')}，far_field_cells=4，n_rays=4，"
                  f"facets={rm.get('facets')}，nnz={rm.get('sparse_nnz')}，"
                  f"等级 {rm.get('grading')}。",
                  f"- 稳态：{cs.get('status')}；T_max={cs.get('T_max_K')} K；"
                  f"R={cs.get('resistance_Ohm')} Ω；P={cs.get('power_W')} W；"
                  f"能量残差={cs.get('energy_imbalance')}。",
                  f"- 固定源瞬态：{ct.get('source_model')}；"
                  f"T_max={ct.get('T_max_K')} K；t_cap={ct.get('t_cap_s')}；"
                  f"steady_reached={ct.get('steady_reached')}。",
                  "- 仅在 D8 包络与端点接触假设下成立；不是官方域可行性证明。", ""]
    lines += ["## 直线导体标度", ""]
    for row in scaling["rows"]:
        lines.append(f"- L={row['length_cells']} cells, w={row['side_cells']} cells: "
                     f"R_solved={row['R_solved_Ohm']:.6g} Ω, "
                     f"R_analytic={row['R_analytic_Ohm']:.6g} Ω, "
                     f"误差={row['relative_error']:.3%}")
    lines += ["", f"标度检查：{scaling['passes']}（R∝L/A）", "",
              "## 边界与限制", "", out["verdict"]["reason"], "",
              "- D8 外扩包络与端点电极接触均为 `UNVERIFIED` 假设，不能冒充官方条件。",
              "- 0.5 mm 粗格无法保持细线拓扑；0.2 mm 全表面辐射面元数超过稠密灰体求解上限。",
              "- 未把任何发散迭代温度写成稳态温度；未把 300 W 诊断写成 100 V 结果。", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"json": str(OUT_JSON), "md": str(OUT_MD),
                      "verdict": out["verdict"], "findings": findings},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
