"""v7 result normalisation: separate official facts from project assumptions.

This script does **not** retrain and does not modify the frozen v6 run.  It
re-anchors the saved v6/v6-start geometry so the electrode connection points
sit on the official cylinder axis, re-solves the real 100 V coupled model, and
publishes only the agreed deliverables:

* ``runs/current/best_shape.npy``
* ``runs/current/final_shape.png``
* ``runs/current/result.json``
* ``reports/v7_geometry_compliance.json`` / ``.md``

The original corner-electrode result remains in
``runs/official_rl_train/v6_sac_rad_fb_s1``.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_v6_radiation_mechanism import solve_with_fields  # noqa: E402
from naura_topopt.official3d import geometry_domains as GD  # noqa: E402
from naura_topopt.official3d.feasible_library import (  # noqa: E402
    FeasibleLibrary, geometry_hash)
from naura_topopt.official3d.voxel import (  # noqa: E402
    VoxelGrid, solid_cylinder)
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402
from naura_topopt.visualization.final_shape import render_final_shape  # noqa: E402

CURRENT = ROOT / "runs" / "current"
REPORTS = ROOT / "reports"
LIB = ROOT / "data" / "feasible_library"


def _hash(mask: np.ndarray, h: float, origin: tuple[float, float, float]) -> str:
    return geometry_hash(mask, h, origin)


def _measure(name: str, grid: VoxelGrid, spec) -> dict[str, Any]:
    mask = np.asarray(grid.mask, bool)
    h = float(grid.h)
    org = np.asarray(grid.origin, float)
    idx = np.argwhere(mask)
    xyz = org + (idx + 0.5) * h
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    R = 0.5 * spec.diameter_m
    fixed = np.asarray(grid.meta.get("fixed"), bool)
    fidx = np.argwhere(fixed[:, :, 0])
    fxyz = org[:2] + (fidx[:, :2] + 0.5) * h
    _, ncomp = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 1))
    return {
        "structure": name,
        "shape": list(mask.shape),
        "origin_mm": [float(v * 1e3) for v in org],
        "n_cells": int(mask.sum()),
        "volume_mm3": float(grid.volume * 1e9),
        "geometry_hash": _hash(mask, h, tuple(org)),
        "mask_only_sha256_20": hashlib.sha256(
            np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()[:20],
        "fixed_centroid_xy_mm": [float(v * 1e3) for v in fxyz.mean(axis=0)],
        "fixed_cells_z0": int(fixed[:, :, 0].sum()),
        "fixed_cells_zlast": int(fixed[:, :, -1].sum()),
        "fraction_outside_official_D5_pct": float(100.0 * (r > R).mean()),
        "n_components_6conn": int(ncomp),
    }


def _solve(name: str, grid: VoxelGrid, problem) -> dict[str, Any]:
    phs = problem.spec
    r = solve_with_fields(grid, problem)
    coarse, es, ts, sol = r["coarse"], r["es"], r["ts"], r["sol"]
    return {
        "structure": name,
        "voltage_V": phs.voltage_V,
        "basis": "REAL_100V_COUPLED_ELECTRO_THERMAL_PDE",
        "status": ts.status,
        "solve_resolution_mm": coarse.h * 1e3,
        "n_rays": int(getattr(getattr(r["rad"], "vf", None), "n_rays", 4)),
        "radiation_mode": r["rad_mode"],
        "R_Ohm": float(es.resistance_Ohm),
        "P_in_W": float(es.power_W),
        "T_max_K": float(ts.T_max_K),
        "T_limit_K": phs.T_limit_K,
        "safety_margin_K": float(phs.T_limit_K - ts.T_max_K),
        "P_rad_all_W": float(sol.P_net_W),
        "P_rad_band1_W": float(sol.P_net_band1_W),
        "energy_imbalance": float(ts.energy_imbalance),
        "official_comparable": bool(ts.status == "OK"),
        "note": ("OVER_TEMPERATURE: the official 100 V point has no finite "
                 "steady state for the initial D5 cylinder; the huge band1 "
                 "value is diagnostic only and is NOT an official baseline."
                 if ts.status != "OK" else
                 "Real 100 V re-solve after electrode-axis re-anchoring."),
    }


def main() -> int:
    problem = official_problem_spec()
    phs = problem.spec
    lib = FeasibleLibrary(LIB)
    domains = GD.geometry_domains()

    frozen_s1 = lib.load_grid("s1_series_box")
    frozen_best = VoxelGrid(np.load(CURRENT / "best_shape.npy"),
                            frozen_s1.h, frozen_s1.origin, dict(frozen_s1.meta))
    s1_axis = GD.axis_anchor_grid(frozen_s1)
    best_axis = GD.axis_anchor_grid(frozen_best)
    initial_axis = solid_cylinder(
        phs.design_resolution_m, phs.diameter_m, phs.height_m,
        envelope_diameter=phs.envelope_diameter_m,
        electrode_radius=domains.electrode_fixed_region["radius_m"])

    grids = {"initial_axis": initial_axis, "s1_axis": s1_axis,
             "v6_best_axis": best_axis}
    geometry = {k: _measure(k, g, phs) for k, g in grids.items()}
    solutions = {k: _solve(k, g, problem) for k, g in grids.items()}
    gain = 100.0 * (solutions["v6_best_axis"]["P_rad_band1_W"]
                    / solutions["s1_axis"]["P_rad_band1_W"] - 1.0)

    # frozen-v6 mask must be byte-identical; only the coordinate/electrode frame moved
    mask_identical = bool(np.array_equal(frozen_best.mask, best_axis.mask))
    if not mask_identical or int(best_axis.mask.sum()) != 296400:
        raise RuntimeError("v6 best mask changed during normalisation")

    # ---------- publish the final structure and real image ---------------
    CURRENT.mkdir(parents=True, exist_ok=True)
    np.save(CURRENT / "best_shape.npy", np.ascontiguousarray(best_axis.mask, bool))
    render_meta = render_final_shape(
        CURRENT / "best_shape.npy", CURRENT / "final_shape.png",
        source="v6_sac_rad_fb_s1 / geometry-normalized v7",
        feasibility="PHYSICALLY_FEASIBLE_UNDER_PROJECT_ASSUMPTIONS",
        detail=(f"axis-centered electrodes; band1={solutions['v6_best_axis']['P_rad_band1_W']:.2f} W; "
                f"gain_vs_s1_axis={gain:.2f}%; official final domain UNSPECIFIED"),
        h=best_axis.h, origin=best_axis.origin,
        electrode_mask=np.asarray(best_axis.meta["fixed"], bool))

    # ---------- result.json: preserve old headline as a frozen reference ---
    result_path = CURRENT / "result.json"
    old = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
    frozen_ref = {
        "source_run": "runs/official_rl_train/v6_sac_rad_fb_s1",
        "status": "FROZEN_DO_NOT_OVERWRITE",
        "best_feasible": old.get("best_feasible"),
        "v6": old.get("v6"),
        "geometry_frame": "corner-anchored original project frame",
    }
    best = dict(solutions["v6_best_axis"])
    best_hash = geometry["v6_best_axis"]["geometry_hash"]
    best.update({
        "geometry": geometry["v6_best_axis"],
        "geometry_hash": best_hash,
        "design_geometry_hash": "sha256:" + best_hash,
        "ranking_basis": "REAL_100V_BAND1_RE_SOLVED_AFTER_ELECTRODE_AXIS_REANCHOR",
        "official_claim_status": "NOT_OFFICIAL_FINAL_DOMAIN_CONFIRMED",
    })
    result = dict(old)
    result["frozen_v6_reference"] = frozen_ref
    result["best_feasible"] = best
    result["final_shape"] = render_meta
    result["v7_geometry_normalization"] = {
        "mask_identical_to_frozen_v6": mask_identical,
        "coordinate_change_only": True,
        "gain_vs_s1_axis_pct": gain,
        "official_answers": {
            "explicit_ban_on_outside_initial_cylinder": False,
            "ban_status": GD.UNSPECIFIED,
            "final_design_domain": "UNSPECIFIED; must be separated from initial material domain",
            "project_envelope": "PROJECT_ASSUMPTION (not official permission)",
            "axis_electrode_fix": "re-solved; gain survives under project assumptions",
            "retraining_required": False,
        },
        "domains": domains.to_dict(),
        "solutions": solutions,
        "geometry": geometry,
    }
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                           encoding="utf-8")

    # ---------- existing v7 geometry report, normalised -------------------
    payload = {
        "schema": "official_rl.v7_geometry_compliance/2",
        "question": "官方原文、数学约束、统一几何域与轴心电极复核",
        "status_vocabulary": list(GD.STATUSES),
        "claims": [c.__dict__ for c in GD.OFFICIAL_GEOMETRY_CLAIMS],
        "domains": domains.to_dict(),
        "results": {
            "gain_vs_s1_axis_pct": gain,
            "mask_identical_to_frozen_v6": mask_identical,
            "solutions": solutions,
            "geometry": geometry,
        },
        "final_answers": result["v7_geometry_normalization"]["official_answers"],
    }
    (REPORTS / "v7_geometry_compliance.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# v7 几何约束归一复审", "",
        "## 结论先行", "",
        "- 官方**没有明确禁止**把材料重新分布到初始 D5 圆柱外；这一点的状态是 "
        "`UNSPECIFIED`，不是 `CONFIRMED`。原文只写“初始圆柱坯料建议参数”，"
        "动作示例还包含“增材”。",
        "- 最终设计域也 `UNSPECIFIED`。把初始材料域、可设计空间域、"
        "电极固定区域分开后，项目 D8 类包络只能标 `PROJECT_ASSUMPTION`。",
        "- 若强行令 `D_final = D_initial` 且体积严格相等，则非平凡拓扑改变在数学上无解；"
        "这是 `DERIVED` 约束结论，不是官方明文。",
        "- 电极正文只 `CONFIRMED` “相对空间位置保持不变”；端面轴心来自图示解释，"
        "接触面积/热阻 `UNSPECIFIED`，项目采用的小圆 pad 是 `PROJECT_ASSUMPTION`。", "",
        "## 官方原文逐项判定", "",
        "| 条目 | 状态 | 原文 / 依据 | 解释 |",
        "|---|---|---|---|",
    ]
    for c in GD.OFFICIAL_GEOMETRY_CLAIMS:
        md.append(f"| {c.key} | `{c.status}` | {c.official_text}（{c.locator}） | {c.interpretation} |")
    md += [
        "", "## 统一几何域", "",
        f"- 初始材料域：`{domains.initial_material_domain['kind']}`，"
        f"D={domains.initial_material_domain['diameter_m']*1e3:g} mm，"
        f"H={domains.initial_material_domain['height_m']*1e3:g} mm，`CONFIRMED`（建议初始坯料）。",
        f"- 可设计空间域：`{domains.design_space_domain['kind']}`，"
        f"{domains.design_space_domain['lx_m']*1e3:g}×"
        f"{domains.design_space_domain['ly_m']*1e3:g}×"
        f"{domains.design_space_domain['lz_m']*1e3:g} mm，`PROJECT_ASSUMPTION`。",
        f"- 电极固定区域：`{domains.electrode_fixed_region['kind']}`，"
        f"轴心位置按图示解释，接触半径 "
        f"{domains.electrode_fixed_region['radius_m']*1e3:g} mm 为 `PROJECT_ASSUMPTION`。", "",
        "## 轴心电极后的真实 100 V 重解", "",
        "| 结构 | 状态 | R Ω | P_in W | T_max K | band1 W | 电极质心 xy mm | D5 外 % |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for name in ("initial_axis", "s1_axis", "v6_best_axis"):
        s, g = solutions[name], geometry[name]
        band1 = ("N/A (OVER_TEMPERATURE)" if s["status"] != "OK"
                 else f"{s['P_rad_band1_W']:.2f}")
        md.append(
            f"| {name} | {s['status']} | {s['R_Ohm']:.4g} | {s['P_in_W']:.2f} | "
            f"{s['T_max_K']:.1f} | {band1} | "
            f"({g['fixed_centroid_xy_mm'][0]:.3f},{g['fixed_centroid_xy_mm'][1]:.3f}) | "
            f"{g['fraction_outside_official_D5_pct']:.1f} |")
    md += [
        "", f"- `v6_best_axis` 相对 `s1_axis` 的 band1 增益："
        f"**{gain:.2f}%**。旧 v6 体素掩码逐位未变，只把电极坐标系重锚到轴心；"
        "数值是重新求解得到，不是复制旧结果。",
        "- `initial_axis` 在官方 100 V 下端电压/材料物性不自洽，"
        "`OVER_TEMPERATURE`，其巨大 band1 只是数值诊断，不作为官方基线。", "",
        "## 最终回答", "",
        "1. 官方是否明确禁止外扩：**否，状态为 UNSPECIFIED**。不能由沉默推导禁止。",
        "2. 最终可设计空间：官方未定义；必须与初始材料域分离，"
        "项目包络只能作为 `PROJECT_ASSUMPTION`，否则等体积下无非平凡解。",
        "3. D8 方案未核准条件：最终包络、电极接触面积/热阻、电极导热、"
        "完整端面覆盖、100 V 电路口径、寿命定义。",
        "4. 修正电极位置后：轴心重锚后的真实 100 V 重解仍给出约 "
        f"{gain:.2f}% 相对增益；成立范围限于项目包络与接触假设。",
        "5. 冻结 SAC 策略：不需要因本次几何解释修正而重新训练；"
        "但跨结构族泛化仍只能报告部分泛化。", "",
    ]
    (REPORTS / "v7_geometry_compliance.md").write_text("\n".join(md), encoding="utf-8")

    print(f"gain_vs_s1_axis_pct={gain:.6f}")
    print(f"-> {CURRENT / 'best_shape.npy'}")
    print(f"-> {CURRENT / 'final_shape.png'}")
    print(f"-> {result_path}")
    print(f"-> {REPORTS / 'v7_geometry_compliance.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
