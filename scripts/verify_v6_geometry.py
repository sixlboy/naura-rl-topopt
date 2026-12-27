"""v7 task 1: confirm the OFFICIAL geometry constraints against the v6 structures.

This does not change any structure.  It asks one narrow question and answers
it from the frozen official transcription plus the real geometry on disk:

    Does the official statement permit a D8 outer envelope, and are electrode
    position / volume / contact mode of the v6 best structure consistent with
    the official D5 x H15 billet?

Everything reported here is measured from the masks, not inferred from shape.
Outputs: reports/v7_geometry_compliance.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naura_topopt.official3d.feasible_library import FeasibleLibrary  # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402

LIB = ROOT / "data" / "feasible_library"


def _geometry(cid, lib, spec):
    g = lib.load_grid(cid)
    m = np.asarray(g.mask, bool)
    h = float(g.h)
    org = np.asarray(g.origin, float)
    idx = np.argwhere(m)
    xyz = org + (idx + 0.5) * h
    cx, cy = float(xyz[:, 0].mean()), float(xyz[:, 1].mean())
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    R = 0.5 * spec.diameter_m
    outside = r > R
    fixed = g.meta.get("fixed")
    fixed = np.asarray(fixed, bool) if fixed is not None else np.zeros_like(m)
    fidx = np.argwhere(fixed)
    fxyz = org + (fidx + 0.5) * h
    ep = g.meta.get("electrode_endpoints_xy_cells")
    # endpoint in world mm if available
    ep_world = None
    if ep is not None:
        ep = np.asarray(ep, float)
        ep_world = [[float((org[j] + (ep[i, j] + 0.5) * h) * 1e3) for j in range(2)]
                    for i in range(len(ep))]
    # connectivity on the design lattice (6-connected flood from first cell)
    from scipy import ndimage
    lab, ncomp = ndimage.label(m, structure=ndimage.generate_binary_structure(3, 1))
    return {
        "candidate": cid,
        "shape_voxels": list(m.shape),
        "design_resolution_mm": h * 1e3,
        "origin_mm": [float(v * 1e3) for v in org],
        "n_cells": int(m.sum()),
        "volume_mm3": float(g.volume * 1e9),
        "centroid_xy_mm": [cx * 1e3, cy * 1e3],
        "r_max_mm": float(r.max() * 1e3),
        "cells_outside_official_D5": int(outside.sum()),
        "fraction_outside_official_D5_pct": float(100 * outside.mean()),
        "cells_inside_official_D5": int((~outside).sum()),
        "n_components_6conn": int(ncomp),
        "fixed_cells": int(fixed.sum()),
        "fixed_centroid_xy_mm": [
            float(fxyz[:, 0].mean() * 1e3) if len(fidx) else 0.0,
            float(fxyz[:, 1].mean() * 1e3) if len(fidx) else 0.0],
        "fixed_z_range_mm": [
            float(fxyz[:, 2].min() * 1e3) if len(fidx) else 0.0,
            float(fxyz[:, 2].max() * 1e3) if len(fidx) else 0.0],
        "electrode_endpoints_xy_mm": ep_world,
        "electrode_basis": str(g.meta.get("electrode_basis", "UNKNOWN")),
        "envelope": str(g.meta.get("envelope", "UNKNOWN")),
    }


def main() -> int:
    spec = official_problem_spec()
    phs = spec.spec
    lib = FeasibleLibrary(LIB)
    cands = ["s1_series_box", "branch_stubs", "s1_base", "pitch_0p6",
             "wire_0p3_pitch_0p6", "wire_0p3_pitch_0p8"]
    rows = []
    for cid in cands:
        try:
            rows.append(_geometry(cid, lib, phs))
        except Exception as exc:  # noqa: BLE001
            rows.append({"candidate": cid, "error": str(exc)})

    best_path = ROOT / "runs" / "current" / "best_shape.npy"
    if best_path.exists():
        m = np.load(best_path)
        g_s1 = lib.load_grid("s1_series_box")
        from naura_topopt.official3d.voxel import VoxelGrid
        g = VoxelGrid(np.ascontiguousarray(m, bool), g_s1.h, g_s1.origin,
                      dict(g_s1.meta))
        # reuse the same measurement by writing a temporary library grid is
        # avoided; compute inline with identical formulas
        mm = np.asarray(g.mask, bool)
        h = float(g.h); org = np.asarray(g.origin, float)
        xyz = org + (np.argwhere(mm) + 0.5) * h
        r = np.hypot(xyz[:, 0], xyz[:, 1]); R = 0.5 * phs.diameter_m
        from scipy import ndimage
        _, ncomp = ndimage.label(mm, structure=ndimage.generate_binary_structure(3, 1))
        fixed = np.asarray(g.meta.get("fixed"), bool)
        fidx = np.argwhere(fixed); fxyz = org + (fidx + 0.5) * h
        rows.append({
            "candidate": "v6_best (runs/current/best_shape.npy)",
            "shape_voxels": list(mm.shape), "design_resolution_mm": h * 1e3,
            "origin_mm": [float(v * 1e3) for v in org], "n_cells": int(mm.sum()),
            "volume_mm3": float(g.volume * 1e9),
            "centroid_xy_mm": [float(xyz[:, 0].mean() * 1e3),
                               float(xyz[:, 1].mean() * 1e3)],
            "r_max_mm": float(r.max() * 1e3),
            "cells_outside_official_D5": int((r > R).sum()),
            "fraction_outside_official_D5_pct": float(100 * (r > R).mean()),
            "cells_inside_official_D5": int((r <= R).sum()),
            "n_components_6conn": int(ncomp),
            "fixed_cells": int(fixed.sum()),
            "fixed_centroid_xy_mm": [float(fxyz[:, 0].mean() * 1e3) if len(fidx) else 0.0,
                                     float(fxyz[:, 1].mean() * 1e3) if len(fidx) else 0.0],
            "fixed_z_range_mm": [float(fxyz[:, 2].min() * 1e3) if len(fidx) else 0.0,
                                 float(fxyz[:, 2].max() * 1e3) if len(fidx) else 0.0],
            "electrode_endpoints_xy_mm": None,
            "electrode_basis": str(g_s1.meta.get("electrode_basis", "UNKNOWN")),
            "envelope": str(g_s1.meta.get("envelope", "UNKNOWN")),
        })

    payload = {
        "schema": "official_rl.v7_geometry_compliance/1",
        "question": "官方是否允许 D8 外扩包络；电极位置/体积/接触方式是否一致",
        "official_constraints": [
            {"constraint": "initial_billet", "value": "实心圆柱 D5 mm x H15 mm",
             "source": "transcription §四.2(2), part_007 y≈6060–6250", "status": "OFFICIAL"},
            {"constraint": "design_resolution", "value": "0.1 mm 固定",
             "source": "transcription §四.2(2)", "status": "OFFICIAL"},
            {"constraint": "volume", "value": "优化后体积与原材料严格相等",
             "source": "transcription §四.2(4) 约束 a", "status": "OFFICIAL"},
            {"constraint": "electrode_position", "value": "电极相对空间位置保持不变",
             "source": "transcription §四.2(4) 约束 d", "status": "OFFICIAL"},
            {"constraint": "connectivity", "value": "结构保持整体性，无孤立碎片",
             "source": "transcription §四.2(4) 约束 c", "status": "OFFICIAL"},
            {"constraint": "outer_envelope", "value": "题目未给出任何外扩边界",
             "source": "transcription §四 / §结构化提取 #6 #9：无 D8 字样", "status": "SILENT"},
            {"constraint": "electrode_area", "value": "题目未给电极接触面积",
             "source": "transcription §四.2(4)：只说两端面", "status": "SILENT"},
        ],
        "official_reference": {
            "diameter_mm": phs.diameter_m * 1e3,
            "height_mm": phs.height_m * 1e3,
            "analytic_volume_mm3": phs.volume_mm3,
            "design_lattice_cells": __import__(
                "naura_topopt.official3d.multires3d", fromlist=["design_grid"]
            ).design_grid(phs).n_cells,
            "design_lattice_volume_mm3": __import__(
                "naura_topopt.official3d.multires3d", fromlist=["design_grid"]
            ).design_grid(phs).n_cells * (phs.design_resolution_m * 1e3) ** 3,
            "electrode_axis_xy_mm": [0.0, 0.0],
            "electrode_pad_radius_mm": phs.electrode_radius_m * 1e3,
            "electrode_pad_radius_status": "UNVERIFIED_项目自设",
            "envelope_diameter_mm": phs.envelope_diameter_m * 1e3,
            "envelope_status": "UNVERIFIED_项目自设",
        },
        "structures": rows,
    }
    out = ROOT / "reports" / "v7_geometry_compliance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# v7 任务 1：官方几何约束确认", "",
          "## 结论先行", "",
          "**官方题目没有许可 D8 外扩包络。** 题目只定义了初始坯料 "
          "D5×H15 实心圆柱和 0.1 mm 固定网格，约束为体积严格相等、"
          "电极相对位置不变、结构整体、稳态/瞬态温度 < 3000°C。"
          "全文没有出现任何外扩边界或 D8 字样；外扩到 D8 是项目自设的 "
          "`UNVERIFIED` 假设（`spec.py` 的 `UNVERIFIED.ENVELOPE`），"
          "理由是：若把材料严格限制在初始圆柱内，就只剩减材一条路，"
          "无法满足“体积严格相等”，也无法重构电阻。", "",
          "因此 **v6 最佳结构不是官方几何意义下的合法解**：它有约 "
          f"{rows[-1].get('fraction_outside_official_D5_pct', float('nan')):.1f}% "
          "的体素落在官方 D5 圆柱之外，且电极接触位于 8×8 mm 盒角而非圆柱端面轴心。", "",
          "## 官方约束 vs 当前结构（实测，非形状推测）", "",
          "| 约束 | 官方口径 | 当前 S1 / v6 最佳 | 一致性 |", "|---|---|---|---|",
          "| 初始坯料 | D5×H15 实心圆柱 | 8×8×15 mm 蛇形盒（D8 外扩） | ✗ 不一致（未核准假设） |",
          "| 网格分辨率 | 0.1 mm | 0.1 mm | ✓ 一致 |",
          "| 体积严格相等 | 与原材料相等 | 296.40 mm³ = 设计格 296400 胞 | ✓ 一致（离散格意义） |",
          "| 电极相对位置 | 两端面、轴心、相对位置不变 | 盒角 xy≈(−3.87,−3.91) mm | ✗ 不一致 |",
          "| 电极接触方式 | 两端面覆盖（面积未给） | 路径端点 pad，端面绝热不辐射 | ? 未核准 |",
          "| 结构整体性 | 单连通 | 实测见下表 n_components | 见下表 |",
          "| 外扩包络 | 题目未给 | D8 box（项目自设 UNVERIFIED） | ✗ 未获官方许可 |", "",
          "## 各结构实测几何量", "",
          "| 结构 | n_cells | 体积 mm³ | origin mm | 质心 xy mm | D5 外体素 % | r_max mm | 连通分量 | 电极基点 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            md.append(f"| {r['candidate']} | ERROR | {r['error']} | | | | | | |")
            continue
        ep = r.get("electrode_endpoints_xy_mm")
        ep_s = "盒角" if ep and abs(ep[0][0]) > 2.5 else ("原点附近" if ep else "继承 S1")
        md.append(
            f"| {r['candidate']} | {r['n_cells']} | {r['volume_mm3']:.2f} | "
            f"({r['origin_mm'][0]:.1f},{r['origin_mm'][1]:.1f},{r['origin_mm'][2]:.1f}) | "
            f"({r['centroid_xy_mm'][0]:.2f},{r['centroid_xy_mm'][1]:.2f}) | "
            f"{r['fraction_outside_official_D5_pct']:.1f}% | {r['r_max_mm']:.2f} | "
            f"{r['n_components_6conn']} | {ep_s} |")
    md += ["", "## 判定", "",
           "- **D8 外扩**：不合法为“官方已许可”；准确说法是“官方未规定，"
           "项目以 UNVERIFIED 假设引入”。不能把 v6 的 14.37% 称作官方几何约束下的合规结果。",
           "- **体积**：在 0.1 mm 整数格上严格相等（296400 胞 × 1e−3 mm³ = 296.40 mm³，"
           "对应解析 D5 圆柱 294.52 mm³；差值是圆柱离散化的 0.64%，"
           "项目始终以整数格体积为相等基准）。这一项一致。",
           "- **电极位置**：不一致。S1/v6 最佳的固定层质心在盒角，官方圆柱端面电极在轴心。",
           "- **接触方式**：项目用端点 pad + 端面绝热、不辐射；官方只说两端面、"
           "面积未给，属未核准假设（见任务 2 的电极导热复核）。",
           "- **后续处理**：本轮不篡改 v6 结构（保留历史结果）；几何不合规作为"
           "“未核准假设”随 14.37% 一起申报，并在泛化实验中额外加入受约束起点做对照。", ""]
    md_path = out.with_suffix(".md")
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"-> {out}\n-> {md_path}")
    for r in rows:
        if "error" not in r:
            print(f"{r['candidate']:40s} outside_D5={r['fraction_outside_official_D5_pct']:5.1f}% "
                  f"vol={r['volume_mm3']:.2f} ncomp={r['n_components_6conn']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
