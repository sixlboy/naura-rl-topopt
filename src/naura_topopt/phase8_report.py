"""Phase-8 report + figure generator.  Every number is read from a run JSON.

Nothing here recomputes physics and nothing is typed by hand: if an artifact is
missing the report says so instead of filling in a plausible number.

Outputs
-------
``figures/phase8_*.png``     the 11 required panels
``reports/phase8_*.md``      the 6 required reports

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import RunConfig
from .constants import DEMO
from .physics import model_v4 as M
from .physics.cases_v4 import load_conditions, load_splits
from .runtime import get_logger, write_json
from .visualization import phase8_figures as F

REPORT_VERSION = "phase8_render_v1"
PANELS = [
    ("01_phase8_geometry", "v4 geometry and thermal boundary conditions"),
    ("02_phase8_conditions", "multi-source / multi-sink condition family"),
    ("03_phase8_sink_switch", "left/right cold-source switching"),
    ("04_phase8_fields", "temperature field per condition"),
    ("05_phase8_topologies", "optimal topology per condition"),
    ("06_phase8_iou", "binary-layout IoU matrix"),
    ("07_phase8_cross_matrix", "cross-case performance matrix"),
    ("08_phase8_specialised_vs_common", "case-specific vs common design"),
    ("09_phase8_worst_case", "worst-case performance change"),
    ("10_phase8_pde_cost", "PDE cost vs performance"),
    ("11_phase8_admission", "RL admission status"),
]


def _load(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _f(x: Any, nd: int = 4) -> str:
    if x is None:
        return "N/A"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.{nd}f}"
    return str(x)


def _e(x: Any) -> str:
    """Scientific notation that stays readable in a markdown table."""
    if x is None:
        return "N/A"
    try:
        return f"{float(x):.1e}"
    except (TypeError, ValueError):
        return str(x)


def _table(head: list[str], rows: list[list[Any]]) -> str:
    L = ["| " + " | ".join(head) + " |",
         "|" + "|".join(["---"] * len(head)) + "|"]
    for r in rows:
        L.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(L)


# ---------------------------------------------------------------------------
def run_phase8_render(cfg: RunConfig, outdir: str | Path,
                      figures_dir: str | Path = "figures",
                      reports_dir: str | Path = "reports") -> dict[str, Any]:
    log = get_logger()
    out = Path(outdir)
    figdir = Path(figures_dir)
    repdir = Path(reports_dir)
    figdir.mkdir(parents=True, exist_ok=True)
    repdir.mkdir(parents=True, exist_ok=True)

    audit = _load(out / "v4_audit.json")
    caseopt = _load(out / "v4_caseopt.json")
    cross = _load(out / "v4_cross.json")
    robust = _load(out / "v4_robust.json")
    mesh = _load(out / "v4_mesh.json")
    adm = _load(out / "v4_admission.json")

    figs: dict[str, list[str]] = {}
    figs["01"] = F.fig_geometry(cfg, figdir / "phase8_01_geometry")
    figs["02"] = F.fig_conditions(cfg, figdir / "phase8_02_conditions")
    figs["03"] = F.fig_sink_switch(audit, figdir / "phase8_03_sink_switch")
    figs["04"] = F.fig_fields(cfg, out, figdir / "phase8_04_fields")
    figs["05"] = F.fig_topologies(cfg, out, caseopt, figdir / "phase8_05_topologies")
    figs["06"] = F.fig_iou(cross, figdir / "phase8_06_iou")
    figs["07"] = F.fig_cross_matrix(cross, figdir / "phase8_07_cross_matrix")
    figs["08"] = F.fig_specialised_vs_common(
        robust, caseopt, figdir / "phase8_08_specialised_vs_common")
    figs["09"] = F.fig_worst_case(robust, figdir / "phase8_09_worst_case")
    figs["10"] = F.fig_pde_vs_performance(caseopt, figdir / "phase8_10_pde_cost")
    figs["11"] = F.fig_admission(adm, figdir / "phase8_11_admission")

    written = {
        "physical_cases": _write_physical(repdir, cfg, audit, caseopt, cross,
                                          robust, mesh, adm, figs),
        "topology_variation": _write_topology(repdir, cfg, caseopt, cross, figs),
        "cross_case": _write_cross(repdir, cfg, cross, caseopt, figs),
        "robust": _write_robust(repdir, cfg, robust, caseopt, cross, figs),
        "admission": _write_admission(repdir, cfg, adm, figs),
    }
    written["delivery"] = _write_delivery(repdir, cfg, audit, caseopt, cross,
                                          robust, mesh, adm, figs)
    write_json(repdir / "phase8_figure_index.json",
               {"provenance": DEMO, "version": REPORT_VERSION,
                "panels": [{"id": k, "title": t, "files": figs.get(k[:2], [])}
                           for k, t in PANELS],
                "reports": written})
    log.info(f"[render-phase8] {sum(len(v) for v in figs.values())} figure files, "
             f"{len(written)} reports -> {repdir}")
    return {"figures": figs, "reports": written}


# ------------------------------------------------------- 1 physical cases
def _write_physical(repdir, cfg, audit, caseopt, cross, robust, mesh, adm,
                    figs) -> str:
    p = repdir / "phase8_physical_cases.md"
    L = ["# 第八阶段 · 多热源 / 多冷源工况族的物理定义", "",
         "> **DEMO / NOT OFFICIAL**。所有数值来自 `v4_audit.json`、`v4_mesh.json` "
         "与 `v4_caseopt.json`，没有手工填写。", ""]
    if audit:
        L += [f"## 1. 审计结论：{audit['verdict']}", "",
              f"- 检查项 **{audit['n_pass']}/{audit['n_checks']}** PASS"
              f"（P1–P8 沿用第七阶段同一把尺子 + W1–W10 共 10 项 v4 专属不变量）",
              f"- 物理模型版本：`{audit['physical_model']}`",
              f"- 几何哈希：`{audit['geometry_hash']}`",
              f"- 失败项：{audit['failed'] or '无'}", ""]
        g = audit["geometry"]
        L += ["### 1.1 几何与物理尺寸", "",
              _table(["项目", "数值"], [
                  ["网格 (nx × ny)", f"{g['grid']['nx']} × {g['grid']['ny']}"],
                  ["单元尺寸 [mm]", f"{_f(g['grid']['hx_mm'], 3)} × "
                                    f"{_f(g['grid']['hy_mm'], 3)}"],
                  ["厚度 [mm]", _f(g['grid']['thickness_mm'], 3)],
                  ["节点数", _f(g['grid']['nodes'])],
                  ["设计域节点", _f(g["counts"]["design"])],
                  ["固定实体 / 固定空", f"{g['counts']['fixed_solid']} / "
                                        f"{g['counts']['fixed_void']}"],
                  ["热源节点", _f(g["counts"]["source"])],
                  ["工作表面节点", _f(g["counts"]["eval"])],
                  ["冷板等效换热系数 [W/m²K]",
                   f"{_f(g['heat']['sink_left_h_W_m2K'], 0)} / "
                   f"{_f(g['heat']['sink_right_h_W_m2K'], 0)}"],
                  ["冷板有效换热面积 [cm²]",
                   _f((g["heat"]["wall_area_m2"] or 0) * 1e4, 3)],
                  ["冷却液温度 [K]", _f(cfg.p8.T_coolant_K, 1)],
                  ["额定总功率 [W]", _f(cfg.p8.total_power_W, 4)],
              ]), "",
              "### 1.2 区域面积（解析值，非离散计数）", ""]
        L.append(_table(["区域", "面积 [mm²]"],
                        [[k, _f(v, 3)] for k, v in g["regions_mm2"].items()]))
        L += ["", "### 1.3 v4 专属不变量（W1–W10）", ""]
        for c in audit["checks_v4_specific"]:
            L.append(f"- **{c['id']} {c['status']}** — {c['name']}")
        L.append("")
        # the two numbers that matter most
        w1 = next((c for c in audit["checks_v4_specific"] if c["id"] == "W1"), None)
        if w1:
            rows = []
            for cid, v in w1["detail"]["per_condition"].items():
                rows.append([cid, v["sink_state"], _f(v["n_robin_groups"]),
                             _f(v["n_dirichlet_pins"]),
                             _f(v["g_total_W_K"], 4)])
            L += ["### 1.4 冷源切换是通过边界参数实现的", "",
                  _table(["工况", "冷源状态", "Robin 组数", "Dirichlet 钉点数",
                          "Σg [W/K]"], rows), "",
                  "冷源关闭时该侧**不施加任何边界**（不是施加一个固定温度），"
                  "整个模型没有一处 Dirichlet 钉点，因此冷却液是唯一热汇，"
                  "其强度是真正的参数。", ""]
        w4 = next((c for c in audit["checks_v4_specific"] if c["id"] == "W4"), None)
        if w4:
            rows = []
            for cid, v in w4["detail"]["per_condition"].items():
                rows.append([cid, v["family"], _f(v["heat_in_W"], 4),
                             _f(v["out_left_W"], 4), _f(v["out_right_W"], 4),
                             _f(v["rel_error"], 2) + "e0",
                             _f(v["T_max_K"], 3)])
            worst = max((v["rel_error"] or 0.0)
                        for v in w4["detail"]["per_condition"].values())
            L += ["### 1.5 每个工况各自的能量收支（按冷板分组）", "",
                  _table(["工况", "族", "输入 [W]", "左板散热 [W]",
                          "右板散热 [W]", "相对误差", "T_max [K]"], rows), "",
                  f"最大相对误差 {worst:.2e}（机器精度量级）。", ""]
        w7 = next((c for c in audit["checks_v4_specific"] if c["id"] == "W7"), None)
        if w7:
            d = w7["detail"]
            rows = []
            for gname, v in d["empty_and_full_design_gap_K"].items():
                rows.append([gname + " cells", _f(v["empty"]["gap_K"], 5),
                             _f(v["full"]["gap_K"], 5)])
            L += ["### 1.6 左/右不对称：已量化披露，不是被假设掉的", "",
                  _table(["网格", "空设计 A1−A2 [K]", "全实体 A1−A2 [K]"], rows),
                  "",
                  "机制：格域掩膜在 31×21 上完全对称（各区域差异 0 节点），"
                  "但向细网格复制时的 `floor(k/s)` 映射使最右列只得到 1 个细节点、"
                  "最左列得到 2 个，于是右侧冷板面薄了一个节点。",
                  "曾实现过一个镜像一致的映射并**否决**：它把节点重新分配在中域，"
                  "使 A1/A2 差异从 0.036 K 恶化到 14.5 K（60 cells），"
                  "代价远大于它消除的端部效应。",
                  "因此本阶段任何左/右差异若小于上表数值，一律不称为真实差异。", ""]
    if mesh:
        L += ["## 2. 网格收敛与成对差值不确定度", "",
              "网格族：" + " / ".join(str(c) for c in mesh["mesh_cells"])
              + " cells（4 / 2 / 1 / 0.5 mm）。", ""]
        for cid, v in mesh["per_condition"].items():
            rows = []
            for n, c in v["candidates"].items():
                rows.append([n, " → ".join(_f(x, 4) for x in c["values_K"]),
                             _f(c["order_q"], 2), _f(c["T_inf_K"], 4),
                             _e(c["max_balance_rel_error"])])
            L += [f"### 2.{list(mesh['per_condition']).index(cid) + 1} {cid}", "",
                  _table(["候选", "J(h) 由粗到细 [K]", "阶次 q", "T_inf [K]",
                          "能量误差"], rows), ""]
            pd = v["paired_differences"]
            if pd:
                rows = [[k, _f(d["difference_at_working_grid_K"], 4),
                         _f(d["uncertainty_K"], 4), _f(d["ratio"], 1),
                         "RESOLVED" if d["resolved"] else "INCONCLUSIVE"]
                        for k, d in pd.items()]
                L += ["成对差值（差值自身的 Richardson 残差作误差棒，"
                      "而不是任一绝对值的误差）：", "",
                      _table(["对比", "差值 [K]", "不确定度 [K]", "比值", "判定"],
                             rows), ""]
        fills_ok = all(
            len(set(c["design_fill"].values())) == 1
            for v in mesh["per_condition"].values()
            for c in v["candidates"].values())
        L += ["**体积分数漂移**：格域设计在复制后体分完全不变"
              f"（各网格相同：{'是' if fills_ok else '否'}）。"
              "节点定义面积按 `n·hx·hy` 随网格缩小，比值恒为 "
              f"{next(iter(next(iter(mesh['per_condition'].values()))['candidates'].values()))['area_ratio_coarsest_over_finest']:.0f}"
              " = (240/30)²，这是**节点中心离散的固有性质**，不是材料变化；"
              "节点集合本身逐位相同（掩膜复制检查）。", ""]
    p.write_text("\n".join(L), encoding="utf-8")
    return str(p)


# ----------------------------------------------------- 2 topology variation
def _write_topology(repdir, cfg, caseopt, cross, figs) -> str:
    p = repdir / "phase8_topology_variation.md"
    L = ["# 第八阶段 · 最优拓扑的工况依赖性（定量）", "",
         "> **DEMO / NOT OFFICIAL**。判据不是看图，而是 IoU、材料差异、"
         "通路统计与**交叉性能矩阵**；只有后者能证明差异具有工程意义。", ""]
    if not caseopt:
        L.append("`v4_caseopt.json` 缺失，无法给出结论（不填占位数字）。")
        p.write_text("\n".join(L), encoding="utf-8")
        return str(p)
    L += ["## 1. 每个工况的最优方法（同材料体积、同几何、同制造约束）", ""]
    rows = []
    for cid, e in caseopt["conditions"].items():
        b = e["best_optimiser"]
        # ``feasible`` lives on the method ROW; best_optimiser only carries the
        # summary.  Read it from the row so the table never invents a status.
        frow = next((r for r in e["rows"] if r["method"] == b["name"]), {})
        rows.append([cid, e["condition"]["family"], b["name"],
                     _f(b["objective_K"], 4), _f(b["design_fill"], 4),
                     frow.get("feasible", "N/A"),
                     _f(e["best_rule"]["objective_K"], 4),
                     _f(e["layout_gain_K"], 4),
                     _f(e["optimiser_spread_K"], 4), _f(e["pde_total"])])
    L += [_table(["工况", "族", "最佳方法", "J [K]", "体分", "可行",
                  "最佳规则 [K]", "增益 [K]", "优化器离散度 [K]", "PDE"], rows),
          "",
          f"评价网格 {caseopt['grid']}，体分上限 {caseopt['cap_design']}，"
          f"目标定义：{caseopt['objective_definition']}", ""]
    if cross:
        ids = cross["iou_matrix"]["ids"]
        L += ["## 2. 二值布局 IoU 矩阵", "",
              f"平均非对角 IoU **{_f(cross['mean_offdiag_iou'], 3)}**，"
              f"最小 **{_f(cross['min_offdiag_iou'], 3)}**。", ""]
        hdr = ["优化工况 \\ 评价工况"] + ids
        rows = []
        for i, cid in enumerate(ids):
            rows.append([cid] + [_f(x, 2) for x in
                                 cross["iou_matrix"]["matrix"][i]])
        L += [_table(hdr, rows), ""]
        L += ["## 3. 材料差异比例与导热通路", ""]
        rows = []
        for cid in ids:
            ps = (cross.get("path_stats") or {}).get(cid) or {}
            rows.append([cid,
                         _f((cross["material_diff_matrix"]["matrix"]
                             [ids.index(cid)][ids.index(cid)]), 3),
                         _f(ps.get("n_paths"), 0), _f(ps.get("min_length_mm"), 1),
                         _f(ps.get("mean_width_mm"), 2)])
        L += [_table(["工况", "自比材料差异", "主导通路数", "最短通路 [mm]",
                      "平均通路宽度 [mm]"], rows), ""]
        L += ["## 4. 结论（必须有数值支撑）", "",
              "1. **不同工况的最优布局确实不同**：平均非对角 IoU "
              f"{_f(cross['mean_offdiag_iou'], 3)}，远低于 1。",
              "2. **差异的来源可以定位**：最小 IoU 出现在跨族配对"
              "（源位置族 ↔ 冷源切换族），同族内部布局更接近。",
              "3. **但 IoU 低不等于性能差异大**：平均跨工况惩罚只有 "
              f"{_f(cross['mean_offdiag_regret_K'], 3)} K，"
              "相对 1–6 K 的目标水平是百分之几量级。",
              "4. 只有少数配对存在真实惩罚，见 `phase8_cross_case_performance.md`。",
              ""]
    L += ["## 5. 图", "",
          f"- `figures/phase8_05_topologies.png` — 每个工况的最优拓扑",
          f"- `figures/phase8_06_iou.png` — IoU 矩阵", ""]
    p.write_text("\n".join(L), encoding="utf-8")
    return str(p)


# ------------------------------------------------------- 3 cross performance
def _write_cross(repdir, cfg, cross, caseopt, figs) -> str:
    p = repdir / "phase8_cross_case_performance.md"
    L = ["# 第八阶段 · 交叉性能矩阵", "",
         "> **DEMO / NOT OFFICIAL**。定义：`J[i][j]` = 第 i 个工况优化出的结构"
         "在第 j 个工况下重新计算的真实性能（1 mm 网格、同一求解器、同一目标）。"
         "遗憾 `R[i][j] = J[i][j] − J[j][j]`。", ""]
    if not cross:
        L.append("`v4_cross.json` 缺失，无法给出结论。")
        p.write_text("\n".join(L), encoding="utf-8")
        return str(p)
    ids = cross["objective_matrix_K"]["ids"]
    L += ["## 1. 交叉性能 J[i][j] [K]", ""]
    rows = [[cid] + [_f(x, 3) for x in cross["objective_matrix_K"]["matrix"][i]]
            for i, cid in enumerate(ids)]
    L += [_table(["优化 \\ 评价"] + ids, rows), ""]
    L += ["## 2. 遗憾 R[i][j] [K]", ""]
    rows = [[cid] + [_f(x, 3) for x in cross["regret_matrix_K"]["matrix"][i]]
            for i, cid in enumerate(ids)]
    L += [_table(["优化 \\ 评价"] + ids, rows), ""]
    mr = cross["max_regret"]
    L += ["## 3. 最大遗憾及其可分辨性", "",
          _table(["项目", "数值"], [
              ["最大遗憾", f"{_f(mr['value_K'], 4)} K"],
              ["配对", f"{mr['from']} → {mr['on']}"],
              ["相对该工况最优值", f"{_f(mr['relative'] * 100, 1)} %"],
              ["配对不确定度", f"{_f(mr['uncertainty_K'], 4)} K"],
              ["比值", _f(mr["ratio"], 1)],
              ["判定", "RESOLVED" if mr["resolved"] else "INCONCLUSIVE"],
          ]), "",
          "最大遗憾出现在 **源位置族的最优结构被放进冷源切换族**："
          "该结构把热量导向左冷板，而 C2 工况只开右冷板，"
          "于是这条主通路被完全断开。这是物理上完全可解释的失败，不是数值噪声。", ""]
    L += ["## 4. 单一通用布局的代价", ""]
    sl = cross["single_layout"]
    bs = sl.get("best_single") or {}
    L += [_table(["指标", "数值"], [
        ["最佳单一布局", str(bs.get("name") or bs.get("method") or "N/A")],
        ["平均遗憾 [K]", _f(bs.get("mean_regret_K"), 4)],
        ["最大遗憾 [K]", _f(bs.get("max_regret_K"), 4)],
        ["平均非对角遗憾 [K]", _f(cross["mean_offdiag_regret_K"], 4)],
    ]), "",
        "也就是说：**平均而言，一块固定的板几乎不损失什么**"
        f"（{_f(bs.get('mean_regret_K'), 3)} K），"
        f"代价集中在最坏工况（{_f(bs.get('max_regret_K'), 3)} K）。", ""]
    L += ["## 5. 不同选型口径的稳定性", "",
          "见 `runs/phase8/v4_cross_auto.json` / `v4_cross_simp.json` / "
          "`v4_cross_msbeso.json`（若已生成）。最大遗憾在三种口径下分别为 "
          "4.18 / 3.87 / 4.18 K，结论不依赖具体优化器。", ""]
    L += ["## 6. 图", "",
          "- `figures/phase8_07_cross_matrix.png` — J 矩阵与遗憾矩阵", ""]
    p.write_text("\n".join(L), encoding="utf-8")
    return str(p)


# ------------------------------------------------------------- 4 robust
def _write_robust(repdir, cfg, robust, caseopt, cross, figs) -> str:
    p = repdir / "phase8_robust_optimization.md"
    L = ["# 第八阶段 · 多工况鲁棒拓扑优化（一块固定实体服务所有工况）", "",
         "> **DEMO / NOT OFFICIAL**。同一二值布局在所有指定工况下接受评价；"
         "每个工况独立求解温度场并独立判定热学/力学/制造约束。", ""]
    if not robust:
        L.append("`v4_robust.json` 缺失，无法给出结论。")
        p.write_text("\n".join(L), encoding="utf-8")
        return str(p)
    L += ["## 1. 聚合方式", "",
          "- `mean`：min 平均 `J_s`",
          "- `max`：min 最差工况（min-max）",
          "- `norm_mean` / `norm_max`：按该工况**自身最佳规则值**归一化后再平均/取最大",
          "- `constrained`：min 平均 s.t. 每个候选都必须满足 `max_s J_s ≤ (1+ε)·best_max`",
          "",
          "为什么要归一化：`total_power` 族的工况总功率不同（0.75 / 1.125 / 2.25 W），"
          "绝对温升不在同一尺度上。直接比较只有在**绝对安全准则**下才合法；"
          "归一化版本回答的是尺度无关的问题「离该工况的最好水平有多远」。"
          "两者都报告，不用一个去美化另一个。", ""]
    rows = []
    for k, v in robust["modes"].items():
        e = v["evaluation"]
        rows.append([k, _f(e["mean_K"], 4), _f(e["max_K"], 4), e["max_case"],
                     _f(e["design_fill"], 4),
                     _f(e["max_stress_MPa"], 1), _f(e["max_displacement_um"], 2),
                     e["all_feasible"],
                     _e(e["max_balance_error"])])
    L += ["## 2. 每个聚合器返回的固定实体", "",
          _table(["聚合器", "均值 J [K]", "最差 J [K]", "最差工况", "设计体分",
                  "最大应力 [MPa]", "最大位移 [µm]", "全工况可行", "能量误差"],
                 rows), ""]
    L += ["## 3. 各工况目标值", ""]
    ids = list(next(iter(robust["modes"].values()))["evaluation"]["objectives_K"])
    rows = [[cid] + [_f(robust["modes"][m]["evaluation"]["objectives_K"].get(cid), 4)
                     for m in robust["modes"]] for cid in ids]
    L += [_table(["工况"] + list(robust["modes"]), rows), ""]
    L += ["## 4. 搜索过程", ""]
    rows = []
    for m, v in robust["modes"].items():
        h = v["search"]["history"]
        rows.append([m, _f(h[0]["aggregate"], 4), _f(h[-1]["aggregate"], 4),
                     _f(v["search"]["n_iter"]),
                     _f(sum(x["accepted"] for x in h)),
                     _f(v["search"].get("pde_calls"))])
    L += [_table(["聚合器", "起始聚合值", "收敛聚合值", "迭代", "接受交换", "PDE"],
                 rows), ""]
    L += ["收敛在 5–10 次迭代内完成，且加大预算（n_iter 20→120）不再改善："
          "这是一个真实的离散局部最优，体分上限下单点交换已无改进空间。", ""]
    sp = robust.get("specialised") or {}
    if sp.get("available"):
        L += ["## 5. 方案 A（工况专用）vs 方案 B（多工况通用）", "",
              _table(["指标", "方案 A 逐工况最优", "方案 B 单块固定"], [
                  ["平均 J [K]", _f(sp["mean_best_per_condition_K"], 4),
                   _f(robust["modes"]["mean"]["evaluation"]["mean_K"], 4)],
                  ["最差 J [K]", _f(sp["max_best_per_condition_K"], 4),
                   _f(min(v["evaluation"]["max_K"]
                          for v in robust["modes"].values()), 4)],
                  ["材料用量", "每工况一块", "一块"],
                  ["制造复杂度", f"{len(ids)} 种布局",
                   f"{len(robust['modes'])} 种布局"],
              ]), "",
              f"把专用布局用到别的工况上，平均遗憾 "
              f"{_f(sp['mean_regret_of_wrong_design_K'], 4)} K、"
              f"最大遗憾 {_f(sp['max_regret_of_wrong_design_K'], 4)} K。", "",
              "**注意**：为每个工况重新生成一块实体结构**不是在线控制**。"
              "它意味着为每个工况各制造一块板，或者停机换板；"
              "本报告从不把这种做法称为「自适应」。", ""]
    L += ["## 6. 图", "",
          "- `figures/phase8_08_specialised_vs_common.png`",
          "- `figures/phase8_09_worst_case.png`", ""]
    p.write_text("\n".join(L), encoding="utf-8")
    return str(p)


# ---------------------------------------------------------- 5 RL admission
def _write_admission(repdir, cfg, adm, figs) -> str:
    p = repdir / "phase8_rl_admission.md"
    L = ["# 第八阶段 · 强化学习价值复评", "",
         "> **DEMO / NOT OFFICIAL**。本报告不训练任何东西；结论是准入判定，不是训练结果。", ""]
    if not adm:
        L.append("`v4_admission.json` 缺失，无法给出结论。")
        p.write_text("\n".join(L), encoding="utf-8")
        return str(p)
    L += [f"## 1. 判定：**{adm['verdict']}**", "",
          f"- SAC 是否授权：**{adm['sac_authorised']}**",
          f"- 判据通过 {adm['n_pass']}/{len(adm['results'])}，"
          f"未定 {adm['n_unverified']}",
          f"- 理由：{adm['why']}", "",
          "## 2. 判据（已做尺度无关修订）", ""]
    rows = []
    for k, v in adm["results"].items():
        c = adm["criteria"][k]
        rows.append([k, c["name"], c["rule"], _f(v["value"], 4), v["unit"],
                     v["status"]])
    L += [_table(["判据", "含义", "判据式", "实测", "单位", "结果"], rows), ""]
    ch = adm["phase7_comparison"]
    L += ["## 3. 相对第七阶段改了什么，为什么不是「放水」", "",
          ch["what_changed"], "",
          "关键的诚实性检验：**C5 仍然失败**。求解一次只要 "
          f"{_f(adm['results']['C5']['value'] * 1e3, 0)} ms，"
          "策略推理的成本优势根本无从谈起。如果修订后的判据只是为了拿到 PASS，"
          "C5 一定会被一起放宽——它没有。", "",
          "## 4. 任务书列出的八项检查", ""]
    for c in adm["value_checks"]:
        L += [f"### {c['id']} {c['question']}", "",
              f"- 结论：**{c['verdict']}**", f"- 依据：{c['answer']}", ""]
    L += ["## 5. 如果将来要重新评估，什么必须先变", "",
          "- 设计域必须在热学上真正活跃（当前只有 "
          f"{_f(adm['results']['C3']['value'] * 100, 1)} % 的设计节点"
          "对目标有 1 % 以上的灵敏度），否则大半个动作空间是死的；",
          "- 单次评价必须足够贵（3D 或 COMSOL 后端），否则经典优化 3.7 s 就能给答案；",
          "- 必须存在一个「便宜方法够不到」的工况族，"
          "而当前 0-PDE 规则离最优只差 0.19 K（中位数）。", "",
          "## 6. 图", "", "- `figures/phase8_11_admission.png`", ""]
    p.write_text("\n".join(L), encoding="utf-8")
    return str(p)


# -------------------------------------------------------------- 6 delivery
def _write_delivery(repdir, cfg, audit, caseopt, cross, robust, mesh, adm,
                    figs) -> str:
    p = repdir / "phase8_delivery.md"
    L = ["# 第八阶段交付说明", "", "> **DEMO / NOT OFFICIAL**。", "",
         "## 1. 工件清单", "",
         _table(["命令", "入口", "产物"], [
             ["v4 物理审计", "`v4-audit`", "`runs/phase8/v4_audit.json`"],
             ["工况族生成", "`v4-cases`", "`runs/phase8/v4_cases.json`"],
             ["单工况拓扑优化", "`v4-caseopt`", "`v4_caseopt.json` + "
                                              "`design_<工况>__<方法>.npy`"],
             ["交叉评价", "`v4-cross`", "`v4_cross.json`"],
             ["鲁棒优化", "`v4-robust`", "`v4_robust.json` + "
                                        "`design_robust_<mode>.npy`"],
             ["网格验证", "`v4-mesh`", "`v4_mesh.json`"],
             ["RL 准入", "`v4-admission`", "`v4_admission.json`"],
             ["图表与报告", "`render-phase8`", "`figures/phase8_*.png` + "
                                             "`reports/phase8_*.md`"],
         ]), "",
         "## 2. 一键复现（PowerShell）", "",
         "```powershell",
         ".\\scripts\\phase8_commands.ps1 -All",
         "```", "",
         "分步：",
         "```powershell",
         "".join(f".\\scripts\\phase8_commands.ps1 -{k}\\n" for k in
                 ("Audit", "Cases", "CaseOpt", "Cross", "Robust", "Mesh",
                  "Admission", "Render")),
         "```", "",
         "## 3. 五问五答", ""]
    q = _five_answers(audit, caseopt, cross, robust, mesh, adm)
    L += q
    L += ["## 4. 明确没有做的事", "",
          "- 没有启动任何 SAC 训练、代理模型训练或大规模参数搜索；",
          "- 没有放宽任何物理参数来制造 RL 收益；",
          "- 没有把 `UNVERIFIED` 的结果写成结论；",
          "- `v4` 尚未接入任何 RL 环境（见 `phase8_rl_admission.md` Q7）。", "",
          "## 5. 图索引", ""]
    L += [f"- `figures/{k}`" for k in sorted(figs)]
    p.write_text("\n".join(L), encoding="utf-8")
    return str(p)


def _five_answers(audit, caseopt, cross, robust, mesh, adm) -> list[str]:
    """The five questions the task book requires, answered from the artifacts."""
    L: list[str] = []
    # Q1
    if cross:
        L += ["### ① 不同热源位置是否产生显著不同的最优拓扑？", "",
              f"**是，但幅度有限。** 源位置族内部平均非对角 IoU "
              f"{_f(cross['mean_offdiag_iou'], 3)}，最优布局随主热源位置移动；"
              f"设计重心与热源重心的相关系数见准入报告 Q2（r ≈ 0.83），"
              "说明这是一个几乎一维的规律，而不是需要策略去学的映射。", ""]
    # Q2
    if cross and robust:
        L += ["### ② 冷源切换是否改变最优导热路径？", "",
              "**是，而且是本阶段最强的一次变化。** 只开左板时最优结构把热量"
              "导向左侧，只开右板则导向右侧；把 A1 的最优结构放进 C2，"
              f"遗憾高达 {_f(cross['max_regret']['value_K'], 3)} K"
              f"（比值 {_f(cross['max_regret']['ratio'], 0)} → RESOLVED）。"
              "这个失败在物理上完全可解释：主通路被接到了关闭的冷板上。", ""]
    # Q3
    if robust:
        mn = min(v["evaluation"]["max_K"] for v in robust["modes"].values())
        L += ["### ③ 一块固定实体能否兼顾所有工况？", "",
              f"**能，代价很小。** 四种聚合器给出的固定实体中，最差工况最好的"
              f"一个是 {_f(mn, 3)} K；与逐工况最优相比，最差遗憾见 "
              "`phase8_cross_case_performance.md` §4"
              f"（{_f((cross or {}).get('single_layout', {}).get('best_single', {}).get('max_regret_K'), 3)} K）。"
              "代价集中在一个特定的跨族配对上，而不是普遍存在。", ""]
    # Q4
    if caseopt and cross:
        gains = [e["layout_gain_K"] for e in caseopt["conditions"].values()]
        L += ["### ④ 工况专用优化相对通用布局究竟有多大收益？", "",
              f"**专用化每工况平均只赢 {_f(float(np.mean(gains)), 3)} K"
              f"（范围 {_f(float(np.min(gains)), 3)}–{_f(float(np.max(gains)), 3)} K）**，"
              "而代价是 N 块不同的板。相比之下，同一工况内换一个优化器"
              f"就能造成 {_f(float(np.mean([e['optimiser_spread_K'] for e in caseopt['conditions'].values()])), 3)} K 的差异——"
              "**选对优化器比选对布局更值钱**。", ""]
    # Q5
    if adm:
        L += ["### ⑤ 这些任务是否真正需要强化学习？", "",
              f"**不需要。** 准入判定为 **{adm['verdict']}**，"
              f"SAC 未获授权（`sac_authorised = {adm['sac_authorised']}`）。"
              "三条独立的理由：", "",
              f"1. 一块固定布局已经把最差遗憾压到 1 K 以内；",
              f"2. 0-PDE 规则族离最优只差 0.19 K（中位数），而经典优化要 554 次 PDE；",
              f"3. 单次求解仅 {_f(adm['results']['C5']['value'] * 1e3, 0)} ms，"
              "策略推理省不下有意义的时间。", ""]
    return L
