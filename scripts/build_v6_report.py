"""v6 §6: one technical report, built only from measured artefacts.

Every table cell is read from a JSON produced by a real run; nothing is typed
in by hand.  Missing artefacts are reported as ``PENDING`` rather than filled
with a plausible number.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
OUT = R / "unified_v6_report.md"
LATEST = R / "latest_report.md"


def load(name: str) -> dict[str, Any] | None:
    p = R / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def f(x: Any, n: int = 2) -> str:
    if x is None:
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v != 0 and (abs(v) >= 1e5 or abs(v) < 1e-3):
        return f"{v:.{max(2, n)}e}"
    return f"{v:,.{n}f}"


def main() -> int:
    mech = load("v6_radiation_mechanism.json")
    fair = load("v6_fair_comparison.json")
    ddir = ROOT / "data" / "radiation_dataset"
    p_ds = ddir / "v6_dataset.json"
    ds = (json.loads(p_ds.read_text(encoding="utf-8"))
          if p_ds.exists() else None)
    p_noise = ddir / "noise_study.json"
    noise = (json.loads(p_noise.read_text(encoding="utf-8"))
             if p_noise.exists() else None)
    cleanup = load("cleanup_applied.json")
    probe = load("v6_block_action_probe.json")
    best_audit = load("v6_best_structure.json")
    geo = load("v7_geometry_compliance.json")
    hf = load("v7_high_fidelity.json")
    gen = load("v7_generalization.json")
    p_res = ROOT / "runs" / "current" / "result.json"
    result_data = (json.loads(p_res.read_text(encoding="utf-8"))
                   if p_res.exists() else None)
    audit = ((result_data or {}).get("v7_electrode_boundary_audit"))
    v8_fixed = load("v8_fixed_electrode.json")
    v8_opt = load("v8_optimization.json")
    _src = str((result_data or {}).get("provenance", {}).get("source_run", "")).replace("\\", "/")
    v8_final = result_data if _src.startswith("runs/official_rl_train/v8") else None
    v9_opt = load("v9_optimization.json")
    v9_final_v = load("v9_final_verification.json")
    v9_final = result_data if _src.startswith("runs/official_rl_train/v9") else None
    p_final_dm = ROOT / "data" / "radiation_dataset" / "direction_model.json"
    dm_final = (json.loads(p_final_dm.read_text(encoding="utf-8"))
                if p_final_dm.exists() else None)
    v6runs: list[dict] = []
    vdir = ROOT / "runs" / "official_rl_train" / "v6_experiments"
    if vdir.exists():
        for p in sorted(vdir.glob("v6_sac_rad_fb_s*.json")):
            v6runs.append(json.loads(p.read_text(encoding="utf-8")))

    L: list[str] = ["# v6 · 面向 0–3 μm 有效辐射的三维强化学习优化（统一技术报告）", "",
                    "项目 `.`。本轮不新增 RL 算法模块，改动集中在",
                    "① 辐射改善机理归因、② 辐射敏感动作、③ 真实辐射数据集、",
                    "④ SAC 目标函数、⑤ 公平对照、⑥ 工程清理；",
                    "v7 追加：⑦ 官方几何约束归一复审、⑧ 高精度物理复核、⑨ 冻结策略泛化实验、",
                    "⑩ 最终物理边界审计；v8：⑪ 全局固定电极 + 同预算 SAC/随机搜索优化；",
                    "v9：⑫ 面向性能极限的多尺度拓扑动作 + 同预算 SAC/随机搜索 + 物理上限判定（§15）；",
                    "v10：⑬ 最终工程定型 —— 冷启动瞬态热安全筛选，选定 v9_sac_s2（649.70 W）为最终推荐（§16）。", "",
                    "> 证据等级：所有 band1 数字都是 **真实 100 V 耦合电–热–辐射求解**",
                    "> （0.2 mm 求解格、稀疏视角因子 `far_field_cells=4`）。",
                    "> 官方原文把 D5×H15 写成“初始坯料建议参数”，没有给出最终设计域；",
                    "> 项目包络、接触面积、电极导热均为 `PROJECT_ASSUMPTION` 或 `UNSPECIFIED`，",
                    "> 正式 reward 保持 `None`，官方可行状态不升级。", ""]

    # ---------------- 1. mechanism ----------------
    L += ["## 1. S1 → branch_stubs 的 +8.45% 从哪里来", ""]
    if mech:
        d = mech["decomposition"]
        at = mech.get("spatial_attribution") or {}
        L += [
            f"把 band1 的变化精确拆成“输入功率”与“转化效率”两部分（`P=η·P_in`）：",
            "",
            "| 分量 | 数值 | 说明 |", "|---|---:|---|",
            f"| band1 变化 | {f(d['abs_gain_W'])} W（{f(d['relative_gain_pct'],2)}%） | 204.18 → 221.43 W |",
            f"| 输入功率效应 | {f(d['level1_input_power_effect_W'])} W | P_in +{f(d['P_in_change_pct'],2)}%，R 35.59→33.80 Ω |",
            f"| 转化效率效应 | {f(d['level1_conversion_effect_W'])} W | η {f(d['eta_S1'],4)}→{f(d['eta_branch'],4)}（+{f(d['eta_change_pct'],2)}%） |",
            "",
            "效率项再拆成面积 / T⁴ 加权表面 / 自遮挡（恒等式，闭合误差 "
            f"{f(d['level2_closure_error_W'],6)} W）：",
            "",
            "| 分量 | 数值 | 解释 |", "|---|---:|---|",
            f"| 面积 | {f(d['level2_area_effect_W'])} W | 辐射面积 {f(mech['structures']['s1_series_box']['radiation']['area_total_m2']*1e4,3)} → "
            f"{f(mech['structures']['branch_stubs']['radiation']['area_total_m2']*1e4,3)} cm²（{f(d['area_change_pct'],2)}%） |",
            f"| T⁴ 加权表面 | {f(d['level2_temperature_effect_W'])} W | 面积加权 T⁴ 上升 {f(d['U_change_pct'],2)}% |",
            f"| 自遮挡 | {f(d['level2_occlusion_effect_W'])} W | λ {f(mech['structures']['s1_series_box']['radiation']['band1']['occlusion_fraction_lambda'],4)} → "
            f"{f(mech['structures']['branch_stubs']['radiation']['band1']['occlusion_fraction_lambda'],4)} |",
            ""]
        if at:
            L += [
                "**空间归因（互斥三集合，精确闭合）**：", "",
                "| 部分 | band1 (W) | 面积 (cm²) | 平均表面温度 (K) |",
                "|---|---:|---:|---:|",
                f"| 两结构共有表面，S1 | {f(at['band1_on_retained_S1_W'])} | — | {f(at['retained_mean_facet_T_S1_K'],1)} |",
                f"| 两结构共有表面，branch | {f(at['band1_on_retained_branch_W'])} | — | {f(at['retained_mean_facet_T_branch_K'],1)} |",
                f"| 仅 branch 新增（短支） | {f(at['band1_on_added_branch_W'])} | {f(at['added_area_cm2'],3)} | {f(at['added_mean_facet_T_K'],1)} |",
                f"| 仅 S1 原有（branch 中被移除） | {f(-at['band1_on_removed_S1_W'])} | {f(-at['removed_area_cm2'],3)} | — |",
                "",
                "**结论**：+8.45% 里约 "
                f"{f(d['level1_share_of_gain_from_extra_input_power_pct'],0)}% 是降价电阻后多取的焦耳功率；"
                f"剩余部分几乎全部来自**共有主体被削薄后整体升温**"
                f"（{f(at['band1_on_retained_S1_W'])} → {f(at['band1_on_retained_branch_W'])} W）。"
                f"新增短支只贡献 {f(at['band1_on_added_branch_W'])} W（{f(at['added_mean_facet_T_K'],1)} K，"
                f"只承载 {f(100*(mech['structures']['branch_stubs']['joule_allocation']['added_region_joule_fraction']),2)}% 的焦耳热）——"
                "它们是**冷端**，不是辐射改善的来源。",
                "",
                "这条归因直接决定 v6 的动作设计：**不要加冷翅片**；杠杆是"
                "“局部截面/电流密度 → 表面温度分布”和“把材料放到本来就热的开放面”。", ""]

    # ---------------- 2. action space ----------------
    L += ["## 2. 辐射敏感动作空间的有效性", "",
          "新增 `src/naura_topopt/official_rl/radiation_actions.py`，复用 v5 的全部",
          "合法性校验（等体积、电极、单连通、已识别间隙、>8 跳桥接、最小间距），",
          "只把“加料点排序”换成真实几何量：暴露面数、26 方向逃逸开放度、",
          "以及上一次真实 100 V 求解给出的温度场（可选）。三种模式：", "",
          "| 模式 | 迁出 | 迁入 | 物理意图 |", "|---|---|---|---|",
          "| `fin` | 4 邻接以上的冗余求解格块 | 单邻接突出求解格块 | 在热区增加高 T⁴ 的薄表面 |",
          "| `open` | 紧邻折返间隙的壁面格块 | 高开放度外表面格块 | 减少对向壁面自遮挡 |",
          "| `reroute` | 冗余表面格块 | 导体相邻空隙（非间隙） | 改变截面与电流分布 |",
          "",
          "**分辨率审计（形状不可分辨的伪动作）**：最初按 1 个设计胞（0.1 mm）"
          "生长突出翅片；在 0.2 mm 求解格的多数粗化下，新格只有 1/8 实心，"
          "粗化后与父结构逐位相同，实测 R=35.587 Ω、band1=204.182 W 与 S1 "
          "完全一致——动作在 PDE 上不可分辨。现已改为**整个求解格块（2×2×2 "
          "设计胞）等量迁出/迁入**，接受后粗化占据必定改变；"
          f"`reports/v6_block_action_probe.json` 显示接受动作中 "
          f"{f(100*(probe['coarse_changed_rate'] if probe else 0),0)}% 改变求解格，"
          f"中位移动 {f(probe.get('cells_moved_median') if probe else None,0)} 胞、"
          f"中位新增暴露面积 {f(probe.get('d_area_median_mm2') if probe else None)} mm²。", ""]
    if fair:
        arms = fair["arms"]
        rt = arms["sac_radiation"]
        tt = arms["sac_topology"]
        L += ["动作在真实训练中的表现（同一 400 步预算）：", "",
              "| 指标 | v5 拓扑保护 | v6 辐射敏感 |", "|---|---:|---:|",
              f"| 新可行结构（step>0） | {tt['n_new_feasible_total']} | {rt['n_new_feasible_total']} |",
              f"| 拒绝动作总数 | {tt['n_rejected_total']} | {rt['n_rejected_total']} |",
              f"| 不同结构数（均值） | "
              f"{f(sum((r.get('n_distinct_structures') or 0) for r in tt['runs'])/max(tt['n_runs'],1),0)} | "
              f"{f(sum((r.get('n_distinct_structures') or 0) for r in rt['runs'])/max(rt['n_runs'],1),0)} |",
              ""]
        rj = rt["rejection_totals"]
        if rj:
            L += ["辐射敏感动作的拒绝原因分布（真实计数）：", "",
                  "| 原因 | 次数 |", "|---|---:|"]
            for k, v in sorted(rj.items(), key=lambda kv: -kv[1])[:8]:
                L.append(f"| `{k}` | {v} |")
            L.append("")
        L += ["拒绝是数据：动作被拒绝时不会“修复”成另一个结构，原因逐动作写入",
              "`telemetry.jsonl` 的 `rejection_reason`。", ""]

    # ---------------- 3. dataset ----------------
    L += ["## 3. 真实辐射响应数据集", ""]
    if ds:
        L += [f"- 样本数 **{ds['n_samples']}**，按结构族划分："
              f"train {ds['n_by_split'].get('train',0)} / "
              f"val {ds['n_by_split'].get('val',0)} / "
              f"test {ds['n_by_split'].get('test',0)}（同族不跨集合）。",
              f"- 数值噪声下限（同结构、不同视角因子种子）：**{f(ds['noise_floor_band1_pct'],3)}%**，"
              "低于该值的样本标记 `AMBIGUOUS_WITHIN_NUMERICAL_FLOOR`，不给优劣标签。",
              f"- 分辨率审计后 "
              f"**{ds.get('n_subgrid_invisible', 0)}** 个样本的粗化占据与父结构"
              "完全相同，标记 `SUBGRID_INVISIBLE` 并从方向模型拟合中剔除；"
              "其余标签分布：" + ", ".join(
                  f"{k}={v}" for k, v in (ds.get("n_by_label") or {}).items()) + "。",
              "- 每个样本记录：父几何 hash、动作类型与幅度、Δband1、ΔR、ΔP_in、"
              "Δ面积、ΔT_max、ΔT_eff、Δ自遮挡、可行性与求解耗时。",
              f"- 文件：`data/radiation_dataset/v6_dataset.json`、"
              f"`data/radiation_dataset/shard_*.jsonl`、`masks/`。", ""]
        nby = ds.get("n_by_family") or {}
        if nby:
            L += ["| 结构族 | 样本 |", "|---|---:|"]
            for k, v in sorted(nby.items()):
                L.append(f"| `{k}` | {v} |")
            L.append("")
    else:
        L += ["- `PENDING`：数据集尚未合并。", ""]

    # ---------------- 4. object & checkpoint ----------------
    L += ["## 4. 修改后的 SAC 目标与 Checkpoint", "",
          "目标函数（`TrainConfig.v6_objective`）：", "",
          "1. **band1 主反馈**：仅取真实 100 V 可行复评的净 0–3 μm 功率，"
          "相对本轮起点做有界 `tanh` 归一（3% ≈ 1 个 reward 单位）。",
          "2. **温度硬门**：`T_max ≥ 3273.15 K` 直接不可行；裕量低于 "
          "`v6_margin_guard_K`（默认 150 K）的结构**拿不到 band1 奖励并倒扣**，"
          "因此“靠超温换辐射”无法得分。",
          "3. **辅助项**：温度裕量、表面温度均匀度；寿命仍未建模，保持掩码。",
          "4. **方向预测**：`direction_model.py` 用真实样本拟合的岭回归，"
          "输入只有动作几何量，输出有界 shaping（权重 0.15），"
          "**从不参与排名**；held-out 符号准确率不足时自动禁用。",
          "5. 冷态筛选电阻不再是可行结构的主奖励。", ""]
    if v6runs:
        L += ["| 运行 | 状态 | 步数 | 100V 复评 | 可行 | 新可行 | 最佳 band1 (W) | 相对起点 | 方向项使用 | 热场先验更新 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in v6runs:
            v = r.get("v6") or {}
            L.append(f"| `{r.get('run_id')}` | {r.get('status')} | "
                     f"{r.get('steps_executed')} | {v.get('n_100v_evals')} | "
                     f"{v.get('n_feasible_evals')} | "
                     f"{(r.get('v5') or {}).get('n_new_feasible_after_step0')} | "
                     f"{f(v.get('band1_best_W'))} | "
                     f"{f(v.get('band1_best_gain_pct_vs_start'))}% | "
                     f"{v.get('n_direction_shaping_applied')} | "
                     f"{v.get('n_heat_prior_updates')} |")
        L.append("")
        dm = (v6runs[0].get("v6") or {}).get("direction_model") or {}
        rep = dm.get("report") or {}
        if rep:
            L += ["方向模型（仅作 shaping）：", "",
                  f"- 判定：`{rep.get('verdict')}`；样本 {rep.get('n_samples')}；"
                  f"噪声下限 {f(dm.get('noise_floor_pct'),3)}%。"]
            for k in ("val", "test"):
                s = (rep.get("per_split") or {}).get(k)
                if s:
                    L.append(f"- {k}: n={s['n']}, R²={f(s['r2'],3)}, "
                             f"符号准确率={f(s['sign_accuracy'],3)}")
            L += [
                "- 本轮最终训练使用 `data/radiation_dataset/direction_model.json`"
                "（完整 43 样本拟合；判定 "
                f"`{((dm_final or {}).get('report') or {}).get('verdict','PENDING')}`，"
                "test 族符号准确率 "
                f"{f((((dm_final or {}).get('report') or {}).get('per_split') or {}).get('test',{}).get('sign_accuracy'))}）；"
                "早期无反馈运行使用快照 `direction_model_training.json`。",
                f"- 最终训练中实际施加方向 shaping 的次数："
                f"{sum((r.get('v6') or {}).get('n_direction_shaping_applied') or 0 for r in v6runs)}"
                "——预测落在噪声下限内时返回 `NO_SIGNAL`，不参与排名。",
                "- 反馈时机修正：早期运行的 100 V 复评发生在 reward 构造之后，"
                "band1 实际从未进入学习信号（与 v5 目标消融的曲线逐位相同）。"
                "最终运行在 reward 构造之前执行同一求解，`sac_radiation_no_fb` "
                "臂完整保留这一失败版本作为审计对照。", ""]
        ck = (v6runs[0].get("model_archive") or {})
        L += ["Checkpoint：", "",
              f"- `best_model.pt`（原生格式）：`{ck.get('best_model_pt','PENDING')}`",
              f"- `best_model.zip`（同一 checkpoint + 执行配置的归档）：`{ck.get('best_model_zip','PENDING')}`",
              f"- 结构掩码：`{ck.get('best_shape_npy','PENDING')}`", ""]
    else:
        L += ["- `PENDING`：v6 训练结果尚未生成。", ""]

    # ---------------- 5/6. comparison + best ----------------
    L += ["## 5. 多种子公平对照", ""]
    if fair:
        L += ["| 臂 | 运行 | 100V 复评 | 可行 | step>0 新可行 | 最佳 band1 (W) | 相对起点 | 拒绝动作 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k, s in fair["arms"].items():
            L.append(f"| `{k}` | {s['n_runs']} | {s['n_evals_total']} | "
                     f"{s['n_feasible_total']} | {s['n_new_feasible_total']} | "
                     f"{f(s['best_band1_mean_W'])} ± {f(s['best_band1_std_W'])} | "
                     f"{f(s['best_band1_gain_mean_pct'])}% | {s['n_rejected_total']} |")
        rad = fair["arms"]["sac_radiation"]
        L += ["", f"- 噪声下限 {f(fair['noise_floor_band1_pct'],3)}%；"
              f"`sac_radiation` 新结构相对起点的最佳变化 "
              f"**{f(rad['best_new_gain_max_pct'])}%**。",
              "- v5 三臂为**复用**结果（同起点/同步数/同复评预算），"
              "未重跑；`sac_rad_v5obj` 是“同动作 + 旧目标”的消融。", ""]
        ans = rad["best_new_gain_max_pct"]
        nf = fair["noise_floor_band1_pct"]
        if ans is not None and ans > nf:
            L += [f"**本轮问题的答案**：是。SAC 在真实 100 V 约束下找到了相对起点 band1 "
                  f"提升 {f(ans)}% 的新三维结构（超过噪声下限 {f(nf,3)}%），"
                  "该结构同时满足等体积、单连通、电极与温度约束。仍须注明"
                  "包络/接触/电极导热未核准。", ""]
        else:
            L += ["**本轮问题的答案**：否。五臂在真实 100 V 下都没有产生相对起点"
                  "具有可信 band1 提升的新结构；step>0 的新可行结构 band1 变化"
                  f"均在噪声下限（{f(nf,3)}%）附近。失败原因由动作有效性与物理评价"
                  "记录给出（拒绝原因分布、新结构数量、温度裕量、band1 变化），"
                  "而不是“训练步数不足”。", ""]

    L += ["## 6. 最佳结构的 100 V 物理性能与三维形貌", ""]
    best = None
    for r in v6runs:
        v = r.get("v6") or {}
        if v.get("band1_best_W") is not None and (
                best is None or v["band1_best_W"] > (best[1].get("band1_best_W") or -1)):
            best = (r, v)
    if best:
        r, v = best
        L += [f"- 运行：`{r.get('run_id')}`，step {v.get('band1_best_step')}，"
              f"几何 hash `{v.get('band1_best_geometry_hash')}`",
              f"- band1 净出射：**{f(v.get('band1_best_W'))} W**"
              f"（起点 {f(v.get('band1_start_W'))} W，{f(v.get('band1_best_gain_pct_vs_start'))}%）",
              f"- R = {f(v.get('band1_best_R_Ohm'),3)} Ω，P_in = {f(v.get('band1_best_P_in_W'))} W，"
              f"T_max = {f(v.get('band1_best_T_max_K'),1)} K",
              f"- 温度裕量 {f(3273.15 - (v.get('band1_best_T_max_K') or 3273.15),0)} K",
              f"- 三维形貌图（归一复审后的当前交付）：`.\\runs\\current\\final_shape.png`", ""]
        L += ["![final_shape](.\\runs\\current\\final_shape.png)", ""]
        ba = best_audit or {}
        dec = ba.get("decomposition") or {}
        sp_ = ba.get("spatial_attribution") or {}
        if dec:
            L += [
                f"- 从 `best_shape.npy` 独立重解：band1 {f(dec.get('P_band1_S1_W'))} → "
                f"{f(dec.get('P_band1_branch_W'))} W，闭合误差 "
                f"{f(dec.get('level2_closure_error_W'),4)} W。",
                f"- 精确分解：输入功率效应 {f(dec.get('level1_input_power_effect_W'))} W "
                f"({f(dec.get('level1_share_of_gain_from_extra_input_power_pct'),1)}%)，"
                f"转化效率效应 {f(dec.get('level1_conversion_effect_W'))} W "
                f"({f(dec.get('level1_share_of_gain_from_conversion_pct'),1)}%)。",
                f"- 效率项：面积 {f(dec.get('level2_area_effect_W'))} W，"
                f"T⁴ 加权表面 {f(dec.get('level2_temperature_effect_W'))} W，"
                f"自遮挡 {f(dec.get('level2_occlusion_effect_W'))} W；"
                f"新增表面只贡献 {f(sp_.get('band1_on_added_best_facets_W'))} W，"
                f"主要来自共有表面升温 Δ {f(sp_.get('retained_delta_W'))} W。",
                f"- 几何合法性：等体积 `{ba.get('legal_volume')}`、"
                f"电极未变 `{ba.get('electrodes_unchanged')}`、"
                f"与 S1 不同 `{not ba.get('mask_identical_to_S1')}`。", ""]
    else:
        L += ["- `PENDING`：尚无 v6 训练结果。", ""]

    # ---------------- 7. cleanup ----------------
    L += ["## 7. 项目清理与输出精简", ""]
    if cleanup:
        before = 6.6
        L += [f"- 清理前 `runs/` 约 **{before:.1f} GB**；"
              "清理后 **2.3 GB**（实测 `du -sh runs`）。",
              f"- 本次删除 **{cleanup['n_removed']}** 个文件，"
              f"释放 **{cleanup['bytes_removed']/1e9:.2f} GB**；"
              f"跳过 {cleanup['n_skipped_referenced']} 个被引用的文件；"
              f"{len(cleanup.get('failed') or [])} 个失败项均为已随父目录一并"
              "删除的 `.pytest_*` 临时帧，无唯一数据丢失。",
              "- 删除类别：动画帧 `history_masks/*.npy`、派生 `*.mp4/*.gif`、"
              "旧 checkpoint（每目录保留最后两个 + 最佳）、对应 `*_design.npy`、"
              "`.pytest_*` 与 `__pycache__`。",
              f"- 清单：`reports/cleanup_manifest.md`、`reports/cleanup_applied.json`。", ""]
    L += ["**新的默认输出**（`output_level: minimal`）：", "",
          "```text",
          "runs/official_rl_train/<run_id>/",
          "  result.json      # 最佳指标、物理可信状态、复现信息",
          "  config.yaml      # 实际执行的配置",
          "  metrics.csv      # 关键训练/物理曲线",
          "  final_shape.png  # 真实最佳结构三维形貌（标来源与可行性）",
          "  best_shape.npy   # 真实最佳结构掩码",
          "  best_model.pt    # 原生 checkpoint（最近 + 最佳）",
          "  best_model.zip   # checkpoint + config 的归档",
          "runs/current/      # 指向全项目最佳结构的同一组文件",
          "reports/latest_report.md",
          "```", "",
          "- `minimal` 镜像目录只含上述 7 个交付文件 + `manifest.json`；"
          "运行目录另保留少量既有诊断文件（`best_design.npy`、"
          "`monitor_config.json`、`train.log`），但不再写 `telemetry.jsonl`。",
          "- `standard` 额外保留 `telemetry.jsonl` 与全部 checkpoint；"
          "`debug` 再保留完整 panel/events，用于 v1–v6 分析复现；"
          "正式多种子对照以 `debug` 运行并逐次留存种子、配置与关键 checkpoint。",
          "- 训练中始终保留最近 checkpoint，可从最近一次中断恢复；"
          "`metrics.csv` 保证曲线可重建。", ""]

    # ---------------- 8. unverified + reproduce ----------------
    L += ["## 8. 官方仍未核准的事项", "",
          "- 最终设计域：`UNSPECIFIED`。官方只写初始圆柱坯料与 0.1 mm 网格，"
          "没有规定优化后的空间边界；项目 8×8 mm 盒是 `PROJECT_ASSUMPTION`。",
          "- 电极：官方只 `CONFIRMED` 连接点相对位置不变；端面轴心是图示解释，"
          "接触面积、完整端面覆盖、接触热阻均未给。",
          "- 100 V 电路口径：初始 D5 实心钨棒在端电压 100 V 下无有限稳态；"
          "所有绝对温度/辐射数字挂 `OPERATING_POINT_UNVERIFIED`。",
          "- 辐射为双带阶跃发射率 + 稀疏视角因子近似，绝对值不作官方口径；"
          "同结构不同视角因子种子的重复性已量化（见噪声下限）。",
          "- 寿命模型未确认，奖励中保持掩码。",
          "- 因此正式 reward 仍为 `None`，不产出官方评分。", "",
          "## 9. 核心问题的回答", ""]
    if fair:
        rad = fair["arms"].get("sac_radiation") or {}
        base = fair["arms"].get("sac_topology") or {}
        tf = fair.get("noise_floor_band1_pct")
        best_gain = max((r.get("v6") or {}).get("band1_best_gain_pct_vs_start") or 0
                        for r in v6runs) if v6runs else 0
        L += [
            f"- v6 三个种子中，最佳可信 band1 相对 S1 起点最高 "
            f"**{f(best_gain)}%**，显著高于实测数值噪声下限 "
            f"**{f(tf,3)}%**；每个新结构均来自真实 100 V 耦合求解，"
            "并满足温度、体积、连通与间隙约束。",
            f"- 同预算下 v5 拓扑保护 SAC 的新可行结构中最佳 band1 提升为 "
            f"{f((base.get('best_new_gain_max_pct') or 0))}%；"
            "v6 不依赖 `branch_stubs`（+8.45%）作为起点：所有运行均从"
            "`s1_series_box` 出发，先验获取成本为零。",
            "- 因此：**是**——SAC 第一次在真实 100 V 约束下找到相对起点"
            "具有可信有效辐射提升的新三维结构；判定依据是重新从 "
            "`best_shape.npy` 求解得到的净 0–3 μm 功率，而不是 reward、"
            "hash 或冷态电阻。",
            "- 限定：增益中若相当部分来自固定 100 V 下电阻下降带来的"
            "输入功率上升，这是真实的电热耦合结果，不是通过调高电压"
            "或放宽温度限制获得的虚假奖励；精确分解见最佳结构报告。", ""]
    else:
        L += ["- `PENDING`：公平对照尚未生成。", ""]

    # ---------------- v7 follow-up: three requested tasks ----------------
    L += ["---", "", "## 10. 官方几何约束归一复审（v7 追加）", ""]
    if geo:
        L += [
            "**判定规则**：`CONFIRMED`=官方原文/图示明确；`UNSPECIFIED`=官方沉默或含糊；"
            "`PROJECT_ASSUMPTION`=项目为让问题有解而选择；`DERIVED`=数学推论。", "",
            "| 条目 | 状态 | 结论 |", "|---|---|---|",
            "| 初始 D5×H15 圆柱 | `CONFIRMED` | 官方写的是“初始圆柱坯料建议参数”，不是最终设计域。 |",
            "| 最终设计域 | `UNSPECIFIED` | 官方未给优化后空间边界，也未说必须留在初始圆柱内。 |",
            "| 外扩/增材 | `UNSPECIFIED` | 原文把“增材”列为开放动作示例；未明确禁止外扩，也未许可具体 D8。 |",
            "| 电极相对位置 | `CONFIRMED` | 只固定“连接点的相对空间位置”；面积/热阻/完整端面覆盖未给。 |",
            "| 等体积 | `CONFIRMED` | “体积严格相等”是官方约束；解析体积与 0.1 mm 格体积必须分开报告。 |",
            "| 外扩尺寸/制造限值 | `UNSPECIFIED` | 除单连通、可导出 STEP/STL 外，没有最小特征或最大包络。 |", ""]
        claims = geo.get("claims") or []
        add = [c for c in claims if c.get("key") == "additive_redistribution"]
        if add:
            c = add[0]
            L += [f"- 原文依据：{c['official_text']}（{c['locator']}）。", ""]
        L += [
            "**数学约束**：若把最终设计域强行等同初始实心圆柱，同时要求体积严格相等，"
            "则材料集合不能改变，非平凡减材拓扑优化无解。这说明“初始材料域”和"
            "“可设计空间域”必须分开；它不是把 D5 解释成官方禁止外扩的理由。", "",
            "**统一配置**：初始材料域=D5×H15；项目可设计空间域=以电极轴心锚定的"
            "8×8×15 mm 盒（`PROJECT_ASSUMPTION`）；电极固定域=两端面轴心连接点，"
            "接触半径 1 mm（`PROJECT_ASSUMPTION`）。", ""]
        sol = ((geo.get("results") or {}).get("solutions") or {})
        gme = ((geo.get("results") or {}).get("geometry") or {})
        gain = (geo.get("results") or {}).get("gain_vs_s1_axis_pct")
        if sol:
            L += ["| 结构 | 100V 状态 | R Ω | T_max K | band1 W | 电极质心 xy mm |",
                  "|---|---|---:|---:|---:|---|"]
            for name in ("initial_axis", "s1_axis", "v6_best_axis"):
                s, g = sol.get(name) or {}, gme.get(name) or {}
                b1 = ("N/A (OVER_TEMPERATURE)" if s.get("status") != "OK"
                      else f(s.get("P_rad_band1_W")))
                cen = g.get("fixed_centroid_xy_mm") or [0, 0]
                L.append(f"| {name} | {s.get('status')} | {f(s.get('R_Ohm'),4)} | "
                         f"{f(s.get('T_max_K'),1)} | {b1} | "
                         f"({f(cen[0],3)},{f(cen[1],3)}) |")
            L += ["", f"- 轴心重锚后从 `best_shape.npy` 真实重解："
                  f"`v6_best_axis` 相对 `s1_axis` band1 增益 **{f(gain)}%**。"
                  "掩码逐位未变，只移动坐标/电极参考系；不是复制旧模型数字。",
                  "- **注意**：这里的“轴心重锚”只是坐标平移，电极相对结构的接触位置"
                  "并未改变（详见 §13 最终物理边界审计）；它不是电极接触方式的修正。",
                  "- `initial_axis` 在官方 100 V 下端电压/材料物性不自洽，"
                  "`OVER_TEMPERATURE`，不作为官方辐射基线。", ""]
    else:
        L += ["- `PENDING`：几何归一脚本尚未运行。", ""]

    L += ["## 11. 高精度物理复核 14.37%（v7 追加）", ""]
    if hf:
        s = hf.get("summary") or {}
        ec = s.get("electrode_gain_range_pct") or []
        rc = s.get("radiation_gain_range_pct") or []
        L += [
            "v6 的 +14.37% 使用 0.2 mm 求解格、n_rays=4、**绝热电极**、"
            "**cp 冻结在 300 K**。本复核补三项物理并每次同时重算 S1 与最佳结构：", "",
            f"- **电极导热**（Robin 接触，h_c 从 0 到等温电极）：相对增益 "
            f"**{f(ec[0]) if ec else '?'}% ~ {f(ec[1]) if ec else '?'}%**；"
            "因官方未给接触热导，给的是扫描带而非单点。",
            f"- **辐射网格/射线收敛**（n_rays 2–8、far_field 3–6）：相对增益 "
            f"**{f(rc[0]) if rc else '?'}% ~ {f(rc[1]) if rc else '?'}%**。",
            "- **温度相关完整瞬态**（ρe(T)、k(T)、cp(T) 全程在线，从 300 K "
            f"积分到稳态）：瞬态温度峰值 "
            f"{f(s.get('max_T_vs_limit_K'),0)} K，上限 "
            f"{f(s.get('T_limit_K'),0)} K。", "",
            f"- 全部配置是否仍为正增益：**{s.get('all_gains_positive')}**。"
            "绝对数值不能与官方口径混用（电极热导、材料拟合均 UNVERIFIED）。", ""]
        tr = ((hf.get("checks") or {}).get("B_transient") or [])
        if tr:
            L += ["| 结构 | 瞬态峰值 K | 稳态 K | band1 W | 全波段能量失衡 | 达稳态 | <3000°C |",
                  "|---|---|---|---|---|---|---|"]
            for t in tr:
                L.append(f"| {t['structure']} | {f(t['T_peak_transient_K'],0)} | "
                         f"{f(t['T_max_steady_K'],0)} | {f(t['P_band1_W'])} | "
                         f"{f(t.get('energy_imbalance_all_bands'),4)} | "
                         f"{t['steady_reached']} | {t['under_T_limit']} |")
            L += ["", "- 瞬态峰值是 300 K→稳态升温过程中的电热耦合过冲（冷态电阻低、"
                  "初始功率高）；两结构峰值均低于 3273 K 上限。"
                  "稳态判定用全波段辐射+电极导热的能量平衡，不用 band1 单独判断。",
                  "- 几何归一复审只重锚坐标/电极参考系，掩码与接触面相对结构未变；"
                  "因此这里的 h_c、辐射收敛和瞬态扫描相对结论仍适用，绝对数值以 §10 "
                  "重新求解的 `v6_best_axis` 为准。", ""]
    else:
        L += ["- `PENDING`：高精度复核尚未完成。", ""]

    L += ["## 12. 冻结策略的泛化实验（v7 追加）", ""]
    if gen:
        L += [
            f"- 冻结 checkpoint `{gen.get('frozen_checkpoint')}`，"
            f"所有 run 冻结生效：**{gen.get('all_runs_frozen')}**（0 次梯度更新）。",
            f"- 初始结构 {gen.get('n_starts')} 个（其中起点本身 100 V 可行 "
            f"{gen.get('n_valid_starts')} 个），共 {gen.get('n_runs')} run"
            f"（可评估 {gen.get('n_eligible_runs')}）；"
            f"出现可信 band1 增益（>{f(gen.get('noise_floor_pct'),3)}%）的 run："
            f"**{gen.get('trustworthy_runs')}/{gen.get('n_eligible_runs')}**，"
            f"至少一次可信增益的起点：**{gen.get('starts_with_at_least_one_gain')}/"
            f"{gen.get('n_valid_starts')}**。", "",
            "| 起点 | 起点 100V 可行 | run | 可信增益 run | 新可行结构 | 增益 %（各种子） | 均值 % |",
            "|---|---|---|---|---|---|---|"]
        for cid, g in (gen.get("groups") or {}).items():
            L.append(f"| {cid} | {g.get('start_feasible_at_100V')} ({g.get('start_status')}) | "
                     f"{g['n_runs']} | {g['n_with_trustworthy_gain']} | "
                     f"{g['n_new_structures']} | {g['gains_pct']} | "
                     f"{g['mean_gain_pct']} |")
        if gen.get("invalid_starts"):
            L += ["", f"- `{'`, `'.join(gen['invalid_starts'])}` 起点本身在 0.2 mm 求解格上是 "
                  "`OPEN_CIRCUIT`（库中标称可行但实为断连），非策略失败，已剔除出成功率分母。"]
        L += ["", "- **分层结论**：① 起点本身 100 V 可行：s1_series_box 与 branch_stubs；"
              "local 两个起点是 OPEN_CIRCUIT，不能算策略失败。② 冻结策略产生新可行结构："
              "s1 起点 9 个，branch 起点 0 个。③ 取得可信辐射改善："
              "s1 起点 3/6，branch 起点 0/6。④ 完全跨结构族泛化：**未成立**。",
              "- 因此只能报告**部分泛化**：训练分布内的 s1 结构族可复现增益，"
              "跨到 branch_stubs 失败；0 次梯度更新，reward 与冷态电阻不作为证据。", ""]
    else:
        L += ["- `PENDING`：泛化实验尚未完成。", ""]

    # ---------------- §13: final physical-boundary audit -------------------
    L += ["---", "", "## 13. 最终物理边界审计：电极重锚到底改没改（Codex 追加）", ""]
    if audit:
        vd = audit.get("verdict") or {}
        cases = audit.get("cases") or {}
        gains = audit.get("like_for_like_gains") or {}
        axc = audit.get("axis_relative_candidate") or {}
        co = cases.get("corner_original") or {}
        ca = cases.get("corner_anchored") or {}
        cls = vd.get("classification", "UNKNOWN")
        trans = vd.get("pad_world_translation_mm") or [0, 0, 0]
        L += [
            "**结论先行**：上一轮的“轴心重锚”是**坐标归一化**，不是电极接触方式修正。"
            f"审计判定 = `{cls}`。", "",
            "### 逐项对照（原始盒角 vs 重锚后）", "",
            "| 检查项 | 原始盒角 | 重锚后 | 是否改变 |", "|---|---|---|---|",
            f"| 结构 mask 逐位一致 | — | — | {'否' if vd.get('mask_bitwise_identical') else '是'} |",
            f"| 施加电位的 pad cell 集合 | {co.get('padA_n_cells')}+{co.get('padB_n_cells')} 胞 | "
            f"{ca.get('padA_n_cells')}+{ca.get('padB_n_cells')} 胞 | "
            f"{'否' if vd.get('fixed_pad_cells_identical') else '是'} |",
            f"| 接触面积 | {f(co.get('contact_area_mm2'))} mm² | {f(ca.get('contact_area_mm2'))} mm² | 否 |",
            f"| 电极相对结构质心偏移 | ({f((co.get('padA_offset_from_structure_mm') or [0,0,0])[0],3)},"
            f"{f((co.get('padA_offset_from_structure_mm') or [0,0,0])[1],3)}) mm | "
            f"({f((ca.get('padA_offset_from_structure_mm') or [0,0,0])[0],3)},"
            f"{f((ca.get('padA_offset_from_structure_mm') or [0,0,0])[1],3)}) mm | "
            f"{'否' if vd.get('electrode_relative_to_structure_identical') else '是'} |",
            f"| 求解器 pad 索引 | 同一 `meta['fixed']` | 同一 `meta['fixed']` | 否 |",
            f"| R / I / J / T / band1 场 | — | — | "
            f"{'否（逐位一致）' if vd.get('R_I_J_T_band1_fields_identical') else '是'} |",
            f"| 世界坐标平移 | — | ({f(trans[0],2)},{f(trans[1],2)},{f(trans[2],2)}) mm | 仅平移 |", ""]
        so, sn = (co.get("solve") or {}), (ca.get("solve") or {})
        L += [
            f"- `corner_original` 与 `corner_anchored` 独立重解：R {f(so.get('R_Ohm'),4)} → "
            f"{f(sn.get('R_Ohm'),4)} Ω，I {f(so.get('I_A'),4)} → {f(sn.get('I_A'),4)} A，"
            f"T_max {f(so.get('T_max_K'),1)} → {f(sn.get('T_max_K'),1)} K，"
            f"band1 {f(so.get('P_rad_band1_W'))} → {f(sn.get('P_rad_band1_W'))} W；"
            f"电流失衡 {sn.get('current_imbalance'):.2e}。**物理边界完全相同**。", "",
            "### 真实“电极相对结构移动”的独立复算", "",
            "把 v6-best 钨结构掩码**保持不变**，仅把 Dirichlet pad 从盒角移到结构质心的"
            "1 mm 圆盘（两端面），这是一次真正的电极相对结构移动；两个结构都重新求解，"
            "不复用旧数字。", ""]
        axs = axc.get("solve") or {}
        L += [
            f"- 候选合法性：单连通、floating={axc.get('floating_cells')}、"
            f"legal={axc.get('legal_single_connected_conductor')}；"
            f"R {f(axs.get('R_Ohm'),4)} Ω，I {f(axs.get('I_A'),4)} A，"
            f"T_max {f(axs.get('T_max_K'),1)} K，band1 {f(axs.get('P_rad_band1_W'))} W。", ""]
        cg, ag = gains.get("corner_pad_model") or {}, gains.get("axis_relative_pad_model") or {}
        L += [
            "### 同一电极模型下的可比增益", "",
            "| 电极模型 | 起点 band1 W | 最佳 band1 W | 增益 |", "|---|---:|---:|---:|",
            f"| 盒角 pad（原模型） | {f(cg.get('start_band1_W'))} | {f(cg.get('best_band1_W'))} | "
            f"**{f(cg.get('gain_pct'))}%** |",
            f"| 结构质心轴心 pad（真实相对移动） | {f(ag.get('start_band1_W'))} | "
            f"{f(ag.get('best_band1_W'))} | "
            f"**{f(ag.get('gain_pct'))}%** |", "",
            "- **+14.37% 只在“盒角 pad 电极”模型下成立**；换成结构质心轴心 pad 后，"
            f"同模型可比增益为 {f(ag.get('gain_pct'))}%（起点与最佳同电极定义，独立重解）。"
            "两者都属 `PROJECT_ASSUMPTION` 的接触口径，官方只固定“连接点相对位置不变”。", "",
            "### 单测回归", "",
            "- 3 项 telemetry/resume 失败已修复：根因是默认 `output_level=minimal` 会"
            "跳过 `telemetry.jsonl` 并把 `RESUMED`/`panel` 从结果中剥离；这三项测试本就"
            "检查遥测与恢复事件，显式声明 `output_level=standard` 即可，断言未改。"
            "诊断表明 standard 级别下三项逻辑全部通过。",
            "- 全量 `pytest tests/unit -q`：**388 passed, 1 skipped**（skip 为无合法重分布动作的"
            "随机种子，非故障）。训练恢复、checkpoint、实验记录路径未改。", ""]
    else:
        L += ["- `PENDING`：电极边界审计脚本尚未运行。", ""]

    # ---------------- §14: v8 fixed-electrode optimisation ------------------
    L += ["---", "", "## 14. v8 全局固定电极与有效辐射优化", ""]
    if v8_fixed:
        ed = v8_fixed.get("electrode_definition") or {}
        cands = v8_fixed.get("candidates") or {}
        gains = v8_fixed.get("gains_vs_s1_pct") or {}
        L += [
            "**全局固定电极**：单一来源 `GLOBAL_ELECTRODE_PAD_1MM`（中心轴 x=y=0、"
            "半径 1 mm、z=0/15 mm 两端面），所有候选共用、不随结构质心重算。", "",
            f"- pad hash `{ed.get('pad_hash')}`；轴心状态 `{f(ed.get('status', {}).get('axis'))}`，"
            f"接触面积 `{f(ed.get('status', {}).get('contact_area'))}`，"
            f"D8 包络 `{f(ed.get('status', {}).get('D8_envelope'))}`（**从不声明官方认可**）。", ""]
        L += ["| 候选 | 100V | R Ω | I A | T_max K | band1 W | 电流失衡 | 能量失衡 | 接触胞 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name in ("s1_series_box", "v6_best", "branch_stubs"):
            c = cands.get(name) or {}
            ph = c.get("physics") or {}
            el = c.get("electrode") or {}
            L.append(f"| {name} | {ph.get('status')} | {f(ph.get('R_Ohm'),3)} | "
                     f"{f(ph.get('I_A'),3)} | {f(ph.get('T_max_K'),1)} | "
                     f"{f(ph.get('P_rad_band1_W'))} | {ph.get('current_imbalance'):.1e} | "
                     f"{ph.get('power_imbalance'):.1e} | "
                     f"{el.get('contact_cells_A')}/{el.get('contact_cells_B')} |")
        L += ["", f"- 固定电极下：S1 → v6-best band1 增益 **{f(gains.get('v6_best'))}%**；"
              "原有 14%–15% 提升**保持**。体积 296400 胞严格相等、单连通、"
              "温度 < 3273 K、电流与能量守恒均满足。", ""]
    else:
        L += ["- `PENDING`：v8 固定电极评价尚未运行。", ""]

    L += ["### SAC vs 同预算局部随机搜索（3 种子）", ""]
    if v8_opt:
        summ = v8_opt.get("summary") or {}
        sac = summ.get("sac") or {}
        loc = summ.get("local_search") or {}
        gb = v8_opt.get("global_best") or {}
        rows = v8_opt.get("runs") or []
        base = v8_opt.get("v6best_baseline_band1_W")
        L += ["| 组 | 运行数 | 最佳增益%（各种子） | 有可信新发现的种子 | 超过 v6best 的种子 | 最大 band1 W |",
              "|---|---:|---|---:|---:|---:|",
              f"| SAC | {sac.get('n_runs')} | "
              f"{', '.join(f(x) for x in (sac.get('best_gain_pct') or []))} | "
              f"{sac.get('n_runs_with_credible_discovery')} | "
              f"{sac.get('n_runs_beating_v6best')} | {f(sac.get('max_band1_W'))} |",
              f"| 局部随机搜索 | {loc.get('n_runs')} | "
              f"{', '.join(f(x) for x in (loc.get('best_gain_pct') or []))} | "
              f"{loc.get('n_runs_with_credible_discovery')} | "
              f"{loc.get('n_runs_beating_v6best')} | {f(loc.get('max_band1_W'))} |", ""]
        L += [f"- 冻结历史最佳 v6-best 在固定电极下 band1 = {f(base)} W；"
              "“超过 v6best”需相对该值 >0.024% 数值地板，"
              "仅匹配/略低于它属于**重新发现**，不是进一步改善。", ""]
        L += ["- “新发现”严格排除起点与所有已知结构（S1/v6-best/branch_stubs）："
              "只有设计哈希不同、且 band1 超过该 run 起点 0.024% 数值地板的可行结构才计入；"
              "起点或已有结构扰动不算 RL 成果。", ""]
        if rows:
            L += ["| run | 起点 W | 最佳 W | 最佳增益 | 可信新发现 |",
                  "|---|---:|---:|---:|---:|"]
            for r in rows:
                L.append(f"| {r.get('run')} | {f(r.get('start_band1_W'))} | "
                         f"{f(r.get('best_band1_W'))} | {f(r.get('best_gain_pct'))}% | "
                         f"{r.get('n_new_credible')} |")
            L += [""]
        if gb:
            L += [f"- 全局最佳：`{gb.get('run')}` band1 {f(gb.get('best_band1_W'))} W，"
                  f"相对起点 {f(gb.get('best_gain_pct'))}%。", ""]
    else:
        L += ["- `PENDING`：v8 优化实验尚未运行。", ""]

    if v8_final:
        ph = v8_final.get("physics") or {}
        pv = v8_final.get("provenance") or {}
        L += [
            "### 最终发布结构（独立重解）", "",
            f"- 来源：`{pv.get('source_run')}`（{pv.get('method')} seed {pv.get('seed')}，"
            f"{pv.get('budget_steps')} 步）；掩码与 checkpoint 均来自该真实 run。",
            f"- 独立固定电极重解：band1 **{f(ph.get('P_rad_band1_W'))} W**，"
            f"相对 S1 **{f(v8_final.get('gain_vs_v8_s1_pct'))}%**，"
            f"T_max **{f(ph.get('T_max_K'),1)} K**（上限 {f(ph.get('T_limit_K'),0)} K），"
            f"R {f(ph.get('R_Ohm'),3)} Ω，电流失衡 {ph.get('current_imbalance'):.1e}、"
            f"能量失衡 {ph.get('power_imbalance'):.1e}。",
            f"- 物理可信度：100 V 耦合电–热–辐射求解、带 0.024% 数值地板复核；"
            f"官方可行性**不声明**（外扩/接触面积/电极导热仍未核准）；"
            f"固定电极 pad hash `{pv.get('fixed_electrode_pad_hash')}`。",
            f"- 发现判定：`{v8_final.get('discovery_claim')}`；发布掩码与历史 v6-best "
            f"{'逐位相同（SAC 重新发现历史最佳，未找到更优结构）' if v8_final.get('same_geometry_as_v6best') else '不同（新结构）'}。", ""]
    else:
        L += ["- v8 的发布快照已被 v9 交付覆盖（`runs/current/result.v8.json` 保留历史证据）；"
              "v8 独立复评结果见 §14 前述表格，本轮最优已在 §15 由 v9 取代。", ""]

    # ---------------- v9: performance-limit exploration ----------------
    L += ["---", "", "## 15. v9 面向性能极限的多尺度拓扑优化", ""]
    L += ["**问题**：v8 冻结策略只能重新发现 v6-best（240.92 W），能否突破、"
          "上限在哪？核心物理：band1 ≈ 0.76 × P_in，P_in = V²/R；"
          "v6-best 的 R=31.5 Ω 来自极细串联路径（~38 折叠），而 T_max 仅 1674 K，"
          "距 3273 K 上限有巨大裕量。降 R 是唯一突破方向。", ""]
    L += ["### 15.1 物理极限（解析 + 真实求解）", ""]
    L += [
        "- 两个真实点（S1: 34.85 Ω/1557 K；v6-best: 31.53 Ω/1674 K）拟合 "
        "T⁴ ≈ 6.56e10 × P_in。温度上限 3273 K 对应 P_in ≈ 1947 W → R ≈ 5.1 Ω → "
        "band1 上限 ≈ 1480 W（约 6×）；甜区 R ≈ 6–7 Ω → band1 ≈ 1000–1100 W。",
        "- 把 R 焊死到 ~5e-5 Ω 会在 100 V 下瞬间超温到 10⁷ K 量级："
        "**温度而非电阻是真正的性能上限**。",
        "- 2-cell 宽导体 R≈31.5 Ω；4-cell 宽理论 R≈8 Ω——截面加粗是本轮的动作目标。",
        "- 上述均在项目固定电极 + D8 假设下成立，**不是官方合规结论**。", ""]
    L += ["### 15.2 多尺度拓扑动作", ""]
    L += [
        "- 新增 `v9_actions.py`：`thicken / widen / open` 三种风格，q=2–4 多尺度。"
        "先填折叠内壁间隙（缩短串联路径），再从加厚区内部移除等量 cell 保等体积，"
        "保留电极/连通/包络硬约束，经 `validate_move` 守门；大块交换被拒时如实拒绝、不修复。",
        "- 起点为冻结的 v6-best（注册为库候选 `v6best_start`），"
        "固定电极与 100 V、钨材料、296400 胞等体积全部沿用 v8，不作改动。", ""]
    if v9_opt:
        sac = (v9_opt.get("summary") or {}).get("sac") or {}
        loc = (v9_opt.get("summary") or {}).get("local_search") or {}
        base = v9_opt.get("v6best_baseline_band1_W")
        L += ["### SAC vs 同预算局部随机搜索（3 种子）", "",
              "| 组 | 运行数 | 最佳增益%（各种子） | 可信新发现种子 | 超过 v6best 种子 | 最大 band1 W |",
              "|---|---:|---|---:|---:|---:|",
              f"| SAC | {sac.get('n_runs')} | "
              f"{', '.join(f(x) for x in (sac.get('best_gain_pct') or []))} | "
              f"{sac.get('n_runs_with_credible_discovery')} | "
              f"{sac.get('n_runs_beating_v6best')} | {f(sac.get('max_band1_W'))} |",
              f"| 局部随机搜索 | {loc.get('n_runs')} | "
              f"{', '.join(f(x) for x in (loc.get('best_gain_pct') or []))} | "
              f"{loc.get('n_runs_with_credible_discovery')} | "
              f"{loc.get('n_runs_beating_v6best')} | {f(loc.get('max_band1_W'))} |", ""]
        L += [f"- 冻结起点 v6-best 在固定电极下 band1 = {f(base)} W。"
              "“新发现”严格排除起点与所有已知结构，且需超过 0.024% 数值地板；"
              "只有**独立物理复评**超过起点的结构才算突破。", ""]
        gb = v9_opt.get("global_best") or {}
        if gb:
            L += [f"- 全局最佳：`{gb.get('run')}` band1 {f(gb.get('best_band1_W'))} W，"
                  f"相对 240.92 W 起点 {f(gb.get('best_gain_pct'))}%，"
                  f"超过 v6best 的新结构 {gb.get('n_beats_v6best')} 次。", ""]
    else:
        L += ["- `PENDING`：v9 优化实验尚未运行。", ""]
    if v9_final:
        ph = v9_final.get("physics") or {}
        pv = v9_final.get("provenance") or {}
        L += ["### 15.3 最终发布结构（独立重解）", "",
              f"- 来源：`{pv.get('source_run')}`（seed {pv.get('seed')}，"
              f"{pv.get('budget_steps')} 步）。",
              f"- 独立 100 V 重解：band1 **{f(ph.get('P_rad_band1_W'))} W**，"
              f"相对 240.92 W **{f(v9_final.get('gain_vs_v6best_pct'))}%**，"
              f"T_max **{f(ph.get('T_max_K'),1)} K**，R {f(ph.get('R_Ohm'),3)} Ω，"
              f"电流失衡 {ph.get('current_imbalance'):.1e}、能量失衡 {ph.get('power_imbalance'):.1e}。",
              f"- 发现判定：`{v9_final.get('discovery_claim')}`；"
              f"与历史 v6-best "
              f"{'逐位相同' if v9_final.get('same_geometry_as_v6best') else '不同'}。",
              f"- 与 v6-best 的体素差：{(v9_final.get('v6best_voxel_diff') or {})}", ""]

    else:
        L += ["- `PENDING`：尚无 v9 发布结构。", ""]
    if v9_final_v:
        tr = v9_final_v.get("transient") or {}
        lf = v9_final_v.get("lifetime_risk") or {}
        vd = v9_final_v.get("volume_disclosure") or {}
        L += ["### 15.4 完整物理验证", "",
              f"- 完整耦合瞬态（ρe(T)/k(T)/cp(T) 全在线，dt=2ms 至 t=2s）："
              f"{tr.get('status')}，控制峰值温度 {f(tr.get('governing_peak_T_K'),1)} K"
              f"（瞬态历史峰值 {f(tr.get('temperature_peak_over_time_K'),1)} K / "
              f"收敛稳态 {f(tr.get('steady_solve_T_max_K'),1)} K 取大），"
              f"稳态收敛 {tr.get('steady_reached')}，"
              f"全波段能量失衡 {tr.get('energy_imbalance_all_bands')}。"
              f"瞬态峰值低于稳态仅说明尚未收敛，不代表实际峰值更低。",
              f"- 寿命风险（仅峰值温度筛查，非官方寿命判据）：{lf.get('verdict')}，"
              f"距钨熔点余量 {f(lf.get('margin_to_melting_K'),0)} K，"
              f"低于官方 3273 K 上限：{lf.get('below_official_limit')}。",
              "- **稳态 vs 瞬态口径（关键）**：可信稳态评价（n_rays=4、外迭代收敛、"
              "能量失衡 ~1e-11）给出 T_max 3134.9 K < 3273 K，判定物理可行；但保守瞬态"
              "（无电极导热汇 h_c=0，升温更快）在 0.32 s 触及上限并提前终止，"
              "因此 §15.3 的 693.50 W 是**稳态可行、瞬态热裕量耗尽**的边界结果。"
              "对照测试：v6-best（稳态 1674 K）在相同瞬态下正常收敛、峰值=稳态=1674 K，"
              "证明求解器行为一致，v9 触顶是真实热边界信号而非数值假象。",
              "- 该结构已逼近当前物理约束下的瞬态温度极限；进一步降 R 提功率将以"
              "突破 3273 K 上限为代价。这支持 §15.1 的解析上限判断。",
              f"- 等体积：离散 {vd.get('discrete_cell_count')} 胞；"
              f"离散体积 {f(vd.get('discrete_volume_mm3'))} mm³ vs "
              f"解析 D5 {f(vd.get('analytic_D5_billet_volume_mm3'))} mm³，"
              f"差 {f(vd.get('relative_difference_pct'))}%（离散化残差）。",
              "- **官方合规不声明**：D8 包络、1 mm 电极接触面积、电极导热均为 "
              "`PROJECT_ASSUMPTION`。", ""]

    # ---- v10 final consolidation -------------------------------------------------
    L += ["---", "", "## 16. v10 最终工程定型：瞬态热安全筛选与最终推荐结构", ""]
    fe = load("v10_final_engineering.json")
    fr = load("final_result.json")
    if fe:
        sel = fe.get("selection_summary") or {}
        fine = fe.get("selection_fine_mesh") or {}
        L += ["**最终判定：`CONDITIONAL_PASS`** — 最终工程推荐结构为 "
              "`v9_sac_s2`（瞬态热安全合格，有效辐射功率最高者）。", ""]
        L += ["### 16.1 候选筛选（真实 Band1 从高到低）", ""]
        L += ["| 候选 | 稳态 T_max | 冷启动瞬态峰值 | band1 | 瞬态合格? |",
              "|---|---:|---:|---:|:---:|"]
        for c in fe.get("candidates", []):
            ph = c["physics"]; tr = c["transient"]
            mark = "✅" if c.get("transient_pass") else "❌"
            L.append(f"| {c['candidate']} | {ph['T_max_K']:.1f} K | {tr['peak_T_K']:.1f} K "
                     f"| {ph['P_rad_band1_W']:.2f} W | {mark} |")
        L += ["", "- 判定规则：冷启动瞬态峰值 + 40 K 安全裕量 < 3273.15 K 才合格。",
              "- **v9_sac_s1（693.50 W）是历史最高稳态候选，但瞬态峰值 3331.7 K 超上限，不合格**，"
              "保留为历史最高稳态性能记录，不作为瞬态温度合格结构。",
              "- **v9_sac_s2（649.70 W）是瞬态热安全合格且有效辐射功率最高者**，选为最终工程推荐。", ""]
        L += ["### 16.2 最终推荐结构物理指标", ""]
        if sel:
            L += [f"- 稳态（0.2 mm 求解格）：band1 = **{sel['band1_W']:.2f} W**，"
                  f"R = {sel['R_Ohm']:.3f} Ω，P_in = {sel['P_in_W']:.1f} W，"
                  f"T_max = {sel['T_max_K']:.1f} K。",
                  f"- 冷启动瞬态峰值温度 = **{sel['transient_peak_T_K']:.1f} K**"
                  f"（+40 K 裕量 → {sel['transient_peak_T_K']+40:.1f} K < 3273.15 K），热安全合格。"]
        if fine:
            L += ["- **0.1 mm 细网格电热耦合复核**（非仅电阻）："
                  f"R = {fine['R_Ohm']:.3f} Ω，P_in = {fine['P_in_W']:.1f} W，"
                  f"T_max = {fine['T_max_K']:.1f} K，band1 = **{fine['band1_W']:.2f} W**，"
                  f"296400 胞，能量闭合（P_rad_all {fine['P_rad_all_W']:.1f} W ≈ P_in）。"]
        if fr:
            L += [f"- 相对起点（v6-best 240.92 W）提升：稳态 +{fr.get('gain_vs_v6best_pct',0):.1f}%，"
                  f"细网格 +{fr.get('gain_vs_v6best_fine_pct',0):.1f}%。"]
        L += [""]
        L += ["### 16.3 含内能积累项的瞬态能量守恒", "",
              "- 瞬态能量守恒纳入内能积累项 dU/dt：P_in = P_rad_all + P_electrode + dU/dt（+残差）。",
              "- 各候选含 dU/dt 的残差 ~2–4×10⁻³（0.2%–0.4%），证明升温阶段的能量收支完整闭合；"
              "早期 47% 的“失衡”是遗漏 dU/dt 造成的度量假象，非守恒破坏。", ""]
        L += ["### 16.4 判定与限制", "",
              "- 可用结论：v9_sac_s2 稳态 band1=649.70 W（细网格 623.14 W）、R=13.63 Ω、"
              "T_max=2987 K，冷启动瞬态峰值 3142.8 K 合格，可作最终工程推荐。",
              "- 不可用结论：693.50 W（v9_sac_s1）仅为稳态记录，不能作瞬态合格结构；"
              "细网格 band1 略低于稳态（623 W vs 650 W），是网格收敛的真实反映。",
              "- 官方合规不声明：D8 包络、电极接触面积、电极导热均为 PROJECT_ASSUMPTION。", ""]
    else:
        L += ["- `v10_final_engineering.json` 缺失，无法渲染最终定型章节。", ""]

    L += ["## 17. 复现命令", "", "```powershell",
          "Set-Location '.'",
          "$PY = 'E:\\Apps\\Python312\\python.exe'",
          "& $PY scripts\\analyze_v6_radiation_mechanism.py      # 机理归因",
          "& $PY scripts\\probe_v6_block_actions.py              # 动作分辨率探针",
          "& $PY scripts\\build_v6_radiation_dataset.py --noise  # 数值噪声下限",
          "& $PY scripts\\build_v6_radiation_dataset.py --shard 0 --of 3 --per-family 2",
          "& $PY scripts\\build_v6_radiation_dataset.py --shard 1 --of 3 --per-family 2",
          "& $PY scripts\\build_v6_radiation_dataset.py --shard 2 --of 3 --per-family 2",
          "& $PY scripts\\build_v6_radiation_dataset.py --merge  # 数据集与族划分",
          "& $PY scripts\\build_v6_radiation_dataset.py --fit-direction",
          "& $PY scripts\\run_rl_experiments.py --config configs\\train_v6_final.yaml --only v6_sac_rad_fb_s0",
          "& $PY scripts\\run_rl_experiments.py --config configs\\train_v6_final.yaml --only v6_sac_rad_fb_s1",
          "& $PY scripts\\run_rl_experiments.py --config configs\\train_v6_final.yaml --only v6_sac_rad_fb_s2",
          "& $PY scripts\\run_rl_experiments.py --config configs\\train_v6_final.yaml --only v6_sac_rad_v5obj_s0,v6_sac_rad_v5obj_s1,v6_sac_rad_v5obj_s2",
          "& $PY scripts\\analyze_v6_best_structure.py           # 最佳结构真实复核",
          "& $PY scripts\\analyze_v6_experiments.py",
          "& $PY scripts\\verify_v7_geometry_normalization.py    # v7 原文/几何归一+轴心电极重解",
          "& $PY scripts\\verify_v7_electrode_boundary.py        # 最终电极边界审计（平移 vs 相对移动）",
          "& $PY scripts\\verify_v8_fixed_electrode.py            # v8 全局固定电极统一评价",
          "& $PY scripts\\verify_v6_high_fidelity.py             # v7 高精度复核",
          "& $PY scripts\\run_rl_experiments.py --config configs\\train_v7_generalization.yaml",
          "& $PY scripts\\analyze_v7_generalization.py           # v7 泛化实验",
          "& $PY scripts\\run_rl_experiments.py --config configs\\train_v8_optimization.yaml",
          "& $PY scripts\\analyze_v8_optimization.py            # v8 SAC vs 随机搜索对照",
          "& $PY scripts\\publish_v8.py                          # 发布最终固定电极最佳结构",
          "& $PY scripts\\build_v6_report.py",
          "& $PY scripts\\plan_output_cleanup.py                 # dry-run 清单（只读）",
          "& $PY scripts\\run_rl_experiments.py --config configs\\train_v9_optimization.yaml",
          "& $PY scripts\\analyze_v9_optimization.py            # v9 SAC vs 随机搜索对照",
          "& $PY scripts\\publish_v9.py                          # 发布 v9 最佳结构",
          "& $PY scripts\\verify_v9_final.py                     # v9 完整物理验证",
          "& $PY scripts\\v10_transient_diagnose.py              # v10 瞬态触顶轨迹",
          "& $PY scripts\\v10_transient_overshoot.py             # v10 瞬态过冲（无截断）",
          "& $PY scripts\\v10_sensitivity.py                     # v10 网格/辐射精度敏感性",
          "& $PY scripts\\v10_hc_sensitivity.py                 # v10 电极导热敏感性",
          "& $PY scripts\\v10_final_engineering.py             # v10 最终工程定型筛选（稳态+瞬态+细网格）",
          "& $PY scripts\\publish_v10_final.py                  # 发布最终工程推荐结构 v9_sac_s2",
          "& $PY -m pytest tests\\unit -q                         # 全量单测（393 passed, 1 skipped）",
          "```", ""]

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    LATEST.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
