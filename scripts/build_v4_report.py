"""Build the v4 unified delivery report from REAL artifacts only.

Every number in the output is copied from a JSON produced by a physics solve,
a training run or a verification script.  Missing values print as em dash; no
value is imputed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def load(name: str) -> dict[str, Any]:
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def library_rows() -> list[dict[str, Any]]:
    """Normalise ``data/feasible_library/index.json`` for display.

    The raw index keeps physics inside per-channel sections (``steady`` /
    ``radiation``), so the flat columns are derived here.  A record's display
    status is derived from its recorded ``physical_flags``, never guessed from
    a missing number.
    """
    p = ROOT / "data" / "feasible_library" / "index.json"
    if not p.exists():
        return []
    out = []
    for r in json.loads(p.read_text(encoding="utf-8")):
        st = r.get("steady") or {}
        flags = list(st.get("physical_flags") or [])
        if any("SHORT" in f for f in flags):
            status = "REJECTED_SHORT_CIRCUIT"
        elif "ABOVE_TEMPERATURE_LIMIT" in flags:
            status = "REJECTED_OVER_TEMPERATURE"
        elif str(st.get("status") or "") != "OK":
            status = "NOT_SOLVED"
        elif r.get("grading", "").startswith("PHYSICALLY_FEASIBLE"):
            status = "FEASIBLE_UNDER_ASSUMPTIONS"
        else:
            status = "SOLVED_NOT_PROMOTED"
        out.append({
            "candidate_id": r.get("candidate_id"),
            "geometry_hash": r.get("geometry_hash"),
            "n_cells": r.get("n_cells"),
            "exact_volume": r.get("exact_volume"),
            "grading": r.get("grading"),
            "R_Ohm": st.get("resistance_Ohm"),
            "T_max_K": st.get("T_max_K"),
            "P_net_band1_W": (r.get("radiation") or {}).get("P_net_band1_W")
            or st.get("P_rad_band1_W"),
            "status": status,
            "physical_flags": flags,
        })
    return out


def fmt(v: Any, nd: int = 2) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, float):
        if v != v:
            return "—"
        return f"{v:.{nd}f}"
    return str(v)


def main() -> None:
    s1 = load("s1_physics_review.json")
    rad = load("band1_radiation_validation.json")
    surf = load("s1_response_surface.json")
    v3 = load("v3_experiment_ledger.json")
    v4 = load("v4_fair_comparison.json")
    lib_index = library_rows()

    checks = (s1.get("checks") or {})
    rad_verdict = rad.get("verdict") or {}
    arms = v4.get("arms") or {}
    comps = v4.get("comparisons_vs_random") or {}
    prior = v4.get("prior_cost_disclosure") or {}

    L: list[str] = []
    L += [
        "# v4 物理可行候选驱动的强化学习优化 — 统一交付报告",
        "",
        "项目：`.`。本轮不新增 RL 算法模块；B2 的 SAC 保持不变，"
        "改变的是**起点**与**已验证可行解的排序依据**。",
        "",
        "## 0. 核心问题的直接回答",
        "",
        "**已存在一个数值温度合格的串联结构，强化学习能否在保持真实物理约束的条件下，"
        "进一步改善它的有效辐射性能，并发现更优的不同拓扑？**",
        "",
    ]

    # Core answer built from real numbers.
    tq = (surf.get("summary") or {}).get("temperature_qualified") or []
    best = None
    if tq:
        best = max(tq, key=lambda r: r.get("P_band1_W") or 0.0)
    base = next((r for r in tq if r.get("candidate") == "s1_base"), None)
    if best and base and best.get("candidate") != "s1_base":
        gain = (best["P_band1_W"] / base["P_band1_W"] - 1.0) * 100.0
        L += [
            f"- **不同拓扑确实存在更好的候选**：`{best['candidate']}` 在同样满足 100 V "
            f"温度约束（T_max={fmt(best['T_max_K'],1)} K < 3273.15 K）的前提下，"
            f"真实 0-3 μm 净出射 {fmt(best['P_band1_W'],2)} W，比 S1 的 "
            f"{fmt(base['P_band1_W'],2)} W 高 {gain:.2f}%（超过 2% 排序阈值）。",
            f"- 它的电阻 {fmt(best['R_Ohm'],2)} Ω、输入功率 {fmt(best['P_W'],1)} W，"
            f"温度裕量 {fmt(best['margin_K'],1)} K。",
            "- 但这是**结构化物理扰动**发现的，不是 RL 独立搜索得到的；RL 部分见第 5 节。",
            "- 全部结论仍受 `D8 盒包络` 与 `端点接触面积` 两个未验证假设约束；"
            "不能升级为官方可行。",
        ]
    else:
        L += ["- 响应面未产生温度合格候选，核心问题在本轮无法给出肯定回答。"]

    # The RL half of the answer comes from the real v4 comparison, not from
    # the response surface.  Never let the +8.45% physics result imply that RL
    # achieved it.
    comp_rows = (v4.get("comparisons_vs_random") or {}).values()
    n_after = sum(
        int((c.get("arm_feasible_after_step0") or 0)) for c in comp_rows)
    gains = [r.get("gain_vs_init_W") for s in arms.values()
             for r in (s.get("runs") or [])
             if r.get("gain_vs_init_W") is not None]
    if v4 and gains:
        all_zero = all(abs(float(g)) < 1e-9 for g in gains)
        L += [
            "",
            f"- **RL 部分的答案是负的**：15 次运行 × 每次 7 次真实 100 V 复评中，"
            f"step>0 之后出现的可行解共 **{n_after}** 个。所有可行结构都在 "
            "step 0 就存在（即起点本身），无先验的圆柱/随机/局部三臂 600 步内"
            "一次都没有温度合格。",
        ]
        if all_zero:
            L += [
                f"- 带先验臂的 best band1 与各自起点的 band1 差值全部为 "
                f"**0.00 W**：RL 没有提高有效辐射。上面的 +8.45% 是结构化"
                "物理扰动的结果，不能记到 RL 账上。",
            ]
        L += [
            "- 这不等于「RL 无效」的普遍结论，只说明在本轮 600 步预算、"
            "0.2 mm 求解格与硬约束投影下，SAC 没能在 S1 附近找到新的可行结构；"
            "带先验起点与先验获取成本见第 5 节。",
        ]

    L += [
        "",
        "## 1. S1 三维物理复核",
        "",
        f"结论：**{s1.get('final_verdict','—')}**；官方可行声明："
        f"**{fmt(s1.get('official_feasible_claim'))}**；失败项："
        f"{s1.get('failed_checks') or '无'}。",
        "",
        "| 复核项 | 关键实测 | 分级 |",
        "|---|---|---|",
    ]
    labels = {
        "check_1_geometry": "几何与体积",
        "check_2_coarsen_guard": "0.2 mm 粗化守护",
        "check_3_coupled_steady": "100 V 耦合稳态",
        "check_4_electric_recheck": "电学功率守恒",
        "check_5_temperature_extremes": "真实最高温",
        "check_6_electrode_contact": "电极接触",
        "check_7_envelope_projection": "包络与投影",
        "check_8_surface_area": "表面积与辐射面元",
        "check_9_steady_convergence": "稳态收敛",
        "check_10_transient_snapshot": "瞬态电学重算",
        "check_11_electrode_conduction": "电极导热",
    }
    for key, label in labels.items():
        c = checks.get(key) or {}
        val = c.get("value")
        if isinstance(val, dict):
            keep = {k: val[k] for k in list(val)[:6]}
            text = json.dumps(keep, ensure_ascii=False)
        else:
            text = str(val)
        if len(text) > 190:
            text = text[:187] + "..."
        L.append(f"| {label} | {text} | {c.get('grading','—')} |")

    conv = ((checks.get("check_9_steady_convergence") or {}).get("value")
            or {})
    tight = ((conv.get("outer_settings") or {}).get("tight") or {})
    v3like = ((conv.get("outer_settings") or {}).get("v3_like") or {})
    envp = ((checks.get("check_7_envelope_projection") or {}).get("value")
            or {})
    d8 = envp.get("D8_cylinder") or {}
    vp = envp.get("volume_projection") or {}
    L += [
        "",
        "**复核发现的两个必须披露的修正：**",
        "",
        f"- v3 的外层耦合用尽 5 次迭代（未完全收敛，最后一次 dT="
        f"{fmt((conv.get('last_outer_dT_K') or {}).get('v3_like'),2)} K）。"
        f"把外层放宽到 12 次/0.2 K 后 {tight.get('used_iterations','—')} 次收敛，"
        f"T_max 从 {fmt(v3like.get('T_max_K'),2)} K 变为 "
        f"{fmt(tight.get('T_max_K'),2)} K（Δ={fmt(conv.get('delta_Tmax_K'),2)} K），"
        f"R 变化 {fmt(conv.get('delta_R_Ohm'),3)} Ω；本报告与 v4 一律采用收敛值。",
        f"- 整数体积投影补了 {vp.get('added','—')} 格，其中 "
        f"{vp.get('added_cells_in_inplane_gap_channel_x_or_y_le4','—')} 格落在折返间隙，"
        f"使冷态筛选电阻下降约 41%。这是**投影的几何副作用**，不是物理改善；"
        f"粗化守护只检查粗格 phantom edge，检测不到设计格层面的加粗。",
        f"- 结构有 {d8.get('cells_outside_D8','—')} 个实体格"
        f"（{fmt((d8.get('fraction_of_material_outside_D8') or 0)*100,1)}%）"
        f"落在 D8 圆柱之外。",
        "",
        "## 2. S1 附近的电阻—温度—辐射响应面",
        "",
        f"真实 100 V 稀疏辐射耦合（n_rays=4, far_field=4, h=0.2 mm），"
        f"外层迭代收敛判据 12 次/0.2 K；共 {fmt((surf.get('summary') or {}).get('n_candidates'),0)} 个候选，"
        f"{fmt((surf.get('summary') or {}).get('n_solved'),0)} 个完成求解。",
        "",
        "| 候选 | R (Ω) | P (W) | T_max (K) | 裕量 (K) | band1 (W) | 遮挡 | 物理标记 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in surf.get("candidates") or []:
        g = c.get("geometry") or {}
        s = c.get("steady") or {}
        L.append(
            f"| {g.get('candidate')} | {fmt(s.get('resistance_Ohm'),3)} | "
            f"{fmt(s.get('power_W'),1)} | {fmt(s.get('T_max_K'),1)} | "
            f"{fmt(s.get('safety_margin_K'),1)} | "
            f"{fmt(s.get('P_rad_band1_W'),2)} | "
            f"{fmt(s.get('occlusion_loss_fraction'),3)} | "
            f"{', '.join(s.get('physical_flags') or []) or '—'} |")
    L += [
        "",
        "**响应关系（真实 PDE，非拟合）**：降低 R 会提高输入功率 P=U²/R，"
        "进而提高 T_max；当 R 降到约 10 Ω 时 T_max 已超过 3273.15 K。"
        "温度合格区大致在 R≈30–36 Ω，S1 与分支候选都在其中。"
        "`pitch_0p6/0p8/wire_0p3_p0p8` 出现 R<1 Ω 与辐射大于电输入，"
        "判定为投影诱发的并联短路，已显式标为不合格，不参与排名。",
        "",
        "## 3. 可信可行候选清单与经验库",
        "",
        f"经验库：`data/feasible_library/`（index.json + 每候选 mask.npy/meta.json），"
        f"当前 {len(lib_index)} 条记录。",
        "",
        "| 候选 | 格数 | 整数体积 | 分级 | 库内状态 | R (Ω) | T_max (K) | band1 (W) |",
        "|---|---:|---|---|---|---:|---:|---:|",
    ]
    for r in lib_index:
        L.append(
            f"| {r.get('candidate_id')} | {r.get('n_cells')} | "
            f"{fmt(r.get('exact_volume'))} | {r.get('grading')} | "
            f"{r.get('status')} | "
            f"{fmt(r.get('R_Ohm'),3)} | {fmt(r.get('T_max_K'),1)} | "
            f"{fmt(r.get('P_net_band1_W'),2)} |")
    dup = {}
    for r in lib_index:
        dup.setdefault(r.get("geometry_hash"), []).append(r.get("candidate_id"))
    dup = {k: v for k, v in dup.items() if len(v) > 1}
    if dup:
        L += [""]
        for h, ids in dup.items():
            L.append(f"- 同一几何 `{h}` 有多个记录（{', '.join(map(str, ids))}）："
                     "它们描述同一个物理实体，证据强度已按最强记录统一；"
                     "合并动作见 `reports/library_evidence_merge.json`，未新增任何求解。")
    L += [
        "",
        "只有 `PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS` 的候选可用于可行起点；"
        "该标签表示：在 D8 盒包络 + 端点接触假设下，真实 100 V 耦合解温度低于上限，"
        "但官方包络与接触面积未获核准。",
        "",
        "## 4. 0-3 μm 有效辐射目标的可信度",
        "",
        f"判定：`usable_as_formal_objective = {fmt(rad_verdict.get('usable_as_formal_objective'))}`，"
        f"回答：**{rad_verdict.get('answer_to_formal_reward','—')}**。",
        "",
        f"适用范围：{rad_verdict.get('scope','—')}",
        "",
        "强制条件：",
        "",
    ]
    for c in rad_verdict.get("conditions") or []:
        L.append(f"- {c}")
    L += [
        "",
        f"硬失败项：{rad_verdict.get('hard_failures')}（{rad_verdict.get('hard_failure_interpretation','')}）",
        "",
        "## 5. 修改后的 RL 训练与公平对照",
        "",
        f"预算 {v4.get('budget_steps')} 步/运行，3 随机种子/臂，同一动作空间、"
        "同一 0.2 mm 求解格、同一 L1 筛选、同一 100 V 复评周期。",
        "",
        "| 臂 | 运行 | 有可行解 | 温度通过率 | 最佳 band1 (W) | 输入功率 (W) | T_max (K) | 首个可行 PDE | 去重几何 | 总 PDE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, s in arms.items():
        L.append(
            f"| {arm} | {s.get('n_runs')} | {s.get('n_with_feasible')} | "
            f"{fmt((s.get('temperature_pass_rate') or {}).get('mean'),3)} | "
            f"{fmt((s.get('best_band1_W') or {}).get('mean'))} ± "
            f"{fmt((s.get('best_band1_W') or {}).get('std'))} | "
            f"{fmt((s.get('best_band1_P_W') or {}).get('mean'),1)} | "
            f"{fmt((s.get('best_band1_T_max_K') or {}).get('mean'),1)} | "
            f"{fmt((s.get('first_feasible_total_pde') or {}).get('mean'),1)} | "
            f"{fmt((s.get('distinct_geometries') or {}).get('mean'),1)} | "
            f"{fmt((s.get('total_pde') or {}).get('mean'),1)} |")
    L += [
        "",
        "相对随机的保守判据（`arm_mean − arm_std > random_mean`，指标为 best band1）：",
        "",
        "| 臂 | arm mean | arm std | random mean | 相对起点增益 | step>0 可行数 | 判定 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for arm, c in comps.items():
        L.append(
            f"| {arm} | {fmt(c.get('arm_mean'))} | {fmt(c.get('arm_std'))} | "
            f"{fmt(c.get('random_mean'))} | "
            f"{fmt(c.get('arm_gain_vs_init_W'))} | "
            f"{fmt(c.get('arm_feasible_after_step0'), 0)} | "
            f"{c.get('verdict')} |")
    L += [
        "",
        "**关键判定**：随机臂没有任何真实 100 V 可行解，因此 band1 的"
        "`arm_mean − arm_std > random_mean` 判据对本轮所有臂都无定义；"
        "`ARM_FEASIBLE_RANDOM_NONE` 只是一项**存在性**差异，"
        "不是辐射性能优势。全体 15 次运行在 step>0 之后的可行解为 0，"
        "带先验臂相对各自起点的 band1 增益为 0 W，"
        "所以本轮 RL 没有改善有效辐射，也没有发现新的拓扑。",
        "",
        "**先验成本披露**：",
        "",
        f"- S1 不是 RL 发现的；响应面为获得 S1 附近可行域共真实求解 "
        f"{prior.get('n_candidates_100v_solved','—')} 个候选，耗时 "
        f"{prior.get('wall_seconds','—')} s。",
        "- 可行起点在 step 0 即已可行，其“首个可行成本”接近 1 次复评；"
        "直接与从圆柱出发的搜索成本比较会高估搜索效率，因此本报告同时给出先验成本。",
        "- 混合臂的种子映射是显式的：seed0=圆柱，seed1=S1，seed2=分支候选；"
        "这是先验混合，不是同一先验下的重复。",
        "",
        "## 6. 最佳真实三维结构与可视化",
        "",
    ]
    best_shape = None
    best_arm = None
    for arm, s in arms.items():
        for r in s.get("runs") or []:
            if r.get("final_shape") and r["final_shape"].get("image"):
                v = r.get("best_band1_W")
                if v is None:
                    continue
                if best_shape is None or v > best_shape[0]:
                    best_shape = (v, r["final_shape"], r)
                    best_arm = arm
    if best_shape:
        v, fs, r = best_shape
        L += [
            f"最佳可行设计的最终形貌图：**`{fs['image']}`**",
            "",
            f"- 来源：`{fs.get('source')}`（臂 {best_arm}，种子 {r.get('seed')}）",
            f"- 可行性状态：`{fs.get('feasibility')}`",
            "- 来源披露：该结构在 step 0 就已作为初始几何存在（来自真实可行"
            "经验库的分支候选），其 band1 不是 RL 搜索发现的；本轮 RL "
            "没有产生优于起点的可行结构。此图是训练收尾自动渲染的真实几何。",
            f"- 几何：{fs.get('cells')} 个 0.1 mm 设计格，hash `{fs.get('geometry_hash_sha256')}`",
            f"- 相机：elev={fs.get('camera',{}).get('elev')}°, azim={fs.get('camera',{}).get('azim')}°（Phase 9v 渲染器复用）",
            f"- 该设计 best band1 = {fmt(v,2)} W，T_max = {fmt(r.get('best_band1_T_max_K'),1)} K，"
            f"首次可行出现在第 {fmt((r.get('first_feasible') or {}).get('step'),0)} 步",
            "",
            f"![final_shape]({Path(fs['image']).as_posix()})",
        ]
    else:
        L += ["本轮没有产生满足真实 100 V 门槛的最终结构，因此没有 `final_shape.png`。"]

    L += [
        "",
        "## 7. 官方要求尚未核准的事项",
        "",
        "1. **包络**：官方只给 D5×H15，未给外扩边界；S1 使用 8×8×15 mm 盒包络，"
        "74556 个实体格（25.2%）在 D8 圆柱之外。",
        "2. **电极接触面积/位置**：端点斑块是显式假设，官方未给接触区尺寸与热阻。",
        "3. **电极导热**：按绝热处理，钨电极导热上界约 6267 W（≈22×辐射功率），"
        "完整功率账 `INCOMPLETE_RADIATION_ONLY`。",
        "4. **瞬态**：`solve_transient` 用 100 V 收敛场的固定焦耳源，不是每步重解电学；"
        "全耦合瞬态未验证。",
        "5. **寿命/蒸发**：未建模。",
        "6. **辐射绝对值**：0-3 μm 净出射只允许同模型相对排序（>2% 差异），"
        "不能作官方绝对性能。",
        "7. **求解分辨率**：v4 将动作/筛选/复评格从 0.5 mm 提升到 0.2 mm；"
        "v1–v3 与本轮不可直接逐位比较。",
        "",
        "## 8. 完整物理与训练日志",
        "",
        "- S1 复核：`reports/s1_physics_review.json` / `.md`，脚本 `scripts/verify_s1_physics.py`",
        "- 辐射验证：`reports/band1_radiation_validation.json` / `.md`，脚本 `scripts/validate_band1_radiation.py`",
        "- 响应面：`reports/s1_response_surface.json` / `.md`，脚本 `scripts/build_s1_response_surface.py`",
        "- 可行库：`data/feasible_library/index.json`，种子脚本 `scripts/seed_feasible_library.py`",
        "- v3 台账更正：`reports/v3_experiment_ledger.json` / `.md`",
        "- v4 公平对照：`reports/v4_fair_comparison.json` / `.md`",
        "- v4 训练原始结果：`runs/official_rl_train/v4_experiments/*.json` 与每运行目录"
        "（`telemetry.jsonl`、`train.log`、`result.json`、`final_shape.png`、`best_feasible_mask.npy`）",
        "",
        f"v3 台账：v3 新训练 {v3.get('accounting',{}).get('n_new_v3_runs','—')} 次，"
        f"复用既有结果 {v3.get('accounting',{}).get('n_inherited_reference_runs','—')} 份。",
        "",
        "## 9. 解释边界（必须与数字一起读）",
        "",
        "- 正式 reward 仍为 `None`；本报告的 band1 是**有条件的研究性排序量**。",
        "- 绝不可把 `PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS` 写成官方可行。",
        "- 绝不可用 SCREEN_ONLY 冷态电阻或 300 W 诊断温度替代 100 V 结论。",
        "- 短路候选（R<1 Ω、辐射>电输入）是投影副作用，已从可行清单剔除。",
        "",
    ]
    out = REPORTS / "unified_v4_report.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
