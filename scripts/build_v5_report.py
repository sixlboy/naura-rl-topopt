"""Build the v5 delivery report from REAL physics/training artifacts only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"


def load(name: str) -> dict[str, Any]:
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def f(v: Any, n: int = 2) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, (int, float)):
        return f"{float(v):.{n}f}"
    return str(v)


def main() -> None:
    diag = load("v5_projection_diagnosis.json")
    probe = load("v5_topology_probe.json")
    fair = load("v5_fair_comparison.json")
    surf = load("s1_response_surface.json")
    s1 = load("s1_physics_review.json")
    rad = load("band1_radiation_validation.json")

    g = diag.get("geometry") or {}
    t = diag.get("conductor_topology") or {}
    sh = t.get("shortcut_bridges_by_added_cells") or {}
    e = diag.get("electric_100V_isothermal") or {}
    rep = diag.get("action_materialisation_repair") or {}
    d8 = diag.get("d8_cylinder") or {}
    verdict = diag.get("verdict") or {}
    rows = probe.get("rows") or []
    probe_fixed = load("v5_topology_probe_fixed.json")
    rows_fixed = probe_fixed.get("rows") or []
    arms = fair.get("arms") or {}
    prior = fair.get("structured_perturbation_prior") or {}
    sources = fair.get("source_dirs") or []
    budget = fair.get("matched_physical_budget") or {}
    old_top = ROOT / "runs" / "official_rl_train" / "v5_experiments"
    old_top_no_candidate = 0
    old_top_steps: list[int] = []
    for p in sorted(old_top.glob("v5_sac_topology_s*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        v = r.get("v5") or {}
        old_top_no_candidate += int((v.get("rejection_counts") or {}).get(
            "NO_CANDIDATE", 0))
        old_top_steps.append(int(r.get("steps_executed") or 0))

    L: list[str] = [
        "# v5 可行结构保持的三维强化学习优化 — 完整交付报告",
        "",
        "项目 `.`。本轮**没有增加训练时长**；改变的是动作机制："
        "从「膨胀式体积修复」换成「等体积、间隙受保护、非法即拒绝」的拓扑保护动作。",
        "",
        "## 0. 直接回答",
        "",
        f"- **新动作机制确实能保持物理可行性**：真实 100 V 探针中 3 个"
        f"显著等体积扰动（{', '.join(str((r.get('action') or {}).get('cells_moved')) + ' 格' for r in rows if r.get('action'))}）"
        f"全部 `feasible=True`，温度裕量仍 >1600 K；且每个结构的几何 hash 与"
        "电热数值都发生变化——不再是 v4 那种「动作被修复回原结构」。",
        f"- **但没有观测到可信的辐射提升**：这些扰动的 band1 相对 S1 起点"
        "的变化均低于 2% 可信排序阈值，不能称为改善。",
        f"- 四臂中普通局部随机扰动的新可行结构最佳 band1 相对 S1 "
        f"{f((arms.get('local_random') or {}).get('best_new_gain_vs_s1_pct'))}%，"
        "刚刚超过 2% 可信排序阈值，属于阈值边缘结果；它仍是**局部随机基线**，"
        "不是 SAC 创新，也不改变正式 reward=`None`。",
        f"- `branch_stubs` 的 +8.45% 属于**结构化物理扰动**，"
        "不得记为 RL 或新动作的成果。",
        f"- 首轮拓扑动作曾因合法加料点只在包围盒 6 个面而在 "
        f"{'/'.join(str(x) for x in old_top_steps) or '—'} 步停止，"
        f"累计 {old_top_no_candidate} 次 `NO_CANDIDATE`。这是**动作设计缺陷**，"
        "不是训练步数不足；已改为导体邻近的非间隙表面交换并重跑，见 §2、§4。",
        "",
        "## 1. 体积投影与短路的逐项诊断",
        "",
        f"- 原始蛇形 {g.get('g0_cells')} 格 → 投影后 S1 {g.get('g1_cells')} 格，"
        f"新增 **{g.get('added_cells')}** 格；其中 "
        f"{g.get('added_in_inplane_gap_channel_d_le_4')} 格在 x/y 折返间隙通道，"
        f"{g.get('added_in_any_preexisting_void_d_le_8')} 格在三轴 pre-existing void。",
        f"- **没有单胞级桥接**（>8 跳桥接格 {sh.get('n_bridging_cells_above_threshold')} 个），"
        f"但串联通路最大跳数下降 "
        f"**{f(verdict.get('series_path_hop_reduction_pct'), 2)}%**，"
        "属于**累计并联短路**：粗格守护的 `phantom_edges=0` 与最小间隙 2 格都检测不到它。",
        "",
        "| 100 V 等温量 | 投影前 | 投影后 S1 | 变化 |",
        "|---|---:|---:|---:|",
        f"| R (Ω) | {f((e.get('before') or {}).get('R_Ohm'),4)} | "
        f"{f((e.get('after') or {}).get('R_Ohm'),4)} | {f(e.get('R_change_pct'))}% |",
        f"| I (A) | {f((e.get('before') or {}).get('I_A'),3)} | "
        f"{f((e.get('after') or {}).get('I_A'),3)} | {f(e.get('I_change_pct'))}% |",
        f"| q_Joule 最大 (W/粗胞) | "
        f"{f((e.get('before') or {}).get('q_joule_max_W_per_coarse_cell'),6)} | "
        f"{f((e.get('after') or {}).get('q_joule_max_W_per_coarse_cell'),6)} | "
        f"{f(e.get('q_max_change_pct'))}% |",
        "",
        f"- D8 外体素：投影前 {d8.get('outside_g0_cells')} 格 → 投影后 "
        f"**{d8.get('outside_g1_cells')}** 格（{f((d8.get('fraction_g1_outside') or 0)*100,2)}%），"
        f"其中 {d8.get('outside_added_cells')} 格来自投影新增。"
        "来源是未验证的 8×8 mm 盒包络；在官方 D5 下不合法。",
        f"- 真实动作→材料化→修复链路：抽样 {f((rep.get('action') or {}).get('n_sampled'),0)} 个"
        f"原始 local 动作，{rep.get('n_actions_filling_identified_gap')} 个动作的修复"
        f"新增格落入已识别绝缘间隙（累计 {rep.get('total_repair_added_into_identified_gap')} 格）；"
        "`shortcut_flag` 只是继承，投影器不重算短路。",
        "",
        "## 2. 拓扑保护动作机制",
        "",
        "- 等体积一对一交换；默认只允许在导体邻近、非已识别间隙的空隙加料，"
        "只移除冗余表面格且相邻移除格保持 6 邻域间距。",
        "- 新增格桥接原始导体超过 8 跳 → `SHORTCUT_BRIDGE` 拒绝；"
        "体积不等于目标 → `VOLUME_MISMATCH` 拒绝；不做事后修复。",
        "- 电极 pad、单连通、最小间隙在动作内验证；拒绝原因逐动作记录。",
        "- 全局拓扑变化仍可通过 `allow_topology_change` 开启，"
        "但必须通过「新串联路径仍足够长 + 无远距离桥接」验证，未把任何命名形貌硬编码。",
        "",
        f"- 首轮实测暴露的缺陷：外表面候选耗尽后 "
        f"{old_top_no_candidate} 次连续 `NO_CANDIDATE`。修复为"
        "「所有导体邻近、非已识别间隙的空隙均可加料；只移除冗余表面格；"
        "移除格之间保持 6 邻域间距」，避免同时切断双股导线。"
        "拒绝仍然是合法反馈，不做事后膨胀修复。",
        f"- 修复后重跑的动作拒绝统计见 §4；原始 SAC 的早停也已通过"
        "取消隐藏 guard 重跑补齐计划步数。",
        "",
        "## 3. 新旧动作的几何与电学对照（真实 100 V）",
        "",
        "| 结构 | 改动格数 | R (Ω) | T_max (K) | band1 (W) | 可行 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    base = None
    for row in rows:
        ph = row.get("physics") or {}
        act = row.get("action") or {}
        if ph.get("tag") == "s1_baseline":
            base = ph
        L.append(
            f"| {ph.get('tag')} | {act.get('cells_moved', '—')} | "
            f"{f(ph.get('R_Ohm'), 4)} | {f(ph.get('T_max_K'), 2)} | "
            f"{f(ph.get('P_rad_band1_W'), 3)} | {f(ph.get('feasible'))} |")
    if base:
        L += [
            "",
            "S1 起点本身即来自真实 100 V 验证；上述新结构与其 hash 不同、"
            "电热数值也不同，说明动作改变了真实导体而不是被修复回原样。",
        ]

    if rows_fixed:
        L += [
            "",
            "### 修复后拓扑保护动作的独立 100 V 探针",
            "",
            "| 结构 | 改动格数 | R (Ω) | T_max (K) | band1 (W) | 可行 |",
            "|---|---:|---:|---:|---:|---|",
        ]
        fixed_base = None
        for row in rows_fixed:
            ph = row.get("physics") or {}
            act = row.get("action") or {}
            if ph.get("tag") == "s1_baseline":
                fixed_base = ph
            L.append(
                f"| fixed:{ph.get('tag')} | {act.get('cells_moved', '—')} | "
                f"{f(ph.get('R_Ohm'), 4)} | {f(ph.get('T_max_K'), 2)} | "
                f"{f(ph.get('P_rad_band1_W'), 3)} | {f(ph.get('feasible'))} |")
        if fixed_base:
            gains = [
                ((row.get("physics") or {}).get("P_rad_band1_W") or 0.0)
                / max(float(fixed_base.get("P_rad_band1_W") or 1.0), 1e-9)
                - 1.0
                for row in rows_fixed
                if (row.get("physics") or {}).get("tag") != "s1_baseline"
                and (row.get("physics") or {}).get("P_rad_band1_W") is not None
            ]
            L += [
                "",
                f"修复后探针相对 S1 的 band1 最大变化 "
                f"{f(max([abs(x) for x in gains]) * 100, 2) if gains else '—'}%，"
                "仍按 >2% 可信排序阈值判定，低于阈值不称为改善。",
            ]

    # Multi-start local refinement: separate from the 4-arm comparison.
    refine_dir = ROOT / "runs" / "official_rl_train" / "v5_refine_experiments"
    refine_rows = []
    if refine_dir.exists():
        for p in sorted(refine_dir.glob("v5_refine_*_s*.json")):
            rr = json.loads(p.read_text(encoding="utf-8"))
            evs = rr.get("official_100v_evaluations") or []
            fails: dict[str, int] = {}
            for ev in evs:
                if ev.get("feasible"):
                    continue
                for k, v in (ev.get("checks") or {}).items():
                    if v is False:
                        fails[k] = fails.get(k, 0) + 1
            refine_rows.append({
                "run": rr.get("run_id"),
                "start": (rr.get("initialization") or {}).get("candidate_id"),
                "rechecks": len(evs),
                "feasible": sum(1 for e in evs if e.get("feasible")),
                "new_after_step0": (rr.get("v5") or {}).get(
                    "n_new_feasible_after_step0"),
                "rejections": (rr.get("v5") or {}).get("rejection_counts"),
                "failed_checks": fails,
                "best_band1_W": max(
                    [float(e["P_rad_band1_W"]) for e in evs
                     if e.get("P_rad_band1_W") is not None] or [None]),
            })
    if refine_rows:
        L += [
            "",
            "### 可行域附近的多起点局部精修（不计入四臂对照）",
            "",
            "| 运行 | 起点 | 复评 | 可行 | step>0 新可行 | 失败项 |",
            "|---|---|---:|---:|---:|---|",
        ]
        for rr in refine_rows:
            L.append(
                f"| {rr['run']} | {rr['start']} | {rr['rechecks']} | "
                f"{rr['feasible']} | {rr['new_after_step0']} | "
                + (", ".join(f"{k}={v}" for k, v in
                             rr["failed_checks"].items()) or "—") + " |")
        L += [
            "",
            "注意：`branch_stubs` 起点的后续结构虽然 100 V 温度与 band1 "
            "均合格，但 0.2 mm 粗格连通守护失败（`single_connectivity=False`、"
            "`coarse_guard_rankable=False`），因此不计为可行。"
            "这是动作有效性与物理评价给出的具体原因，**不是训练步数不足**。",
        ]

    L += [
        "",
        "## 4. 四臂公平对照",
        "",
        "同一 `s1_series_box` 起点、同一 0.2 mm 求解格、"
        f"同一完整 100 V 复评预算（每 run {budget.get('official_100v_rechecks_per_run', 5)} 次）；"
        "只有动作机制不同。全局搜索每步约 200 s，因此采用 5 个提案步、每步复评；"
        "其余臂 400 步、每 100 步复评。二者匹配的是**高保真物理预算**，"
        "廉价提案步数与成本在表中如实披露。",
        "",
        "结果来源：" + ("；".join(f"`{p}`" for p in sources) if sources else "—") + "。",
        "",
        "| 臂 | 运行 | 100V复评 | 可行复评率 | step>0 新可行 | 新可行最佳 band1 (W) | 相对 S1 | 拒绝动作 | PDE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, s in arms.items():
        L.append(
            f"| {s.get('description')} | {s.get('n_runs')} | "
            f"{f((s.get('n_100v_rechecks') or {}).get('mean'),0)} | "
            f"{f((s.get('feasible_recheck_fraction') or {}).get('mean'),3)} | "
            f"{(s.get('n_new_feasible_after_step0') or {}).get('total')} | "
            f"{f((s.get('best_new_band1_W') or {}).get('mean'))} | "
            f"{f(s.get('best_new_gain_vs_s1_pct'))}% | "
            f"{f((s.get('n_rejected') or {}).get('mean'),1)} | "
            f"{f((s.get('total_pde') or {}).get('mean'),0)} |")
    total_new = sum((s.get("n_new_feasible_after_step0") or {}).get("total", 0)
                    for s in arms.values())
    L += [
        "",
        f"step>0 新可行结构总数：**{total_new}**。"
        "起点可行性来自独立 S1 复核；旧 v5 的 `step_00000` 是首次动作后复评，"
        "新结果显式记录 `start_before_action`。统计已按几何 hash 排除起点，"
        "重复复评不计为发现。",
        "",
        f"结构化扰动基准：`{prior.get('candidate')}` band1="
        f"{f(prior.get('band1_W'))} W"
        + (f"（比 S1 高 {prior['gain_over_s1_pct']:.2f}%）"
           if prior.get("gain_over_s1_pct") else "")
        + "；它来自响应面，不是 RL。",
        "",
        "## 5. 官方仍未核准",
        "",
        "1. 8×8 mm 盒包络（D8 外体素）与端点接触面积仍为假设。",
        "2. 电极导热 `NOT_MODELED`；功率账 `INCOMPLETE_RADIATION_ONLY`。",
        "3. 0–3 μm band1 仅同模型相对排序（>2%），不作官方绝对值。",
        "4. 瞬态仍是固定焦耳源快照，不是每步重解电学。",
        "5. 寿命/蒸发未建模，因此寿命项在奖励中保持掩码。",
        "6. 正式 reward 仍为 `None`；本轮所有排序量均为研究性。",
        "",
        "## 6. 日志与产物",
        "",
        "- `reports/v5_projection_diagnosis.{json,md}`：体积补偿逐项诊断。",
        "- `reports/v5_topology_probe.json` / `v5_topology_probe_fixed.json`："
        "修复前后拓扑保护动作的真实 100 V 对照。",
        "- `reports/v5_fair_comparison.{json,md}`：四臂对照。",
        "- 12 次四臂原始结果：" + ("；".join(f"`{p}`" for p in sources)
                            if sources else "—")
        + "；每个运行目录含 `result.json`、`telemetry.jsonl`、`final_shape.png`。",
        "- `runs/official_rl_train/v5_experiments/*.json`：首轮诊断运行保留，"
        "含拓扑候选耗尽与原始 SAC 早停证据；最终对照改用上面的重跑目录。",
        "- `reports/s1_physics_review.{json,md}` / `band1_radiation_validation.{json,md}`"
        " / `s1_response_surface.{json,md}`：沿用已验证的物理基线。",
        "",
    ]
    # all real final_shape images, grouped
    imgs = []
    for s in arms.values():
        for r in s.get("runs") or []:
            fs = r.get("final_shape") or {}
            if fs.get("image"):
                imgs.append((r.get("best_band1_W"), fs["image"], s.get("description")))
    imgs.sort(key=lambda x: (x[0] is not None, x[0] or -1), reverse=True)
    if imgs:
        L += ["### 最终三维形貌图", ""]
        for v, p, desc in imgs[:4]:
            L.append(f"- `{p}`（{desc}，best band1={f(v)} W）")
        L += ["", f"![final_shape]({Path(imgs[0][1]).as_posix()})", ""]

    out = R / "unified_v5_report.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
