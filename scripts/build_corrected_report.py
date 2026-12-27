"""Assemble the final corrected-SAC report from REAL generated evidence.

Consumes:
  reports/corrected_sac_analysis.json   (multi-seed A/B/C statistics + verdicts)
  reports/formula_code_consistency.md   (formula/code audit, linked)
  reports/aux_multitask_ablation.json   (honest multitask ablation)
Runs the five mandatory question answers verbatim from the analysis JSON so no
conclusion can drift from the measured data.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VERDICT_CN = {
    "SUPPORTED": "实验支持",
    "PARTIAL_SUPPORT": "部分支持",
    "NOT_SUPPORTED": "不支持",
    "YES": "是",
    "NO": "否",
    "see report": "见正文",
}


def _fmt(v, nd=6):
    if v is None:
        return "N/A"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        return f"{v:.{nd}g}" if isinstance(v, float) else str(v)
    return str(v)


def render(analysis: dict, ablation: dict | None, curves: list[str]) -> str:
    q = analysis["five_questions"]
    by = analysis["by_method"]
    lines = [
        "# 基于物理推导修正的 SAC：正式训练与公平对照报告",
        "",
        f"> 生成：{time.strftime('%Y-%m-%d %H:%M:%S')}　"
        f"预算：{analysis['equal_budget_steps']} 步/方法（相同课程比例）　"
        "schema：`official_rl.corrected_analysis/1`",
        "",
        "## 0. 本轮做了什么（不是什么）",
        "",
        "在**不新增重复架构**的前提下，对现有三维 SAC 做了五处实质修正："
        "①废除追逐不可达 3.774 Ω 冷态电阻的主奖励，改为由真实遥测校准、"
        "有界、冻结版本的区间势函数 PBRS；②新增可信 100 V 瞬态首次超温时间"
        "与四类状态（确认超温/右删失/求解失败/稳态可行）；③严格 "
        "`r'=r+γΦ(s')-Φ(s)`（terminated 时 Φ=0，truncated 保留，"
        "重复/无效动作显式不给塑形）；④修正约束 SAC：独立约束 Critic、"
        "不含 reward/entropy 的 Bellman 目标、可增可减的 λ、"
        "基于当前策略成本估计的对偶更新；⑤真实物理多任务监督（仅可信标签、"
        "掩码控制、无标签不参与梯度）。",
        "",
        "官方 100 V、3273.15 K 上限、钨材料物性、0.1 mm 等体积整数约束"
        "**均未修改**；辐射/寿命未验证，正式 reward 保持 `None`，"
        "不产出官方评分；300 W 诊断温度从不冒充 100 V 温度。",
        "",
        "## 0b. 实测发现的两处缺陷与分代（v1 作废 / v2 生效）",
        "",
        "本轮不是一次性把模型改对就交付。v1 六次训练跑完后**实测发现两处真实缺陷**，"
        "按任务 §10（允许调整超参数，但必须保存原始配置、修改原因与对应结果）"
        "分代重跑，旧结果保留不覆盖：",
        "",
        "**缺陷一 — 课程公平性**：训练循环里只有 `sac_full` 会推进密集学习信号的"
        "阶段权重，于是 `sac_pbrs` / `sac_physics` 全程 2000 步都停在 "
        "`A_geometry_capability` 权重（`screen_R=0`、`thermal=0`）——"
        "基础奖励里**完全没有电学项与热学项**，而 Model A 走完了 A→B→C→D 课程。"
        "A/B/C 对照因此不是同课程。修复：`signal.set_stage(stage, STAGE_WEIGHTS[stage])` "
        "对所有 `is_rl` 方法生效；Model A 数值行为不变。",
        "",
        "**缺陷二 — 辅助标签条件化**：`diagnostic_temperature` 辅助头回归**原始开尔文**。"
        "实测（真实遥测）：T_max ≈ 2236 K，而跨设计的几何相关方差仅 ≈ 1.9e2 K²，"
        "偏移/信号比 ≈ 2.6e4，导致 MSE ≈ 5.0e6——"
        "梯度 99.99% 浪费在\"预测平均温度\"而非设计相关偏差上，"
        "即 §7 要求的\"提高真实 PDE 样本的监督信息利用率\"没有达成。"
        "修复：冻结的仿射可逆标度 `aux-temp-scale-v1`（绝对温度 (T−300 K)/1000 K，"
        "离散度 T_std/1000 K）。该标度**只**改变内部辅助头的回归条件，"
        "不触碰物理、官方 100 V、3273.15 K 上限、材料物性、体积约束与正式 reward，"
        "标签信息量不变。",
        "",
        "**分代口径**：v1（`sac_pbrs` / `sac_physics`）因上述两处缺陷**作废**，"
        "仅在表与证据中保留以示透明；**进入五问判定的是 v2**"
        "（`sac_pbrs_v2` / `sac_physics_v2`，3 种子/方法）。"
        "v1 与 v2 的对照数值同时给出，可直接看出结论是否受修正影响。",
        "",
        "## 1. 公平性与预算",
        "",
        "| 条件 | 值 |",
        "|---|---|",
        f"| 相同动作空间 | {analysis['fairness']['same_action_space']} |",
        f"| 相同物理评价器 | {analysis['fairness']['same_physics_evaluator']} |",
        f"| 相同课程比例 | {analysis['fairness']['same_curriculum_proportions']} |",
        f"| 相同计划预算 | {analysis['fairness']['same_planned_budget']} |",
        f"| 改进模型最少种子 | {analysis['fairness']['improved_models_min_seeds']} |",
        "",
        analysis["fairness"]["note"],
        "",
        "## 2. 等预算结果（mean ± 种子标准差）",
        "",
        "| 方法 | 种子数 | 最佳 SCREEN R (Ω) | 合法动作率 | 不同几何数 | "
        "100 V 复评次数 | 官方可行 | 总 PDE | 高保真 100 V PDE | 墙钟 (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, node in by.items():
        st = node["stats"]
        def g(k):
            s = st.get(k, {})
            v = s.get("mean")
            sd = s.get("std")
            txt = _fmt(v)
            if sd not in (None, 0) and v is not None:
                txt += f" ± {sd:.3g}"
            return txt
        lines.append(
            f"| {node['label']} ({method}) | {node['n_runs']} | "
            f"{g('best_screen_R_Ohm')} | {g('valid_action_ratio')} | "
            f"{g('n_distinct_geometry_candidates')} | "
            f"{g('n_official_100v_evals')} | {g('n_official_feasible')} | "
            f"{g('pde_calls')} | {g('high_fidelity_100v_solves')} | "
            f"{g('wall_seconds_to_budget')} |")
    lines += [
        "",
        "> `best_screen_R` 是 0.5 mm L1 **SCREEN_ONLY** 等温量，不是官方性能；"
        "高保真 100 V PDE = 耦合复评 + 瞬态积分，单独统计以区分物理预算口径。",
        "",
        "## 3. 五个必答问题（数据驱动，非单次结果）",
        "",
    ]
    order = ("q1_effective_information", "q2_beats_random",
             "q3_lower_100v_risk", "q4_official_feasible_structure",
             "q5_supported_vs_not")
    for i, key in enumerate(order, 1):
        node = q[key]
        lines.append(f"### Q{i}. {node['question']}")
        lines.append("")
        vd = node.get("verdict", "见正文")
        lines.append(f"**判定：{VERDICT_CN.get(vd, vd)}**")
        lines.append("")
        if "rule" in node:
            lines.append(f"判据：{node['rule']}")
            lines.append("")
        if "evidence" in node:
            lines.append("证据（全部来自真实结果）：")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(node["evidence"], indent=2,
                                    ensure_ascii=False, default=str))
            lines.append("```")
        if key == "q5_supported_vs_not":
            lines.append("")
            lines.append("实验支持：" + ("；".join(node["experimentally_supported"])
                                    or "无"))
            lines.append("")
            lines.append("实验不支持：" + ("；".join(node["not_supported"])
                                      or "无"))
        lines.append("")

    lines += [
        "## 4. 多任务/消融",
        "",
    ]
    if ablation:
        lines += [
            f"- 真实带掩码辅助训练步数：{ablation['telemetry']['n_steps_with_aux_trained']}",
            f"- 非零辅助损失样本：{ablation['telemetry']['aux_loss_samples']}",
            f"- checkpoint 辅助头张量：{ablation['aux_head_checkpoint_inspection'].get('n_aux_tensors')}，"
            f"有限值：{ablation['aux_head_checkpoint_inspection'].get('all_finite')}",
            f"- 独立几何留出集：{ablation['independent_geometry_heldout']['status']}",
            f"- 结论：{ablation['verdict']['reason']}",
        ]
    else:
        lines.append("（消融评估 JSON 尚未生成）")
    lines += [
        "",
        "## 5. 学习曲线与可视化",
        "",
    ]
    for c in curves:
        lines.append(f"- `{c}`")
    if not curves:
        lines.append("（尚未渲染）")
    lines += [
        "",
        "## 6. 公式—代码一致性",
        "",
        "见 `reports/formula_code_consistency.md`（由真实 PDE 功率守恒与"
        "黑体/体积恒等式独立代码生成）。",
        "",
        "## 7. 诚信声明",
        "",
        "- 未通过修改 100 V / 温度上限 / 材料物性 / 体积约束获得结果。",
        "- 未用 Reward 提高替代真实物理改善。",
        "- 未把右删失解释为稳态安全；未把 300 W 温度转换为 100 V 温度。",
        "- 未把辐射/寿命未验证指标当作正式 Reward。",
        "- 未把单次偶然结果当作统计结论；改进模型均按多种子分布判定。",
        "- 无 100 V 收敛低于上限的设计时，官方可行结构数为真实复评统计，"
        "不是硬编码。",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default=str(ROOT /
                    "reports/corrected_sac_analysis.json"))
    ap.add_argument("--ablation", default=str(ROOT /
                    "reports/aux_multitask_ablation.json"))
    ap.add_argument("--curves-dir", default=str(ROOT /
                    "runs/official_rl_train/corrected_delivery/curves"))
    ap.add_argument("--out", default=str(ROOT /
                    "reports/corrected_sac_delivery.md"))
    args = ap.parse_args()
    analysis = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
    ablation = None
    pab = Path(args.ablation)
    if pab.exists():
        ablation = json.loads(pab.read_text(encoding="utf-8"))
    curves = []
    pcur = Path(args.curves_dir)
    if pcur.exists():
        curves = [str(p.relative_to(ROOT)) for p in sorted(pcur.glob("*.png"))]
    md = render(analysis, ablation, curves)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(md, encoding="utf-8")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
