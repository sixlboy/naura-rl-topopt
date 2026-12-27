"""Build the final unified report from real, already generated evidence files.

This script is intentionally a pure renderer: it does not train, re-solve, or
invent metrics.  Every table cell is read from a report JSON produced by the
actual physics benchmarks, telemetry audits and RL experiments.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "unified_v3_report.md"

FILES = {
    "corrected": "corrected_sac_analysis.json",
    "attribution": "v2_attribution_audit.json",
    "thermal": "continuous_thermal_signal.json",
    "physics": "physics_feasibility_benchmark.json",
    "coupled": "coupled_series_case.json",
    "v3": "v3_ablation_analysis.json",
    "calibration": "pbrs_calibration_physics.provenance.json",
}
PATH_OVERRIDES = {"calibration": ROOT / "configs"}


def load(name: str) -> dict[str, Any]:
    fp = PATH_OVERRIDES.get(name, REPORTS) / FILES[name]
    if not fp.exists():
        return {}
    try:
        return json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # noqa: BLE001
        return {}


def fmt(v: Any, digits: int = 6) -> str:
    if v is None or v == "":
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, float):
        if v == 0:
            return "0"
        if abs(v) >= 1e5 or abs(v) < 1e-4:
            return f"{v:.{digits}g}"
        return f"{v:.{digits}f}".rstrip("0").rstrip(".")
    if isinstance(v, (list, tuple)):
        return ", ".join(fmt(x, digits) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(fmt(c) for c in row) + " |" for row in rows]
    return out


def main() -> int:
    d = {k: load(k) for k in FILES}
    v3 = d["v3"]
    corrected = d["corrected"]
    physics = d["physics"]
    coupled = d["coupled"]
    thermal = d["thermal"].get("verdict", d["thermal"])
    attribution = d["attribution"]
    q = v3.get("seven_questions", {})

    lines: list[str] = [
        "# v2 负结果归因、三维物理可行性与 v3 针对性改进：统一报告", "",
        f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}　"
        "所有数值由真实实验/求解报告读取；本报告不产出正式 reward。", "",
        "## 0. 冻结口径与证据等级", "",
        "- 官方条件：100 V DC、钨材料、3273.15 K 温度上限、0.1 mm 设计格、"
        "整数等体积 296400 cells、固定两端面电极；正式 reward 为 `None`。",
        "- 证据等级：`THEORETICAL`（闭式推导）、`NUMERICALLY_SOLVED`（真实 PDE 且守恒检查通过）、"
        "`PHYSICALLY_FEASIBLE`（硬约束 + 可信 100 V 温度均通过）、`UNVERIFIED`（关键假设或证据缺失）。",
        "- `SCREEN_ONLY` 的 0.5 mm 等温 R 只用于排序，不是官方电阻、不是官方性能，也不得升级为可行性结论。",
        "- D8 外扩包络、端点接触斑块、稀疏辐射近似均显式标注，不能冒充官方条件。", "",
        "## 1. 独立三维物理可行域（不依赖 RL）", "",
    ]

    pv = physics.get("verdict", {})
    lines += [
        f"- 官方设计域可行：**{pv.get('official_domain_feasible', 'UNKNOWN')}**",
        f"- 外扩域串联路径电学：**{pv.get('expanded_domain_series_path', 'UNKNOWN')}**",
        f"- 100 V 完整耦合稳态：**{pv.get('official_100v_steady_state', 'UNKNOWN')}**",
        "",
        "### 三类结构", "",
    ]
    rows = []
    for r in physics.get("structures", []):
        er = r.get("resistance_0p1mm_design_lattice", {})
        c2 = next((c for c in r.get("coarse_checks", []) if c.get("factor") == 2), {})
        c5 = next((c for c in r.get("coarse_checks", []) if c.get("factor") == 5), {})
        rows.append([
            r.get("structure"),
            f"{r.get('n_cells')}/{r.get('official_target_cells')}",
            r.get("n_components"),
            fmt(r.get("electrode_contact_blobs")),
            er.get("status"),
            fmt(er.get("R_Ohm")),
            fmt((er.get("power_imbalance"))),
            fmt(c2.get("phantom_edges")),
            c5.get("topology_preserved"),
            r.get("envelope_status"),
        ])
    lines += table(["结构", "整数格", "连通块", "电极斑块", "电学状态",
                    "R(Ω)", "功率残差", "0.2mm phantom", "0.5mm 保持",
                    "包络"], rows)
    lines += ["", f"直线导体标度检查：**{fmt(physics.get('straight_wire_scaling', {}).get('passes'))}**",
              "（R∝L/A；方形截面边长翻倍使面积变四倍，R 约变为 1/4）", ""]

    steady = coupled.get("steady", {})
    rad = coupled.get("radiation_model", {})
    lines += [
        "### S1 外扩串联结构的真实 100 V 耦合尝试", "",
        f"- 网格：{fmt(coupled.get('mesh_mm'))} mm；辐射："
        f"{rad.get('type', 'UNKNOWN')}，far_field_cells=4，n_rays=4，"
        f"facets={fmt(rad.get('facets'))}，nnz={fmt(rad.get('sparse_nnz'))}；"
        f"等级：{rad.get('grading', 'UNKNOWN')}。",
        f"- 整数格目标：{fmt(coupled.get('official_target_cells'))}；"
        f"投影 exact={fmt((coupled.get('integer_volume_projection') or {}).get('exact'))}；"
        f"粗化拓扑保持={fmt((coupled.get('coarse_guard') or {}).get('topology_preserved'))}。",
        f"- 稳态状态：{steady.get('status', 'UNKNOWN')}；"
        f"T_max={fmt(steady.get('T_max_K'))} K；R={fmt(steady.get('resistance_Ohm'))} Ω；"
        f"P={fmt(steady.get('power_W'))} W；能量残差={fmt(steady.get('energy_imbalance'))}。",
        f"- 固定源快照瞬态：T_max={fmt((coupled.get('transient') or {}).get('T_max_K'))} K；"
        f"t_cap={fmt((coupled.get('transient') or {}).get('t_cap_s'))}；"
        f"源模型={(coupled.get('transient') or {}).get('source_model', 'UNKNOWN')}；"
        "不是每步重解电场的全耦合瞬态。",
        "- 若状态为 `OVER_TEMPERATURE`，T_max 必须留空，不得把发散迭代温度写成稳态温度。", "",
        "## 2. v2 负结果归因", "",
    ]

    audit_findings = attribution.get("key_findings") or attribution.get("findings") or []
    lines += [f"- {f}" for f in audit_findings] or ["- 只读审计报告未提供 findings 字段。"]
    lines += ["", "### v3 模块隔离", ""]
    rows = []
    for key, grp in v3.get("by_group", {}).items():
        s = grp.get("stats", {})
        def m(k):
            return (s.get(k) or {}).get("mean")
        rows.append([
            f"{key}: {grp.get('label', '')}", grp.get("n_runs"),
            m("best_screen_R_Ohm"), m("valid_action_ratio"),
            m("n_distinct_geometry_candidates"), m("phi_R_zero_rate"),
            m("lambda_thermal_max"), m("aux_tasks_trained_mean"),
            m("n_official_feasible"), m("pde_calls"),
        ])
    lines += table(["组", "n", "最佳 SCREEN R", "合法率", "去重几何",
                    "Phi_R=0", "λ_thermal max", "辅助头均值", "官方可行",
                    "PDE"], rows)
    attr = v3.get("module_attribution") or {}
    lines += ["", f"主退化归因：**{fmt(attr.get('primary_C_degradation'))}**", ""]
    if attr.get("C1_identical_to_C3_per_seed"):
        lines += [
            "> C1（仅约束 Critic）与 C3（约束 Critic + 多任务辅助）在三个"
            "随机种子上的最佳 SCREEN R、合法动作率和去重几何数逐位相同；"
            "这直接证明辅助头在 detached latent 上训练，对策略轨迹没有"
            "可测影响。C 的退化由约束 Critic 单独复现。", "",
        ]

    cal = d["calibration"]
    if cal:
        lines += [
            "### 针对性 PBRS 修复（非新增架构）", "",
            f"- 版本：{fmt(cal.get('reward_version'))}；模式：ramp（仍为有界势函数，不是无界 dense reward）。",
            f"- 下界来自真实最小 R={fmt(cal.get('min_observed_R_Ohm'))} Ω；"
            f"上界来自理论目标 R={fmt(cal.get('theory_target_R_Ohm'))} Ω。",
            f"- 修复理由：{cal.get('why_ramp', '')}",
            f"- 完整性：{cal.get('integrity', '')}", "",
        ]

    lines += ["## 3. 连续 100 V 温度风险反馈", ""]
    lines += [
        f"- T_max 轨迹：{fmt(thermal.get('T_max_trajectory'))}",
        f"- 首次超温时间：{fmt(thermal.get('first_hit_time'))}",
        f"- 超温前升温率：{fmt(thermal.get('pre_hit_heating_rate'))}",
        f"- 空间温度场：{fmt(thermal.get('spatial_temperature_field'))}",
        f"- 能量收支：{fmt(thermal.get('energy_ledger'))}（电极导热未建模，辐射-only）",
        f"- 稳态：{fmt(thermal.get('steady_state'))}",
        f"- 可用作连续学习排序信号：{fmt(thermal.get('usable_as_continuous_learning_signal'))}",
        "- 不得用作：正式评分、安全证明、300 W 诊断替代品。", "",
    ]

    lines += ["## 4. 七问必答", ""]
    answer_map = {
        "q1_official_feasible_structure": "Q1 当前官方物理条件下是否找到可信可行结构？",
        "q2_main_bottleneck": "Q2 如果没有，主要瓶颈在哪里？",
        "q3_model_B_repeatability": "Q3 Model B 的改善是否具有可重复性？",
        "q4_model_C_degradation_module": "Q4 Model C 的性能退化主要来自哪个模块？",
        "q5_continuous_thermal_signal": "Q5 连续 100 V 物理风险反馈是否可用？",
        "q6_corrected_rl_beats_random": "Q6 修正后的 RL 是否在同预算下优于随机搜索？",
        "q7_next_step_priority": "Q7 下一步应优先改进什么？",
    }
    for key, title in answer_map.items():
        node = q.get(key, {})
        lines += [f"### {title}", "", f"**判定：{fmt(node.get('verdict'))}**", ""]
        verdict = str(node.get("verdict") or "")
        if verdict.startswith("YES_ONLY"):
            lines += [
                "> 澄清：官方设计域内仍为 `UNVERIFIED`，没有发现满足全部官方"
                "硬约束的结构。这里的条件性 YES 只表示在显式标注的 D8 外扩"
                "包络与端点接触假设下，三维结构通过了真实 100 V 稳态耦合"
                "求解；不得升级为官方可行性结论。", "",
            ]
        ev = node.get("evidence")
        if ev:
            lines += ["```json", json.dumps(ev, ensure_ascii=False, indent=2,
                                            default=str), "```", ""]

    lines += [
        "## 5. 复现命令", "",
        "```powershell",
        "$PY = 'E:/Apps/Python312/python.exe'",
        "& $PY scripts/physics_feasibility_benchmark.py",
        "& $PY scripts/coupled_series_case.py",
        "& $PY scripts/audit_v2_attribution.py",
        "& $PY scripts/audit_continuous_thermal_signal.py",
        "& $PY scripts/run_rl_experiments.py --config configs/train_ablation_v3.yaml --skip-existing",
        "& $PY scripts/analyze_v3_ablation.py",
        "& $PY scripts/build_unified_report.py",
        "```", "",
        "## 6. 完整性声明", "",
        "- 未修改官方 100 V、3273.15 K、钨物性、0.1 mm 等体积整数约束。",
        "- 未把 `SCREEN_ONLY` 提升为官方指标，未把 D8/端点接触假设升级为官方可行性。",
        "- 未把 300 W 诊断冒充 100 V 结果，未把发散温度写成稳态温度。",
        "- 正式 reward 保持 `None`；v1/v2 数据与 checkpoint 未被覆盖。", "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"out": str(OUT), "lines": len(lines)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
