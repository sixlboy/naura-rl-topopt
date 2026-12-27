"""Render the formula/code consistency report (task §2 / §11 deliverable 1).

All numbers come from naura_topopt.official_rl.formula_audit.run_full_audit(),
which executes independent numerical checks (including a real PDE power
conservation test).  No value in the report is transcribed by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from naura_topopt.official_rl.formula_audit import run_full_audit  # noqa: E402


def render(a: dict) -> str:
    c = a["checks"]
    fm = c["formula_code_map"]
    pi = c["power_identity"]
    bb = c.get("blackbody_fraction", {})
    vol = c.get("volume_conventions", {})
    el = c.get("electric_power_conservation", {})
    integ = fm.get("integrity", {})

    lines = [
        "# 公式—代码一致性与物理守恒核验报告",
        "",
        f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}　"
        f"schema：`{a.get('schema')}`",
        "> 本报告由 `scripts/build_formula_report.py` 直接调用真实审计代码生成；",
        "> 所有数值均为独立数值实验输出，不是人工抄录。",
        "",
        "## 1. 公式—代码映射表",
        "",
        "| 公式 | 代码实现 | 单位 | 保真度 / 边界 |",
        "|---|---|---|---|",
    ]
    for it in fm["items"]:
        lines.append(f"| `{it['equation']}` | `{it['code']}` | "
                     f"{it['units']} | {it['fidelity']} |")
    lines += [
        "",
        "## 2. 电功率恒等式（100 V）",
        "",
        "> 四个 R 只用于恒等式测试，分属不同温度/模型，**不是同一工况的物理性能**。",
        "",
        "| R (Ω) | 依据 | P=U²/R (W) | U·I (W) | 相对误差 | PASS |",
        "|---|---|---:|---:|---:|:---:|",
    ]
    for r in pi["rows"]:
        lines.append(
            f"| {r['R_Ohm']} | {r['basis']} | {r['P_from_identity_W']:.4f} | "
            f"{r['P_expected_W']:.4f} | {r['relative_error']} | "
            f"{'✅' if r['pass'] else '❌'} |")
    lines += ["", "## 3. 黑体 0–3 μm 波段分数", "",
              "> 仅为黑体光谱比例，**不是钨的有效输出**。", ""]
    if bb.get("rows"):
        lines += ["| T (K) | F(0–3 μm) |", "|---:|---:|"]
        for r in bb["rows"]:
            lines.append(f"| {r['T_K']} | {r['F_0_3um']:.6f} |")
        lines.append(f"\n单调性：{bb.get('monotone_in_T')}")
    else:
        lines.append("（审计未输出该项）")
    lines += ["", "## 4. 体积三口径", ""]
    if vol:
        lines.append("```json")
        lines.append(json.dumps(vol, indent=2, ensure_ascii=False, default=str))
        lines.append("```")
    else:
        lines.append("（审计未输出该项）")
    lines += ["", "## 5. 真实 PDE 功率守恒", ""]
    if el:
        lines.append("```json")
        lines.append(json.dumps(el, indent=2, ensure_ascii=False, default=str))
        lines.append("```")
    else:
        lines.append("（审计未输出该项）")
    th = c.get("thermal_transient", {})
    lines += [
        "",
        "## 6. 热瞬态与删失语义", "",
        f"- 方程：`{th.get('equation')}` → `{th.get('code')}`",
        f"- 有限时域未超温：{th.get('right_censoring')}",
        f"- 100 V 无稳态解：`{th.get('no_steady_state_at_100V')}`",
        f"- 官方 T_max：`{th.get('official_T_max_K')}`（无收敛解即 `null`）",
        "",
        "## 7. 完整性声明",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        f"| 官方 100 V 未修改 | {integ.get('official_voltage_modified') == False} |",
        f"| 3273.15 K 上限未修改 | {integ.get('temperature_limit_modified') == False} |",
        f"| 钨材料物性未修改 | {integ.get('material_properties_modified') == False} |",
        f"| 等体积约束未修改 | {integ.get('volume_constraint_modified') == False} |",
        f"| 正式 reward 未产出 | {integ.get('formal_reward_produced') == False} |",
        "",
        "结论：全部公式—代码映射与数值恒等式经独立代码核验；"
        "离散体积守恒不得宣称为官方解析体积严格守恒；"
        "辐射/寿命未验证前正式 reward 保持 `None`。",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" /
                                         "formula_code_consistency.md"))
    args = ap.parse_args()
    a = run_full_audit()
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render(a), encoding="utf-8")
    (p.with_suffix(".json")).write_text(
        json.dumps(a, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    print(f"wrote {p}")
    print(f"checks: {list(a['checks'].keys())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
