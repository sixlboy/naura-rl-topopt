"""Automatic technical report (Markdown) + competition delivery checklist.

Only verified data is turned into numeric conclusions; missing items state so
explicitly.  HTML export is a light Markdown->HTML wrapper (no external deps).
"""
from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from ..constants import DEMO, OFFICIAL_SCORING_UNVERIFIED
from ..runtime import write_json

SECTIONS = [
    "项目背景", "赛题需求追踪", "物理模型", "几何与材料说明", "数值离散与边界条件",
    "SIMP-MMA 方法", "强化学习状态与动作设计", "SAC 训练方法", "奖励函数与约束",
    "代理模型设计", "混合优化流程", "验证方法", "性能对照", "计算成本分析",
    "典型结构展示", "失败案例分析", "当前限制", "可复现运行命令",
]


def _load_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def generate_report(outdir: str | Path, runs_dir: str | Path,
                    reports_dir: str | Path) -> dict[str, Any]:
    out = Path(reports_dir); out.mkdir(parents=True, exist_ok=True)
    runs = Path(runs_dir)
    lines: list[str] = [
        "# NAURA-RL-TopOpt 技术报告（自动生成）",
        "",
        f"> 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        f"> 数据来源标记：{DEMO}；赛题评分：{OFFICIAL_SCORING_UNVERIFIED}",
        "> 本报告只陈述已验证数据；未运行的项目明确标记未完成，不填充虚构结果。",
        "",
    ]
    # gather artifacts
    val = _find_latest(runs, "validation_report.json")
    bench = _find_latest(runs, "benchmark_summary.json")
    opt = _find_latest(runs, "summary.json")
    sur = _find_latest(runs, "surrogate_report.json")
    status_doc = {
        "物理验证": val, "基准对照": bench, "SIMP优化": opt, "代理模型": sur,
    }
    body: dict[str, str] = {
        "项目背景": "2026 第十届全国大学生集成电路创新创业大赛北方华创命题："
                 "基于强化学习的半导体设备温控部件拓扑优化设计。当前为可运行的"
                 " Python-only DEMO，未载入官方几何/材料/评分细则。",
        "赛题需求追踪": f"详见 docs/requirements_traceability.md；评分状态 "
                   f"{OFFICIAL_SCORING_UNVERIFIED}。",
        "物理模型": "二维稳态热传导 div(k∇T)+Q=0，节点中心有限体积离散，"
                 "界面导热谐平均保证通量守恒。应力/位移由快速求解器标记为未计算，"
                 "仅 COMSOL 高保真链路可给出（本机 COMSOL 未安装，BLOCKED）。",
        "几何与材料说明": "DEMO 矩形截面 0.12×0.08 m，结构化 41×29 网格，"
                     "含固定实体、设计域、热源、评价面与夹持区；材料参数见 "
                     "configs/demo_2d.yaml（均为工程假设/DEMO，非官方）。",
        "数值离散与边界条件": "底部 Dirichlet 300 K，顶部对流 h=250 W/(m²K)，"
                        "源区体热源，稳态直接求解 scipy.sparse.spsolve。",
        "SIMP-MMA 方法": "SIMP 惩罚 + 圆锥核密度滤波 + Heaviside 投影 + "
                     "真正 MMA（CCSA 对偶），伴随梯度经有限差分校验。"
                     + (f" 优化摘要：{json.dumps(opt, ensure_ascii=False)}"
                        if opt else " 优化尚未运行。"),
        "强化学习状态与动作设计": "24 维高斯 RBF 低维参数化，动作=参数增量；"
                          "状态含设计向量、目标、温度指标、体积分数、剩余步数、"
                          "热负载、约束违反，全部归一化，无测试集泄漏。",
        "SAC 训练方法": "Stable-Baselines3 SAC，自动 CUDA/CPU 检测，checkpoint/"
                    "恢复/TensorBoard/CSV 日志齐备。正式训练必须由用户在 "
                    "PowerShell 手动启动；Codex 未进行任何正式训练。",
        "奖励函数与约束": "reward = 归一化改善 − 约束惩罚 − 评估成本，含终止奖励；"
                     "重复访问不给改善奖励；高奖励不能覆盖硬约束，"
                     "可行性由 SimulationResult.feasible 独立判定。",
        "代理模型设计": "PyTorch MLP 集成（3 成员）以成员间标准差作为不确定性；"
                    "按设计族分组划分防泄漏。"
                    + (f" 训练报告：{json.dumps(sur, ensure_ascii=False)}"
                       if sur else " 代理模型尚未训练。"),
        "混合优化流程": "RL 候选 → 快速 PDE 筛选 Top-K → 真实 MMA 局部优化 → "
                    "COMSOL 验证（本机 BLOCKED）→ 约束过滤 → 排行榜与可追溯记录。",
        "验证方法": (f"共 {val['n_checks']} 项，PASS {val['n_pass']}，"
                  f"FAIL {val['n_fail']}。" if val else "验证套件尚未运行。"),
        "性能对照": (f"后端精度：{bench.get('backend')}，{bench.get('n_results')} 次运行。"
                  "不同精度结果禁止直接排名；应力列为空（快速求解器不计算）。"
                  if bench else "基准尚未运行，无对照数据。"),
        "计算成本分析": "以实际记录的 fem_calls 与 wall_time_s 为准；"
                    "COMSOL 调用数在无 COMSOL 环境下为 0。",
        "典型结构展示": "figures/ 下图像均由真实计算结果生成；缺失数据源生成"
                    "“DATA UNAVAILABLE”占位图，绝不手工构造收益曲线。",
        "失败案例分析": "COMSOL 未安装 → 高保真链路 BLOCKED；STEP 导出缺少 CAD "
                    "内核 → BLOCKED_CAD_EXPORT；官方输入缺失 → DEMO 模式。",
        "当前限制": "热应力未验证；官方评分细则未核实；未进行正式 RL/代理训练；"
                 "未生成 COMSOL MPH/STEP。",
        "可复现运行命令": "见 README.md「PowerShell 命令」章节，所有命令可复制运行。",
    }
    for s in SECTIONS:
        lines.append(f"## {s}")
        lines.append("")
        lines.append(body.get(s, "（本节暂无已验证数据）"))
        lines.append("")
    md = "\n".join(lines)
    md_path = out / "technical_report.md"
    md_path.write_text(md, encoding="utf-8")
    # lightweight HTML
    parts = ["<html><head><meta charset='utf-8'><title>NAURA-RL-TopOpt 技术报告</title>",
             "<style>body{font-family:sans-serif;max-width:900px;margin:auto;line-height:1.6}"
             "h1,h2{color:#2E5A88}pre{background:#f5f5f5;padding:8px}</style></head><body>"]
    for line in lines:
        if line.startswith("## "):
            parts.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            parts.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith(">"):
            parts.append(f"<blockquote>{html.escape(line[1:].strip())}</blockquote>")
        elif line.strip() == "":
            parts.append("<br>")
        else:
            parts.append(f"<p>{html.escape(line)}</p>")
    parts.append("</body></html>")
    html_path = out / "technical_report.html"
    html_path.write_text("\n".join(parts), encoding="utf-8")

    checklist = delivery_checklist(Path(outdir))
    write_json(out / "delivery_checklist.json", checklist)
    return {"markdown": str(md_path), "html": str(html_path),
            "checklist": str(out / "delivery_checklist.json")}


def _find_latest(runs: Path, filename: str) -> Any:
    found = sorted(runs.glob(f"*/{filename}"), key=lambda p: p.stat().st_mtime)
    return _load_json(found[-1]) if found else None


def delivery_checklist(root: Path) -> dict[str, Any]:
    items = {
        "源码": bool((root / "src" / "naura_topopt").is_dir()),
        "配置文件": bool(list((root / "configs").glob("*.yaml"))),
        "README": (root / "README.md").exists(),
        "PROJECT_STATUS": (root / "PROJECT_STATUS.md").exists(),
        "MPH模型": bool(list((root / "comsol_models" / "validated").glob("*.mph"))),
        "STEP实体": bool(list((root / "exports").rglob("*.step"))),
        "STL网格": bool(list((root / "exports").rglob("*.stl"))),
        "日志": bool(list((root / "runs").rglob("*.json"))),
        "曲线图": bool(list((root / "figures").glob("*.png"))),
        "说明文档": bool(list((root / "docs").glob("*.md"))),
        "视频素材": bool(list((root / "exports").rglob("*.mp4"))),
    }
    return {"items": items, "n_present": sum(items.values()),
            "n_total": len(items), "provenance": DEMO,
            "note": "MPH/STEP/视频 缺失属预期（COMSOL/CAD 未安装，BLOCKED）。"}
