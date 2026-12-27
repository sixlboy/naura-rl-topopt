"""Delivery report generator -- the 10 required deliverables of the brief
and the four final questions, always honest.

The report distinguishes, everywhere:
  * code/interface READY      -- delivered, importable, dry-runnable
  * real physics VERIFIED     -- computed by a real PDE in this repo
  * UNVERIFIED / BLOCKED      -- open official questions or missing kernels
and never writes "test passed" as "optimisation works", never writes
"model predicts feasible" as "officially feasible", never writes "code is
ready" as "SAC training completed".
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .problem_spec import official_problem_spec
from .signals import reliability_summary

REPORT_VERSION = "official_rl_delivery/1"


def requirement_matrix() -> list[dict[str, Any]]:
    """Official requirement vs current engineering status (deliverable 1)."""
    R = lambda req, status, where, note="": {  # noqa: E731
        "requirement": req, "status": status, "where": where, "note": note}
    return [
        R("official problem spec (single config)", "READY+VERIFIED",
          "official_rl/problem_spec.py",
          "28 frozen fields with provenance + 9 open questions"),
        R("OfficialEvaluation (hard constraints + performance)", "READY",
          "official_rl/evaluation.py",
          "L0 real; L3/L4 attach on demand; UNDEFINED_BASELINE semantics"),
        R("OfficialScoreEvaluator (45/20/15/10/5/5)", "READY+GATED",
          "official_rl/scoring.py",
          "versioned SCORING_VERSION_UNVERIFIED; refuses unverified inputs"),
        R("volume conservation voxel/grid/CAD mapping", "READY+PARTIAL",
          "official_rl/evaluation.py::volume_conservation",
          "three bases separated; CAD equality BLOCKED (no B-rep kernel)"),
        R("temperature-dependent electric solver", "READY+VERIFIED",
          "official3d/electric.py+materials.py",
          "real PDE; energy closure checked in phase 9b"),
        R("3-D steady+transient conduction with radiation BC", "READY",
          "official3d/thermal.py+coupled.py",
          "real; 100 V solves currently OVER_TEMPERATURE (as reported)"),
        R("spectral 0-3 um radiation with occlusion", "READY+UNVERIFIED",
          "official3d/radiation.py",
          "11% area-model spread; L4 status masked"),
        R("evaporation + lifetime interfaces", "READY+UNVERIFIED",
          "official3d/evaporate.py+materials.py",
          "two variants kept; sign conflict unresolved"),
        R("PDE performance (0.1 mm affordable solver)", "BLOCKED",
          "official3d/multires3d.py",
          "0.1 mm direct LU >300 s; CG/AMG upgrade listed as open work"),
        R("hierarchical 3-D action space", "READY",
          "official_rl/actions.py",
          "global/meso/local + projection; 108/36/8 continuous baselines"),
        R("multi-physics learning signals (unified contract)", "READY",
          "official_rl/signals.py+contracts.py",
          "28 signals with source/fidelity/validity/mask"),
        R("constrained SAC (hierarchical, continuous)", "READY+BLOCKED_TORCH",
          "official_rl/policy.py+networks.py",
          "definitions delivered; torch not installed here"),
        R("3-D CNN encoder + 9 auxiliary heads + masked loss", "READY",
          "official_rl/networks.py",
          "numpy interface probe passes; torch instantiation pending"),
        R("multi-fidelity scheduler L0-L4 + active sampling", "READY",
          "official_rl/fidelity.py",
          "high-fidelity labels always win; bias bookkeeping"),
        R("curriculum A-F with launch gates", "READY",
          "official_rl/curriculum.py",
          "A/B/F available; C/D/E blocked by unverified physics"),
        R("offline experience from real 9s/9s2/9s3 histories", "READY+VERIFIED",
          "official_rl/curriculum.py::build_offline_experience",
          "35 real steps, family-isolated splits, leak audit passed"),
        R("fair baselines + 7 ablations", "READY",
          "official_rl/baselines.py",
          "8 baselines; identical BudgetLedger semantics"),
        R("budget accounting (7 counting bases)", "READY",
          "official_rl/budget.py",
          "never equated with the official <=500 iterations"),
        R("surface instability scenario (200/500 um)", "READY",
          "official_rl/instability.py",
          "real unit-cell study; absolute fluxes masked"),
        R("Gym environment + real history recording", "READY+VERIFIED",
          "official_rl/env.py",
          "real moves + real L1 PDE per step; naura.history/2"),
        R("training orchestration + checkpoint + monitoring", "READY",
          "official_rl/trainer.py",
          "dry-run validated; launch is user-only"),
        R("STL export", "READY", "official3d/export3d.py",
          "binary STL, zero 3-D deps"),
        R("STEP export", "BLOCKED", "official3d/export3d.py",
          "needs a B-rep kernel (pythonocc); CadKernelMissing today"),
        R("COMSOL cross-verification interface", "READY+BLOCKED",
          "comsol/", "independent channel; not required to run the system"),
        R("formal SAC training", "NOT STARTED",
          "user PowerShell launch",
          "no training has been run by this repo, ever"),
    ]


def signal_table() -> list[dict[str, str]]:
    from .signals import CATALOGUE
    return [{"key": d.key, "family": d.family, "unit": d.unit,
             "source": d.source, "fidelity": d.fidelity,
             "reliability": d.reliability,
             "supervisable": str(d.supervisable),
             "official_scoring_input": str(d.official_scoring_input),
             "missing_reason": d.missing_reason or "-"} for d in CATALOGUE]


def latest_training(root: str | Path = Path("runs")) -> dict[str, Any] | None:
    """The longest REAL training result on disk, or None if none exists.

    This is what makes the four answers report the actual campaign instead of
    a hard-coded 'UNTRAINED'.  Only files with the real result schema count.
    """
    d = Path(root) / "official_rl_train" / "experiments"
    if not d.is_dir():
        return None
    best = None
    for f in sorted(d.glob("*.json")):
        if f.name == "comparison.json":
            continue
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if r.get("schema") != "official_rl.train_result/1":
            continue
        if best is None or int(r.get("steps_executed", 0)) > int(
                best.get("steps_executed", 0)):
            best = r
    return best


def four_questions(root: str | Path = Path("runs")) -> dict[str, str]:
    tr = latest_training(root)
    if tr:
        n100 = tr.get("n_official_100v_evaluations")
        feas = tr.get("official_feasible_structures")
        q1 = (
            "**已经完成真实三维 SAC 训练。** 最长运行 "
            f"`{tr.get('run_id')}`：{tr.get('steps_executed')} 步、"
            f"{tr.get('n_gradient_updates')} 次梯度更新（权重确已改变 "
            f"{tr.get('weight_update_verified')}），设备 {tr.get('device')}；"
            f"真实 100 V 耦合复评 {n100} 次，官方可行结构 {feas} 个；"
            f"最佳 SCREEN_ONLY 电阻 {tr.get('best_screen_R_Ohm')} Ω。"
            "但辐射/寿命仍 UNVERIFIED、100 V 无稳态解，故正式 reward 与官方评分"
            "仍为 None：'能训练'成立，'满足官方全部约束的优化策略'不成立。")
    else:
        q1 = (
            "代码、环境、数据契约与训练编排已完整交付且接口验证通过：Gym 环境每步"
            "执行真实分层动作+真实 L1 等温 PDE 并写入 naura.history/2 真实历史；"
            "但本机未安装 torch（BLOCKED_NO_TORCH），且任何正式训练从未被启动"
            "（UNTRAINED）。因此：接口层'能'，正式训练'尚未'，官方意义上的优化策略"
            "目前不存在。")
    return {
        "1_current_system_able_to_train_real_3d_rl": q1,
        "2_which_verified_physics_signals_usable":
            "已验证可用：几何族信号（体积离散等式、六邻域连通、迂曲度、最小宽度/"
            "间隙、并联支路数，全部来自 0.1 mm 设计格真实计算）；电学 SCREEN_ONLY"
            "信号（0.5/0.2 mm 真实等温 PDE 的冷态电阻、功率闭合、电流密度、三维"
            "过剩度）。诊断 300W 热场是真实 PDE 但永远不是官方工况。100 V 稳态/"
            "瞬态温度、0–3 μm 有效辐射、蒸发与寿命全部 UNVERIFIED——对应信号保留"
            "接口和掩码，不参与任何正式评分或可行性判定。",
        "3_when_switch_from_electric_assist_to_full_official_objective":
            "切换条件（全部满足才允许）：(a) 官方澄清 100 V 电路条件（限流/端电压/"
            "笔误，当前量级差 2.5e4）；(b) 出现至少一类通过真实 100 V 温度约束的"
            "候选（目前全部 OVER_TEMPERATURE）；(c) 0–3 μm 光谱辐射通过曲面取样"
            "收敛与自遮挡验证（当前 11% 敏感性）；(d) 蒸发符号与寿命定义核准。"
            "在此之前，RL 只允许在课程 A/B/F（几何+电学辅助）上训练，其结果只能"
            "标注为辅助搜索，不得称为官方目标优化。",
        "4_objective_rl_vs_classical_comparison":
            "框架已经具备：所有方法共用同一 BudgetLedger（梯度更新/交互步/几何"
            "候选/外循环/分保真 PDE/高保真/墙钟七口径）与同一物理配置 hash，"
            "比较是预算公平的。但今天还不能给出客观结论：没有任何方法拥有经"
            "验证的可行候选类（100 V 全部过温）、L4 辐射目标未验证、官方迭代"
            "口径未定义。当前可客观比较的只有 L2 筛选电阻改进/PDE 调用、结构"
            "多样性与首约束削减成本，均已标注 SCREEN_ONLY。物理闸门打开后，"
            "同一框架即可输出正式对比。",
    }


def powershell_commands() -> list[str]:
    return [
        "# 0) 环境自检（torch 缺失会如实报告 BLOCKED_NO_TORCH）",
        "python -m naura_topopt orl-spec --output runs",
        "python -m naura_topopt orl-check --output runs",
        "",
        "# 1) 完整 dry-run（全部课程/基准/消融配置校验，无昂贵计算）",
        "python -m naura_topopt orl-dryrun --output runs",
        "",
        "# 2) 离线经验集（从 9s/9s2/9s3 真实历史构建）",
        "python -m naura_topopt orl-offline --output runs",
        "",
        "# 3) 单结构评价（低成本：L0+L1 真实几何与筛选电学）",
        "python -m naura_topopt orl-eval --output runs",
        "",
        "# 4) 交付报告（逐项匹配表 + 信号表 + 四问）",
        "python -m naura_topopt orl-report --output runs --reports reports",
        "",
        "# 5) 正式训练（用户手动启动；先装 torch(cu128)）",
        "#    pip install torch --index-url https://download.pytorch.org/whl/cu128",
        "#    pip install stable-baselines3>=2.2 tensorboard",
        "python -m naura_topopt orl-train --course A_geometry_capability "
        "--timesteps 200000 --launch",
        "#    （课程 C/D/E 会被物理闸门自动拒绝，见 orl-dryrun 输出）",
        "",
        "# 6) 基准与消融（短规模烟测可由 Codex 跑，大规模由用户启动）",
        "python -m naura_topopt orl-baseline --name random_3d_search "
        "--steps 4",
        "python -m naura_topopt orl-baseline --ablation no_spatial_encoder",
        "",
        "# 7) 真实历史三维动画（复用 Phase 9v 渲染器）",
        "python -m naura_topopt p9s-history --history "
        "runs/official_rl/history.json --fps 4",
    ]


def generate_report(root: Path | str = Path("runs"),
                    reports_dir: Path | str = Path("reports"),
                    run_checks: dict[str, Any] | None = None) -> Path:
    """Write reports/official_rl_delivery.md."""
    cfg = official_problem_spec()
    root, reports_dir = Path(root), Path(reports_dir)
    from .curriculum import curriculum_manifest, build_offline_experience
    from .policy import policy_summary
    from .baselines import baseline_registry, benchmark_fairness_check
    from .networks import network_status
    from .instability import ripple_amplification, official_ripple_parameters

    matrix = requirement_matrix()
    sigs = signal_table()
    offline = build_offline_experience(root, cfg)
    n_ready = sum(1 for m in matrix if m["status"].startswith("READY"))
    n_blocked = sum(1 for m in matrix if m["status"].startswith("BLOCKED")
                    or m["status"] == "NOT STARTED")

    lines: list[str] = []
    A = lines.append
    A("# 官方赛题完整强化学习优化系统 — 交付报告")
    A("")
    A(f"- 版本：`{REPORT_VERSION}`；生成时间：{time.strftime('%Y-%m-%d %H:%M')}")
    A(f"- 物理配置 hash：`{cfg.physics_hash()}`；配置 hash：`{cfg.config_hash()}`")
    A(f"- 评分表状态：`SCORING_VERSION_UNVERIFIED`（2026-07-02 修订未取得）")
    A(f"- 需求矩阵：{n_ready} 项 READY（其中多项目带 GATED/UNVERIFIED 限定），"
      f"{n_blocked} 项 BLOCKED/未开始")
    _tr = latest_training(root)
    if _tr:
        A(f"- **训练状态：TRAINED**（`{_tr.get('run_id')}`，"
          f"{_tr.get('steps_executed')} 步，"
          f"{_tr.get('n_gradient_updates')} 次梯度更新，设备 "
          f"{_tr.get('device')}；真实 100 V 复评 "
          f"{_tr.get('n_official_100v_evaluations')} 次，官方可行结构 "
          f"{_tr.get('official_feasible_structures')} 个；正式 reward 仍为 None）")
    else:
        A("- **训练状态：UNTRAINED——本仓库从未启动任何正式 SAC 训练**")
    A("")
    A("## 1. 官方要求逐项匹配表")
    A("")
    A("| 官方要求 | 状态 | 位置 | 说明 |")
    A("|---|---|---|---|")
    for m in matrix:
        A(f"| {m['requirement']} | {m['status']} | `{m['where']}` | "
          f"{m['note']} |")
    A("")
    A("## 2. RL 架构（状态/动作/奖励定义）")
    A("")
    ps = policy_summary()
    A(f"- 算法：{ps['algorithm']}")
    A(f"- 动作空间：{ps['action_space']['dim']} 维连续复合动作 "
      f"（{ps['action_space']['layout']}），层选择为连续槽位，与 SAC 完全兼容，"
      f"无不相容混合离散动作")
    A(f"- 硬约束：{ps['hard_constraints']}")
    A(f"- 安全约束：{ps['safety_constraints']}")
    A(f"- 观测：8 通道多尺度 3-D 场（占据/电极/厚度/间隙/电流/焦耳/温度/有效位）"
      f"+ 11 维掩码标量")
    A(f"- 网络状态：{ps['sac_status']}；torch 可用性：{ps['torch_available']}")
    A("")
    A("## 3. 学习信号表（物理来源与可靠性等级）")
    A("")
    A("| 信号 | 族 | 单位 | 来源 | 保真 | 可靠性 | 可监督 | 官方评分输入 | 缺失原因 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for s in sigs:
        A(f"| {s['key']} | {s['family']} | {s['unit']} | {s['source']} | "
          f"{s['fidelity']} | {s['reliability']} | {s['supervisable']} | "
          f"{s['official_scoring_input']} | {s['missing_reason']} |")
    A("")
    rs = reliability_summary()
    A(f"共 {rs['n_signals']} 个信号；掩码信号保留接口与显式无数据掩码，"
      "绝不以编造数值填充。")
    A("")
    A("## 4. 课程与闸门")
    A("")
    for c in curriculum_manifest()["courses"]:
        st = "可用" if c["available"] else "BLOCKED"
        A(f"- **{c['course']}**（{c['fidelity']}）：{st}"
          f"{'' if c['available'] else ' — ' + c['blocked_reason']}")
    A("")
    A("## 5. 离线经验集（真实数据）")
    A("")
    A(f"- 样本数：{offline['n_samples']}（来源：{', '.join(offline['sources_read'])}）")
    A(f"- 划分：{offline['splits']}（按结构族隔离，泄漏审计 "
      f"{'通过' if offline['leak_audit']['passed'] else '失败'}）")
    A("")
    A("## 6. 基准与消融")
    A("")
    br = baseline_registry()
    A(f"- 基准：{', '.join(br['baselines'])}")
    A(f"- 消融：{', '.join(br['ablations'])}")
    fq = benchmark_fairness_check()
    A("- 公平性：共享预算账本 + 同一物理配置 hash；"
      f"今日可客观比较：{fq['what_is_comparable_today']}")
    A("")
    A("## 7. 表面失稳场景")
    A("")
    rip = ripple_amplification()
    rp = official_ripple_parameters()
    A(f"- 官方起伏参数：{rp['amplitude_m']*1e6:.0f} μm 幅度 / "
      f"{rp['period_m']*1e6:.0f} μm 周期；设计格上可解析："
      f"{rp['resolvable_on_design_grid']}")
    A(f"- 单元面积比（真实计算）：{rip['area_ratio_analytic']}")
    A(f"- 放大结论：{rip['amplification_conclusion']}；绝对通量："
      f"{rip['evaporation_flux_comparison']}")
    A("")
    A("## 8. 可复现 PowerShell 指令")
    A("")
    A("```powershell")
    lines.extend(powershell_commands())
    A("```")
    A("")
    A("## 9. 官方评分版本与未核实清单")
    A("")
    A(f"- 评分器版本：`{cfg.scoring.name}`；状态：`{cfg.scoring.status}`")
    A("- 未核实项（不通过修改官方物理条件解决）：")
    for q in cfg.open_questions:
        A(f"  - **{q.key}**：{q.question}（{q.status}）")
    A("")
    A("## 10. 仍受限于物理求解精度的任务及原因")
    A("")
    A("1. **0.1 mm 全坯 PDE**：直接 LU >300 s（BLOCKED_COST）；需要 CG/AMG/"
      "仅实体域求解/自适应网格——已列为正式训练前的首要工程缺口。")
    A("2. **100 V 电–热耦合**：几何与激励量级不自洽（差 2.5e4），全部真实求解"
      "OVER_TEMPERATURE；等待官方澄清（V100_CIRCUIT）。")
    A("3. **0–3 μm 光谱辐射**：曲面取样敏感性 ~11%（subcell 面积模型相位差）；"
      "需要 CAD 一致表面网格与收敛性验证后才可解除 L4 掩码。")
    A("4. **蒸发与寿命**：B 符号冲突（1e30 量级差）+ L_i 定义未给；两套候选模型"
      "并列保留，正式评分保持 UNVERIFIED。")
    A("5. **STEP 导出**：无 B-rep 内核（CadKernelMissing）；STL 已可用。")
    A("")
    if run_checks:
        A("## 11. 本轮接口验证结果（真实运行）")
        A("")
        for k, v in run_checks.items():
            ok = v.get("ok", v.get("status", "")) if isinstance(v, dict) else v
            A(f"- {k}: {ok}")
        A("")
    A("## 12. 四问最终回答")
    A("")
    for q, a in four_questions(root).items():
        A(f"**{q}**")
        A("")
        A(f"> {a}")
        A("")
    A("---")
    A("")
    A("诚实边界：测试通过 ≠ 优化有效；模型预测可行 ≠ 正式物理可行；代码就绪 ≠ "
      "已完成 SAC 训练。以上所有结论均来自本仓库的真实计算或显式标注的"
      "UNVERIFIED/BLOCKED 状态。")

    reports_dir.mkdir(parents=True, exist_ok=True)
    p = reports_dir / "official_rl_delivery.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    # machine-readable companion
    (reports_dir / "official_rl_delivery.json").write_text(
        json.dumps({"version": REPORT_VERSION, "matrix": matrix,
                    "signals": sigs, "four_questions": four_questions(root),
                    "offline": {k: offline[k] for k in
                                ("n_samples", "splits", "leak_audit")},
                    "powershell": powershell_commands()},
                   indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    return p
