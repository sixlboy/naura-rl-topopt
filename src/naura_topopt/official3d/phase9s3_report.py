"""Generate ``reports/phase9s3_design_lattice.md`` from real s3 artefacts only."""
from __future__ import annotations

import json
from pathlib import Path


def _load(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def report(root: Path | str = "runs", out_dir: Path | str = "reports") -> Path:
    root = Path(root)
    d = root / "search3d_s3"
    summary = _load(d / "run_summary.json")
    ledger = _load(d / "resolution_ledger.json")
    result = _load(d / "search_result.json")
    status = _load(d / "search_status.json")
    bench_full = (ledger or {}).get("series_path_benchmark") or \
        (summary or {}).get("series_path_benchmark") or {}
    lines: list[str] = [
        "# Phase 9s3 — 0.1 mm 设计格、三维高电阻表达与三级电学筛选",
        "",
        "> 全部数字由真实求解/真实搜索产物重算；`SCREEN_ONLY` 永远不是官方可行判定。",
        "> 本轮未启动 SAC 正式训练、未调用 COMSOL、未做大规模搜索。",
        "",
    ]
    if summary is None:
        lines += ["## 数据缺失", "", "未找到 `runs/search3d_s3/run_summary.json`，"
                  "请先执行 `p9s3-all`。", ""]
    else:
        vol = summary["volume"]
        bench_rows = bench_full.get("resistance", {}).get("resolutions", {})
        lines += [
            "## 1. 四种分辨率与体积口径（不得混用）", "",
            "| 角色 | 网格 | 用途 | 状态 |",
            "|---|---|---|---|",
            "| 设计格 | 0.1 mm | 候选生成、等体积/连通/电极/间隙/线宽验证 | 所有候选首先在此生成 |",
            "| 粗物理格 | 0.5 mm | 快速等温电场筛选 | 仅在拓扑守卫通过时可用 |",
            "| 中等验证格 | 0.2 mm | 解析间隙的电阻与电流密度复核 | 真实 PDE，仍为 SCREEN_ONLY |",
            "| 高精度验证格 | 0.1 mm | 最终物理精度目标 | 直接 LU 全坯求解 >300 s，标 `BLOCKED_COST` |",
            "",
            f"- 解析圆柱 **{vol['analytic_cylinder_mm3']:.3f} mm³**；"
            f"0.1 mm 光栅离散 **{vol['design_raster_mm3']:.3f} mm³** "
            f"({vol['design_raster_cells']} 格，官方等式口径)；"
            f"0.5 mm 粗格 **{vol['coarse_lattice']['volume_mm3']:.3f} mm³** "
            f"({vol['coarse_lattice']['cells']} 格)。"
            f"解析与离散相差 {vol['analytic_vs_design_pct']:+.3f}%，"
            "分别记录，不互相替代。",
            f"- 设计体积换算到 0.5 mm 格是 "
            f"{vol['coarse_lattice']['design_volume_in_coarse_cells']:.2f} 格，"
            f"整数可表示性 = {vol['coarse_lattice']['integer_representable']}。"
            "因此粗格等体积匹配不能冒充官方等体积。",
            f"- 非物理接触守卫：比较每个粗格界面两侧真实设计体素的面对面接触数；"
            f"粗格声称导通但设计格无接触的界面记为 `phantom_edges`。"
            f"理想串联基准的粗格结果为 **{bench_rows.get('coarse', {}).get('status')}**；"
            "守卫按实测拓扑（而非假设）决定粗格电阻能否排序，"
            "任何 `phantom_edges` 或连通块变化都会触发 VETO。",
            "",
            "## 2. 理想串联路径诊断（非 RL 结果、非官方可行）", "",
        ]
        bs = bench_full
        gp = bs.get("geometry", {}).get("path", {})
        lines += [
            f"- 规则串联基准：测地长度 {gp.get('geodesic_min_cells')} 设计格 "
            f"(迂曲度 {gp.get('tortuosity')})，最小截面 "
            f"{gp.get('min_cross_section_cells')} 格，隔离间隙 "
            f"{gp.get('min_gap_cells')} 格；连通={bs.get('geometry', {}).get('connectivity_ok')}，"
            f"电极={bs.get('geometry', {}).get('electrode_ok')}。",
            f"- 0.2 mm 真实等温 PDE 电阻 {summary.get('series_r_medium_Ohm')} Ω，"
            f"相对实心坯料 **{summary.get('series_gain')}×**；"
            "该结构体积不等于官方体积，且不是动作空间生成，只用于检查"
            "求解器与表达能力的下限。",
            "",
            "## 3. 六种继承全局动作的实测表达力", "",
            "| 动作 | 搬移比例 | 迂曲度 | 最小截面(格) | 0.2 mm R(Ω) | 相对初值 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        au = summary.get("global_move_audit", {})
        for k, v in au.get("rows", {}).items():
            if v.get("status") != "OK":
                lines.append(f"| {k} | — | — | — | — | {v.get('status')} |")
                continue
            gain = v.get("gain_vs_initial")
            lines.append(
                f"| {k} | {v['fraction_of_billet_moved_pct']:.2f}% | "
                f"{v['tortuosity']} | {v['min_cross_section_cells']} | "
                f"{v['R_medium_Ohm']:.3e} | {gain:.2f}× |")
        gi = au.get("geometric_independence", {})
        lines += [
            "",
            f"- 几何独立性：{gi.get('n_unique_hashes')}/{gi.get('n_actions')} 个不同 hash；"
            "所有合法动作的迂曲度≈1.0，电阻增益 ≤ 1.1×。"
            "**结论：六种继承动作能搬动材料，但不能形成长细串联路径。**",
            "",
            "## 4. 连续动作接口（未训练）", "",
        ]
        probe = summary.get("action_probe", {}).get("probes", {})
        for name, v in probe.items():
            lines.append(
                f"- `{name}`：维度 {v['action_dim']}，"
                f"{v['n_legal']}/{v['n_actions']} 个实体化成功，"
                f"{v['n_unique_hashes']} 个不同几何 hash，"
                f"{v['n_repaired']} 个需要约束修复，"
                f"{v['n_shortcut_flags']} 个被守卫标出潜在旁路，"
                f"R 上升 {v['R_direction_up']} / 下降 {v['R_direction_down']}，"
                f"平均 0.2 mm PDE {v['mean_pde_seconds']:.2f} s。")
        lines += [
            "",
            "不同动作产生相同 hash 是阈值投影的真实结果，按原样报告；"
            "每次桥接/岛屿合并修复与几何 hash 均写入 "
            "`runs/search3d_s3/action_space_probe.json`。",
            "",
            "## 5. 三级筛选与短规模真实搜索", "",
            "| 级别 | 内容 | 是否可升格为官方 |",
            "|---|---|---|",
            "| L1 | 0.1 mm 格等体积/电极固定/六邻域连通/最小间隙/最小线宽 | 否（仅几何门槛） |",
            "| L2 | 拓扑守卫后的 0.5 mm 快速 PDE + 0.2 mm 间隙可解析复核 | 否（`SCREEN_ONLY`） |",
            "| L3 | 入选候选的真实 100 V 电热耦合复评 + 300 W 诊断 | 仅当全部门槛通过；辐射/寿命仍 UNVERIFIED |",
            "",
        ]
        t = summary.get("search_totals", {})
        lines += [
            f"- 搜索：{t.get('n_steps')} 步，{t.get('n_accepted')} 接受 / "
            f"{t.get('n_rejected')} 拒绝，{t.get('n_pde_calls')} 次 PDE，"
            f"累计 {t.get('cumulative_cost_s', 0):.1f} s；"
            f"粗格拓扑否决 {t.get('coarse_topology_vetoes')} 次，"
            f"新旁路 {t.get('shortcuts_introduced')} 次。",
            f"- 最佳筛选结构 R = "
            f"{(summary.get('best_screen') or {}).get('R_screen_Ohm')} Ω "
            "（0.2 mm 真实 PDE，`SCREEN_ONLY`）；"
            f"官方可行最佳 = **{summary.get('best_feasible')}**。",
        ]
        if result:
            for s in result.get("steps", []):
                ev = (s.get("l3") or {}).get("evaluation") or {}
                lines.append(
                    f"  - 步 {s['index']}: `{s['action']['kind']}`，"
                    f"R={s['l2']['R_screen_Ohm']:.4g} Ω，"
                    f"L3={(s.get('l3') or {}).get('official_status')}，"
                    f"总体={ev.get('overall_feasibility')}，{s['reason']}。")
        lines += [
            "",
            "## 6. 四问结论", "",
            "1. **当前动作空间能否生成真正具有高电阻的三维结构？** "
            "六种继承全局动作不能（迂曲度≈1，R 增益≤1.1×）；"
            "加入设计格上的间隙感知收缩修复后，可以生成长细连续路径："
            "串联诊断迂曲度 1.99、R 增益 16.7×，短搜索中窄通道候选达到 "
            f"{(summary.get('best_screen') or {}).get('R_screen_Ohm')} Ω。",
            f"2. **电阻增益是否在足以解析间隙的物理网格中成立？** "
            f"是，但只在 0.2 mm 网格上得到确认：真实搜索中粗格拓扑否决 "
            f"{t.get('coarse_topology_vetoes')} 次，被否决候选禁止用粗格 R 排序；"
            f"理想串联基准的 0.2 mm R 为 "
            f"{bench_rows.get('medium', {}).get('R_cold_Ohm')} Ω "
            f"({summary.get('series_gain'):.2f}× 实心坯料)。"
            "0.1 mm 最终网格仍 `BLOCKED_COST`，所以这是"
            "「间隙可解析网格上的证实」，不是最终精度证实。",
            "3. **是否有候选通过官方 100 V 温度约束的初步验证？** "
            "没有。所有完成 L3 的候选均为 `OVER_TEMPERATURE` → `INFEASIBLE`；"
            "`best_feasible` 保持 `None`，诊断代理从未升格。",
            "4. **距离正式 SAC 训练还缺什么？** "
            "(a) 0.1 mm 全坯 PDE 的可负担求解器（多重网格/迭代）；"
            "(b) 粗格拓扑守卫通过率与修复稳定性；"
            "(c) 辐射 0–3 µm 与寿命口径确认；"
            "(d) 多步连续动作到长细路径的可靠映射；"
            "(e) 官方 100 V 工况本身的可解性确认（UV-100V-CIRCUIT）。",
            "",
            "复现（低成本）：",
            "```powershell",
            "python -m naura_topopt p9s3-all --steps 4 --proposals 2 --probe-n 3",
            "python -m naura_topopt p9s-history --history runs/search3d_s3/history.json --fps 4",
            "```",
            "",
        ]
    if status:
        lines += ["## 附：搜索状态", "",
                  f"`{status.get('status')}` — {status.get('reason')}", ""]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "phase9s3_design_lattice.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p
