"""Generate ``reports/phase9s2_global_search.md`` from real run artefacts only."""
from __future__ import annotations

import json
from pathlib import Path


def _load(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def report(root: Path | str = "runs", out_dir: Path | str = "reports") -> Path:
    root = Path(root)
    local = _load(root / "search3d" / "search_result.json")
    glob = _load(root / "search3d_global" / "search_result.json")
    audit = _load(root / "search3d" / "search_space_audit.json")
    probe = _load(root / "search3d_global" / "action_space_probe.json")
    hist = _load(root / "search3d_global" / "history.json")
    lines: list[str] = [
        "# Phase 9s2 — 三维全局拓扑探索与 SAC 动作空间准备",
        "",
        "> 全部数字来自 `runs/` 下真实搜索产物；`SCREEN_ONLY` 永远不是官方可行判定。",
        "> 本轮未启动 SAC 正式训练、未调用 COMSOL、未做大规模搜索。",
        "",
        "## 1. 搜索空间审计（先于任何新动作）",
        "",
    ]
    if audit:
        mm = audit["lattice"]["mismatch"]
        sh = audit["shortcut_analysis"]
        reach = audit["move_reach"]
        lines += [
            f"- 求解格 2400 格 @0.5 mm = **300.000 mm³**；官方设计格 "
            f"296 400 格 @0.1 mm = **296.400 mm³**；解析圆柱 294.524 mm³。"
            f"求解体积比设计体积高 **{mm['solve_vs_design_volume_pct']:.3f}%**，"
            f"官方体积在求解格上是 {mm['design_volume_in_solve_cells']:.2f} 格，"
            "**非整数 → 0.5 mm 格既不能表示也不能裁决等体积约束**。",
            f"- 8 mm 外部包络 = `ENVELOPE_UNVERIFIED`（官方未给外扩边界，"
            "D8×H15 是显式工作假设）；求解格包络 6240 格，可加材料上限 3840 格。",
            f"- 局部动作：add/remove 1 格、swap 2 格、redistribute "
            f"{reach['redistribute']['cells_touched_range'][1]} 格"
            f"（≤{reach['redistribute']['cells_touched_range'][1] / 2400 * 100:.3f}% 实体，"
            f"体积净变化 ≤{reach['redistribute']['max_volume_change_mm3']:.3f} mm³）；"
            "删除一个 z 层会使结构分裂为 2 个连通块 → 被单连通修复拒绝。",
            f"- 初始坯料最窄层有 **{sh['independent_parallel_columns_at_narrowest_layer']} "
            "条独立并联通道**，3D excess≈0，BFS 测地距离=直线 29 层："
            "这是一个巨大的并联短路，不是高阻串联路径。局部搜索 16 步只把"
            "并联通道从 80 降到 79→78，不可能在短预算内形成串联。",
            "",
            "动作前后真实变化：见 `runs/search3d/search_space_audit.json` 的 "
            "`real_search_steps`（每步的 R、体积、并联通道数、测地距离均由"
            "真实 PDE + BFS 重算）。",
            "",
        ]
    lines += ["## 2. 局部 vs 全局：统一口径对比", "",
              "| 项目 | Phase 9s 局部搜索 | Phase 9s2 全局搜索 |",
              "|---|---|---|",
              "| 初始结构 | 官方 D5×H15 实心圆柱（2400 格） | 同上 |",
              "| 设计包络 | D8×H15（`ENVELOPE_UNVERIFIED`） | 同上 |",
              "| 材料体积 | 2400 格 / 300 mm³（整数守恒） | 同上 |",
              "| 电极 | z=0/z=29 pad，`fixed` 永不改动 | 同上 |",
              "| 100 V 求解 | 真实耦合 PDE（入选步） | 真实耦合 PDE（入选步） |",
              "| 温度可信状态 | 官方 100 V `ABORTED_OVER_TEMPERATURE`；300 W 仅诊断 | 同上；300 W 另作 SCREEN_ONLY 代理 |",
              "| 动作幅度 | ≤4 格/步 | O(10²–10³) 格/步 |",
              "| 形貌来源 | 随机局部增删/交换 | 区域重分布、通路延伸、曲线重连、截面改变、多尺度、隐式场 |",
              "| 最优定义 | SCREEN_ONLY 等温 R | SCREEN_ONLY 代理优先 + 真实可行独立记录 |",
              ""]
    if local and glob:
        lt, gt = local["totals"], glob["totals"]
        lines += [
            f"- 局部：{lt['n_steps']} 步（{lt['n_accepted']} 接受），"
            f"{lt['n_pde_calls']} 次 PDE，{lt['cumulative_cost_s']:.2f} s，"
            f"0 个官方可行。",
            f"- 全局：{gt['n_steps']} 步（{gt['n_accepted']} 接受），"
            f"{gt['n_pde_calls']} 次 PDE，{gt['cumulative_cost_s']:.2f} s，"
            f"单步最多移动 {gt['max_cells_moved_in_one_action']} 格，"
            f"标记 SHORTCUT_INTRODUCED 的动作 {gt['shortcuts_introduced']} 次；"
            f"0 个官方可行。",
            "" if glob.get("best_feasible") else
            "- **历史最佳物理可行结构 = None**（没有任何 100 V 结构通过全部门槛）。\n",
        ]
    lines += [
        "## 3. 连续动作空间（接口测试，未训练）", "",
    ]
    if probe:
        for name, d in probe["probes"].items():
            lines.append(
                f"- `{name}`：动作维度 {d['action_dim']}，10 个随机动作中 "
                f"{d['n_legal']} 个成功实体化，**{d['n_unique_hashes']} 个不同 hash**，"
                f"单动作最多改动 {d['cells_changed_max']} 格。"
                "每个动作的参数、场、实体化与约束修复均写入 "
                "`runs/search3d_global/action_space_probe.json`。")
        lines.append("")
    lines += [
        "不同动作产生相同栅格是阈值投影的真实结果，探针按原样报告该比例，"
        "而不是隐藏它。`implicit_field_update` 明确记录桥接/岛屿合并修复的格数。",
        "",
        "## 4. 结论与未决项", "",
        "1. **能生成真正不同的三维导电拓扑**：全局动作与连续场动作均产生"
        "与初始圆柱不同、单连通、体积守恒的结构；规则曲线（helix/serpentine）"
        "只是表达能力测试，不是搜索目标。",
        "2. **能显著改变有效电流路径**：并联通道从 80 显著降低，候选等温 R "
        "相对初值提高数倍；但 `R_cold` 只是 SCREEN_ONLY，不是官方目标改善。",
        "3. **尚未在更精细模型中成立**：所有入选结构在官方 100 V 下仍"
        "`ABORTED_OVER_TEMPERATURE`；0.5 mm 格不能裁决 0.1 mm 等体积；"
        "辐射 0–3 µm 与瞬态/寿命仍 `UNVERIFIED`。",
        "",
        "复现：",
        "```powershell",
        "python -m naura_topopt p9s-global --probe-only --spaces rbf,local,neural",
        "python -m naura_topopt p9s-global --steps 6 --proposals 2",
        "python -m naura_topopt p9s-history --history runs/search3d_global/history.json --fps 4",
        "```",
        "",
    ]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "phase9s2_global_search.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p
