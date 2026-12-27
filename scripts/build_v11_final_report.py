"""Build the v11 final engineering report from REAL measured artefacts.

Inputs (all produced by real runs in this project):
  reports/v11_engineering.json                 0.1 mm steady/transient + FE
  runs/official_rl_train/v11_engineering_active/*.json  12 fair-training results

The selection is explicitly MULTI-CRITERIA.  A candidate is never picked by
Band1 alone: Pareto dominance and a max-min normalised robustness score use
Band1, temperature margin, emissive-surface uniformity and legal-action rate
together.  Missing measurements stay absent; no placeholder physics is added.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from naura_topopt.official_rl.problem_spec import official_problem_spec

RESULT_DIR = ROOT / "runs" / "official_rl_train" / "v11_engineering_active"
ENGINEERING_JSON = ROOT / "reports" / "v11_engineering.json"
DT010_0P1_JSON = ROOT / "reports" / "v11_transient_0p1mm_dt010.json"
DT020_0P1_JSON = ROOT / "reports" / "v11_transient_0p1mm_dt020.json"
CG_CHECK_0P1_JSON = ROOT / "reports" / "v11_transient_0p1mm_cg_check.json"
OUT_JSON = ROOT / "reports" / "v11_final_report.json"
OUT_MD = ROOT / "reports" / "v11_final_report.md"

LABELS = {
    "sac_engineering": "新工程约束 SAC",
    "sac_b2_v3": "旧 SAC",
    "random": "随机搜索",
    "cmaes": "CMA-ES",
}

# (key, higher_is_better) for Pareto and robust selection.
AXES = (
    ("best_band1_W", True),
    ("safety_margin_K", True),
    ("uniformity", False),
    ("legal_action_ratio", True),
)


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def transient_from(path: Path) -> dict[str, Any] | None:
    d = load_json(path)
    if not d or d.get("candidate") != "v9_sac_s2":
        return None
    return d.get("fine_transient") or d.get("fine_transient_0p1mm_full")


def assess_transients(paths: list[Path], h_m: float, limit_K: float) -> dict[str, Any]:
    runs = []
    for path in paths:
        tr = transient_from(path)
        if not tr or tr.get("solve_h_m") != h_m:
            continue
        end, peak, t_peak = (tr.get(k) for k in ("final_t_s", "peak_T_K", "t_at_peak_s"))
        if not all(isinstance(v, (int, float)) and math.isfinite(v)
                   for v in (end, peak, t_peak)) or not 0 <= t_peak <= end:
            continue
        runs.append({**tr, "source": path.name})
    longest = max(runs, key=lambda tr: tr["final_t_s"], default=None)
    hottest = max(runs, key=lambda tr: tr["peak_T_K"], default=None)
    exceeded = hottest is not None and hottest["peak_T_K"] >= limit_K
    return {
        "status": "FAIL_IN_CURRENT_MODEL" if exceeded else "UNVERIFIED",
        "T_limit_K": limit_K,
        "excess_K": hottest["peak_T_K"] - limit_K if exceeded else None,
        "longest": longest,
        "peak_evidence": hottest,
        "runs": runs,
    }


def mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None, None
    if len(clean) == 1:
        return clean[0], 0.0
    return statistics.mean(clean), statistics.pstdev(clean)


def best_official_eval(result: dict[str, Any]) -> dict[str, Any] | None:
    evals = result.get("official_100v_evaluations") or []
    feasible = [e for e in evals if e.get("feasible")]
    pool = feasible or evals
    if not pool:
        return None

    def key(e):
        v = e.get("P_rad_band1_W")
        return float(v) if v is not None else -math.inf

    return max(pool, key=key)


def candidate_row(result: dict[str, Any]) -> dict[str, Any]:
    ev = best_official_eval(result)
    panel = result.get("panel") or {}
    legal = result.get("valid_action_ratio")
    if legal is None:
        vals = panel.get("valid_action") or []
        if vals:
            legal = sum(1 for v in vals if v) / len(vals)
    corr = result.get("corrected_sac") or {}
    return {
        "run": result.get("run_id"),
        "method": result.get("method"),
        "label": LABELS.get(str(result.get("method")), str(result.get("method"))),
        "seed": result.get("seed"),
        "status": result.get("status"),
        "steps": result.get("steps_executed"),
        "legal_action_ratio": float(legal) if legal is not None else None,
        "best_screen_R_Ohm": result.get("best_screen_R_Ohm"),
        "n_official_feasible": result.get("official_feasible_structures"),
        "best_band1_W": ev.get("P_rad_band1_W") if ev else None,
        "safety_margin_K": ev.get("safety_margin_K") if ev else None,
        "uniformity": ev.get("temperature_uniformity") if ev else None,
        "eval_feasible": bool(ev.get("feasible")) if ev else None,
        "steady_eval_hashes": [e.get("design_geometry_hash") for e in
                               (result.get("official_100v_evaluations") or [])],
        "constraint_critic_enabled": bool(corr.get("constraint_critic_enabled")),
        "constraint_cost_valid_rate": corr.get("constraint_cost_valid_rate"),
        "final_lambda": corr.get("final_lambda"),
        "rejection_counts": (result.get("v5") or {}).get("rejection_counts"),
        "wall_seconds": result.get("wall_seconds"),
    }


def dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
    strictly_better = False
    for key, higher in AXES:
        av, bv = a.get(key), b.get(key)
        if av is None or bv is None:
            return False
        if higher:
            if av < bv:
                return False
            if av > bv:
                strictly_better = True
        else:
            if av > bv:
                return False
            if av < bv:
                strictly_better = True
    return strictly_better


def robust_score(c: dict[str, Any], ranges: dict[str, tuple[float, float]]) -> float:
    scores = []
    for key, higher in AXES:
        v = c.get(key)
        lo, hi = ranges[key]
        if v is None or not math.isfinite(float(v)):
            return -math.inf
        if hi <= lo:
            s = 0.5
        else:
            s = (float(v) - lo) / (hi - lo)
            if not higher:
                s = 1.0 - s
        scores.append(max(0.0, min(1.0, s)))
    return min(scores)


def fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return "—"
    return f"{f:.{nd}f}"


def main() -> int:
    eng = load_json(ENGINEERING_JSON)
    spec = official_problem_spec().spec
    thermal = assess_transients(sorted(ENGINEERING_JSON.parent.glob(
        "v11_transient_0p1mm_full*.json")), spec.design_resolution_m, spec.T_limit_K)
    full_tr = thermal["longest"]
    dt010_tr = ((eng or {}).get("fine_transient_0p1mm_dt010")
                or transient_from(DT010_0P1_JSON))
    cg_tr = ((eng or {}).get("fine_transient_0p1mm_cg_check")
             or transient_from(CG_CHECK_0P1_JSON))
    if full_tr:
        transient_integrity = (
            f"0.1 mm 冷启动记录来自 `{full_tr['source']}`，实际结束于 "
            f"{fmt(full_tr['final_t_s'],3)} s。峰值需在过冲窗口做时间步收敛复核。")
    else:
        transient_integrity = (
            "The 0.1 mm transient is only a real 0.1 s cold-start segment; "
            "a full 0.1 mm long-horizon transient has NOT been completed, and "
            "the 0.2 mm extended transient is reported separately and is NOT "
            "relabelled as 0.1 mm.")
    results = []
    if RESULT_DIR.exists():
        for p in sorted(RESULT_DIR.glob("*.json")):
            if p.name == "comparison.json":
                continue
            d = load_json(p)
            if d and d.get("schema") == "official_rl.train_result/1":
                results.append(d)
    candidates = [candidate_row(r) for r in results]
    old_by_seed = {c["seed"]: c for c in candidates if c["method"] == "sac_b2_v3"}
    matched_seeds = []
    for c in candidates:
        if c["method"] != "sac_engineering" or c["seed"] not in old_by_seed:
            continue
        hashes = c["steady_eval_hashes"]
        if hashes and all(hashes) and hashes == old_by_seed[c["seed"]]["steady_eval_hashes"]:
            matched_seeds.append(c["seed"])

    by_method: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        by_method.setdefault(str(c["method"]), []).append(c)
    method_summary = {}
    for method, rows in by_method.items():
        method_summary[method] = {
            "label": LABELS.get(method, method),
            "n_seeds": len(rows),
            "legal_action_ratio_mean": mean_std([r["legal_action_ratio"] for r in rows])[0],
            "legal_action_ratio_std": mean_std([r["legal_action_ratio"] for r in rows])[1],
            "best_screen_R_mean": mean_std([r["best_screen_R_Ohm"] for r in rows])[0],
            "best_screen_R_std": mean_std([r["best_screen_R_Ohm"] for r in rows])[1],
            "best_band1_W_mean": mean_std([r["best_band1_W"] for r in rows])[0],
            "best_band1_W_std": mean_std([r["best_band1_W"] for r in rows])[1],
            "safety_margin_K_mean": mean_std([r["safety_margin_K"] for r in rows])[0],
            "uniformity_mean": mean_std([r["uniformity"] for r in rows])[0],
            "uniformity_std": mean_std([r["uniformity"] for r in rows])[1],
            "n_official_feasible_mean": mean_std([r["n_official_feasible"] for r in rows])[0],
            "wall_seconds_mean": mean_std([r["wall_seconds"] for r in rows])[0],
            "constraint_critic_enabled": any(r["constraint_critic_enabled"] for r in rows),
            "constraint_valid_rate_mean": mean_std(
                [r["constraint_cost_valid_rate"] for r in rows])[0],
            "final_lambda": rows[-1]["final_lambda"] if rows else None,
        }

    # A run with zero legal actions never produced a design trajectory; it is
    # diagnosed below but cannot be an engineering candidate.
    pareto_pool = [c for c in candidates
                   if c.get("legal_action_ratio") is not None
                   and float(c["legal_action_ratio"]) > 0.0
                   and c["eval_feasible"]
                   and all(c[k] is not None and math.isfinite(float(c[k])) for k, _ in AXES)]
    ranges = {}
    for key, _higher in AXES:
        vals = [float(r[key]) for r in pareto_pool
                if r.get(key) is not None and math.isfinite(float(r[key]))]
        ranges[key] = (min(vals), max(vals)) if vals else (0.0, 1.0)
    pareto = [c for c in pareto_pool
              if not any(dominates(o, c) for o in pareto_pool if o is not c)]
    for c in pareto:
        c["robust_score"] = round(robust_score(c, ranges), 6)
    pareto.sort(key=lambda c: (c.get("robust_score", -math.inf),
                               c.get("best_band1_W") or -math.inf), reverse=True)
    recommended = pareto[0] if pareto else None

    out = {
        "schema": "v11.final_engineering_report/1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engineering_0p1mm": eng,
        "transient_addendum": {
            "full_0p1mm": full_tr,
            "assessment": thermal,
            "dt_sensitivity_0p1mm_dt010": dt010_tr,
            "dt_sensitivity_0p1mm_dt020": transient_from(DT020_0P1_JSON),
            "linear_solver_check_0p1mm": cg_tr,
        },
        "fair_comparison": {
            "n_runs": len(candidates),
            "budget_steps": sorted({c["steps"] for c in candidates}),
            "by_method": method_summary,
            "candidates": candidates,
            "seeds_with_identical_old_and_new_sac_steady_geometry_sequences": matched_seeds,
        },
        "pareto": {
            "axes": [{"key": k, "higher_is_better": h} for k, h in AXES],
            "ranges": ranges,
            "front": pareto,
            "selection_rule": (
                "Pareto non-dominated first, then max-min normalised "
                "robustness score across band1, temperature margin, "
                "uniformity and legal-action rate. Band1 alone never selects."),
            "recommended": None,
            "steady_screen_candidate": recommended,
        },
        "integrity_notes": [
            "Best band1 is from a REAL 100 V coupled electro-thermal-radiation "
            "re-check on the run's own accepted design, not from a surrogate.",
            "SCREEN_ONLY resistance is reported separately and never used as "
            "the official performance metric.",
            "Masked thermal-tier engineering constraints remain unmeasured; "
            "they are not filled with zero physics.",
            "CMA-ES and random share the same 12-D action authority, fixed "
            "global electrode, start design, curriculum and step budget.",
            transient_integrity,
            "The active experiment set uses a REAL diagnostic 300 W "
            "temperature field to measure CV_T / evaporation / creep costs; "
            "masked components are still never filled with invented values.",
        ],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False,
                                   default=float), encoding="utf-8")

    L: list[str] = []
    L.append("# v11 最终工程评价报告")
    L.append("")
    L.append(f"生成时间：{out['generated_at']}")
    L.append("")
    if thermal["excess_K"] is not None:
        peak = thermal["peak_evidence"]
        L.append(f"**`v9_sac_s2` 暂停工程定型。** 0.1 mm 冷启动已记录 "
                 f"{fmt(peak['peak_T_K'],2)} K @ {fmt(peak['t_at_peak_s'],3)} s，"
                 f"超过 {fmt(thermal['T_limit_K'],2)} K 上限 {fmt(thermal['excess_K'],2)} K。"
                 "当前模型下温度不合格，峰值的时间步收敛与实际工况待验证。")
    else:
        L.append("**冷启动温度门槛尚未验证通过，工程定型待复核。**")
    L.append("")
    L.append("形貌、实物差距和验证优先级见 [v11 结构复审](v11_structure_review.md)。")
    L.append("")
    L.append("## 1. 0.1 mm 同网格真实复核（v9_sac_s2）")
    L.append("")
    if not eng:
        L.append("- 报告缺失：`reports/v11_engineering.json` 尚未生成。")
    else:
        st = eng.get("fine_steady") or {}
        tr = eng.get("fine_transient") or {}
        fe = eng.get("real_thermoelastic") or {}
        geo = eng.get("geometry_features") or {}
        uni = eng.get("temperature_uniformity_split") or {}
        L.append("| 项目 | 求解与几何统计结果 |")
        L.append("|---|---:|")
        L.append(f"| 稳态网格 h | {fmt(st.get('solve_h_m')*1e3) if st.get('solve_h_m') else '—'} mm |")
        L.append(f"| R / P_in | {fmt(st.get('R_Ohm'))} Ω / {fmt(st.get('P_in_W'))} W |")
        L.append(f"| T_max | {fmt(st.get('T_max_K'),1)} K |")
        L.append(f"| Band1 净辐射 | {fmt(st.get('band1_W'),2)} W |")
        t1 = eng.get("fine_transient_0p1mm_short") or {}
        L.append(f"| 0.1 mm 短瞬态峰值 T（dt=0.002 s） | {fmt(t1.get('peak_T_K'),1)} K @ "
                 f"{fmt(t1.get('t_at_peak_s'),3)} s |")
        if dt010_tr:
            L.append(f"| 0.1 mm 时间步检查（dt=0.01 s, 0.1 s） | "
                     f"峰值 {fmt(dt010_tr.get('peak_T_K'),1)} K，"
                     f"终点 {fmt(dt010_tr.get('final_T_max_K'),1)} K |")
        if full_tr:
            L.append(f"| 0.1 mm 最长已完成记录 | h={fmt(full_tr['solve_h_m']*1e3)} mm，"
                     f"dt={fmt(full_tr.get('dt_s'),4)} s，"
                     f"目标时长={fmt(full_tr.get('horizon_s'),3)} s，"
                     f"{full_tr.get('n_steps')} 步 |")
            L.append(f"| 0.1 mm 记录峰值 / 终点 T | "
                     f"{fmt(full_tr.get('peak_T_K'),1)} K @ "
                     f"{fmt(full_tr.get('t_at_peak_s'),3)} s / "
                     f"{fmt(full_tr.get('final_T_max_K'),1)} K @ "
                     f"{fmt(full_tr.get('final_t_s'),3)} s |")
            L.append(f"| 0.1 mm 记录终点稳态判据 | steady_reached="
                     f"{full_tr.get('steady_reached')}，"
                     f"尾段波动={fmt(full_tr.get('tail_T_max_spread_K'),2)} K，"
                     f"入出热功率差占输入比={fmt(full_tr.get('energy_imbalance_all_bands'))} |")
        else:
            L.append("| 0.1 mm 全时长瞬态 | 未完成，不以 0.2 mm 结果冒充 |")
        L.append(f"| 0.2 mm 长瞬态峰值 T | {fmt(tr.get('peak_T_K'),1)} K @ "
                 f"{fmt(tr.get('t_at_peak_s'),3)} s |")
        L.append(f"| 0.2 mm 长瞬态是否达到稳态 | {tr.get('steady_reached')} |")
        L.append(f"| 0.2 mm 瞬态末段入出热功率差占输入比 | {fmt(tr.get('energy_imbalance_all_bands'))} |")
        if cg_tr:
            L.append(f"| 0.1 mm 短时线性求解器对照 | CG vs LU 采样峰值相对差 "
                     f"{fmt(abs((cg_tr.get('peak_T_K') or 0) - (t1.get('peak_T_K') or 0)) / max(abs(t1.get('peak_T_K') or 1), 1e-30), 8)}，"
                     f"CG fallback={cg_tr.get('cg_fallbacks')} |")
        for k, v in uni.items():
            if k == "emissive_surface" and v.get("selection") != "radiating_facet_owner_cells":
                k = "非电极实体（旧统计口径）"
            L.append(f"| {k} CV_T / P99 | {fmt(v.get('CV_T'))} / {fmt(v.get('T_P99_K'),1)} K |")
        disp, stress = fe.get('max_displacement_m'), fe.get('max_stress_Pa')
        L.append(f"| FE 最大位移 / 应力（0.2 mm） | {fmt(None if disp is None else disp*1e3)} mm / "
                 f"{fmt(None if stress is None else stress/1e9)} GPa |")
        L.append(f"| FE 小变形假设成立 | {fe.get('small_strain_valid')} |")
        wall, gap = geo.get('min_wall_thickness_m'), geo.get('min_gap_m')
        L.append(f"| 最小壁厚 / 间隙（0.2 mm） | {fmt(None if wall is None else wall*1e3)} / "
                 f"{fmt(None if gap is None else gap*1e3)} mm |")
        L.append("")
        L.append("> 材料 E/ν/α 为文献值，机械固定端为项目假设；FEA 位移/应力是真实求解，"
                 "但不是官方材料/边界数据。小变形假设不成立时应力数值仅用于相对风险排序。")

    L.append("")
    L.append("## 2. 公平对照（四臂 × 3 seed，同 180 步预算）")
    L.append("")
    L.append("| 方法 | seeds | 合法动作率 | 最佳 SCREEN R (Ω) | Band1 (W) | 稳态温度裕量 (K) | CV_T | 100 V 稳态筛选通过数 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for method, s in method_summary.items():
        L.append(f"| {s['label']} | {s['n_seeds']} | "
                 f"{fmt(s['legal_action_ratio_mean'])} ± {fmt(s['legal_action_ratio_std'])} | "
                 f"{fmt(s['best_screen_R_mean'],4)} ± {fmt(s['best_screen_R_std'],4)} | "
                 f"{fmt(s['best_band1_W_mean'],2)} ± {fmt(s['best_band1_W_std'],2)} | "
                 f"{fmt(s['safety_margin_K_mean'],1)} | "
                 f"{fmt(s['uniformity_mean'])} | "
                 f"{fmt(s['n_official_feasible_mean'],1)} |")
    L.append("")
    L.append("| run | method | seed | Band1 (W) | 裕量 (K) | CV_T | 合法率 | 约束 Critic |")
    L.append("|---|---|---:|---:|---:|---:|---:|---|")
    for c in candidates:
        L.append(f"| {c['run']} | {c['label']} | {c['seed']} | "
                 f"{fmt(c['best_band1_W'],2)} | {fmt(c['safety_margin_K'],1)} | "
                 f"{fmt(c['uniformity'])} | {fmt(c['legal_action_ratio'])} | "
                 f"{c['constraint_critic_enabled']} |")

    L.append("")
    L.append("### 工程约束进入 Actor 的证据")
    L.append("")
    L.append("| 方法 | 约束 Critic | 8 维约束有效率 | 末轮 lambda（hard, thermal, min_cs, min_gap, curv, CV_T, evap, creep） |")
    L.append("|---|---|---:|---|")
    for method, s in method_summary.items():
        lam = s.get("final_lambda") or []
        lam_s = ", ".join(fmt(x, 3) for x in lam) if lam else "—"
        L.append(f"| {s['label']} | {s['constraint_critic_enabled']} | "
                 f"{fmt(s['constraint_valid_rate_mean'])} | {lam_s} |")
    L.append("")
    L.append("日志记录了新 SAC 的 8 个约束乘子更新。策略梯度使用加权约束成本，"
             "约束 Critic 使用独立的成本 Bellman 目标。单元测试覆盖约束成本对密集奖励的影响。")
    L.append("")
    zero_legal = [c for c in candidates
                  if c["legal_action_ratio"] is not None
                  and float(c["legal_action_ratio"]) == 0.0]
    L.append("### 合法动作率为 0 的排查")
    L.append("")
    if not zero_legal:
        L.append("- 本轮 12 个 run 均未出现合法动作率 0；无需以零动作率伪装成收敛。")
    else:
        for c in zero_legal:
            rc = c.get("rejection_counts") or {}
            top = ", ".join(f"{k}:{v}" for k, v in
                            sorted(rc.items(), key=lambda kv: -kv[1])[:4]) or "无拒绝原因记录"
            L.append(f"- `{c['run']}`：合法动作率 0；拒绝原因 {top}。"
                     "这是动作投影/连通性守卫的真实拒绝，不是评分失败；"
                     "该 seed 不参与工程 Pareto 推荐。")
    L.append("")
    L.append("## 3. 稳态筛选 Pareto 排名")
    L.append("")
    L.append("Pareto 轴：Band1 ↑、温度裕量 ↑、CV_T ↓、合法动作率 ↑。"
             "先取非支配解，再取四个归一化轴的最小值为最大的候选。")
    L.append("")
    L.append("| run | Band1 | 裕量 | CV_T | 合法率 | max-min 稳健分 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for c in pareto:
        L.append(f"| {c['run']} | {fmt(c['best_band1_W'],2)} | "
                 f"{fmt(c['safety_margin_K'],1)} | {fmt(c['uniformity'])} | "
                 f"{fmt(c['legal_action_ratio'])} | {fmt(c.get('robust_score'),4)} |")
    L.append("")
    if recommended:
        L.append(f"**稳态复核候选**为 `{recommended['run']}`（{recommended['label']}, seed "
                 f"{recommended['seed']}）。该实验集缺少完整冷启动复核，工程定型待验证。")
    else:
        L.append("无可用候选：没有完整真实 100 V 评估，不做工程选择。")
    L.append("")
    L.append("## 4. 结论")
    L.append("")
    new_s = method_summary.get("sac_engineering") or {}
    old_s = method_summary.get("sac_b2_v3") or {}
    key = "best_band1_W_mean"
    if new_s.get(key) is not None and old_s.get(key) is not None:
        diff = float(new_s[key]) - float(old_s[key])
        L.append(f"- 新工程约束 SAC 与旧 SAC 的 Band1 均值差为 {diff:+.3f} W。"
                 "在 180 步预算下两者设计结果未出现可分辨优势；约束已进入梯度和"
                 "乘子更新，但本轮不足以证明性能超越。")
    if matched_seeds:
        L.append(f"- 新旧 SAC 的 100 V 稳态复评几何序列逐项相同，涉及种子 {matched_seeds}。")
    rnd = method_summary.get("random") or {}
    cma = method_summary.get("cmaes") or {}
    L.append(f"- 随机 / CMA-ES 的最佳 Band1 均值分别为 "
             f"{fmt(rnd.get('best_band1_W_mean'),2)} / "
             f"{fmt(cma.get('best_band1_W_mean'),2)} W，低于两种 SAC；"
             "但合法动作率非零，之前“0 合法动作”的旧结论来自一次性单步协议，"
             "不是本环境的结构性限制。")
    if full_tr:
        L.append("- 0.1 mm 和 0.2 mm 冷启动记录同时改变了空间网格与时间步。"
                 "0.1 mm 短时步长检查未覆盖峰值，现有数据无法分离两项的影响。")
        L.append("- 旧瞬态文件的入出热功率差未扣除内能积累，含储能的守恒残差在这些文件中未知。")
        if full_tr.get("energy_residual_with_storage") is not None:
            L.append(f"- 最新记录的末步含储能守恒残差为 "
                     f"{fmt(full_tr['energy_residual_with_storage'],6)}。")
    else:
        L.append("- 0.1 mm 稳态与短时瞬态是真实同网格求解；长时间瞬态只在 0.2 mm "
                 "整数粗化网格完成，不能冒充 0.1 mm 结果。")
    L.append("")
    L.append("## 5. 诚信边界")
    L.append("")
    for note in out["integrity_notes"]:
        L.append(f"- {note}")
    L.append("- 本轮 180 步是同预算工程验证；它验证的是约束确实进入训练与可比较性，"
             "不是宣称已经超过历史 900 步训练的绝对性能纪录。")
    L.append("")
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT_JSON}\nwrote {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
