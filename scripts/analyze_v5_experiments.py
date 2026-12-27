"""v5 fair comparison: four action mechanisms, one verified start, one budget.

Reads ONLY real result JSONs from ``runs/official_rl_train/v5_experiments``.
The structured-perturbation result (``branch_stubs``) is reported as a
SEPARATE prior fact and is never attributed to RL.
"""
from __future__ import annotations

import json
import math
import os
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(os.environ.get("V5_EXP_DIR")
           or (ROOT / "runs" / "official_rl_train" / "v5_experiments"))
# Final comparison may draw each arm from a different honest source:
# fixed topology action rerun, full-budget original SAC rerun, short-budget
# global search, and the completed local-random arm.  Search them in order
# and take the first directory that actually contains that arm.
EXP_DIRS = [Path(x) for x in os.environ.get(
    "V5_EXP_DIRS", str(EXP)).split(os.pathsep) if x]
STEM = os.environ.get("V5_OUT_STEM") or "v5_fair_comparison"
OUT = ROOT / "reports" / f"{STEM}.json"
OUT_MD = ROOT / "reports" / f"{STEM}.md"
SURFACE = ROOT / "reports" / "s1_response_surface.json"

ARMS = {
    "local_random": ("v5_local_random", "ordinary local random perturbation"),
    "global_search": ("v5_global_search", "existing global search"),
    "sac_original": ("v5_sac_original", "original SAC action mechanism"),
    "sac_topology": ("v5_sac_topology", "topology-preserving SAC actions"),
}


def _load(prefix: str) -> list[dict[str, Any]]:
    for directory in EXP_DIRS:
        paths = sorted(directory.glob(f"{prefix}_s*.json"))
        if paths:
            return [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    return []


def _mean(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return statistics.fmean(xs) if xs else None


def _std(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return statistics.pstdev(xs) if len(xs) > 1 else (0.0 if xs else None)


def _norm_hash(value: Any) -> str:
    return str(value or "").split(":")[-1][:20]


def _metrics(r: dict[str, Any]) -> dict[str, Any]:
    evals = list(r.get("official_100v_evaluations") or [])
    v5 = r.get("v5") or {}
    # New runs tag the pre-action baseline; older v5 runs labelled the
    # POST-action first re-check as "step 0".  Never treat the latter as a
    # start prior: classify by tag, not by the step number.
    start = [e for e in evals
             if str(e.get("tag") or "") == "start_before_action"]
    post = [e for e in evals if e not in start]
    feas = [e for e in evals if e.get("feasible")]
    post_feas = [e for e in post if e.get("feasible")]
    start_hashes = {_norm_hash((r.get("initialization") or {}).get(
        "geometry_hash"))}
    start_hashes |= {_norm_hash(e.get("design_geometry_hash")) for e in start}
    start_hashes.discard("")
    unique_new: dict[str, dict[str, Any]] = {}
    for e in post_feas:
        h = _norm_hash(e.get("design_geometry_hash"))
        if h and h not in start_hashes:
            unique_new.setdefault(h, e)
    with_b1 = [e for e in post_feas if e.get("P_rad_band1_W") is not None]
    best = max(with_b1, key=lambda e: float(e["P_rad_band1_W"])) \
        if with_b1 else None
    new_b1 = [float(e["P_rad_band1_W"]) for e in unique_new.values()
              if e.get("P_rad_band1_W") is not None]
    phys = r.get("physics_cost") or {}
    failed: dict[str, int] = {}
    for e in evals:
        if e.get("feasible"):
            continue
        checks = e.get("checks") or {}
        keys = [k for k, v in checks.items() if v is False]
        if not keys:
            keys = [str(e.get("status") or "UNKNOWN")]
        for k in keys:
            failed[k] = failed.get(k, 0) + 1
    return {
        "failed_check_counts": failed,
        "run": r.get("run_id"),
        "seed": r.get("seed"),
        "method": r.get("method"),
        "status": r.get("status"),
        "stop_reason": r.get("stop_reason"),
        "action_mode": v5.get("action_mode"),
        "init": (r.get("initialization") or {}).get("candidate_id"),
        "steps": r.get("steps_executed"),
        "steps_planned": r.get("steps_planned"),
        "n_rechecks": len(evals),
        "n_feasible": len(feas),
        "feasible_recheck_fraction": (len(feas) / len(evals) if evals else None),
        "n_feasible_baseline_recorded": sum(1 for e in start if e.get("feasible")),
        "recheck_label_semantics": (
            "explicit pre-action baseline" if start else
            "legacy v5: step_00000 is the FIRST POST-ACTION re-check"),
        "n_new_feasible_after_start": len(unique_new),
        "n_new_feasible_after_step0": len(unique_new),
        "new_feasible_hashes": sorted(unique_new),
        "n_feasible_post_action_rechecks_including_repeats": len(post_feas),
        "rejection_counts": v5.get("rejection_counts") or {},
        "n_rejected": int(v5.get("n_rejected_actions") or 0),
        "best_band1_W": float(best["P_rad_band1_W"]) if best else None,
        "best_new_band1_W": max(new_b1) if new_b1 else None,
        "best_band1_T_max_K": (float(best["T_max_K"])
                               if best and best.get("T_max_K") else None),
        "best_band1_margin_K": (float(best["safety_margin_K"])
                                if best and best.get("safety_margin_K")
                                is not None else None),
        "best_band1_step": int(best["step"]) if best else None,
        "best_band1_geometry_hash": (best or {}).get("design_geometry_hash"),
        "total_pde": (int(phys.get("n_env_steps") or 0)
                      + int(phys.get("candidate_selection_solves") or 0)
                      + int(phys.get("official_100v_solves") or 0)
                      + int(phys.get("diagnostic_300w_solves") or 0)),
        "wall_seconds": r.get("wall_seconds"),
        "final_shape": r.get("final_shape"),
    }


def main() -> None:
    arms = {k: [_metrics(r) for r in _load(p)] for k, (p, _) in ARMS.items()}
    if not any(arms.values()):
        raise SystemExit(f"no v5 results under {EXP}")
    summary = {}
    for arm, rows in arms.items():
        def col(key):
            return [r.get(key) for r in rows]
        summary[arm] = {
            "description": ARMS[arm][1],
            "n_runs": len(rows),
            "n_with_feasible": sum(1 for r in rows if r["n_feasible"] > 0),
            "executed_steps": {
                "values": col("steps"),
                "mean": _mean(col("steps")),
                "min": min((int(x) for x in col("steps")
                            if x is not None), default=None),
                "max": max((int(x) for x in col("steps")
                            if x is not None), default=None)},
            "planned_steps": {
                "values": sorted({x for x in col("steps_planned")
                                  if x is not None})},
            "n_100v_rechecks": {
                "values": col("n_rechecks"),
                "mean": _mean(col("n_rechecks"))},
            "status_counts": {
                k: sum(1 for r in rows if r["status"] == k)
                for k in sorted({r["status"] for r in rows if r["status"]})},
            "stop_reasons": {
                k: sum(1 for r in rows if r.get("stop_reason") == k)
                for k in sorted({r.get("stop_reason") for r in rows
                                 if r.get("stop_reason")})},
            "feasible_recheck_fraction": {
                "mean": _mean(col("feasible_recheck_fraction")),
                "std": _std(col("feasible_recheck_fraction"))},
            "n_new_feasible_after_step0": {
                "total": sum(int(r["n_new_feasible_after_step0"]) for r in rows),
                "values": col("n_new_feasible_after_step0")},
            "best_band1_W": {"mean": _mean(col("best_band1_W")),
                             "std": _std(col("best_band1_W")),
                             "values": col("best_band1_W")},
            "best_new_band1_W": {"mean": _mean(col("best_new_band1_W")),
                                 "values": col("best_new_band1_W")},
            "best_band1_margin_K": {
                "mean": _mean(col("best_band1_margin_K"))},
            "n_rejected": {"mean": _mean(col("n_rejected"))},
            "rejection_counts": {
                k: sum(r["rejection_counts"].get(k, 0) for r in rows)
                for k in sorted({k for r in rows
                                 for k in r["rejection_counts"]})},
            "failed_physics_checks": {
                k: sum(r["failed_check_counts"].get(k, 0) for r in rows)
                for k in sorted({k for r in rows
                                 for k in r["failed_check_counts"]})},
            "total_pde": {"mean": _mean(col("total_pde"))},
            "wall_seconds": {"mean": _mean(col("wall_seconds"))},
            "runs": rows,
        }

    surf = json.loads(SURFACE.read_text(encoding="utf-8")) \
        if SURFACE.exists() else {}
    tq = (surf.get("summary") or {}).get("temperature_qualified") or []
    struct = max(tq, key=lambda r: r.get("P_band1_W") or 0.0) if tq else None
    prior = {
        "source": "structured physics perturbation (s1_response_surface)",
        "candidate": (struct or {}).get("candidate"),
        "band1_W": (struct or {}).get("P_band1_W"),
        "T_max_K": (struct or {}).get("T_max_K"),
        "not_an_rl_result": True,
        "note": ("branch_stubs was produced by the v4 response surface, "
                 "never by an RL step. It is reported only as a prior fact."),
    }
    base = next((r for r in tq if r.get("candidate") == "s1_base"), None)
    s1_b1 = float(base.get("P_band1_W")) if base and base.get("P_band1_W") \
        else None
    for arm, s in summary.items():
        b = s["best_new_band1_W"]["mean"]
        s["best_new_gain_vs_s1_pct"] = (
            (b / s1_b1 - 1.0) * 100.0
            if b is not None and s1_b1 else None)
    if base and struct and base.get("P_band1_W"):
        prior["gain_over_s1_pct"] = (
            (struct["P_band1_W"] / base["P_band1_W"] - 1.0) * 100.0)

    out = {
        "schema": "official_rl.v5_fair_comparison/2",
        "budget_steps": 400,
        "matched_physical_budget": {
            "official_100v_rechecks_per_run": 5,
            "solve_lattice_m": 0.0002,
            "common_start": "s1_series_box",
            "note": ("Global search needs ~200 s per proposal step at the "
                     "0.1 mm design lattice; it uses 5 steps with a 100 V "
                     "re-check at every step.  Other arms use 400 steps "
                     "with five 100 V re-checks.  The matched budget is the "
                     "FULL 100 V coupled solves, not the cheap proposal count."),
        },
        "source_dirs": [str(p) for p in EXP_DIRS],
        "common_start": "s1_series_box",
        "arms": summary,
        "structured_perturbation_prior": prior,
        "rules": {
            "feasible": ("REAL 100 V coupled solve, status OK, T<3273.15 K, "
                         "exact 296400 cells, single connectivity, rankable "
                         "coarse guard"),
            "metric": "verified 0-3 um band1 net power, relative ranking only",
            "never_counted_as_rl": [
                "step-0 S1 start", "response-surface branch_stubs",
                "cold screen resistance", "300 W diagnostic temperature"],
        },
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    _md(out)
    print(OUT_MD)


def _md(d: dict[str, Any]) -> None:
    arms = d["arms"]
    prior = d["structured_perturbation_prior"]
    L = [
        "# v5 公平对照：四种动作机制，同一可行起点",
        "",
        "数据源：" + "、".join(f"`{p}`" for p in d.get("source_dirs", []))
        + "；四臂均从真实可行的 `s1_series_box` 出发，"
        f"同一 0.2 mm 求解格，同一**完整 100 V 复评预算（每 run "
        f"{d.get('matched_physical_budget', {}).get('official_100v_rechecks_per_run', 5)} 次）**。"
        "全局搜索每步约 200 s，故只执行 5 个廉价提案步但每步复评；"
        "其余臂执行 400 个廉价提案步、每 100 步复评。成本列如实披露差异。",
        "",
        "| 臂 | 运行 | 计划/实跑步数 | 100V复评 | 状态 | 可行复评率 | step>0 新可行 | 新可行最佳 band1 (W) | 相对 S1 | 温度裕量 (K) | 拒绝动作 | 总 PDE |",
        "|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def f(x, n=2):
        return "—" if x is None else f"{float(x):.{n}f}"
    for arm, s in arms.items():
        steps = "/".join("—" if x is None else str(int(x))
                         for x in s["executed_steps"]["values"])
        planned = "/".join(str(int(x)) for x in s["planned_steps"]["values"]) \
            or "—"
        status = ", ".join(f"{k}×{v}"
                           for k, v in s["status_counts"].items()) or "—"
        L.append(
            f"| {s['description']} | {s['n_runs']} | {planned}/{steps} | "
            f"{f(s['n_100v_rechecks']['mean'], 0)} | {status} | "
            f"{f(s['feasible_recheck_fraction']['mean'], 3)} | "
            f"{s['n_new_feasible_after_step0']['total']} | "
            f"{f(s['best_new_band1_W']['mean'])} | "
            f"{f(s['best_new_gain_vs_s1_pct'])}% | "
            f"{f(s['best_band1_margin_K']['mean'], 1)} | "
            f"{f(s['n_rejected']['mean'], 1)} | "
            f"{f(s['total_pde']['mean'], 0)} |")
    total_new = sum(s["n_new_feasible_after_step0"]["total"]
                    for s in arms.values())
    total_runs = sum(s["n_runs"] for s in arms.values())
    early = [
        f"{arm}: {s['stop_reasons']}"
        for arm, s in arms.items() if s["stop_reasons"]
    ]
    L += [
        "",
        "## 关键判定",
        "",
        f"- 全体 {total_runs} 次运行在 step>0 之后的新可行结构数：**{total_new}**。",
        "- 计划/实跑步数按每个结果 JSON 的 `steps_planned`/`steps_executed` 如实列出；"
        "全局搜索臂按完整物理复评预算匹配，而不是按廉价提案步数匹配。"
        + ("提前停止：" + "；".join(early) + "。这些运行未跑满计划步数，"
           "不能把更低成本解释为更高效率。" if early else "本次无提前停止。"),
        "- 起点可行性来自独立 S1 复核，不靠任何臂的 step 0 复评。"
        "旧 v5 结果的 `step_00000` 实际是**第一次动作之后**的复评；"
        "新结果显式记录 `start_before_action`。新可行结构按几何 hash "
        "排除所有起点/基线 hash，重复复评不算发现。",
        f"- 结构化扰动的 `{prior.get('candidate')}` band1="
        f"{f(prior.get('band1_W'))} W"
        + (f"（比 S1 高 {prior['gain_over_s1_pct']:.2f}%）"
           if prior.get("gain_over_s1_pct") else "")
        + "，来自响应面，不是 RL 创新。",
        "",
        "## 拒绝原因（动作有效性证据）",
        "",
    ]
    for arm, s in arms.items():
        rc = s["rejection_counts"]
        fc = s["failed_physics_checks"]
        L.append(f"- {s['description']}：动作拒绝 "
                 + (", ".join(f"{k}={v}" for k, v in rc.items())
                    if rc else "无")
                 + "；真实 100 V 复评失败项 "
                 + (", ".join(f"{k}={v}" for k, v in fc.items())
                    if fc else "无"))
    L += [
        "",
        "## 口径",
        "",
        "- 可行 = 真实 100 V 耦合 status OK、T_max<3273.15 K、296400 格、单连通、粗化守护可排序。",
        "- band1 = 该可行解在 h=0.2 mm、n_rays=4、far_field=4 下的 0–3 μm 净出射，仅作相对排序。",
        "- 冷态筛选电阻、300 W 诊断温度、超温迭代温度不作为性能或可行性结论。",
        "- 电极导热 NOT_MODELED；D8 盒包络与端点接触仍是未验证假设。",
        "",
    ]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
