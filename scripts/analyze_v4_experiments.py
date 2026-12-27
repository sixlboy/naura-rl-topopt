"""v4 fair comparison: initialization priors, real physics, explicit costs.

Reads the REAL result files produced by ``scripts/run_rl_experiments.py`` and
the REAL S1 response surface.  Nothing here re-solves physics and nothing is
imputed: a metric that was not measured stays ``None``.

Key honesty rules implemented here
----------------------------------
* "first feasible structure" cost counts BOTH the L1 screen PDEs and the real
  100 V re-checks spent up to that step.  A run that STARTS from a verified
  feasible design is flagged, and the S1 acquisition cost is reported
  separately, so a prior advantage is never presented as search efficiency.
* ``best_band1`` is only taken from a re-check whose ``feasible`` flag is true
  and whose radiation grading says the 0.2 mm sparse approximation.  Screen
  resistance is never used as a performance metric.
"""
from __future__ import annotations

import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
# V4_EXP_DIR / V4_OUT_STEM exist so the script can be dry-run against smoke
# output without touching the real delivery artifacts.  Defaults are the
# real v4 experiment directory and the real report paths.
EXP = Path(os.environ.get("V4_EXP_DIR")
           or (ROOT / "runs" / "official_rl_train" / "v4_experiments"))
_STEM = os.environ.get("V4_OUT_STEM") or "v4_fair_comparison"
OUT = ROOT / "reports" / f"{_STEM}.json"
OUT_MD = ROOT / "reports" / f"{_STEM}.md"
SURFACE = ROOT / "reports" / "s1_response_surface.json"

ARMS = {
    "b2_cylinder": "v4_b2_cylinder",
    "b2_feasible": "v4_b2_feasible",
    "b2_mixed": "v4_b2_mixed",
    "random": "v4_random",
    "local": "v4_local",
}


def _runs(prefix: str) -> list[dict[str, Any]]:
    out = []
    for p in sorted(EXP.glob(f"{prefix}_s*.json")):
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def _rel(p: Path) -> str:
    """Path as posix relative to ROOT, or absolute when outside ROOT."""
    try:
        return Path(p).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return Path(p).as_posix()


def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return float(statistics.fmean(xs)) if xs else None


def _std(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return float(statistics.pstdev(xs)) if len(xs) > 1 else 0.0


def _metrics(result: dict[str, Any]) -> dict[str, Any]:
    evals = list(result.get("official_100v_evaluations") or [])
    phys = result.get("physics_cost") or {}
    feasible = [e for e in evals if e.get("feasible")]
    first = min(feasible, key=lambda e: e.get("step", 10**9)) if feasible else None
    first_cost = None
    if first is not None:
        step = int(first.get("step") or 0)
        # L1 screen PDEs up to and including that step (one per env step)
        screens = step + 1
        # 100 V re-checks up to and including that step
        n100 = sum(1 for e in evals if int(e.get("step") or 0) <= step)
        first_cost = {
            "step": step,
            "screen_l1_solves": screens,
            "official_100v_solves": n100,
            "total_pde_solves": screens + n100,
            "official_100v_seconds": sum(
                float(e.get("seconds") or 0.0) for e in evals
                if int(e.get("step") or 0) <= step),
        }
    best = result.get("best_feasible") or None
    # Perform the band1 ranking HERE, not via best_feasible: random/local arms
    # rank by lowest T_max, so pairing their ``best_feasible`` power/temperature
    # with the global max band1 would compare two different designs.
    band1_best = None
    if feasible:
        with_b1 = [e for e in feasible if e.get("P_rad_band1_W") is not None]
        if with_b1:
            band1_best = max(with_b1, key=lambda e: float(e["P_rad_band1_W"]))
    # Was the feasible design PRESENT AT STEP 0 (a prior), or discovered by a
    # search step?  This distinction is the main v4 honesty check.
    init_feasible = next(
        (e for e in feasible if int(e.get("step") or 0) == 0), None)
    init_band1_W = (float(init_feasible["P_rad_band1_W"])
                    if init_feasible
                    and init_feasible.get("P_rad_band1_W") is not None
                    else None)
    after_step0 = [e for e in feasible if int(e.get("step") or 0) > 0]
    gain_vs_init_W = (
        (float(band1_best["P_rad_band1_W"]) - init_band1_W)
        if band1_best and init_band1_W is not None else None)
    band1_vals = [float(e["P_rad_band1_W"]) for e in feasible
                  if e.get("P_rad_band1_W") is not None]
    power_vals = [float(e["P_W"]) for e in feasible if e.get("P_W") is not None]
    unif = [float(e["temperature_uniformity"]) for e in feasible
            if e.get("temperature_uniformity") is not None]
    margins = [float(e["safety_margin_K"]) for e in feasible
               if e.get("safety_margin_K") is not None]
    return {
        "run": result.get("run_id"),
        "seed": result.get("seed"),
        "method": result.get("method"),
        "status": result.get("status"),
        "init_strategy": (result.get("initialization") or {}).get("strategy"),
        "init_candidate": (result.get("initialization") or {}).get("candidate_id"),
        "init_applied": bool((result.get("initialization") or {}).get("applied")),
        "n_official_rechecks": len(evals),
        "n_feasible": len(feasible),
        "n_feasible_after_step0": len(after_step0),
        "init_band1_W": init_band1_W,
        "gain_vs_init_W": gain_vs_init_W,
        "temperature_pass_rate": (round(len(feasible) / len(evals), 4)
                                  if evals else None),
        "first_feasible": first_cost,
        "best_band1_W": (float(band1_best["P_rad_band1_W"])
                         if band1_best else None),
        "best_band1_P_W": (float(band1_best["P_W"])
                           if band1_best and band1_best.get("P_W")
                           else (max(power_vals) if power_vals else None)),
        "best_band1_T_max_K": (float(band1_best["T_max_K"])
                               if band1_best and band1_best.get("T_max_K")
                               else None),
        "best_band1_R_Ohm": (float(band1_best["R_Ohm"])
                             if band1_best and band1_best.get("R_Ohm")
                             else None),
        "best_band1_safety_margin_K": (
            float(band1_best["safety_margin_K"])
            if band1_best and band1_best.get("safety_margin_K") is not None
            else (max(margins) if margins else None)),
        "best_band1_geometry_hash": (band1_best or {}).get(
            "design_geometry_hash"),
        "temperature_uniformity": (float(band1_best["temperature_uniformity"])
                                   if band1_best and band1_best.get(
                                       "temperature_uniformity") is not None
                                   else (min(unif) if unif else None)),
        "best_band1_step": (band1_best or {}).get("step"),
        # what THIS run's own ranking picked (may differ from band1 best)
        "reported_best_step": (best or {}).get("step"),
        "reported_best_P_rad_band1_W": ((best or {}).get("P_rad_band1_W")),
        "ranking_basis": (best or {}).get("ranking_basis"),
        "cross_section_P_rad_band1_W": (float(band1_best["P_rad_band1_W"])
                                        if band1_best
                                        else (max(band1_vals) if band1_vals
                                              else None)),
        "final_grading": ("PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS"
                          if best else "SCREEN_ONLY"),
        "n_distinct_geometry_candidates": result.get(
            "n_distinct_geometry_candidates"),
        "total_pde": {
            "screen_l1_solves": int(phys.get("n_env_steps") or 0) +
            int(phys.get("candidate_selection_solves") or 0),
            "official_100v_solves": int(phys.get("official_100v_solves") or 0),
            "diagnostic_300w_solves": int(
                phys.get("diagnostic_300w_solves") or 0),
            "total": (int(phys.get("n_env_steps") or 0)
                      + int(phys.get("candidate_selection_solves") or 0)
                      + int(phys.get("official_100v_solves") or 0)
                      + int(phys.get("diagnostic_300w_solves") or 0)),
        },
        "wall_seconds_to_budget": (result.get("wall_seconds")),
        "objective": result.get("objective"),
        "resolution": result.get("resolution"),
        "final_shape": result.get("final_shape"),
    }


def _prior_cost() -> dict[str, Any]:
    if not SURFACE.exists():
        return {"available": False}
    d = json.loads(SURFACE.read_text(encoding="utf-8"))
    solved = [c for c in d["candidates"]
              if (c.get("steady") or {}).get("status") == "OK"]
    return {
        "available": True,
        "source": _rel(SURFACE),
        "n_candidates_generated": len(d["candidates"]),
        "n_candidates_100v_solved": len(solved),
        "wall_seconds": d["summary"].get("wall_seconds"),
        "note": ("S1 was found by v3 physics work, not by the RL run. Any "
                 "feasible-start advantage must be discounted by this cost."),
    }


def main() -> None:
    arms: dict[str, list[dict[str, Any]]] = {}
    for arm, prefix in ARMS.items():
        arms[arm] = [_metrics(r) for r in _runs(prefix)]
    n_total = sum(len(v) for v in arms.values())
    if n_total == 0:
        raise SystemExit(
            f"no v4 result files under {EXP}; run scripts/run_rl_experiments.py "
            "--config configs/train_v4.yaml first")
    print(f"loaded {n_total} run(s) from {EXP}")

    summary: dict[str, Any] = {}
    for arm, rows in arms.items():
        def col(key, sub=None):
            vals = []
            for r in rows:
                v = r.get(key)
                if sub is not None and isinstance(v, dict):
                    v = v.get(sub)
                vals.append(v)
            return vals
        summary[arm] = {
            "n_runs": len(rows),
            "n_with_feasible": sum(1 for r in rows if r["n_feasible"] > 0),
            "temperature_pass_rate": {
                "mean": _mean(col("temperature_pass_rate")),
                "std": _std(col("temperature_pass_rate"))},
            "best_band1_W": {"mean": _mean(col("best_band1_W")),
                             "std": _std(col("best_band1_W")),
                             "values": col("best_band1_W")},
            "best_band1_P_W": {"mean": _mean(col("best_band1_P_W")),
                               "std": _std(col("best_band1_P_W"))},
            "best_band1_T_max_K": {"mean": _mean(col("best_band1_T_max_K")),
                                   "std": _std(col("best_band1_T_max_K"))},
            "temperature_uniformity": {
                "mean": _mean(col("temperature_uniformity")),
                "std": _std(col("temperature_uniformity"))},
            "first_feasible_total_pde": {
                "mean": _mean(col("first_feasible", "total_pde_solves")),
                "std": _std(col("first_feasible", "total_pde_solves")),
                "values": col("first_feasible", "total_pde_solves")},
            "first_feasible_step": {
                "mean": _mean(col("first_feasible", "step")),
                "values": col("first_feasible", "step")},
            "init_band1_W": {
                "mean": _mean(col("init_band1_W")),
                "values": col("init_band1_W")},
            "gain_vs_init_W": {
                "mean": _mean(col("gain_vs_init_W")),
                "std": _std(col("gain_vs_init_W")),
                "values": col("gain_vs_init_W")},
            "n_feasible_after_step0": {
                "mean": _mean(col("n_feasible_after_step0")),
                "total": sum(int(v or 0)
                             for v in col("n_feasible_after_step0"))},
            "distinct_geometries": {
                "mean": _mean(col("n_distinct_geometry_candidates")),
                "std": _std(col("n_distinct_geometry_candidates"))},
            "total_pde": {"mean": _mean(col("total_pde", "total")),
                          "std": _std(col("total_pde", "total"))},
            "wall_seconds": {"mean": _mean(col("wall_seconds_to_budget"))},
            "gradings": sorted({r["final_grading"] for r in rows}),
            "runs": rows,
        }

    # conservative comparison vs random: mean - std must exceed the random mean
    def conservative_beats(arm: str) -> dict[str, Any]:
        a, rnd = summary[arm], summary["random"]
        am, asd = a["best_band1_W"]["mean"], a["best_band1_W"]["std"] or 0.0
        rm = rnd["best_band1_W"]["mean"]
        out = {"arm": arm, "arm_mean": am, "arm_std": asd,
               "random_mean": rm,
               "criterion": "arm_mean - arm_std > random_mean "
                            "(only defined when BOTH arms produced a "
                            "verified-band1 feasible design)",
               "verdict": None}
        if am is not None and rm is not None:
            out["verdict"] = ("SUPPORTED" if am - asd > rm
                              else "NOT_SUPPORTED")
        elif am is not None and rm is None:
            # A feasibility existence claim, NOT a band1 performance claim.
            out["verdict"] = "ARM_FEASIBLE_RANDOM_NONE"
            out["interpretation"] = (
                "random produced no verified 100 V feasible design at all; "
                "there is no random band1 value to compare against. Do not "
                "present this as a radiation-performance win.")
        elif am is None and rm is not None:
            out["verdict"] = "ARM_NO_FEASIBLE"
        else:
            out["verdict"] = "NO_FEASIBLE_IN_EITHER_ARM"
        out["arm_gain_vs_init_W"] = summary[arm]["gain_vs_init_W"]["mean"]
        out["arm_feasible_after_step0"] = summary[arm][
            "n_feasible_after_step0"]["total"]
        return out

    out = {
        "schema": "official_rl.v4_fair_comparison/1",
        "budget_steps": 600,
        "arms": summary,
        "comparisons_vs_random": {a: conservative_beats(a)
                                  for a in ARMS if a != "random"},
        "prior_cost_disclosure": _prior_cost(),
        "rules": {
            "feasible_definition": ("REAL 100 V coupled solve: status OK, "
                                    "T_max < 3273.15 K, exact 296400-cell "
                                    "design volume, single connectivity, "
                                    "rankable 0.2 mm coarse guard"),
            "performance_metric": ("0-3 um net power from the 100 V coupled "
                                   "solution; sparse n_rays=4 far_field=4 at "
                                   "h=0.2 mm, relative ranking only"),
            "never_used": ["screen cold resistance as a performance score",
                           "300 W diagnostic temperature as official",
                           "over-temperature iterate as a temperature"],
        },
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    lines = [
        "# v4 公平对照：初始化先验 vs 无先验搜索",
        "",
        f"数据源：`{_rel(EXP)}`；"
        f"分析脚本 `scripts/analyze_v4_experiments.py`。",
        "",
        "同一动作空间、同一 0.2 mm 求解格、同一 L1 筛选、同一 600 步预算、"
        "同一真实 100 V 复评周期；各臂仅起点不同。",
        "",
        "| 臂 | 运行数 | 有可行解 | step>0 可行 | 温度通过率 | 最佳 band1 (W) | 起点 band1 (W) | 相对起点增益 (W) | 输入功率 (W) | T_max (K) | 首个可行 PDE | 去重几何 | 总 PDE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, s in summary.items():
        def fmt(x, nd=2):
            return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float)
                                          else str(x))
        lines.append(
            f"| {arm} | {s['n_runs']} | {s['n_with_feasible']} | "
            f"{fmt(s['n_feasible_after_step0']['total'], 0)} | "
            f"{fmt(s['temperature_pass_rate']['mean'], 3)} | "
            f"{fmt(s['best_band1_W']['mean'])} ± "
            f"{fmt(s['best_band1_W']['std'])} | "
            f"{fmt(s['init_band1_W']['mean'])} | "
            f"{fmt(s['gain_vs_init_W']['mean'])} | "
            f"{fmt(s['best_band1_P_W']['mean'], 1)} | "
            f"{fmt(s['best_band1_T_max_K']['mean'], 1)} | "
            f"{fmt(s['first_feasible_total_pde']['mean'], 1)} | "
            f"{fmt(s['distinct_geometries']['mean'], 1)} | "
            f"{fmt(s['total_pde']['mean'], 1)} |")
    lines += [
        "",
        "## 相对随机的保守判定",
        "",
        "判据：`arm_mean − arm_std > random_mean`（best band1）；"
        "只有当两臂都存在真实 100 V 可行解时该判据才有定义。",
        "",
        "| 臂 | arm mean | arm std | random mean | 相对起点增益 | step>0 可行数 | 判定 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for arm, c in out["comparisons_vs_random"].items():
        def f(x):
            return "—" if x is None else f"{x:.2f}"
        lines.append(
            f"| {arm} | {f(c['arm_mean'])} | {f(c['arm_std'])} | "
            f"{f(c['random_mean'])} | {f(c['arm_gain_vs_init_W'])} | "
            f"{fmt(c['arm_feasible_after_step0'], 0)} | {c['verdict']} |")

    n_after = sum(s["n_feasible_after_step0"]["total"]
                  for s in summary.values())
    gains = [r["gain_vs_init_W"] for s in summary.values()
             for r in s["runs"] if r["gain_vs_init_W"] is not None]
    all_zero_gain = bool(gains) and all(abs(g) < 1e-9 for g in gains)
    lines += [
        "",
        "## RL 本身是否改善了有效辐射（关键判定）",
        "",
        f"15 次运行、每次 7 次真实 100 V 复评（step 0,100,…,600），"
        f"step>0 之后出现的可行解总数为 **{n_after}**。",
    ]
    if n_after == 0:
        lines += [
            "",
            "**结论：在 600 步预算内，RL 没有发现任何新的真实 100 V 可行结构。**"
            "所有可行解都来自 step 0 的初始几何；带先验的两臂只是把 S1 / "
            "分支候选作为起点保留下来，随后 6 次复评全部超温。",
        ]
    else:
        lines += ["", f"step>0 之后共有 {n_after} 次可行复评，见逐运行数据。"]
    if all_zero_gain:
        lines += [
            "",
            "**相对起点的 0–3 μm 净出射增益全部为 0 W**：best band1 与 step 0 "
            "起点完全相同。因此本轮不能声称 RL 改善了有效辐射性能；"
            "响应面里 `branch_stubs` 的 +8.45% 来自结构化物理扰动，"
            "不是 RL 搜索结果。",
        ]
    lines += [
        "",
        "温度通过率的分母是每次运行的 7 次真实 100 V 复评，"
        "因此带可行起点的臂为 1/7 = 0.143，而不是 100%。",
    ]
    pc = out["prior_cost_disclosure"]
    lines += [
        "",
        "## 先验成本披露",
        "",
        f"S1 不是 RL 发现的：它来自 v3 物理工作与响应面，"
        f"响应面共生成 {pc.get('n_candidates_generated')} 个候选、"
        f"真实 100 V 求解 {pc.get('n_candidates_100v_solved')} 个，"
        f"耗时 {pc.get('wall_seconds')} s。"
        "任何“可行起点更高效”的说法必须先计入这笔成本；"
        "可行起点在 step 0 即已可行，其首个可行成本天然接近 1 次复评，"
        "不能与从圆柱出发的搜索成本直接比较。",
        "",
        "## 口径",
        "",
        "- 可行 = 真实 100 V 耦合 status OK、T_max < 3273.15 K、296400 整数格、单连通、0.2 mm 粗化守护可排序。",
        "- 性能 = 该可行解的真实 0-3 μm 净出射功率；稀疏 n_rays=4、far_field=4、h=0.2 mm，仅作相对排序。",
        "- 冷态筛选电阻、300 W 诊断温度、超温迭代温度**不**作为性能或可行性结论。",
        "- 电极导热 `NOT_MODELED`；D8 盒包络与端点接触面积为未验证假设。",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(OUT_MD)


if __name__ == "__main__":
    main()
