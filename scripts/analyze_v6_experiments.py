"""v6 §5: the four-arm (plus one ablation) fair comparison.

Arms
----
``local_random``   v5's plain local random perturbation  (reused run dirs)
``sac_original``   v5's original dilated SAC action        (reused run dirs)
``sac_topology``   v5's topology-safe SAC action           (reused run dirs)
``sac_radiation``  v6 radiation-sensitive action + v6 objective  (new)
``sac_rad_v5obj``  v6 radiation-sensitive action + v5 objective (ablation)

All arms start from the same verified ``s1_series_box``, run the same 400
steps at the same 0.2 mm solve resolution, and spend the same five REAL 100 V
coupled re-checks.  The v5 arms are *reused* rather than re-run, and the report
says so; their configuration is byte-identical in the fields that matter
(start, steps, eval period, coarsening, rays, outer iterations, tolerance).

Every number is read from a run's own ``result.json``.  A band1 gain is only
called real when the structure is feasible, its hash differs from every
step-0/start hash, and the change exceeds the measured numerical floor.

Outputs ``reports/v6_fair_comparison.{json,md}``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "official_rl_train"
OUT_JSON = ROOT / "reports" / "v6_fair_comparison.json"
OUT_MD = ROOT / "reports" / "v6_fair_comparison.md"

ARMS = {
    "local_random": {
        "description": "v5 普通局部随机扰动",
        "dirs": ["v5_experiments"], "prefix": "v5_local_random",
        "reused": True},
    "sac_original": {
        "description": "v5 原始 SAC 动作（膨胀修复）",
        "dirs": ["v5_experiments_original_full"], "prefix": "v5_sac_original",
        "reused": True},
    "sac_topology": {
        "description": "v5 拓扑保护 SAC 动作",
        "dirs": ["v5_experiments_topology_fixed"], "prefix": "v5_sac_topology",
        "reused": True},
    "sac_radiation": {
        "description": "v6 辐射敏感 SAC（真实 band1 反馈进入 reward）",
        "dirs": ["v6_experiments"], "prefix": "v6_sac_rad_fb_s",
        "reused": False},
    "sac_radiation_no_fb": {
        "description": "v6 动作 + 旧反馈时机（复评晚于 reward，band1 未进入学习）",
        "dirs": ["v6_experiments"], "prefix": "v6_sac_rad_s",
        "reused": False},
    "sac_rad_v5obj": {
        "description": "v6 辐射敏感动作 + v5 目标（消融）",
        "dirs": ["v6_experiments"], "prefix": "v6_sac_rad_v5obj_s",
        "reused": False},
}


def _norm_hash(v: Any) -> str:
    return str(v or "").split(":")[-1][:20]


def _load(prefix: str, dirs: list[str]) -> list[dict[str, Any]]:
    out = []
    for d in dirs:
        base = RUNS / d
        if not base.exists():
            continue
        for p in sorted(base.glob(f"{prefix}*.json")):
            if p.name in ("comparison.json",):
                continue
            try:
                r = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "official_100v_evaluations" not in r:
                continue
            r["_file"] = p.name
            out.append(r)
    return out


def _metrics(r: dict[str, Any]) -> dict[str, Any]:
    evals = list(r.get("official_100v_evaluations") or [])
    feas = [e for e in evals if e.get("feasible")]
    start_hashes = {_norm_hash((r.get("initialization") or {}).get("geometry_hash"))}
    start_hashes |= {_norm_hash(e.get("design_geometry_hash"))
                     for e in feas if int(e.get("step") or 0) == 0}
    start_hashes.discard("")
    v6 = r.get("v6") or {}
    guard = float(v6.get("margin_guard_K") or 150.0)
    feas_guarded = [e for e in feas
                    if (e.get("safety_margin_K") is None
                        or float(e["safety_margin_K"]) >= guard)]
    new = [e for e in feas_guarded
           if int(e.get("step") or 0) > 0
           and _norm_hash(e.get("design_geometry_hash")) not in start_hashes]
    uniq: dict[str, dict] = {}
    for e in new:
        uniq.setdefault(_norm_hash(e.get("design_geometry_hash")), e)
    best = max(feas_guarded, key=lambda e: float(e.get("P_rad_band1_W") or -1),
               default=None)
    start_b1 = v6.get("band1_start_W")
    if start_b1 is None:
        step0 = [e for e in feas if int(e.get("step") or 0) == 0
                 and e.get("P_rad_band1_W") is not None]
        start_b1 = float(step0[0]["P_rad_band1_W"]) if step0 else None
    best_new = max(uniq.values(),
                   key=lambda e: float(e.get("P_rad_band1_W") or -1),
                   default=None)
    pde = (r.get("physics_cost") or {})
    return {
        "run": r.get("run_id") or r.get("_file"),
        "file": r.get("_file"),
        "status": r.get("status"),
        "stop_reason": r.get("stop_reason"),
        "steps": r.get("steps_executed"),
        "n_evals": len(evals),
        "n_feasible": len(feas),
        "n_feasible_guarded": len(feas_guarded),
        "n_new_feasible": len(uniq),
        "new_hashes": sorted(uniq),
        "start_band1_W": start_b1,
        "best_band1_W": (float(best["P_rad_band1_W"]) if best else None),
        "best_band1_gain_pct": (100.0 * (float(best["P_rad_band1_W"]) - start_b1)
                                / max(start_b1, 1e-30)
                                if (best and start_b1) else None),
        "best_band1_step": (best.get("step") if best else None),
        "best_T_max_K": (best.get("T_max_K") if best else None),
        "best_R_Ohm": (best.get("R_Ohm") if best else None),
        "best_P_in_W": (best.get("P_W") if best else None),
        "best_eta_band1": ((float(best["P_rad_band1_W"]) / float(best["P_W"]))
                           if (best and best.get("P_W")) else None),
        "best_new_band1_W": (float(best_new["P_rad_band1_W"]) if best_new else None),
        "best_new_gain_pct": (100.0 * (float(best_new["P_rad_band1_W"]) - start_b1)
                              / max(start_b1, 1e-30)
                              if (best_new and start_b1) else None),
        "best_new_is_step0": False,
        "rejections": ((r.get("v5") or {}).get("rejection_counts") or {}),
        "n_rejected": ((r.get("v5") or {}).get("n_rejected_actions") or 0),
        "official_solve_seconds": pde.get("official_100v_seconds"),
        "wall_seconds": r.get("wall_seconds"),
        "action_mode": (r.get("v5") or {}).get("action_mode"),
        "objective": ("v6" if v6.get("v6_objective") else
                      "v5" if (r.get("v5") or {}).get("objective_verified_band1")
                      else "screen_r"),
        "margin_guard_blocks": v6.get("n_margin_guard_blocks"),
        "direction_shaping_uses": v6.get("n_direction_shaping_applied"),
        "heat_prior_updates": v6.get("n_heat_prior_updates"),
        "final_shape": (r.get("final_shape") or {}),
        "valid_action_ratio": r.get("valid_action_ratio"),
        "n_distinct_structures": r.get("n_distinct_geometry_candidates"),
    }


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def col(k):
        return [r[k] for r in rows if r.get(k) is not None]

    def mean(k):
        v = col(k)
        return sum(v) / len(v) if v else None

    def std(k):
        v = col(k)
        if len(v) < 2:
            return None
        m = sum(v) / len(v)
        return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5

    return {
        "n_runs": len(rows),
        "seeds": sorted({str(r["run"]).split("_s")[-1] for r in rows}),
        "n_evals_total": sum(r["n_evals"] for r in rows),
        "n_feasible_total": sum(r["n_feasible"] for r in rows),
        "n_new_feasible_total": sum(r["n_new_feasible"] for r in rows),
        "runs_with_new_feasible": sum(1 for r in rows if r["n_new_feasible"] > 0),
        "best_band1_mean_W": mean("best_band1_W"),
        "best_band1_std_W": std("best_band1_W"),
        "best_band1_gain_mean_pct": mean("best_band1_gain_pct"),
        "best_band1_gain_max_pct": max(col("best_band1_gain_pct"), default=None),
        "best_new_gain_max_pct": max(col("best_new_gain_pct"), default=None),
        "best_T_max_max_K": max(col("best_T_max_K"), default=None),
        "best_eta_max": max(col("best_eta_band1"), default=None),
        "n_rejected_total": sum(r["n_rejected"] for r in rows),
        "official_solve_seconds_total": sum(
            r["official_solve_seconds"] or 0 for r in rows),
        "wall_seconds_mean": mean("wall_seconds"),
        "rejection_totals": {
            k: sum((r["rejections"] or {}).get(k, 0) for r in rows)
            for k in sorted({k for r in rows for k in (r["rejections"] or {})})},
        "runs": rows,
    }


def main() -> int:
    noise = 0.0
    nf = ROOT / "data" / "radiation_dataset" / "noise_study.json"
    if nf.exists():
        nd = json.loads(nf.read_text(encoding="utf-8"))
        noise = max(r["band1_range_pct"] for r in nd["rows"])

    arms: dict[str, Any] = {}
    for key, spec in ARMS.items():
        rows = [_metrics(r) for r in _load(spec["prefix"], spec["dirs"])]
        rows = [r for r in rows if r["n_evals"] > 0]
        arms[key] = {"description": spec["description"],
                     "reused_from_v5": spec["reused"],
                     "prefix": spec["prefix"],
                     "dirs": spec["dirs"], **_agg(rows)}

    payload = {
        "schema": "official_rl.v6_fair_comparison/1",
        "common_start": "s1_series_box",
        "budget": {"steps": 400, "official_100v_rechecks_per_run": 5,
                   "solve_resolution_m": 0.0002,
                   "official_eval_period": 100},
        "noise_floor_band1_pct": noise,
        "arms": arms,
        "prior_disclosure": {
            "s1_start_band1_W": 204.18,
            "branch_stubs_prior_band1_W": 221.43,
            "branch_stubs_prior_gain_pct": 8.45,
            "note": ("branch_stubs is a STRUCTURED PHYSICAL PERTURBATION from "
                     "v4, not an RL discovery, and it is not a starting point "
                     "for any arm here. Its acquisition cost is one 100 V "
                     "evaluation per variant."),
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")

    def f(x, n=2):
        return "—" if x is None else f"{float(x):,.{n}f}"

    L = ["# v6 · 五臂真实 100 V 公平对照", "",
         f"数据源：`runs/official_rl_train/`。所有臂从同一个已验证起点 "
         f"`{payload['common_start']}` 出发，同样是 400 步、0.2 mm 求解格、"
         f"同样 **5 次** 真实 100 V 耦合复评。", "",
         "| 臂 | 说明 | 运行 | 100V 复评 | 可行 | step>0 新可行 | 最佳 band1 (W) | 相对起点 | 最高 T (K) | 拒绝动作 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, s in arms.items():
        L.append(
            f"| `{key}` | {s['description']} | {s['n_runs']} | "
            f"{s['n_evals_total']} | {s['n_feasible_total']} | "
            f"{s['n_new_feasible_total']} | "
            f"{f(s['best_band1_mean_W'])} ± {f(s['best_band1_std_W'])} | "
            f"{f(s['best_band1_gain_mean_pct'])}% | "
            f"{f(s['best_T_max_max_K'],1)} | {s['n_rejected_total']} |")

    tot_new = sum(s["n_new_feasible_total"] for s in arms.values())
    rad = arms["sac_radiation"]
    best_gain = rad["best_new_gain_max_pct"]
    L += ["", "## 关键判定", "",
          f"- 噪声下限（同结构、不同视角因子随机种子）：**{noise:.3f}%**；"
          "任何小于它的差异都不作为改善。",
          f"- 全部五臂在 step>0 之后产生的**新可行结构**合计 "
          f"**{tot_new}** 个。",
          f"- `sac_radiation`：{rad['n_runs']} 次运行、"
          f"{rad['n_evals_total']} 次真实 100 V 复评、"
          f"**{rad['n_new_feasible_total']}** 个新可行结构，"
          f"新结构相对起点的最佳 band1 变化 "
          f"**{f(best_gain)}%**。", ""]
    if best_gain is not None and best_gain > noise:
        L.append(f"- 判定：新结构 band1 提升 **{f(best_gain)}%** 超过噪声下限 "
                 f"{noise:.3f}%，可作为“可信改善”报告（仍需注明包络/接触/"
                 "电极导热未核准）。")
    else:
        L.append("- 判定：**没有**任何 SAC 臂在真实 100 V 下找到相对起点具有"
                 "可信 band1 提升的新结构（变化未超出噪声下限）。"
                 "因此本轮问题“SAC 是否第一次找到可信辐射提升”的答案是**否**。")
    L += ["", "## 复用与先验披露", "",
          "- `local_random` / `sac_original` / `sac_topology` 直接复用 v5 的"
          "真实运行结果（同起点、同步数、同复评周期），未重跑；这是复用而非"
          "新实验，报告如实标注 `reused_from_v5=true`。",
          "- `branch_stubs` 的 +8.45% 是 v4 的结构化物理扰动先验，"
          "**不属于任何 RL 臂**，也不作为任何臂的起点。",
          "- 起点 `s1_series_box` 本身来自 v3 的构造 + v4 的 100 V 复核，"
          "其先验成本（构造搜索 + 复核）不计入任何臂。", ""]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: v[kk] for kk in
                          ("n_runs", "n_evals_total", "n_feasible_total",
                           "n_new_feasible_total", "best_band1_gain_mean_pct",
                           "best_new_gain_max_pct")}
                      for k, v in arms.items()}, indent=2, ensure_ascii=False))
    print(f"noise floor {noise:.3f}% -> {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
