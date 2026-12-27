"""v7 task 3: does the FROZEN v6 policy generalise across starts / seeds?

Twelve runs use the SAME frozen actor (runs/current/best_model.pt, 0 gradient
updates after load) but start from four different verified structures and
three seeds each.  A success is a REAL 100 V feasible re-check whose design
hash differs from the start and whose 0-3 um net power exceeds the start by
more than the measured numerical floor (0.024%, see noise_study.json).

The question answered is NOT "did reward go up"; it is "does the same policy
reliably find new verified better-radiating shapes from more than one start".

Outputs: reports/v7_generalization.{json,md}
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "official_rl_train" / "v7_generalization"
OUT = ROOT / "reports" / "v7_generalization.json"
NOISE_FLOOR_PCT = 0.024


def _nh(v):
    return str(v or "").split(":")[-1][:20]


def _metrics(p: Path) -> dict:
    r = json.loads(p.read_text(encoding="utf-8"))
    evals = list(r.get("official_100v_evaluations") or [])
    feas = [e for e in evals if e.get("feasible")]
    init = r.get("initialization") or {}
    cid = init.get("candidate_id") or "unknown"
    start_hash = _nh(init.get("geometry_hash"))
    start_hashes = {start_hash}
    start_hashes |= {_nh(e.get("design_geometry_hash")) for e in feas
                     if int(e.get("step") or 0) == 0}
    start_hashes.discard("")
    v6 = r.get("v6") or {}
    guard = float(v6.get("margin_guard_K") or 150.0)
    good = [e for e in feas
            if (e.get("safety_margin_K") is None
                or float(e["safety_margin_K"]) >= guard)]
    # Is the START itself a valid 100 V point?  A library candidate can be
    # labelled feasible yet be OPEN_CIRCUIT on the 0.2 mm solve lattice --
    # that is a START problem, not a policy generalisation failure, and must
    # be separated in the verdict.
    start_eval = next((e for e in evals if int(e.get("step") or 0) == 0), None)
    start_feasible = bool(start_eval and start_eval.get("feasible"))
    start_status = str((start_eval or {}).get("status") or "NONE")
    start_b1 = v6.get("band1_start_W")
    if start_b1 is None and start_eval and start_eval.get("P_rad_band1_W") is not None:
        start_b1 = float(start_eval["P_rad_band1_W"])
    # new feasible structures with a real band1 gain beyond the noise floor
    new = {}
    for e in good:
        h = _nh(e.get("design_geometry_hash"))
        if int(e.get("step") or 0) <= 0 or h in start_hashes or not h:
            continue
        prev = new.get(h)
        if prev is None or float(e.get("P_rad_band1_W") or -1) > float(
                prev.get("P_rad_band1_W") or -1):
            new[h] = e
    gains = []
    for e in new.values():
        if start_b1 and e.get("P_rad_band1_W") is not None:
            g = 100.0 * (float(e["P_rad_band1_W"]) - start_b1) / max(start_b1, 1e-30)
            gains.append((g, e))
    best = max(gains, key=lambda t: t[0], default=None)
    trustworthy = [g for g, _ in gains if g > NOISE_FLOOR_PCT]
    return {
        "run": r.get("run_id"), "file": p.name,
        "start_structure": cid, "seed": r.get("seed"),
        "start_feasible_at_100V": start_feasible,
        "start_status": start_status,
        "status": r.get("status"), "steps": r.get("steps_executed"),
        "frozen_policy": r.get("frozen_policy"),
        "frozen_checkpoint": r.get("frozen_checkpoint"),
        "weights_unchanged": r.get("weights_unchanged"),
        "n_gradient_updates": r.get("n_gradient_updates"),
        "frozen_n_updates_at_load": r.get("frozen_n_updates_at_load"),
        "n_evals": len(evals), "n_feasible": len(feas),
        "n_new_feasible": len(new),
        "start_band1_W": start_b1,
        "best_new_gain_pct": (best[0] if best else None),
        "best_new_band1_W": (float(best[1]["P_rad_band1_W"]) if best else None),
        "best_new_step": (best[1].get("step") if best else None),
        "best_new_T_max_K": (best[1].get("T_max_K") if best else None),
        "best_new_R_Ohm": (best[1].get("R_Ohm") if best else None),
        "n_trustworthy_gains": len(trustworthy),
        "max_gain_pct": max(gains) if gains else None,
        "wall_seconds": r.get("wall_seconds"),
    }


def main() -> int:
    rows = []
    if RUNS.exists():
        for p in sorted(RUNS.glob("v7_frozen_*.json")):
            if p.name == "comparison.json":
                continue
            try:
                rows.append(_metrics(p))
            except Exception as exc:  # noqa: BLE001
                rows.append({"file": p.name, "error": str(exc)})
    rows = [r for r in rows if "error" not in r]
    # group by start structure
    by_start: dict[str, list[dict]] = {}
    for r in rows:
        by_start.setdefault(r["start_structure"], []).append(r)
    groups = {}
    for cid, rs in sorted(by_start.items()):
        start_ok = all(r.get("start_feasible_at_100V") for r in rs)
        gs = [r["best_new_gain_pct"] for r in rs if r["best_new_gain_pct"] is not None]
        groups[cid] = {
            "n_runs": len(rs),
            "start_feasible_at_100V": start_ok,
            "start_status": rs[0].get("start_status") if rs else "NONE",
            "n_with_trustworthy_gain": sum(1 for r in rs if r["n_trustworthy_gains"] > 0),
            "gains_pct": [round(g, 3) for g in gs],
            "mean_gain_pct": round(statistics.mean(gs), 3) if gs else None,
            "max_gain_pct": round(max(gs), 3) if gs else None,
            "min_gain_pct": round(min(gs), 3) if gs else None,
            "n_new_structures": sum(r["n_new_feasible"] for r in rs),
            "all_frozen": all(r.get("weights_unchanged") for r in rs),
        }
    # only starts that are themselves valid 100 V points can test the policy
    valid_starts = {cid: g for cid, g in groups.items()
                    if g.get("start_feasible_at_100V")}
    eligible = [r for r in rows if r.get("start_feasible_at_100V")]
    all_gains = [r["best_new_gain_pct"] for r in eligible
                 if r["best_new_gain_pct"] is not None]
    trustworthy_runs = sum(1 for r in eligible if r["n_trustworthy_gains"] > 0)
    n_starts_with_gain = sum(1 for g in valid_starts.values()
                             if g["n_with_trustworthy_gain"] > 0)
    payload = {
        "schema": "official_rl.v7_generalization/1",
        "question": "冻结的 v6 策略能否在不同初始结构与多种子上稳定发现优质形貌",
        "frozen_checkpoint": "runs/current/best_model.pt",
        "noise_floor_pct": NOISE_FLOOR_PCT,
        "n_runs": len(rows),
        "n_starts": len(groups),
        "n_valid_starts": len(valid_starts),
        "invalid_starts": [cid for cid, g in groups.items()
                           if not g.get("start_feasible_at_100V")],
        "n_eligible_runs": len(eligible),
        "trustworthy_runs": trustworthy_runs,
        "starts_with_at_least_one_gain": n_starts_with_gain,
        "all_runs_frozen": all(r.get("weights_unchanged") for r in rows),
        "mean_gain_pct": round(statistics.mean(all_gains), 3) if all_gains else None,
        "groups": groups, "runs": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# v7 任务 3：冻结策略的泛化实验", "",
          f"- 冻结 checkpoint：`{payload['frozen_checkpoint']}`；"
          f"所有 run 冻结生效：**{payload['all_runs_frozen']}**",
          f"- 初始结构 {payload['n_starts']} 个（其中起点本身 100 V 可行 "
          f"{payload['n_valid_starts']} 个），run {payload['n_runs']} 个"
          f"（可评估 {payload['n_eligible_runs']}），每种子 200 步、复评 period=50",
          f"- 可信增益门槛：相对起点 > {NOISE_FLOOR_PCT}%（数值噪声下限）", "",
          "## 按初始结构分组（同一冻结策略）", "",
          "| 初始结构 | 起点 100V 可行 | 种子 | 可信增益 run | 新可行结构 | 增益 %（各种子） | 均值 % |",
          "|---|---|---|---|---|---|---|"]
    for cid, g in groups.items():
        md.append(f"| {cid} | {g.get('start_feasible_at_100V')} ({g.get('start_status')}) | "
                  f"{g['n_runs']} | {g['n_with_trustworthy_gain']} | "
                  f"{g['n_new_structures']} | {g['gains_pct']} | {g['mean_gain_pct']} |")
    if payload["invalid_starts"]:
        md += ["", f"- **起点质量问题（非策略失败）**：`{payload['invalid_starts']}` "
              "在库中标称可行，但在 0.2 mm 求解格官重复评中是 `OPEN_CIRCUIT`"
              "（单连通检查失败），不能作为泛化起点，已从成功率分母剔除。"]
    verdict = ("是" if n_starts_with_gain >= 2 and trustworthy_runs >= 4 else
               "部分" if trustworthy_runs >= 1 else "否")
    md += ["", "## 结论", "",
           f"- 出现可信 band1 增益的 run：**{trustworthy_runs}/{len(eligible)}**"
           "（仅起点本身可行者）；"
           f"至少一次可信增益的起点：**{n_starts_with_gain}/{len(valid_starts)}**。",
           f"- 跨初始结构稳定发现优质形貌：**{verdict}**。",
           f"- 全部 run 权重未变（冻结生效）：**{payload['all_runs_frozen']}** —— "
           "因此增益只能来自“同一策略 + 不同起点/种子”，不是重新训练。",
           "- 增益口径：真实 100 V 复评、可行、温度裕量达标、几何 hash 不同于起点、"
           "且超过噪声下限；reward 与冷态电阻不作为证据。", ""]
    (ROOT / "reports" / "v7_generalization.md").write_text("\n".join(md), encoding="utf-8")
    print(f"-> {OUT}")
    print(f"trustworthy runs {trustworthy_runs}/{len(rows)}, starts with gain "
          f"{n_starts_with_gain}/{len(groups)}, verdict={verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
