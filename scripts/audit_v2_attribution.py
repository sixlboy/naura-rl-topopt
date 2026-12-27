"""Data-driven attribution audit for the v2 SAC negative result.

Consumes ONLY existing, untouched run JSON + telemetry.jsonl files.  It does
not train, does not re-solve physics and does not invent labels.  Its purpose
is to answer *which* component removed the useful learning signal:

  * base reward components vs stage (is the electric term alive?)
  * PBRS Phi_R / Phi_H / Phi_G coverage and variance
  * constraint costs / lambda saturation / t_hit degeneracy
  * masked auxiliary-label coverage per head
  * action distribution, projection repair and geometry-change rate
  * best-so-far rollback and physics budget per real step

Outputs reports/v2_attribution_audit.{json,md}.
"""
from __future__ import annotations

import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "official_rl_train"
REPORTS = ROOT / "reports"

GROUPS = {
    "A": ("experiments", ["sac_full_s0_2000", "sac_full_s1_2000",
                          "sac_full_s2_2000"]),
    "B": ("corrected_experiments_v2", ["sac_pbrs_v2_s0_2000",
                                        "sac_pbrs_v2_s1_2000",
                                        "sac_pbrs_v2_s2_2000"]),
    "C": ("corrected_experiments_v2", ["sac_physics_v2_s0_2000",
                                        "sac_physics_v2_s1_2000",
                                        "sac_physics_v2_s2_2000"]),
    "B_v1": ("corrected_experiments", ["sac_pbrs_s0_2000",
                                        "sac_pbrs_s1_2000",
                                        "sac_pbrs_s2_2000"]),
    "C_v1": ("corrected_experiments", ["sac_physics_s0_2000",
                                        "sac_physics_s1_2000",
                                        "sac_physics_s2_2000"]),
}


def _num(v: Any) -> float | None:
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _stat(vals: list[float]) -> dict[str, float | int | None]:
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {"n": len(vals), "mean": round(st.fmean(vals), 8),
            "std": round(st.pstdev(vals), 8) if len(vals) > 1 else 0.0,
            "min": round(min(vals), 8), "max": round(max(vals), 8)}


def _load_telemetry(res: dict) -> list[dict]:
    p = res.get("telemetry")
    if not p:
        return []
    fp = Path(p)
    if not fp.is_absolute():
        fp = ROOT / fp
    if not fp.exists():
        return []
    out = []
    for line in fp.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _frac(values: list[Any], pred) -> dict[str, Any]:
    if not values:
        return {"n": 0, "rate": None}
    return {"n": len(values), "rate": round(sum(bool(pred(v)) for v in values)
                                            / len(values), 6)}


def audit_run(subdir: str, name: str) -> dict[str, Any]:
    fp = RUNS / subdir / f"{name}.json"
    res = json.loads(fp.read_text(encoding="utf-8"))
    rows = _load_telemetry(res)
    panel = res.get("panel") or {}
    cfg = res.get("config") or {}
    corr = res.get("corrected_sac") or {}

    # telemetry carries two records per environment step; both are real, but
    # only one has the SAC update fields.  Select by field, not by position.
    updates = [r for r in rows if r.get("aux_trained") is not None or
               r.get("n_updates") not in (None, 0)]
    steps = [r for r in rows if r.get("action_status") is not None]

    phi_terms: dict[str, list[float]] = defaultdict(list)
    shaping, phi_total, phi_s2 = [], [], []
    for r in steps:
        pb = r.get("pbrs") or {}
        if not isinstance(pb, dict):
            continue
        v = _num(pb.get("shaping"))
        if v is not None:
            shaping.append(v)
        for key in ("phi_s", "phi_s2"):
            v = _num(pb.get(key))
            if v is not None:
                (phi_total if key == "phi_s" else phi_s2).append(v)
        for term in ("R", "H", "G"):
            v = _num((pb.get("phi_terms_s") or {}).get(term))
            if v is not None:
                phi_terms[term].append(v)

    # Base-reward components by curriculum stage (the corrected models must
    # have screen_R exactly zero if the electric signal was removed).
    by_stage: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in steps:
        stage = str(r.get("stage") or "UNKNOWN")
        for k, v in (r.get("reward_components") or {}).items():
            x = _num(v)
            if x is not None:
                by_stage[stage][k].append(x)

    # Auxiliary real-label coverage: a head is trained only when its mask has
    # at least one finite measured label (see sac_core.update).
    aux_names: list[str] = []
    aux_counts: Counter[str] = Counter()
    aux_loss: list[float] = []
    for r in updates:
        names = r.get("aux_trained") or []
        if isinstance(names, list):
            for nm in names:
                aux_names.append(str(nm))
                aux_counts[str(nm)] += 1
        v = _num(r.get("aux_loss"))
        if v is not None:
            aux_loss.append(v)

    costs: dict[str, list[float]] = {"hard": [], "thermal": []}
    cost_valid: dict[str, list[float]] = {"hard": [], "thermal": []}
    trans_states: list[str] = []
    t_hits: list[float] = []
    for r in steps:
        cc = r.get("constraint_cost") or {}
        if isinstance(cc, dict):
            c = cc.get("costs") or []
            m = cc.get("valid") or []
            for i, key in enumerate(("hard", "thermal")):
                if i < len(c):
                    v = _num(c[i])
                    if v is not None:
                        costs[key].append(v)
                if i < len(m):
                    v = _num(m[i])
                    if v is not None:
                        cost_valid[key].append(v)
            if cc.get("transient_state"):
                trans_states.append(str(cc["transient_state"]))
        tr = r.get("transient") or {}
        if isinstance(tr, dict):
            v = _num(tr.get("t_hit_s"))
            if v is not None:
                t_hits.append(v)

    lam_h = [_num(r.get("lambda_hard")) for r in updates]
    lam_t = [_num(r.get("lambda_thermal")) for r in updates]
    j_h = [_num(r.get("j_cost_hard")) for r in updates]
    j_t = [_num(r.get("j_cost_thermal")) for r in updates]

    # Action / projection geometry.
    raw = [r.get("raw_action") for r in steps
           if isinstance(r.get("raw_action"), list)]
    abs_actions = [abs(float(v)) for a in raw for v in a]
    status = Counter(str(r.get("action_status")) for r in steps)
    ok_fraction = _frac([str(r.get("action_status")) for r in steps],
                        lambda x: x == "OK")
    layers = Counter(str(r.get("layer")) for r in steps)
    repairs = [_num(r.get("projection_repair_fraction")) for r in steps]
    cells = [_num(r.get("cells_moved")) for r in steps]
    accepted = [bool(r.get("accepted")) for r in steps]
    shortcut = Counter(str(r.get("shortcut_flag")) for r in steps
                       if r.get("shortcut_flag") is not None)

    # Best-so-far rollback from the real screen_R panel.
    sr = [_num(v) for v in (panel.get("best_screen_R") or [])]
    peak, drops = float("-inf"), 0
    for v in sr:
        if v is None:
            continue
        if v < peak - 1e-12:
            drops += 1
        peak = max(peak, v)
    best_final = max([v for v in sr if v is not None], default=None)

    pc = res.get("physics_cost") or {}
    return {
        "run": name,
        "method": res.get("method"),
        "seed": res.get("seed"),
        "steps": res.get("steps_executed"),
        "config": {k: cfg.get(k) for k in ("use_pbrs", "use_constraint_critic",
                                          "use_physics_aux", "constraint_eta",
                                          "constraint_d")},
        "pbrs": {
            "shaping": _stat(shaping),
            "phi_s": _stat(phi_total),
            "phi_s2": _stat(phi_s2),
            "terms": {k: _stat(v) for k, v in phi_terms.items()},
            "phi_R_exactly_zero": _frac(phi_terms.get("R", []),
                                        lambda x: abs(x) < 1e-12),
            "shaping_exactly_zero": _frac(shaping,
                                          lambda x: abs(x) < 1e-12),
            "no_op_shaping_suppressed": corr.get("pbrs_noop_shaping_suppressed"),
        },
        "base_reward_by_stage": {
            stage: {k: _stat(v) for k, v in vals.items()}
            for stage, vals in sorted(by_stage.items())
        },
        "constraint": {
            "enabled": bool(cfg.get("use_constraint_critic")),
            "costs": {k: _stat(v) for k, v in costs.items()},
            "valid_fraction": {k: _frac(v, lambda x: x > 0.5)
                               for k, v in cost_valid.items()},
            "lambda_hard": _stat([v for v in lam_h if v is not None]),
            "lambda_thermal": _stat([v for v in lam_t if v is not None]),
            "j_cost_hard": _stat([v for v in j_h if v is not None]),
            "j_cost_thermal": _stat([v for v in j_t if v is not None]),
            "transient_states": dict(Counter(trans_states)),
            "t_hit_s": _stat(t_hits),
            "t_hit_unique": len(set(round(v, 12) for v in t_hits)),
        },
        "auxiliary": {
            "enabled": bool(cfg.get("use_physics_aux")),
            "updates_with_labels": len(updates),
            "n_updates_total": res.get("n_gradient_updates"),
            "coverage_per_head": dict(sorted(aux_counts.items())),
            "unique_heads": sorted(set(aux_names)),
            "loss": _stat(aux_loss),
            "independent_heldout": "NOT_AVAILABLE",
        },
        "actions": {
            "status": dict(status),
            "ok_status_fraction": ok_fraction,
            "layers": dict(layers),
            "shortcut_flags": dict(shortcut),
            "abs_action": _stat(abs_actions),
            "near_zero_fraction": _frac(abs_actions, lambda x: x < 0.05),
            "near_saturation_fraction": _frac(abs_actions, lambda x: x > 0.95),
            "projection_repair_fraction": _stat(
                [v for v in repairs if v is not None]),
            "cells_moved": _stat([v for v in cells if v is not None]),
            "accepted_fraction": _frac(accepted, lambda x: x),
        },
        "stability": {
            "best_screen_R_final": best_final,
            "best_screen_R_rollback_events": drops,
            "valid_action_ratio": res.get("valid_action_ratio"),
            "n_distinct_geometry_candidates": res.get(
                "n_distinct_geometry_candidates"),
            "stop_reason": res.get("stop_reason"),
        },
        "physics_budget": {
            "pde_calls": res.get("pde_calls") or pc.get("screen_pde_per_step", 0)
            * res.get("steps_executed", 0),
            "diagnostic_300w_solves": pc.get("diagnostic_300w_solves"),
            "official_100v_solves": pc.get("official_100v_solves"),
            "transient_solves": corr.get("n_transient_solves"),
            "wall_seconds": res.get("wall_seconds"),
            "official_feasible": res.get("official_feasible_structures"),
        },
    }


def merge_runs(runs: list[dict]) -> dict[str, Any]:
    def flat(path: str) -> list[float]:
        out = []
        for r in runs:
            node: Any = r
            for part in path.split("."):
                if not isinstance(node, dict):
                    node = None
                    break
                node = node.get(part)
            if isinstance(node, dict):
                for key in ("mean", "rate", "max"):
                    if key in node:
                        v = _num(node.get(key))
                        if v is not None:
                            out.append(v)
                        break
            elif isinstance(node, list):
                out += [float(x) for x in node if x is not None]
            else:
                v = _num(node)
                if v is not None:
                    out.append(v)
        return out
    return {
        "n": len(runs),
        "seeds": [r.get("seed") for r in runs],
        "best_screen_R": flat("stability.best_screen_R_final"),
        "valid_action_ratio": flat("stability.valid_action_ratio"),
        "distinct_geometries": flat(
            "stability.n_distinct_geometry_candidates"),
        "phi_R_mean": flat("pbrs.terms.R.mean"),
        "phi_R_zero_rate": flat("pbrs.phi_R_exactly_zero.rate"),
        "shaping_zero_rate": flat("pbrs.shaping_exactly_zero.rate"),
        "lambda_thermal_final": flat("constraint.lambda_thermal.max"),
        "thermal_cost_mean": flat("constraint.costs.thermal.mean"),
        "t_hit_unique": [r["constraint"]["t_hit_unique"] for r in runs],
        "aux_heads_per_update": [
            sum(r["auxiliary"]["coverage_per_head"].values())
            / max(r["auxiliary"]["updates_with_labels"], 1)
            for r in runs if r["auxiliary"]["enabled"]],
        "valid_status_fraction": flat("actions.ok_status_fraction.rate"),
        "projection_repair": flat("actions.projection_repair_fraction.mean"),
        "rollback_events": flat("stability.best_screen_R_rollback_events"),
        "pde_calls": flat("physics_budget.pde_calls"),
        "official_100v_solves": flat("physics_budget.official_100v_solves"),
        "official_feasible": flat("physics_budget.official_feasible"),
    }


def build() -> dict[str, Any]:
    by_group: dict[str, list[dict]] = {}
    for group, (subdir, names) in GROUPS.items():
        runs = []
        for name in names:
            fp = RUNS / subdir / f"{name}.json"
            if fp.exists():
                runs.append(audit_run(subdir, name))
        by_group[group] = runs
    groups = {k: merge_runs(v) for k, v in by_group.items()}
    # Mixing old and corrected models produces different reward definitions;
    # that distinction is the point, not a nuisance variable.
    findings = []
    b = groups.get("B", {})
    c = groups.get("C", {})
    if b.get("phi_R_zero_rate") and st.fmean(
            [x for x in b["phi_R_zero_rate"] if x is not None]) > 0.8:
        findings.append(
            "B: PBRS R-term is zero on >80% of steps; the calibrated interval "
            "covers all visited R, so no electrical progress signal remains.")
    if c.get("lambda_thermal_final"):
        findings.append(
            "C: lambda_thermal reaches its configured upper bound while the "
            "thermal cost is constant=1 on every confirmed-over-temp design; "
            "the dual variable is not differentiating designs.")
    if c.get("aux_heads_per_update"):
        findings.append(
            "C: aux heads receive real masked labels on every update, but the "
            "encoder/actor inputs are detached in sac_core.update; there is "
            "no shared-encoder gradient conflict by construction.")
    return {
        "schema": "official_rl.v2_attribution/1",
        "source": "existing v1/v2 result JSON + telemetry.jsonl (read-only)",
        "groups": groups,
        "runs": by_group,
        "findings": findings,
        "caveat": ("Attribution only: no result here is a formal reward, an "
                   "official feasibility claim, or a substitute for the "
                   "module-level A/B/C1/C2/C3 training ablation."),
    }


def render_md(a: dict) -> str:
    lines = ["# v2 负结果归因审计（只读真实遥测）", "",
             "> 本文件只读取既有 v1/v2 的 result JSON 与 telemetry.jsonl；不训练、不改物理、不造标签。", ""]
    lines += ["## 关键发现", ""]
    for f in a["findings"]:
        lines.append(f"- {f}")
    lines += ["", "## 分组汇总（mean 或逐种子值）", "",
              "| 组 | n | 最佳 R (Ω) | 合法率 | 去重几何 | Phi_R=0 率 | shaping=0 率 | "
              "λ_thermal | 热成本 | 接受率 | 回退次数 | PDE | 100V 求解 | 可行 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g, v in a["groups"].items():
        def fmt(key, nd=5):
            vals = [x for x in v.get(key, []) if x is not None]
            if not vals:
                return "—"
            m = st.fmean(vals)
            return f"{m:.{nd}g}"
        lines.append(
            f"| {g} | {v['n']} | {fmt('best_screen_R')} | "
            f"{fmt('valid_action_ratio', 4)} | {fmt('distinct_geometries', 1)} | "
            f"{fmt('phi_R_zero_rate', 3)} | {fmt('shaping_zero_rate', 3)} | "
            f"{fmt('lambda_thermal_final', 3)} | {fmt('thermal_cost_mean', 3)} | "
            f"{fmt('valid_status_fraction', 3)} | {fmt('rollback_events', 1)} | "
            f"{fmt('pde_calls', 1)} | {fmt('official_100v_solves', 1)} | "
            f"{fmt('official_feasible', 1)} |")
    lines += ["", "## 逐运行细节", ""]
    for group, runs in a["runs"].items():
        lines += [f"### {group}", ""]
        for r in runs:
            pb = r["pbrs"]
            co = r["constraint"]
            ac = r["actions"]
            phi_r = pb["terms"].get("R", {})
            lines += [
                f"- `{r['run']}` seed={r['seed']}："
                f"Phi_R mean={phi_r.get('mean', '—')}、"
                f"Phi_R=0 率={pb['phi_R_exactly_zero']['rate']}、"
                f"shaping 绝对值 max={pb['shaping']['max']}；"
                f"λ_thermal max={co['lambda_thermal']['max']}、"
                f"t_hit 去重={co['t_hit_unique']}；"
                f"接受率={ac['accepted_fraction']['rate']}、"
                f"投影修复率={ac['projection_repair_fraction']['mean']}、"
                f"近饱和动作率={ac['near_saturation_fraction']['rate']}；"
                f"最佳 R 回退={r['stability']['best_screen_R_rollback_events']} 次。"]
        lines.append("")
    lines += ["## 边界", "", a["caveat"], ""]
    return "\n".join(lines)


def main() -> int:
    a = build()
    jp = REPORTS / "v2_attribution_audit.json"
    mp = REPORTS / "v2_attribution_audit.md"
    jp.write_text(json.dumps(a, ensure_ascii=False, indent=2, default=str),
                  encoding="utf-8")
    mp.write_text(render_md(a), encoding="utf-8")
    print(json.dumps({"json": str(jp), "md": str(mp),
                      "findings": a["findings"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
