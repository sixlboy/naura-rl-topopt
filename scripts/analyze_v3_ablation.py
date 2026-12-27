"""Aggregate the v3 module-isolation ablation and answer the seven questions.

This script is READ-ONLY with respect to training and physics: it consumes the
real result JSON / telemetry produced by the runs, plus the already generated
physics reports.  It never promotes SCREEN_ONLY quantities to official scores.

Outputs:
  reports/v3_ablation_analysis.json
  reports/v3_ablation_analysis.md
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_rl_experiments as X  # noqa: E402
import audit_v2_attribution as AUD  # noqa: E402

RUNS = ROOT / "runs" / "official_rl_train"
REPORTS = ROOT / "reports"

SOURCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("experiments", ("sac_full", "random", "global_search", "sac_standard")),
    ("corrected_experiments", ("random",)),
    ("corrected_experiments_v2", ("sac_pbrs_v2", "sac_physics_v2")),
    ("ablation_v3", ("sac_c1_v3", "sac_c2_v3", "sac_b2_v3")),
)

GROUP_OF_METHOD = {
    "sac_full": "A",
    "random": "RANDOM",
    "global_search": "GLOBAL",
    "sac_standard": "STANDARD",
    "sac_pbrs_v2": "B",
    "sac_physics_v2": "C3",
    "sac_c1_v3": "C1",
    "sac_c2_v3": "C2",
    "sac_b2_v3": "B2",
}

LABEL = {
    "A": "Model A (original SAC)",
    "B": "Model B (PBRS, v2)",
    "C3": "Model C3 (full constraint + aux, v2)",
    "C1": "C1 (PBRS + constraint critic only)",
    "C2": "C2 (PBRS + auxiliary heads only)",
    "B2": "B2 (physics-anchored ramp PBRS only)",
    "RANDOM": "Random search",
    "GLOBAL": "Global search",
    "STANDARD": "SAC-standard",
}

METRICS = (
    "best_screen_R_Ohm", "valid_action_ratio",
    "n_distinct_geometry_candidates", "n_official_100v_evals",
    "n_official_feasible", "pde_calls", "high_fidelity_100v_solves",
    "wall_seconds_to_budget", "transient_overtemp_rate",
    "lambda_thermal_max", "phi_R_zero_rate", "shaping_zero_rate",
    "thermal_cost_one_rate", "aux_tasks_trained_mean",
    "projection_repair_mean", "near_saturation_action_rate",
    "rollback_events",
)


def _num(v: Any) -> float | None:
    return AUD._num(v)


def _load_results() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for subdir, methods in SOURCES:
        base = RUNS / subdir
        if not base.exists():
            continue
        for fp in sorted(base.glob("*.json")):
            if fp.name in ("comparison.json", "experiments.log"):
                continue
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, ValueError):  # noqa: BLE001
                continue
            if d.get("schema") != "official_rl.train_result/1":
                continue
            if d.get("method") not in methods:
                continue
            planned = int(d.get("steps_planned") or d.get("steps_executed") or 0)
            if planned != 2000 or d.get("status") != "TRAINED":
                continue
            out.append(d)
    return out


def _telemetry_signals(res: dict[str, Any]) -> dict[str, Any]:
    rows = AUD._load_telemetry(res)
    updates = [r for r in rows if r.get("aux_trained") is not None
               or r.get("n_updates") not in (None, 0)]
    steps = [r for r in rows if r.get("action_status") is not None]

    phi_r: list[float] = []
    shaping: list[float] = []
    for r in steps:
        pb = r.get("pbrs") or {}
        if not isinstance(pb, dict):
            continue
        v = _num(pb.get("shaping"))
        if v is not None:
            shaping.append(v)
        v = _num((pb.get("phi_terms_s") or {}).get("R"))
        if v is not None:
            phi_r.append(v)

    thermal_cost: list[float] = []
    for r in steps:
        cc = r.get("constraint_cost") or {}
        if not isinstance(cc, dict):
            continue
        costs, valid = cc.get("costs") or [], cc.get("valid") or []
        if len(costs) > 1 and len(valid) > 1 and bool(valid[1]):
            v = _num(costs[1])
            if v is not None:
                thermal_cost.append(v)

    lam_t = [_num(r.get("lambda_thermal")) for r in updates]
    aux_trained = [float(len(r.get("aux_trained") or [])) for r in updates
                   if isinstance(r.get("aux_trained"), list)]
    repairs = [_num(r.get("projection_repair_fraction")) for r in steps]
    abs_actions = [abs(float(v)) for r in steps
                   for v in (r.get("raw_action") or [])
                   if isinstance(r.get("raw_action"), list)]

    panel = res.get("panel") or {}
    peak, drops = float("-inf"), 0
    for v in panel.get("best_screen_R") or []:
        x = _num(v)
        if x is None:
            continue
        if x < peak - 1e-12:
            drops += 1
        peak = max(peak, x)

    return {
        "phi_R_zero_rate": AUD._frac(phi_r, lambda x: abs(x) < 1e-12)["rate"],
        "shaping_zero_rate": AUD._frac(shaping, lambda x: abs(x) < 1e-12)["rate"],
        "thermal_cost_one_rate": AUD._frac(
            thermal_cost, lambda x: abs(x - 1.0) < 1e-9)["rate"],
        "lambda_thermal_max": max([v for v in lam_t if v is not None],
                                  default=None),
        "aux_tasks_trained_mean": st.fmean(aux_trained) if aux_trained else None,
        "projection_repair_mean": st.fmean([v for v in repairs
                                            if v is not None]) if any(
            v is not None for v in repairs) else None,
        "near_saturation_action_rate": AUD._frac(
            abs_actions, lambda x: x > 0.95)["rate"],
        "rollback_events": drops,
    }


def _row(res: dict[str, Any]) -> dict[str, Any]:
    m = X._metrics_at(res, None)
    c = m.get("corrected") or {}
    lam = c.get("final_lambda")
    lam_t = None
    if isinstance(lam, (list, tuple)) and len(lam) > 1:
        lam_t = _num(lam[1])
    row: dict[str, Any] = {
        "run": res.get("run_id"),
        "method": res.get("method"),
        "group": GROUP_OF_METHOD.get(str(res.get("method"))),
        "seed": res.get("seed"),
        "steps": m.get("steps"),
        "best_screen_R_Ohm": m.get("best_screen_R_Ohm"),
        "valid_action_ratio": m.get("valid_action_ratio"),
        "n_distinct_geometry_candidates": res.get(
            "n_distinct_geometry_candidates"),
        "n_official_100v_evals": m.get("n_official_100v_evals"),
        "n_official_feasible": m.get("n_official_feasible"),
        "pde_calls": m.get("pde_calls"),
        "high_fidelity_100v_solves": m.get("high_fidelity_100v_solves"),
        "wall_seconds_to_budget": m.get("wall_seconds_to_budget"),
        "n_gradient_updates": m.get("n_gradient_updates"),
        "pbrs_enabled": bool(c.get("pbrs_enabled")),
        "pbrs_reward_version": c.get("pbrs_reward_version"),
        "constraint_critic_enabled": bool(c.get("constraint_critic_enabled")),
        "physics_aux_enabled": bool(c.get("physics_aux_enabled")),
        "transient_overtemp_rate": c.get("transient_overtemp_rate"),
        "final_lambda_thermal": lam_t,
    }
    row.update(_telemetry_signals(res))
    return row


def _group_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "label": LABEL.get(str(rows[0].get("group")) if rows else "", ""),
        "n_runs": len(rows),
        "seeds": sorted({r.get("seed") for r in rows}),
        "stats": {k: AUD._stat([_num(r.get(k)) for r in rows])
                  for k in METRICS},
        "per_run": rows,
    }


def _mean(group: dict[str, Any], key: str) -> float | None:
    if not group:
        return None
    return group["stats"].get(key, {}).get("mean")


def _std(group: dict[str, Any], key: str) -> float | None:
    if not group:
        return None
    return group["stats"].get(key, {}).get("std")


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # noqa: BLE001
        return None


def build() -> dict[str, Any]:
    results = _load_results()
    by_group: dict[str, list[dict[str, Any]]] = {}
    by_method: dict[str, list[dict[str, Any]]] = {}
    for res in results:
        row = _row(res)
        by_group.setdefault(str(row["group"]), []).append(row)
        by_method.setdefault(str(row["method"]), []).append(row)
    groups = {k: _group_summary(v) for k, v in sorted(by_group.items())}
    method_for_render = {
        m: {"label": LABEL.get(GROUP_OF_METHOD.get(m, ""), m),
            "seeds": sorted({r["seed"] for r in v}),
            "n_runs": len(v),
            "stats": {k: AUD._stat([_num(r.get(k)) for r in v])
                      for k in METRICS},
            "per_run": v}
        for m, v in by_method.items()
    }

    g = {k: groups.get(k, {}) for k in LABEL}
    random_r = _mean(g["RANDOM"], "best_screen_R_Ohm")

    def beats_random(key: str) -> bool | None:
        m, sd = _mean(g[key], "best_screen_R_Ohm"), _std(
            g[key], "best_screen_R_Ohm")
        if m is None or random_r is None:
            return None
        return m - max(sd or 0.0, 0.0) > random_r

    compare_keys = ("best_screen_R_Ohm", "valid_action_ratio",
                    "n_distinct_geometry_candidates")
    b = {k: _mean(g["B"], k) for k in compare_keys}
    c1 = {k: _mean(g["C1"], k) for k in compare_keys}
    c2 = {k: _mean(g["C2"], k) for k in compare_keys}
    c3 = {k: _mean(g["C3"], k) for k in compare_keys}
    b2 = {k: _mean(g["B2"], k) for k in compare_keys}

    def worse_than_b(x: dict[str, float | None]) -> bool:
        return all(x[k] is not None and b[k] is not None and x[k] < b[k]
                   for k in compare_keys)

    c3_degraded = worse_than_b(c3)
    c1_degraded = worse_than_b(c1)
    c2_degraded = worse_than_b(c2)

    def _seed_map(group: dict[str, Any], key: str) -> dict[int, float]:
        out: dict[int, float] = {}
        for row in group.get("per_run", []):
            v = _num(row.get(key))
            if v is not None:
                out[int(row.get("seed"))] = v
        return out

    c1_c3_identical = False
    if g["C1"].get("n_runs") == 3 and g["C3"].get("n_runs") == 3:
        c1_c3_identical = all(
            key_seed in _seed_map(g["C1"], key)
            and key_seed in _seed_map(g["C3"], key)
            and abs(_seed_map(g["C1"], key)[key_seed]
                    - _seed_map(g["C3"], key)[key_seed]) < 1e-12
            for key in compare_keys for key_seed in (0, 1, 2))

    if c3_degraded and c1_degraded and not c2_degraded:
        c_degradation = ("CONSTRAINT_CRITIC_DOMINANT_AUX_ZERO_EFFECT"
                         if c1_c3_identical else "CONSTRAINT_CRITIC_DOMINANT")
    elif c3_degraded and c2_degraded and not c1_degraded:
        c_degradation = "AUXILIARY_SUPERVISION_DOMINANT"
    elif c3_degraded and c1_degraded and c2_degraded:
        c_degradation = "BOTH_MODULES_DEGRADE"
    elif c3_degraded and not c1_degraded and not c2_degraded:
        c_degradation = "MODULE_INTERACTION_OR_PBRS_INTERVAL"
    else:
        c_degradation = "NOT_REPRODUCED_BY_ISOLATION"

    phys = _read_json(REPORTS / "physics_feasibility_benchmark.json") or {}
    coupled = _read_json(REPORTS / "coupled_series_case.json") or {}
    thermal = _read_json(REPORTS / "continuous_thermal_signal.json") or {}
    thermal_verdict = thermal.get("verdict") or {}

    phys_verdict = (phys.get("verdict") or {}).get(
        "official_domain_feasible", "UNKNOWN")
    coupled_status = (coupled.get("steady") or {}).get("status", "UNKNOWN")
    feasible_found = any(
        int((r.get("n_official_feasible") or 0)) > 0 for r in results)
    coupled_tmax = _num((coupled.get("steady") or {}).get("T_max_K"))
    t_limit = _num(thermal.get("T_limit_K")) or 3273.15
    if feasible_found:
        q1 = "YES"
    elif coupled_status == "OK" and coupled_tmax is not None \
            and coupled_tmax < t_limit:
        q1 = "YES_ONLY_UNDER_UNVERIFIED_ASSUMPTIONS"
    else:
        q1 = "NO"

    beats = {
        "B": beats_random("B"), "C1": beats_random("C1"),
        "C2": beats_random("C2"), "C3": beats_random("C3"),
        "B2": beats_random("B2"),
    }
    q6 = "YES" if any(v is True for v in beats.values()) else "NO"

    if q1.startswith("YES_ONLY"):
        q7 = ("TOPOLOGY_ACTION_AND_ENVELOPE_ASSUMPTIONS_FIRST: a conditional "
              "3-D structure passes 100 V, but it needs an unverified D8 "
              "envelope and endpoint-contact assumption; official-domain "
              "representation is the bottleneck")
    elif phys_verdict == "UNVERIFIED" and q1 == "NO":
        q7 = ("PHYSICS_MODEL_AND_TOPOLOGY_ACTION_FIRST: no official-domain "
              "structure passes 100 V; RL prompt engineering cannot manufacture "
              "thermal margin")
    elif q6 == "NO":
        q7 = "TOPOLOGY_ACTION_SPACE_FIRST: RL signal is usable but has not beaten random"
    else:
        q7 = "RL_TRAINING_MECHANISM_FIRST: a corrected arm beats random at equal budget"

    attribution = {
        "comparison_keys": list(compare_keys),
        "model_B_reference": b,
        "C1_constraint_only": c1,
        "C2_aux_only": c2,
        "C3_full": c3,
        "B2_ramp_pbrs": b2,
        "C3_degraded_vs_B": c3_degraded,
        "C1_degraded_vs_B": c1_degraded,
        "C2_degraded_vs_B": c2_degraded,
        "C1_identical_to_C3_per_seed": c1_c3_identical,
        "primary_C_degradation": c_degradation,
    }

    out = {
        "schema": "official_rl.v3_ablation_analysis/1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "budget_steps": 2000,
        "fairness": {
            "same_action_space": True,
            "same_screen_pde": True,
            "same_curriculum_proportions": True,
            "same_budget": True,
            "same_seed_set": [0, 1, 2],
            "old_v2_not_overwritten": True,
        },
        "by_group": groups,
        "by_method": method_for_render,
        "module_attribution": attribution,
        "physics_evidence": {
            "benchmark_verdict": phys_verdict,
            "coupled_series_status": coupled_status,
            "coupled_series_T_max_K": (coupled.get("steady") or {}).get(
                "T_max_K"),
            "continuous_signal_usable": thermal_verdict.get(
                "usable_as_continuous_learning_signal"),
            "continuous_signal_energy_ledger": thermal_verdict.get(
                "energy_ledger"),
        },
        "seven_questions": {
            "q1_official_feasible_structure": {
                "verdict": q1,
                "evidence": {
                    "official_domain_feasible": phys_verdict,
                    "series_coupled_status": coupled_status,
                    "series_coupled_T_max_K": coupled_tmax,
                    "series_coupled_temperature_limit_K": t_limit,
                    "official_feasible_structures_in_all_rl_runs": sum(
                        int(r.get("n_official_feasible") or 0) for r in results),
                },
            },
            "q2_main_bottleneck": {
                "verdict": q7,
                "evidence": {
                    "physics": phys.get("verdict"),
                    "coupled": (coupled.get("steady") or {}).get("status"),
                },
            },
            "q3_model_B_repeatability": {
                "verdict": ("EFFECTIVE_INFO_SUPPORTED_PERFORMANCE_NOT"
                            if (_mean(g["B"], "valid_action_ratio") or 0)
                            > (_mean(g["A"], "valid_action_ratio") or 0)
                            and (_mean(g["B"],
                                       "n_distinct_geometry_candidates") or 0)
                            > (_mean(g["A"],
                                     "n_distinct_geometry_candidates") or 0)
                            and beats["B"] is not True
                            else ("PERFORMANCE_SUPPORTED" if beats["B"]
                                  else "NOT_SUPPORTED")),
                "evidence": {
                    "A": {k: _mean(g["A"], k) for k in compare_keys},
                    "B": b,
                    "B_beats_random": beats["B"],
                },
            },
            "q4_model_C_degradation_module": {
                "verdict": c_degradation,
                "evidence": attribution,
            },
            "q5_continuous_thermal_signal": {
                "verdict": ("USABLE_FOR_CONTINUOUS_RANKING_ONLY"
                            if thermal_verdict.get(
                                "usable_as_continuous_learning_signal")
                            else "NOT_USABLE"),
                "evidence": thermal_verdict,
            },
            "q6_corrected_rl_beats_random": {
                "verdict": q6,
                "rule": ("mean(best_screen_R) - seed std > random mean at "
                         "equal 2000-step budget; SCREEN_ONLY ranking only"),
                "evidence": {
                    "random_best_screen_R": random_r,
                    "beats_random": beats,
                },
            },
            "q7_next_step_priority": {"verdict": q7},
        },
        "caveat": ("best_screen_R is SCREEN_ONLY. No official score exists "
                   "while radiation/lifetime are UNVERIFIED and no official "
                   "100 V design converges below 3273.15 K."),
    }
    return out


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def render_md(data: dict[str, Any]) -> str:
    lines = [
        "# v3 消融与统一归因分析", "",
        f"> 生成：{data['generated_at']}　预算：2000 步/方法　"
        "所有数值来自真实结果 JSON，SCREEN_ONLY 不是官方指标。", "",
        "## 等预算分组统计", "",
        "| 组 | seeds | 最佳 SCREEN R (Ω) | 合法动作率 | 去重几何 | "
        "100V 可行 | Phi_R=0 | λ_thermal max | PDE | 墙钟(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, grp in data["by_group"].items():
        s = grp["stats"]

        def m(name):
            return s.get(name, {}).get("mean")

        lines.append(
            f"| {key} {grp['label']} | {grp['n_runs']} | "
            f"{_fmt(m('best_screen_R_Ohm'))} | {_fmt(m('valid_action_ratio'))} | "
            f"{_fmt(m('n_distinct_geometry_candidates'))} | "
            f"{_fmt(m('n_official_feasible'))} | {_fmt(m('phi_R_zero_rate'))} | "
            f"{_fmt(m('lambda_thermal_max'))} | {_fmt(m('pde_calls'))} | "
            f"{_fmt(m('wall_seconds_to_budget'))} |")
    lines += ["", "## 七问判定", ""]
    for q, node in data["seven_questions"].items():
        lines += [f"### {q}", "", f"**{node['verdict']}**", ""]
        if "evidence" in node:
            lines += ["```json", json.dumps(node["evidence"], ensure_ascii=False,
                                            indent=2, default=str), "```", ""]
        if "rule" in node:
            lines += [f"判据：{node['rule']}", ""]
    lines += ["## 边界", "", data["caveat"], ""]
    return "\n".join(lines)


def main() -> int:
    data = build()
    jp = REPORTS / "v3_ablation_analysis.json"
    mp = REPORTS / "v3_ablation_analysis.md"
    jp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str),
                  encoding="utf-8")
    mp.write_text(render_md(data), encoding="utf-8")
    print(json.dumps({
        "json": str(jp), "md": str(mp),
        "groups": {k: v["n_runs"] for k, v in data["by_group"].items()},
        "seven_questions": {k: v["verdict"]
                            for k, v in data["seven_questions"].items()},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
