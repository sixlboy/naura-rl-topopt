"""Rebuild the v3 experiment ledger from the ACTUAL result files.

The earlier phrase "nine training runs for A/B/C1/C2/C3/B2" conflated the
nine NEW v3 ablation runs with the nine inherited A/B/C3 reference runs.
This script resolves every method to its real files, seeds, step counts and
directory so the accounting is reproducible and never overstates new work.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

SOURCES: tuple[tuple[str, str, str], ...] = (
    # (method, group, directory)
    ("sac_full", "A", "runs/official_rl_train/experiments"),
    ("sac_pbrs_v2", "B", "runs/official_rl_train/corrected_experiments_v2"),
    ("sac_physics_v2", "C3", "runs/official_rl_train/corrected_experiments_v2"),
    ("sac_c1_v3", "C1", "runs/official_rl_train/ablation_v3"),
    ("sac_c2_v3", "C2", "runs/official_rl_train/ablation_v3"),
    ("sac_b2_v3", "B2", "runs/official_rl_train/ablation_v3"),
    ("random", "RANDOM", "runs/official_rl_train/experiments"),
    ("random_s1", "RANDOM", "runs/official_rl_train/corrected_experiments"),
    ("random_s2", "RANDOM", "runs/official_rl_train/corrected_experiments"),
    ("sac_standard", "STANDARD", "runs/official_rl_train/experiments"),
    ("global_search", "GLOBAL", "runs/official_rl_train/experiments"),
)

NEW_V3_METHODS = {"sac_c1_v3", "sac_c2_v3", "sac_b2_v3"}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    methods: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"runs": [], "seeds": [], "steps": [], "dirs": []})
    seen: set[Path] = set()
    for method, group, directory in SOURCES:
        d = ROOT / directory
        for path in sorted(d.glob(f"{method}_s*_2000.json")):
            if path in seen:
                continue
            seen.add(path)
            row = _load(path)
            actual = str(row.get("method") or method)
            entry = methods[group]
            entry["runs"].append(path.relative_to(ROOT).as_posix())
            entry["seeds"].append(int(row.get("seed") or 0))
            entry["steps"].append(int(row.get("steps_executed")
                                      or row.get("steps_planned") or 0))
            entry["dirs"].append(directory)
            entry["method"] = actual

    new_runs = sum(len(v["runs"]) for g, v in methods.items()
                   if g in {"C1", "C2", "B2"})
    inherited = sum(len(v["runs"]) for g, v in methods.items()
                    if g not in {"C1", "C2", "B2"})
    out = {
        "schema": "official_rl.v3_experiment_ledger/1",
        "purpose": "correct the 'nine trainings' vs six methods accounting",
        "accounting": {
            "methods_in_v3_analysis": sorted(methods),
            "n_methods": len(methods),
            "n_new_v3_runs": new_runs,
            "new_v3_methods": ["C1", "C2", "B2"],
            "n_inherited_reference_runs": inherited,
            "inherited_methods": ["A", "B", "C3", "RANDOM", "STANDARD", "GLOBAL"],
            "n_total_runs_used": new_runs + inherited,
            "correction": (
                "The nine runs in runs/official_rl_train/ablation_v3 are ONLY "
                "C1/C2/B2 (3 seeds each). A/B/C3 are existing 3-seed v1/v2 "
                "results reused as references; they were NOT re-trained in v3."
            ),
            "all_steps_2000": all(s == 2000 for v in methods.values()
                                  for s in v["steps"]),
            "seeds_per_method": {g: sorted(set(v["seeds"]))
                                 for g, v in methods.items()},
        },
        "groups": {g: dict(v) for g, v in sorted(methods.items())},
    }
    jpath = ROOT / "reports" / "v3_experiment_ledger.json"
    jpath.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                     encoding="utf-8")

    lines = [
        "# v3 实验台账（按真实结果文件复核）",
        "",
        f"生成脚本：`scripts/build_v3_ledger.py`；数据源：{jpath.relative_to(ROOT).as_posix()}。",
        "",
        "## 统计更正",
        "",
        "旧的“九次训练覆盖 A/B/C1/C2/C3/B2”表述**不准确**。",
        f"真实情况：v3 新训练 **{new_runs} 次**，只覆盖 C1 / C2 / B2 三个方法（各 3 seeds × 2000 步）；"
        f"A / B / C3 是既有 v1/v2 的 3-seed 结果，作为参考**复用**，v3 未重跑。"
        f"v3 分析共使用 {new_runs + inherited} 份真实结果文件。",
        "",
        "## 逐方法核对",
        "",
        "| 分组 | 方法 | 运行数 | 种子 | 步数 | 来源目录 | 本轮性质 |",
        "|---|---|---:|---|---|---|",
    ]
    for g, v in sorted(methods.items()):
        nature = "v3 新训练" if g in {"C1", "C2", "B2"} else "既有结果复用"
        lines.append(
            f"| {g} | `{v.get('method')}` | {len(v['runs'])} | "
            f"{sorted(set(v['seeds']))} | {sorted(set(v['steps']))} | "
            f"{', '.join(sorted(set(v['dirs'])))} | {nature} |")
    lines += [
        "",
        "所有被纳入对照的运行均为 2000 步；C1/C2/B2 的真实结果位于 "
        "`runs/official_rl_train/ablation_v3/`，v1/v2 结果目录保持原样未覆盖。",
        "",
    ]
    mpath = ROOT / "reports" / "v3_experiment_ledger.md"
    mpath.write_text("\n".join(lines), encoding="utf-8")
    print(f"new_v3_runs={new_runs} inherited={inherited} total={new_runs + inherited}")
    print(mpath)


if __name__ == "__main__":
    main()
