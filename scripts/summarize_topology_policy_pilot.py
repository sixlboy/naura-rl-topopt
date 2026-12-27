"""Verify matched physical budgets and write the pilot's paired comparison."""
from pathlib import Path
import json

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "topology_policy_comparison.yaml"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measured_result(folder, settings):
    result = read_json(folder / "result.json")
    assert result["formal_reward"] is None and result["official_lifetime"] == "UNVERIFIED", folder
    assert result["coupled_evaluations"] == settings["rechecks"], folder
    records = result["rechecks"]
    assert len(records) == settings["rechecks"] and len({r["design_geometry_hash"] for r in records}) == len(records), folder
    eligible = [r for r in records if r["lifetime_risk"]["screen_pass"]]
    incumbent = max(eligible, key=lambda r: r["P_rad_band1_W"])
    assert result["best_feasible"]["design_geometry_hash"] == incumbent["design_geometry_hash"], folder
    image = Path(result["final_shape"]["image"])
    assert image.is_file(), folder
    moves = [json.loads(x) for x in (folder / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    progress = [x for x in moves if "measured" in x]
    attempts = [x for x in moves if "options" in x]
    assert len(attempts) == (settings["rechecks"] - 1) * settings["moves_per_round"], folder
    assert all(len(x["options"]) + sum(x["rejected"].values()) == settings["candidate_attempts"]
               for x in attempts), folder
    assert all(x["choice"] is None or x["choice"] in x["options"] for x in attempts), folder
    assert len(progress) == settings["rechecks"] - 1, folder
    if result["method"] == "hierarchical_rl":
        assert result["policy"]["updates"] == len(progress), folder
    sensitivity = {}
    for cap in (0.05, 0.20, settings["lifetime_cost_budget"]):
        below = [r["P_rad_band1_W"] for r in eligible if r["lifetime_risk"]["cost"]["value"] <= cap]
        sensitivity[f"{cap:.2f}"] = max(below, default=None)
    return {
        "method": result["method"], "seed": result["seed"],
        "initial_hash": records[0]["design_geometry_hash"], "initial_W": result["initial_band1_W"],
        "best_hash": incumbent["design_geometry_hash"], "best_step": incumbent["step"],
        "best_W": incumbent["P_rad_band1_W"], "T_max_K": incumbent["T_max_K"],
        "risk": incumbent["lifetime_risk"]["cost"]["value"],
        "risk_passes": len(eligible), "new_passes": len(eligible) - 1,
        "measured_new_hashes": [r["design_geometry_hash"] for r in records[1:]],
        "candidate_attempts": len(attempts) * settings["candidate_attempts"],
        "coupled_evaluations": result["coupled_evaluations"],
        "screened_isothermal": result["isothermal_evaluations"],
        "best_measured_W_by_risk_cap": sensitivity,
        "policy": result["policy"], "seconds": result["wall_seconds"],
        "image": str(image), "result": str(folder / "result.json"),
    }


def main():
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    runs = ROOT / settings["root"] / "official_rl_train"
    pairs = []
    for seed in settings["seeds"]:
        a, b = [measured_result(runs / f"{settings['study']}_{method}_s{seed}", settings)
                for method in ("active_search", "hierarchical_rl")]
        assert (a["initial_hash"], a["initial_W"]) == (b["initial_hash"], b["initial_W"])
        pairs.append({"seed": seed, "active_search": a, "hierarchical_rl": b,
                      "delta_net_W": b["best_W"] - a["best_W"],
                      "delta_risk": b["risk"] - a["risk"]})
    target = runs / settings["study"]
    target.mkdir(exist_ok=True)
    data = target / "comparison.json"
    data.write_text(json.dumps({"scope": "STEADY_RESEARCH_PILOT", "pairs": pairs},
                               ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    report = ROOT / "reports" / "topology_policy_pilot.md"
    ref = pairs[0]["active_search"]["initial_W"]
    lines = [
        "# 主动搜索与分层强化学习的第一轮配对试验", "",
        f"两种方法各跑三个种子，从同一参考结构 {ref:.2f} W 出发。每臂各有 {settings['rechecks']} 次 "
        f"100 V 稳态耦合复评（含起点），每次新复评前最多走 {settings['moves_per_round']} 步，"
        f"每步用同一规则尝试 {settings['candidate_attempts']} 个候选。两种方法使用同一选型阈值 "
        f"{settings['lifetime_cost_budget']:.2f} 和 0–3 µm 净出射排序。", "",
        "主动搜索用已复评样本更新出射与退蚀风险的岭回归模型，并用冷态电阻及候选不确定度辅助选点。"
        "分层 RL 先在可用的动作族与规模组合中选择，再选具体几何，使用整段轨迹末端的真实物理复评更新两层策略。"
        "两组均只在通过等体积、六邻域连通、固定电极及粗化拓扑守卫的候选中选择。", "",
        "| 种子 | 主动搜索净出射 W | 分层 RL 净出射 W | RL 减主动 W | 风险 主动 / RL | 新通过复评 主动 / RL | 主动 / RL 形貌 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for pair in pairs:
        a, b = pair["active_search"], pair["hierarchical_rl"]
        lines.append(f"| {pair['seed']} | {a['best_W']:.2f} | {b['best_W']:.2f} | {pair['delta_net_W']:+.2f} "
                     f"| {a['risk']:.4g} / {b['risk']:.4g} | {a['new_passes']} / {b['new_passes']} "
                     f"| [主动](<{Path(a['image']).as_posix()}>) / [RL](<{Path(b['image']).as_posix()}>) |")
    lines.extend(["", "附加对照用同一批已求解的候选重排。0.05 与 0.20 是事后筛查切片，训练预算仍为 0.50。", "",
                  "| 风险上限 | 种子 | 主动搜索净出射 W | 分层 RL 净出射 W |",
                  "|---:|---:|---:|---:|"])
    for cap in ("0.05", "0.20"):
        for pair in pairs:
            a, b = (pair[k]["best_measured_W_by_risk_cap"][cap]
                    for k in ("active_search", "hierarchical_rl"))
            cells = ["无可比较结构" if x is None else f"{x:.2f}" for x in (a, b)]
            lines.append(f"| {cap} | {pair['seed']} | {' | '.join(cells)} |")
    lines.extend(["", "等温电场求解次数随各方法实际遇到的合法候选数变化，配对数据记录了该成本和总耗时。"
                  "本轮只有一个起点、一个风险预算，每个 RL 种子仅作三次轨迹更新。结果属于稳态工程筛查，"
                  "实际冷启动、正式寿命与正式奖励仍未验证。", "",
                  f"[配对台账](<{data.as_posix()}>) · [实验配置](<{CONFIG.as_posix()}>)。"])
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)
    for p in pairs:
        print(f"S{p['seed']} RL minus active = {p['delta_net_W']:+.3f} W, risk {p['delta_risk']:+.6f}")


if __name__ == "__main__":
    main()
