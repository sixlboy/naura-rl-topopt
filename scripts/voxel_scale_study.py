"""Run or compare the paired edit-voxel SAC study using saved results."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from naura_topopt.official3d import fixed_electrodes as fe
from naura_topopt.official3d.multires3d import coarsen_guard, geodesic_distance
from naura_topopt.official3d.voxel import VoxelGrid, _neighbour_count_of
from naura_topopt.official_rl.topology_actions import gap_channel
from naura_topopt.visualization.constraint_status import geometry_hash

CONFIG = ROOT / "configs" / "train_voxel_scale_study.yaml"


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def compare_run(run, result, initial):
    name = run["name"]
    resolution = result.get("resolution") or {}
    initial_info = result.get("initialization") or {}
    ok = (result.get("status") == "TRAINED"
          and result.get("method") == run["method"]
          and result.get("steps_executed") == run["total_steps"]
          and result.get("seed") == run["seed"]
          and resolution.get("edit_voxel_cells") == run["edit_voxel_cells"]
          and resolution.get("design_resolution_m") == 0.0001
          and resolution.get("steady_recheck_resolution_m") == 0.0002
          and initial_info.get("candidate_id") == run["init_candidate_ids"][0]
          and initial_info.get("applied") and result.get("weight_update_verified"))
    shape = result.get("final_shape") or {}
    best = result.get("best_feasible") or {}
    row = {"run": name, "seed": run["seed"], "edit_voxel_mm": run["edit_voxel_cells"] * 0.1,
           "status": "PENDING" if not result else "INCOMPLETE_OR_MISMATCHED",
           "training_status": result.get("status"), "steps": result.get("steps_executed"),
           "legal_action_ratio": result.get("valid_action_ratio"),
           "accepted_actions": result.get("n_accepted"),
           "unique_designs": result.get("n_distinct_geometry_candidates"),
           "gradient_updates": result.get("n_gradient_updates"),
           "rejection_counts": (result.get("v5") or {}).get("rejection_counts"),
           "band1_steady_W": best.get("P_rad_band1_W"), "steady_peak_K": best.get("T_max_K"),
           "steady_input_W": best.get("P_W")}
    if run.get("lifetime_reward_enabled"):
        measured = [e for e in result.get("official_100v_evaluations", [])
                    if (e.get("lifetime_risk") or {}).get("cost", {}).get("valid")
                    and e.get("P_rad_band1_W") is not None]
        highest = max(measured, key=lambda e: e["P_rad_band1_W"], default={})
        life = best.get("lifetime_risk") or {}
        row.update(lifetime_training=result.get("lifetime_risk_training"),
                   lifetime_cost=life.get("cost", {}).get("value"),
                   lifetime_screen_pass=life.get("screen_pass"),
                   highest_measured_band1_W=highest.get("P_rad_band1_W"),
                   highest_band1_lifetime_cost=(highest.get("lifetime_risk") or {}).get("cost", {}).get("value"),
                   unique_lifetime_evaluations=len({e["design_geometry_hash"] for e in measured}))
        if best:
            ok = ok and life.get("screen_pass") is True and best.get("coupling_converged") is True
    if not ok or not all(shape.get(key) and Path(shape[key]).is_file() for key in ("mask", "image")):
        return row, None
    mask = np.load(shape["mask"], allow_pickle=False)
    if (mask.shape != initial.shape or mask.dtype != bool or mask.sum() != initial.sum()
            or not mask[fe.ELECTRODE_PAD_1MM & initial].all()
            or sha256(mask.tobytes()).hexdigest()[:20] != shape.get("geometry_hash_sha256")):
        return row, None
    grid = VoxelGrid(mask, fe.H_DESIGN_M, fe.CANONICAL_ORIGIN_M)
    n_components = int(grid.component_sizes().size)
    if (n_components != 1 or
            (best and geometry_hash(grid) != best.get("design_geometry_hash"))):
        return row, None
    starts = np.zeros_like(mask)
    starts[:, :, 0] = (fe.ELECTRODE_PAD_1MM & mask)[:, :, 0]
    end = (fe.ELECTRODE_PAD_1MM & mask)[:, :, -1]
    distance = geodesic_distance(mask, starts)[:, :, -1][end]
    path_hops = int(distance.min()) if distance.size and np.all(distance >= 0) else None
    row.update(status="COMPLETE", final_shape=shape["image"], final_mask=shape["mask"],
               shape_selection=shape.get("selection"),
               start_hash=initial_info.get("geometry_hash"), physics_hash=result.get("physics_hash"),
               modified_design_cells=int(np.count_nonzero(mask ^ initial)),
               face_connected_components=n_components, volume_mm3=grid.volume * 1e9,
               electrode_shortest_path_design_hops=path_hops,
               raw_surface_mm2=float((6 - _neighbour_count_of(mask)[mask]).sum()) * (grid.h * 1e3) ** 2,
               one_cell_gap_sites=int(gap_channel(mask, dmax=1).sum()))
    return row, mask


def retained_mask(result, selected, initial):
    info = result.get("best_structure") or {}
    path = info.get("mask_npy")
    if not path or not Path(path).is_file():
        return None, None
    mask = np.load(path, allow_pickle=False)
    if (mask.shape != selected.shape or mask.dtype != bool or mask.sum() != initial.sum()
            or not mask[fe.ELECTRODE_PAD_1MM & initial].all()):
        return None, None
    return mask, path


def screen_projection(mask):
    grid = VoxelGrid(mask, fe.H_DESIGN_M, fe.CANONICAL_ORIGIN_M)
    return coarsen_guard(fe.install_fixed_electrode(grid), 2, gap_diagnostics=False)


def write_report(spec, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    run_root = ROOT / spec["compute"]["root"] / "official_rl_train"
    first = spec["runs"][0]
    initial = np.load(ROOT / first["feasible_library"] / first["init_candidate_ids"][0] / "mask.npy",
                      allow_pickle=False)
    initial_screen, _ = screen_projection(initial)
    rows, pairs_by_seed = [], {}
    for run in spec["runs"]:
        result = read_json(run_root / run["name"] / "result.json")
        if not result:
            result = read_json(out / f"{run['name']}.json")
        row, mask = compare_run(run, result, initial)
        rows.append(row)
        if mask is not None:
            last, last_path = retained_mask(result, mask, initial)
            if last is not None:
                last_screen, screen_guard = screen_projection(last)
                row.update(retained_mask=last_path,
                           retained_modified_design_cells=int((last ^ initial).sum()),
                           retained_modified_screen_cells=int((last_screen.mask ^ initial_screen.mask).sum()),
                           retained_screen_rankable=screen_guard["rankable_by_coarse_resistance"])
            pairs_by_seed.setdefault(run["seed"], {})[run["edit_voxel_cells"]] = (row, mask)
    pairs = []
    for seed, arms in sorted(pairs_by_seed.items()):
        if set(arms) != {1, 2}:
            continue
        (fine, fine_mask), (coarse, coarse_mask) = arms[1], arms[2]
        if not all(fine[key] and fine[key] == coarse[key] for key in ("start_hash", "physics_hash")):
            continue
        a, b = fine["band1_steady_W"], coarse["band1_steady_W"]
        terminal_differences = None
        if fine.get("retained_mask") and coarse.get("retained_mask"):
            last_fine = np.load(fine["retained_mask"], allow_pickle=False)
            last_coarse = np.load(coarse["retained_mask"], allow_pickle=False)
            terminal_differences = int((last_fine ^ last_coarse).sum())
        pairs.append({"seed": seed, "different_design_cells": int((fine_mask ^ coarse_mask).sum()),
                      "iou": float((fine_mask & coarse_mask).sum() / (fine_mask | coarse_mask).sum()),
                      "different_retained_design_cells": terminal_differences,
                      "band1_delta_01_minus_02_W": a - b if a is not None and b is not None else None})
    state = "COMPLETE" if len(pairs) * 2 == len(rows) else "PARTIAL"
    report = {"status": state, "runs": rows, "pairs": pairs,
              "design_lattice_mm": 0.1, "screen_grid_mm": 0.2, "cold_start": "UNVERIFIED"}
    (out / "voxel_scale_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def fmt(value):
        return "—" if value is None else f"{value:.4g}"

    title = "带寿命风险项的编辑体素 SAC 对照" if first.get("lifetime_reward_enabled") else "编辑体素尺度的 SAC 配对对照"
    lines = [f"# {title}", "", f"状态 `{state}`，完成 {len(pairs)} / {len(rows) // 2} 对。", "",
             "设计与计数格固定 0.1 mm。两组共用 0.2 mm 求解格和 8×8 mm 方形包络。每步允许搬移的材料体积上限相同。Band1 与温度来自 100 V 稳态筛选，冷启动待验证。",
             "", "形貌列链接到按相同规则选出的结构。末轮保留结构的改动格数分别在设计格及求解格上与起点异或计数。未复评的掩码无对应的稳态功率。",
             "", "| 运行 | 编辑体素 mm | 状态 | 接受动作数 | 合法率 | 选中结构改动格数 | 末轮改动格数（设计格 / 求解格） | 选中结构电极间最短格步数 | Band1 W | 稳态峰值 K | 形貌及选择依据 |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        image = f"[final_shape.png]({Path(row['final_shape']).as_posix()})" if row.get("final_shape") else "—"
        if row.get("shape_selection"):
            image += f" · `{row['shape_selection']}`"
        lines.append(f"| {row['run']} | {row['edit_voxel_mm']:.1f} | {row['status']} | "
                     f"{fmt(row['accepted_actions'])} | "
                     f"{fmt(row['legal_action_ratio'])} | {fmt(row.get('modified_design_cells'))} | "
                     f"{fmt(row.get('retained_modified_design_cells'))} / "
                     f"{fmt(row.get('retained_modified_screen_cells'))} | "
                     f"{row.get('electrode_shortest_path_design_hops') or '—'} | "
                     f"{fmt(row['band1_steady_W'])} | {fmt(row['steady_peak_K'])} | {image} |")
    lines += ["", "| 种子 | 两组选中结构异或格数 | 选中结构 IoU | 两组末轮保留结构异或格数 | ΔBand1（0.1 − 0.2 mm），W |",
              "|---:|---:|---:|---:|---:|"]
    for pair in pairs:
        lines.append(f"| {pair['seed']} | {pair['different_design_cells']} | {pair['iou']:.6f} | "
                     f"{fmt(pair['different_retained_design_cells'])} | "
                     f"{fmt(pair['band1_delta_01_minus_02_W'])} |")
    if first.get("lifetime_reward_enabled"):
        lines += ["", "## 寿命风险筛查", "",
                  f"本次采用工程风险预算 {first['lifetime_cost_budget']:.2f}，以候选自身已收敛的 100 V 稳态温度场计算局部退蚀风险。赛题寿命与相对初始圆柱的寿命比仍待验证。",
                  "", "| 运行 | 寿命风险标签数（复评 / 去重几何 / 学习步） | 风险筛查通过复评数 | 入选风险值 | 已测最高 Band1 W | 最高 Band1 候选风险值 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in rows:
            life = row.get("lifetime_training") or {}
            lines.append(f"| {row['run']} | {fmt(life.get('n_valid_rechecks'))} / "
                         f"{fmt(row.get('unique_lifetime_evaluations') if life else None)} / "
                         f"{fmt(life.get('n_valid_cost_transitions'))} | "
                         f"{fmt(life.get('n_research_screen_pass'))} | {fmt(row.get('lifetime_cost'))} | "
                         f"{fmt(row.get('highest_measured_band1_W'))} | {fmt(row.get('highest_band1_lifetime_cost'))} |")
    lines.append("")
    (out / "voxel_scale_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{state}: {len(pairs)} paired results -> {out / 'voxel_scale_report.md'}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG, help="Study YAML used for training")
    parser.add_argument("--launch", action="store_true", help="Start the six training runs explicitly")
    parser.add_argument("--resume", action="store_true", help="Resume incomplete runs with --launch")
    args = parser.parse_args()
    if args.resume and not args.launch:
        parser.error("--resume requires --launch")
    config = args.config.resolve()
    spec = yaml.safe_load(config.read_text(encoding="utf-8"))
    out = ROOT / spec["experiments_dir"]
    report = write_report(spec, out)
    pending = [row["run"] for row in report["runs"] if row["status"] != "COMPLETE"]
    if not args.launch or not pending:
        return 0
    run_root = ROOT / spec["compute"]["root"] / "official_rl_train"
    if not args.resume and any((run_root / name).exists() for name in pending):
        parser.error("An incomplete run already has artifacts. Use --launch --resume to continue.")
    command = [sys.executable, str(ROOT / "scripts" / "run_rl_experiments.py"),
               "--config", str(config), "--only", ",".join(pending)]
    if args.resume:
        command.append("--resume")
    process = subprocess.run(command, cwd=ROOT, check=False)
    final = write_report(spec, out)
    return process.returncode or int(final["status"] != "COMPLETE")


if __name__ == "__main__":
    raise SystemExit(main())
