"""Audit paired lifetime-weight runs and assemble their archived final shapes."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from naura_topopt.official3d.fixed_electrodes import (
    CANONICAL_ORIGIN_M, ELECTRODE_PAD_1MM, H_DESIGN_M,
)
from naura_topopt.official3d.voxel import VoxelGrid
from naura_topopt.visualization.constraint_status import geometry_hash

RUNS = ROOT / "runs" / "official_rl_train"
OUTPUT = RUNS / "voxel_lifetime_weight4"


def load_run(seed: int, weight: int):
    name = "voxel_lifetime_02" if weight == 1 else "voxel_lifetime_w4_02"
    folder = RUNS / f"{name}_s{seed}"
    record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    if (record["status"] != "TRAINED" or record["steps_executed"] != 180
            or not record["weight_update_verified"]
            or record["config"]["lifetime_reward_weight"] != weight):
        raise ValueError(f"Incomplete or mismatched run {folder.name}")
    rechecks = record["official_100v_evaluations"]
    if [r["step"] for r in rechecks] != [0, 30, 60, 90, 120, 150, 179]:
        raise ValueError(f"Unexpected steady recheck schedule in {folder.name}")
    selected = record["best_feasible"]
    shape = folder / "final_shape.png"
    mask = np.load(folder / "best_feasible_mask.npy", allow_pickle=False)
    grid = VoxelGrid(mask, H_DESIGN_M, CANONICAL_ORIGIN_M)
    if geometry_hash(grid) != selected["design_geometry_hash"] or not shape.is_file():
        raise ValueError(f"Unverified shape output in {folder.name}")
    lifetime = record["lifetime_risk_training"]
    if not selected["lifetime_risk"]["screen_pass"] or lifetime["official_lifetime_ratio"] is not None:
        raise ValueError(f"Lifetime screening provenance mismatch in {folder.name}")
    valid = [r for r in rechecks if r["feasible"] and r["coupling_converged"]
             and r["lifetime_risk"]["cost"]["valid"] and r["P_rad_band1_W"] is not None]
    brightest = max(valid, key=lambda r: r["P_rad_band1_W"])

    penalties = []
    with (folder / "telemetry.jsonl").open(encoding="utf-8") as stream:
        trace = [json.loads(line) for line in stream]
    if [row["step"] for row in trace] != list(range(180)):
        raise ValueError(f"Missing or duplicate training steps in {folder.name}")
    for row in trace:
        risk = row.get("lifetime_risk") or {}
        logged = risk.get("reward_adjustment")
        if logged is None:
            continue
        if not math.isclose(logged, -weight * risk["cost"]["value"], rel_tol=1e-9):
            raise ValueError(f"Logged lifetime weight mismatch in {folder.name}")
        penalties.append(logged)
    if not penalties:
        raise ValueError(f"No measured lifetime feedback in {folder.name}")

    metrics = {
        "weight": weight,
        "run": str(folder.relative_to(ROOT)),
        "image": str(shape),
        "selected_step": selected["step"],
        "selected_hash": selected["design_geometry_hash"],
        "band1_W": selected["P_rad_band1_W"],
        "steady_peak_K": selected["T_max_K"],
        "risk": selected["lifetime_risk"]["cost"]["value"],
        "log10_fractional_recession_s_1": selected["lifetime_risk"]["log10_fractional_loss_rate_by_variant"]["physical_sign"]["value"],
        "risk_budget": lifetime["cost_budget"],
        "highest_measured_band1_W": brightest["P_rad_band1_W"],
        "risk_at_highest_measured_band1": brightest["lifetime_risk"]["cost"]["value"],
        "passed_rechecks": lifetime["n_research_screen_pass"],
        "valid_risk_rechecks": lifetime["n_valid_rechecks"],
        "unique_recheck_masks": len({r["design_geometry_hash"] for r in rechecks}),
        "distinct_candidates": record["n_distinct_geometry_candidates"],
        "accepted_actions": record["n_accepted"],
        "gradient_updates": record["n_gradient_updates"],
        "feedback_transition_count": len(penalties),
        "summed_negative_feedback": sum(penalties),
        "largest_step_penalty": -min(penalties),
    }
    return record, grid.mask, metrics, trace


def render_shape_comparison(pairs):
    width, height = 640, 771
    header = 110
    panel_title = 60
    image = Image.new("RGB", (3 * width, header + 2 * (height + panel_title)), "white")
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 40)
    text = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 26)
    draw.text((25, 13), "寿命奖励权重 1.0 与 4.0 的入选结构", font=title, fill="#152434")
    draw.text((25, 70), "0.2 mm 编辑  |  100 V 稳态筛查  |  功率为 0–3 µm 近似净出射",
              font=text, fill="#3d4b59")
    for pair in pairs:
        for row, key in enumerate(("weight1", "weight4")):
            point = pair[key]
            x = pair["seed"] * width
            y = header + row * (height + panel_title)
            draw.text((x + 15, y + 11), (f"权重 {point['weight']:.1f}  ·  种子 {pair['seed']}  ·  "
                                          f"{point['band1_W']:.2f} W  ·  风险 {point['risk']:.3g}"),
                      font=text, fill="#152434")
            with Image.open(point["image"]) as src:
                if src.size != (width, height):
                    raise ValueError(f"Unexpected shape image dimensions in {point['image']}")
                image.paste(src.convert("RGB"), (x, y + panel_title))
    image.save(OUTPUT / "weight_shape_comparison.png")


def main():
    pairs = []
    for seed in range(3):
        old, old_mask, base, before = load_run(seed, 1)
        new, new_mask, higher, after = load_run(seed, 4)
        for key in ("physics_hash", "resolution", "steps_per_stage", "initialization"):
            if old[key] != new[key]:
                raise ValueError(f"Paired runs differ in {key} for seed {seed}")
        old_cfg, new_cfg = old["config"], new["config"]
        unequal = {k for k in old_cfg.keys() | new_cfg.keys() if old_cfg.get(k) != new_cfg.get(k)}
        allowed = {"run_id", "lifetime_reward_weight", "lifetime_dense_feedback", "lifetime_critic_feedback"}
        if (unequal - allowed
                or not all(new_cfg[k] for k in ("lifetime_dense_feedback", "lifetime_critic_feedback"))):
            raise ValueError(f"Paired configuration mismatch: {unequal}")
        mask_diff = old_mask ^ new_mask
        if int(old_mask.sum()) != 296400 or int(new_mask.sum()) != 296400 or mask_diff[ELECTRODE_PAD_1MM].any():
            raise ValueError(f"Paired geometry violated equal volume or fixed contact for seed {seed}")
        deltas = np.asarray([row["action_vector"] for row in after]) - np.asarray(
            [row["action_vector"] for row in before])
        action_max_abs = np.max(np.abs(deltas), axis=1)
        action_differed = np.flatnonzero(action_max_abs > 1e-6)
        geometry_differed = [a["step"] for b, a in zip(before, after, strict=True)
                             if b["next_geometry_hash"] != a["next_geometry_hash"]]
        pairs.append({"seed": seed, "weight1": base, "weight4": higher,
                      "delta_band1_W": higher["band1_W"] - base["band1_W"],
                      "delta_risk": higher["risk"] - base["risk"],
                      "delta_steady_peak_K": higher["steady_peak_K"] - base["steady_peak_K"],
                      "changed_design_cells": int(mask_diff.sum()),
                      "different_continuous_actions": int(action_differed.size),
                      "first_different_continuous_action_step": (
                          int(action_differed[0]) if action_differed.size else None),
                      "max_absolute_action_component_delta": float(action_max_abs.max()),
                      "different_post_step_geometry_count": len(geometry_differed),
                      "first_different_post_step_geometry": next(iter(geometry_differed), None)})
    render_shape_comparison(pairs)
    path = OUTPUT / "weight_comparison.json"
    path.write_text(json.dumps({"scope": "100V_STEADY_RESEARCH_SCREEN", "pairs": pairs},
                               ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(path)
    for p in pairs:
        print(f"Seed {p['seed']}: Δband1={p['delta_band1_W']:+.3f} W, "
              f"Δrisk={p['delta_risk']:+.6f}, Δpeak={p['delta_steady_peak_K']:+.3f} K, "
              f"changed geometry cells={p['changed_design_cells']}")


if __name__ == "__main__":
    main()
