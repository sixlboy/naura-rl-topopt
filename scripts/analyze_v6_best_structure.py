"""v6: real 100 V physics audit of the BEST SAC-discovered structure.

A reward increase, a new design hash or a lower cold resistance is not a
radiation claim.  This script takes the design that the v6 runs recorded as
the best FEASIBLE 100 V band1 re-check, re-solves it from disk (`best_shape.npy`)
with the same coupled solver used for S1 and branch_stubs, and decomposes the
band1 change into input-power and conversion-efficiency terms.

Outputs: reports/v6_best_structure.json and .md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyze_v6_radiation_mechanism import (  # noqa: E402
    LIB, decompose, structure_report)
from naura_topopt.official3d.feasible_library import FeasibleLibrary  # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid  # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402


def _sum_on(r, region):
    c = r["facets_cells"]
    sel = region[c[:, 0], c[:, 1], c[:, 2]]
    return (float(r["q1"][sel].sum()), float(r["areas"][sel].sum()),
            float(r["Tf"][sel].mean()) if sel.any() else None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="v6_sac_rad_fb_s*.json")
    ap.add_argument("--out", default="reports/v6_best_structure.json")
    a = ap.parse_args()

    spec = official_problem_spec()
    lib = FeasibleLibrary(LIB)
    g_s1 = lib.load_grid("s1_series_box")
    pattern = a.pattern
    results = sorted((ROOT / "runs" / "official_rl_train" / "v6_experiments"
                      ).glob(pattern))
    if not results:
        raise SystemExit(f"no runs matching {pattern}")
    best = None
    for p in results:
        r = json.loads(p.read_text(encoding="utf-8"))
        v = r.get("v6") or {}
        gain = v.get("band1_best_gain_pct_vs_start")
        margin = v.get("band1_best_T_max_K")
        if gain is None or margin is None:
            continue
        if margin <= spec.spec.T_limit_K - 150.0 and (
                best is None or gain > best[0]):
            best = (gain, r, p)
    if best is None:
        raise SystemExit("no run with a trustworthy feasible best structure")
    gain_claim, run, result_path = best
    mask_path = ROOT / "runs" / "official_rl_train" / run["run_id"] / "best_shape.npy"
    if not mask_path.exists():
        raise SystemExit(f"missing real best shape: {mask_path}")
    mask = np.load(mask_path)
    if mask.shape != g_s1.mask.shape:
        raise SystemExit(f"shape mismatch {mask.shape} != {g_s1.mask.shape}")
    g_best = VoxelGrid(np.ascontiguousarray(mask, bool), g_s1.h, g_s1.origin,
                       dict(g_s1.meta))

    print("[v6] re-solving S1 from the library ...", flush=True)
    s1, r1 = structure_report("s1_series_box", g_s1, spec)
    print(f"[v6] re-solving best from {mask_path} ...", flush=True)
    bs, r2 = structure_report(run["run_id"], g_best, spec)

    dec = decompose(s1, bs, s1, bs)
    m1 = np.asarray(r1["mask"], bool)
    m2 = np.asarray(r2["mask"], bool)
    retained, added, removed = m1 & m2, m2 & ~m1, m1 & ~m2
    p_ret1, a_ret1, T_ret1 = _sum_on(r1, retained)
    p_ret2, a_ret2, T_ret2 = _sum_on(r2, retained)
    p_add2, a_add2, T_add2 = _sum_on(r2, added)
    p_rem1, a_rem1, T_rem1 = _sum_on(r1, removed)
    spatial = {
        "band1_retained_S1_W": p_ret1, "band1_retained_best_W": p_ret2,
        "retained_delta_W": p_ret2 - p_ret1,
        "band1_on_added_best_facets_W": p_add2,
        "band1_on_removed_S1_facets_W": p_rem1,
        "added_area_cm2": a_add2 * 1e4, "removed_area_cm2": a_rem1 * 1e4,
        "added_mean_facet_T_K": T_add2,
        "retained_mean_facet_T_S1_K": T_ret1,
        "retained_mean_facet_T_best_K": T_ret2,
        "check_closure_W": (p_ret2 + p_add2) - (p_ret1 + p_rem1),
        "note": ("three disjoint coarse cell sets: retained / added / removed. "
                 "P(best)-P(S1) = delta(retained) + added - removed, exactly."),
    }
    qc = r2["es"].q_joule
    Tc = r2["ts"].T
    spatial["added_region_cells"] = int(added.sum())
    spatial["added_region_joule_fraction"] = float(
        qc[added].sum() / max(qc[m2].sum(), 1e-30))
    spatial["added_region_T_mean_K"] = float(Tc[added].mean()) if added.any() else None

    payload = {
        "schema": "official_rl.v6_best_structure/1",
        "source_run": run["run_id"],
        "result_json": str(result_path.relative_to(ROOT)),
        "best_shape_npy": str(mask_path.relative_to(ROOT)),
        "geometry_hash": (run.get("v6") or {}).get("band1_best_geometry_hash"),
        "claimed_band1_gain_pct": gain_claim,
        "n_design_cells_designed": int(mask.sum()),
        "n_design_cells_S1": int(g_s1.mask.sum()),
        "legal_volume": bool(mask.sum() == g_s1.mask.sum()),
        "electrodes_unchanged": bool((
            mask & np.asarray(g_s1.meta["fixed"], bool)).sum()
            == np.asarray(g_s1.meta["fixed"], bool).sum()),
        "mask_identical_to_S1": bool(np.array_equal(mask, np.asarray(g_s1.mask, bool))),
        "structures": {"s1_series_box": s1, run["run_id"]: bs},
        "decomposition": dec,
        "spatial_attribution": spatial,
        "verification": ("REAL_100V_COUPLED_ELECTRO_THERMAL_PDE; "
                         "re-solved from best_shape.npy, not from training memory"),
    }
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                   encoding="utf-8")

    d = payload["decomposition"]
    md = [
        "# v6 最佳结构的真实 100 V 复核", "",
        f"- 来源：`{run['run_id']}`（{result_path.relative_to(ROOT)}）",
        f"- 几何 hash：`{payload['geometry_hash']}`；等体积："
        f"**{payload['legal_volume']}**，电极固定层未变："
        f"**{payload['electrodes_unchanged']}**，与 S1 不同："
        f"**{not payload['mask_identical_to_S1']}**",
        f"- band1：S1 {d['P_band1_S1_W']:.2f} W → "
        f"{d['P_band1_branch_W']:.2f} W（**{d['relative_gain_pct']:.2f}%**）",
        f"- 输入功率 {d['P_in_S1_W']:.1f} → {d['P_in_branch_W']:.1f} W "
        f"({d['P_in_change_pct']:.2f}%)，η {d['eta_S1']:.4f} → "
        f"{d['eta_branch']:.4f} ({d['eta_change_pct']:.2f}%)",
        f"- 精确分解：输入功率效应 {d['level1_input_power_effect_W']:.2f} W "
        f"({d['level1_share_of_gain_from_extra_input_power_pct']:.1f}%)，"
        f"转化效率效应 {d['level1_conversion_effect_W']:.2f} W "
        f"({d['level1_share_of_gain_from_conversion_pct']:.1f}%)",
        f"- 效率项：面积 {d['level2_area_effect_W']:.2f} W，"
        f"T⁴ 加权表面 {d['level2_temperature_effect_W']:.2f} W，"
        f"自遮挡 {d['level2_occlusion_effect_W']:.2f} W，"
        f"闭合误差 {d['level2_closure_error_W']:.2e} W",
        f"- 保留表面 Δ {spatial['retained_delta_W']:.2f} W；"
        f"新增表面 {spatial['band1_on_added_best_facets_W']:.2f} W "
        f"({spatial['added_mean_facet_T_K']:.0f} K)；"
        f"移除表面 {spatial['band1_on_removed_S1_facets_W']:.2f} W",
        f"- T_max {bs['thermal']['T_max_K']:.1f} K，"
        f"安全裕量 {bs['thermal']['safety_margin_K']:.1f} K，"
        f"R {bs['electrical']['resistance_Ohm']:.3f} Ω，"
        f"连通性 {bs['geometry']['n_components']} 分量，"
        f"粗化判定 {bs['geometry']['guard_verdict']}",
        "",
        "结论只用真实净辐射功率；reward、冷态电阻或 hash 变化均不作为证据。",
    ]
    md_path = out.with_suffix(".md")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"-> {out}\n-> {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
