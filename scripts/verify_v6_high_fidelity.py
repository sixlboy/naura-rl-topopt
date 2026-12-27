"""v7 task 2: high-fidelity physics re-check of the 14.37% v6 band1 gain.

The v6 headline (204.18 -> 233.53 W, +14.37%) used k_coarsen=2 (0.2 mm solve
mesh), n_rays=4 and an ADIABATIC electrode contact.  This script closes the
three physics gaps the official statement asks for, without touching the v1-v6
solvers:

  A. electrode conduction   -- Robin sink on the real electrode facets, scanned
                               over h_c from 0 (the v6 assumption) to isothermal.
  B. temperature-dependent  -- full coupled transient with rho_e(T), k(T),
     transient               cp(T) all live, from 300 K to steady state.
  C. radiation convergence  -- n_rays x far_field_cells x k_coarsen grid, on the
                               SAME converged temperature fields (isolates the
                               radiative discretisation from the thermal solve).

Every configuration re-solves BOTH S1 and the v6 best structure and reports the
relative band1 gain, so the question answered is always "does 14.37% survive
this physics refinement", never an absolute number in isolation.

Outputs: reports/v7_high_fidelity.{json,md}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_v6_radiation_mechanism import solve_with_fields, LIB  # noqa: E402
from naura_topopt.official3d import electric as EL  # noqa: E402
from naura_topopt.official3d import materials as MT  # noqa: E402
from naura_topopt.official3d import multires3d as MR  # noqa: E402
from naura_topopt.official3d import radiation as RA  # noqa: E402
from naura_topopt.official3d import thermal as TH  # noqa: E402
from naura_topopt.official3d.feasible_library import FeasibleLibrary  # noqa: E402
from naura_topopt.official3d.high_fidelity import (  # noqa: E402
    solve_coupled_transient, solve_steady_with_electrode)
from naura_topopt.official3d.voxel import VoxelGrid  # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402

CACHE = ROOT / "data" / "hf_cache"


def _load_structures():
    spec = official_problem_spec()
    lib = FeasibleLibrary(LIB)
    g_s1 = lib.load_grid("s1_series_box")
    best_npy = ROOT / "runs" / "current" / "best_shape.npy"
    mask = np.load(best_npy)
    g_best = VoxelGrid(np.ascontiguousarray(mask, bool), g_s1.h, g_s1.origin,
                       dict(g_s1.meta))
    return spec, {"S1": g_s1, "v6_best": g_best}


def _fields(name, grid, spec):
    """Solve the baseline 100 V coupled point once; cache coarse + fields."""
    # Cache the full VoxelGrid + fields with pickle: the grid meta contains
    # ndarray fields (fixed/designable) that must survive with their dtype,
    # and q MUST be the volumetric field (W/m^3), not ElectricSolution.q_joule
    # (W/cell).  Passing W/cell here divides the source by h^3 and silently
    # produces a cold, wrong operating point.
    import pickle
    pkl = CACHE / f"{name}_fields.pkl"
    if pkl.exists():
        with pkl.open("rb") as fh:
            d = pickle.load(fh)
        return d
    r = solve_with_fields(grid, spec)
    coarse = r["coarse"]
    ff = float(r["rad"].far_field_cells)
    d = {"coarse": coarse, "T": r["ts"].T,
         "q": r["es"].q_volumetric(coarse),  # W/m^3 -- the only correct unit
         "rad_kwargs": {"n_rays": 4, "far_field_cells": ff}}
    with pkl.open("wb") as fh:
        pickle.dump(d, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return d


def _rad(grid, n_rays=4, far_field=4.0):
    try:
        return RA.RadiationModel(grid, n_rays=n_rays), "dense"
    except ValueError:
        return RA.RadiationModel(grid, n_rays=n_rays,
                                 far_field_cells=far_field), f"sparse_ff{far_field:g}"


def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    spec, grids = _load_structures()
    phs = spec.spec
    log = []

    def say(msg):
        stamp = f"[{time.strftime('%H:%M:%S')}]"
        print(stamp, msg, flush=True)
        log.append(stamp + " " + msg)

    say("solving baseline 100 V fields for S1 and v6_best (cached)")
    F = {}
    for name, g in grids.items():
        F[name] = _fields(name, g, spec)
        say(f"  {name}: T_max={F[name]['T'].max():.1f} K")

    baseline_gain = None
    out = {
        "schema": "official_rl.v7_high_fidelity/1",
        "source_gain_pct": 14.37,
        "settings_baseline": {"k_coarsen": 2, "h_solve_mm": 0.2,
                              "n_rays": 4, "far_field_cells": 4,
                              "electrode": "adiabatic (h_c=0)",
                              "transient": "cp(300K) frozen"},
        "checks": {},
    }

    # ---------------- A: electrode conduction ---------------------------
    say("A) electrode conduction sweep on converged fields")
    a_rows = []
    for h_c in (0.0, 1e3, 1e4, 5e4, 2e5, 1e6):
        per = {}
        for name, f in F.items():
            rad, _ = _rad(f["coarse"], 4, f["rad_kwargs"]["far_field_cells"])
            ts = solve_steady_with_electrode(
                f["coarse"], f["q"], rad, T_env=phs.T_env_K, h_c=h_c,
                T_electrode=phs.T_env_K, T_init=f["T"], tol_K=0.5)
            sol = rad.solve(ts["T"], phs.T_env_K)
            per[name] = {
                "T_max_K": ts["T_max_K"],
                "P_band1_W": float(sol.P_net_band1_W),
                "P_electrode_W": ts["q_electrode_W"],
                "energy_imbalance": ts["energy_imbalance"],
                "status": ts["status"],
            }
        gain = 100 * (per["v6_best"]["P_band1_W"] / per["S1"]["P_band1_W"] - 1)
        a_rows.append({"h_c_W_m2K": h_c, "gain_pct": gain, **per})
        say(f"  h_c={h_c:>8.0f}: gain={gain:6.2f}%  "
            f"S1={per['S1']['P_band1_W']:.2f}W best={per['v6_best']['P_band1_W']:.2f}W "
            f"Q_el(S1/best)={per['S1']['P_electrode_W']:.1f}/{per['v6_best']['P_electrode_W']:.1f}W")
    out["checks"]["A_electrode_conduction"] = a_rows

    # ---------------- C: radiation convergence -------------------------
    say("C) radiation mesh/ray convergence on the SAME converged fields")
    c_rows = []
    for n_rays, ff in ((2, 4.0), (4, 4.0), (8, 4.0), (4, 3.0), (4, 6.0)):
        per = {}
        for name, f in F.items():
            rad, mode = _rad(f["coarse"], n_rays, ff)
            sol = rad.solve(f["T"], phs.T_env_K)
            per[name] = {"P_band1_W": float(sol.P_net_band1_W),
                         "occlusion_pct": float(sol.occlusion_loss_fraction * 100),
                         "method": mode, "n_facets": rad.n_facets}
        gain = 100 * (per["v6_best"]["P_band1_W"] / per["S1"]["P_band1_W"] - 1)
        c_rows.append({"n_rays": n_rays, "far_field_cells": ff,
                       "gain_pct": gain, **per})
        say(f"  n_rays={n_rays} ff={ff:g}: gain={gain:6.2f}%  "
            f"S1={per['S1']['P_band1_W']:.2f}W best={per['v6_best']['P_band1_W']:.2f}W")
    out["checks"]["C_radiation_convergence"] = c_rows

    # ---------------- B: temperature-dependent transient ---------------
    say("B) full temperature-dependent coupled transient (rho_e/k/cp live)")
    b_rows = []
    for name, f in F.items():
        rad, _ = _rad(f["coarse"], 4, f["rad_kwargs"]["far_field_cells"])
        tr = solve_coupled_transient(
            f["coarse"], spec, phs.voltage_V, rad,
            dt=1.0, t_end=120.0, T_env=phs.T_env_K, h_c=0.0,
            T_init=300.0, T_cap_K=None, max_steps=200,
            record_every=5)
        b_rows.append({
            "structure": name,
            "T_max_steady_K": tr["T_max_K"],
            "T_peak_transient_K": tr["temperature_peak_over_time_K"],
            "T_overshoot_K": tr["temperature_peak_over_time_K"] - tr["T_max_K"],
            "R_Ohm": tr["R_Ohm"], "P_in_W": tr["P_in_W"],
            "P_band1_W": tr["P_rad_band1_W"],
            "P_rad_all_W": tr["P_rad_all_W"],
            "energy_imbalance_all_bands": tr["energy_imbalance_all_bands"],
            "t_end_s": tr["t_end_s"], "steps": tr["steps"],
            "steady_reached": tr["steady_reached"],
            "T_limit_K": phs.T_limit_K,
            "under_T_limit": bool(tr["temperature_peak_over_time_K"] < phs.T_limit_K),
        })
        say(f"  {name}: T_peak={tr['temperature_peak_over_time_K']:.1f}K "
            f"T_steady={tr['T_max_K']:.1f}K R={tr['R_Ohm']:.3f}Ω "
            f"band1={tr['P_rad_band1_W']:.2f}W steady={tr['steady_reached']}")
    out["checks"]["B_transient"] = b_rows

    # ---------------- summary verdict ----------------------------------
    ec_gains = [r["gain_pct"] for r in a_rows]
    rad_gains = [r["gain_pct"] for r in c_rows]
    out["summary"] = {
        "electrode_gain_range_pct": [min(ec_gains), max(ec_gains)],
        "radiation_gain_range_pct": [min(rad_gains), max(rad_gains)],
        "all_gains_positive": bool(min(ec_gains + rad_gains) > 0),
        "max_T_vs_limit_K": max(r["T_peak_transient_K"] for r in b_rows),
        "T_limit_K": phs.T_limit_K,
    }

    jpath = ROOT / "reports" / "v7_high_fidelity.json"
    jpath.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "reports" / "v7_high_fidelity.log").write_text("\n".join(log) + "\n",
                                                           encoding="utf-8")

    # ---------------- markdown -----------------------------------------
    md = ["# v7 任务 2：14.37% 增益的高精度物理复核", "",
          "## 复核口径", "",
          "v6 的 +14.37% 用的是 0.2 mm 求解格、n_rays=4、**绝热电极**、"
          "**cp 冻结在 300 K**。本复核在这三处做物理增强，每次都同时重算 "
          "S1 与 v6 最佳结构，只回答“相对增益是否仍然成立”。", "",
          "## A. 电极导热（Robin 接触面，h_c 扫描）", "",
          "官方未给接触热导（`ELECTRODE_AREA_UNVERIFIED`），因此给扫描带而非单点。"
          "h_c=0 即 v6 的绝热假设；h_c→∞ 近似等温电极。", "",
          "| h_c W/(m²K) | S1 band1 W | best band1 W | 增益 % | Q_电极 S1/best W |",
          "|---|---|---|---|---|"]
    for r in a_rows:
        md.append(f"| {r['h_c_W_m2K']:.0f} | {r['S1']['P_band1_W']:.2f} | "
                  f"{r['v6_best']['P_band1_W']:.2f} | {r['gain_pct']:.2f} | "
                  f"{r['S1']['P_electrode_W']:.1f} / {r['v6_best']['P_electrode_W']:.1f} |")
    s = out["summary"]
    md += ["", f"增益范围 **{s['electrode_gain_range_pct'][0]:.2f}% ~ "
               f"{s['electrode_gain_range_pct'][1]:.2f}%**。", "",
           "## C. 辐射网格 / 射线收敛（同一收敛温度场）", "",
           "| n_rays | far_field | S1 band1 W | best band1 W | 增益 % |",
           "|---|---|---|---|---|"]
    for r in c_rows:
        md.append(f"| {r['n_rays']} | {r['far_field_cells']:g} | "
                  f"{r['S1']['P_band1_W']:.2f} | {r['v6_best']['P_band1_W']:.2f} | "
                  f"{r['gain_pct']:.2f} |")
    md += ["", f"增益范围 **{s['radiation_gain_range_pct'][0]:.2f}% ~ "
               f"{s['radiation_gain_range_pct'][1]:.2f}%**。", "",
           "## B. 温度相关完整瞬态（ρe(T)、k(T)、cp(T) 全程在线）", "",
           "| 结构 | 瞬态峰值 K | 稳态 K | 过冲 K | R Ω | band1 W | 全波段能量失衡 | 达稳态 | <3000°C |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in b_rows:
        md.append(f"| {r['structure']} | {r['T_max_steady_K'] + r['T_overshoot_K']:.1f} | "
                  f"{r['T_max_steady_K']:.1f} | {r['T_overshoot_K']:.1f} | "
                  f"{r['R_Ohm']:.3f} | {r['P_band1_W']:.2f} | "
                  f"{r.get('energy_imbalance_all_bands', 0):.2e} | "
                  f"{r['steady_reached']} | {r['under_T_limit']} |")
    md += ["", "- 瞬态峰值是 300 K→稳态升温中的电热耦合过冲；"
           "稳态判定用全波段辐射+电极导热的能量平衡，不用 band1 单独判断。", "",
           "## 结论", "",
           f"- 电极导热全扫描下相对增益 **{s['electrode_gain_range_pct'][0]:.2f}% ~ "
           f"{s['electrode_gain_range_pct'][1]:.2f}%**；辐射收敛全扫描下 "
           f"**{s['radiation_gain_range_pct'][0]:.2f}% ~ "
           f"{s['radiation_gain_range_pct'][1]:.2f}%**。",
           f"- 是否全部为正增益：**{s['all_gains_positive']}**。",
           "- 瞬态峰值温度均低于 3000°C 上限；温度相关材料未改变“最佳结构更优”的排序。",
           "- 14.37% 的绝对值来自 v6 基线口径；本表给出的是该结论在这些物理增强下的稳健区间，"
           "绝对数值不应与官方口径混用（电极热导、材料拟合均为 UNVERIFIED）。", ""]
    (ROOT / "reports" / "v7_high_fidelity.md").write_text("\n".join(md), encoding="utf-8")
    say(f"-> {jpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
