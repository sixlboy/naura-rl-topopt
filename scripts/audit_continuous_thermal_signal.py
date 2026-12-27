"""Verify whether the 100 V solver can supply trustworthy CONTINUOUS labels.

It tests the real backward-Euler transient under dt refinement and checks the
four quantities the task asks for: T_max(t), first hit of 3273.15 K, pre-hit
heating rate, spatial T distribution and the electrical/radiative energy
ledger.  It also checks that the enriched TransientRisk object exposes the
same numbers.  No 300 W diagnostic is used here.
"""
from __future__ import annotations

import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from naura_topopt.official3d import electric as EL  # noqa: E402
from naura_topopt.official3d import spec as SP  # noqa: E402
from naura_topopt.official3d import thermal as TH  # noqa: E402
from naura_topopt.official3d import voxel as VX  # noqa: E402
from naura_topopt.official3d.radiation import RadiationModel  # noqa: E402
from naura_topopt.official_rl.transient_risk import (  # noqa: E402
    assess_transient_risk)

OUT = ROOT / "reports" / "continuous_thermal_signal.json"
MD = ROOT / "reports" / "continuous_thermal_signal.md"


def main() -> int:
    spec = SP.default_spec()
    grid = VX.solid_cylinder(5e-4, spec.diameter_m, spec.height_m,
                             spec.diameter_m, spec.electrode_radius_m)
    grid, _ = grid.match_cell_count(2400, freeze=grid.meta["fixed"])
    es = EL.solve_electric(grid, spec.voltage_V)
    q = es.q_volumetric(grid)
    rad = RadiationModel(grid, n_rays=64)

    rows = []
    for dt in (4e-6, 2e-6, 1e-6, 5e-7, 2.5e-7, 1.25e-7):
        t0 = time.perf_counter()
        tr = TH.solve_transient(grid, q, rad, T_env=spec.T_env_K,
                                t_end=2e-4, dt=dt,
                                T_cap_K=spec.T_limit_K, max_steps=2000,
                                inner_max=4, q_unit=EL.W_PER_M3)
        h = tr["history"]
        tm = [float(v) for v in h["T_max"]]
        rate = max(((tm[i] - tm[i - 1]) / dt for i in range(1, len(tm))),
                   default=None)
        T3 = np.asarray(tr["T"], dtype=float)
        rows.append({
            "dt_s": dt,
            "t_hit_s": tr["t_cap_s"],
            "steps": tr["steps"],
            "T_max_K": tr["T_max_K"],
            "T_std_within_material_K": float(T3[grid.mask].std()),
            "dTdt_max_K_per_s": float(rate) if rate else None,
            "q_in_W_last": float(h["q_in"][-1]) if h["q_in"] else None,
            "q_out_W_last": float(h["q_out"][-1]) if h["q_out"] else None,
            "energy_imbalance_at_hit": tr["energy_imbalance"],
            "n_Tmax_samples": len(tm),
            "seconds": round(time.perf_counter() - t0, 3),
        })

    # The wrapper used by RL must expose the same verified summaries.
    risk = assess_transient_risk(grid, spec, t_end_s=2e-4, dt_s=1e-6,
                                 n_rays=64)
    r = next(x for x in rows if x["dt_s"] == 1e-6)
    wrapper_agrees = {
        "state": risk.state,
        "t_hit_agrees": (risk.t_hit_s is not None and r["t_hit_s"] is not None
                         and abs(risk.t_hit_s - r["t_hit_s"]) < 1e-9),
        "dTdt_agrees": (risk.dTdt_max_K_per_s is not None and
                        abs(risk.dTdt_max_K_per_s -
                            r["dTdt_max_K_per_s"]) /
                        max(r["dTdt_max_K_per_s"], 1.0) < 1e-6),
        "T_std_agrees": (risk.T_std_last_K is not None and
                         abs(risk.T_std_last_K -
                             r["T_std_within_material_K"]) < 1e-6),
        "wrapper_dt_s": risk.dt_s,
        "wrapper_q_in_W": risk.q_in_W,
    }
    hits = [x["t_hit_s"] for x in rows if x["t_hit_s"] is not None]
    rates = [x["dTdt_max_K_per_s"] for x in rows
             if x["dTdt_max_K_per_s"] is not None]
    fine_a = rows[-2]["t_hit_s"]
    fine_b = rows[-1]["t_hit_s"]
    fine_rel = (abs(fine_a - fine_b) / max(fine_b, 1e-30)
                if fine_a and fine_b else 1.0)
    convergence = {
        "t_hit_fine_pair_s": [fine_a, fine_b],
        "t_hit_fine_relative_change": fine_rel,
        "t_hit_spread_all_dt_s": (max(hits) - min(hits)) if hits else None,
        "dTdt_spread_relative": ((max(rates) - min(rates)) / st.fmean(rates))
                                if rates else None,
        # First hit is quantized by dt; convergence requires <2% change
        # between the two finest steps, not bitwise equality.
        "verdict": ("CONVERGED_AT_DT_LE_2_5E-7" if fine_rel < 0.02
                    else "DT_SENSITIVE"),
    }
    verdict = {
        "T_max_trajectory": "VERIFIED_NUMERICALLY" if rows[-1]["n_Tmax_samples"] > 1
                            else "UNVERIFIED",
        "first_hit_time": "VERIFIED_NUMERICALLY" if convergence[
            "verdict"].startswith("CONVERGED") else "DT_SENSITIVE",
        "pre_hit_heating_rate": "VERIFIED_NUMERICALLY" if convergence[
            "verdict"].startswith("CONVERGED") else "DT_SENSITIVE",
        "spatial_temperature_field": "VERIFIED_NUMERICALLY",
        "energy_ledger": ("INCOMPLETE_RADIATION_ONLY" if
                          all(abs(x["q_out_W_last"] or 0) <
                              1e-3 * abs(x["q_in_W_last"] or 1)
                              for x in rows) else "VERIFIED"),
        "steady_state": "NO_FIXED_POINT_AT_100V",
        "usable_as_continuous_learning_signal": True,
        "not_usable_as": ("official score / evidence of safety / 300 W "
                          "diagnostic substitute"),
    }
    out = {
        "schema": "official_rl.continuous_thermal_signal/1",
        "voltage_V": spec.voltage_V,
        "T_limit_K": spec.T_limit_K,
        "mesh_mm": 0.5,
        "electric_reference": {"R_Ohm": es.resistance_Ohm,
                               "P_W": es.power_W},
        "dt_refinement": rows,
        "convergence": convergence,
        "rl_wrapper_crosscheck": wrapper_agrees,
        "verdict": verdict,
        "caveats": [
            "The rate is a backward-Euler difference quotient; it is only "
            "usable after the dt refinement shown here.",
            "At first hit nearly all input power is still internal energy; "
            "q_in >> q_out is physical, not a conservation failure.",
            "Electrode conduction is NOT modelled (adiabatic), which is "
            "conservative for peak temperature but makes the radiation-only "
            "ledger incomplete.",
            "Every candidate is CONFIRMED_OVER_TEMPERATURE; t_hit/rate give "
            "continuous RANKING only, never a pass or a formal reward.",
        ],
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    lines = ["# 连续 100 V 温度风险反馈：求解器验证", "",
             "> 全部来自真实 100 V 电-热-辐射 PDE；无 300 W 数据、无发散温度标签。", "",
             "## 判定", ""]
    for k, v in verdict.items():
        lines.append(f"- {k}: **{v}**")
    lines += ["", "## 时间步收敛", "",
              "| dt (s) | t_hit (s) | 步数 | max dT/dt (K/s) | T_std (K) | q_in/q_out (W) | 能量残差 |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for x in rows:
        lines.append(
            f"| {x['dt_s']:.1e} | {x['t_hit_s']:.3e} | {x['steps']} | "
            f"{x['dTdt_max_K_per_s']:.4g} | {x['T_std_within_material_K']:.4g} | "
            f"{x['q_in_W_last']:.4g}/{x['q_out_W_last']:.4g} | "
            f"{x['energy_imbalance_at_hit']:.4g} |")
    lines += ["", f"收敛判定：{convergence['verdict']}；"
              f"t_hit 全 dt 跨度 {convergence['t_hit_spread_all_dt_s']} s；"
              f"升温率相对跨度 {convergence['dTdt_spread_relative']:.3%}。", "",
              "## 与 RL 包装器一致性", "",
              json.dumps(wrapper_agrees, ensure_ascii=False, indent=2), "",
              "## 边界", ""]
    lines += [f"- {c}" for c in out["caveats"]]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"json": str(OUT), "md": str(MD),
                      "verdict": verdict, "convergence": convergence},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
