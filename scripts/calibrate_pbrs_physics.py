"""Freeze a PHYSICS-ANCHORED PBRS potential (version 2).

v1 calibrated ``[logR_low, logR_high]`` to the 5/95 percentile of *achieved*
RL resistances.  The v2 attribution audit measured that this band contains
~87-95% of all visited states, so ``Phi_R`` is exactly zero there: the agent
had no electrical progress signal.  Version 2 keeps the same potential-based,
bounded, frozen design but anchors the upper end to the independent
THEORY feasibility resistance ``rho L^2 / V`` and the lower end to the real
minimum resistance observed in the v2 telemetry.  It is a POTENTIAL, not an
unbounded dense reward, and it is never an official score.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official3d import feasibility as F  # noqa: E402
from naura_topopt.official3d.spec import default_spec  # noqa: E402
from naura_topopt.official_rl.pbrs import PotentialConfig  # noqa: E402

V2 = ROOT / "runs" / "official_rl_train" / "corrected_experiments_v2"
OUT = ROOT / "configs" / "pbrs_calibration_physics.json"
PROV = ROOT / "configs" / "pbrs_calibration_physics.provenance.json"


def observed_resistance_and_t_hit() -> tuple[float, float, int]:
    rs, hits = [], []
    for fp in sorted(V2.glob("sac_*_v2_s*_2000.json")):
        res = json.loads(fp.read_text(encoding="utf-8"))
        tpath = ROOT / res["telemetry"]
        for line in tpath.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            r = ((row.get("screen_meta") or {}).get("R_Ohm"))
            if isinstance(r, (int, float)) and r > 0:
                rs.append(float(r))
            t = ((row.get("transient") or {}).get("t_hit_s"))
            if isinstance(t, (int, float)) and t > 0:
                hits.append(float(t))
    if not rs or not hits:
        raise SystemExit("no real v2 telemetry found; cannot calibrate")
    return min(rs), st.median(hits), len(rs)


def main() -> int:
    spec = default_spec()
    r_low, t_hit_ref, n_samples = observed_resistance_and_t_hit()
    # THEORY upper endpoint: w=0.4 mm wire, energy-balance critical length.
    # This is a necessary condition from the frozen official spec, not a claim
    # that this structure is an official feasible design.
    wire = 0.4e-3
    V = spec.volume_m3
    L = V / wire ** 2
    target = F.wire_state(spec, L, eta=0.916, fold=0.889)["R_Ohm"]
    U = spec.voltage_V
    cfg = PotentialConfig(
        gamma=0.99, w_R=1.0, w_H=0.6, w_G=0.4, mode="ramp",
        logR_low=float(__import__("math").log10(r_low)),
        logR_high=float(__import__("math").log10(target)),
        voltage_V=U, p_floor_W=U ** 2 / target,
        p_ceil_W=U ** 2 / r_low, uniformity_ref=0.055604,
        t_hit_ref_s=t_hit_ref, term_clip=1.0).with_version()
    OUT.write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False)
                   + "\n", encoding="utf-8")
    provenance = {
        "source": "existing v2 telemetry + frozen official spec + analytic "
                  "wire feasibility identity",
        "n_real_resistance_samples": n_samples,
        "min_observed_R_Ohm": r_low,
        "median_observed_t_hit_s": t_hit_ref,
        "theory_wire_m": wire,
        "theory_path_length_m": L,
        "eta_escape_measured": 0.916,
        "fold_factor_measured": 0.889,
        "theory_target_R_Ohm": target,
        "why_ramp": ("v1 interval calibration made Phi_R exactly zero on "
                     "87-95% of visited states (reports/"
                     "v2_attribution_audit.json); a bounded monotone "
                     "potential is required to restore the electric signal"),
        "integrity": ("mode=ramp is still potential-based shaping with "
                      "gamma=0.99 and term_clip=1; no official voltage, "
                      "temperature limit, material property, volume rule or "
                      "formal reward is changed; the theory endpoint is NOT "
                      "an official feasibility claim"),
        "reward_version": cfg.reward_version,
    }
    PROV.write_text(json.dumps(provenance, indent=2, ensure_ascii=False)
                    + "\n", encoding="utf-8")
    print(json.dumps({"config": str(OUT), "provenance": str(PROV),
                      "version": cfg.reward_version,
                      "R_low": r_low, "R_target_theory": target,
                      "t_hit_ref_s": t_hit_ref},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
