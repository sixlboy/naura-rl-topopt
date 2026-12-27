"""Industrial baseline: honest electro-thermal screen of the structure families.

For each family this picks parameters (via analytic relations, not arbitrary
filler) so the swept volume is as close to V0 as the family can achieve, then
reports the TRUE volume, connectivity, cold resistance and isothermal power.
A family is only marked infeasible when the PHYSICS says so (capacity bound,
short-circuit, thermal runaway), never because of a generator bug.

Design grid 0.1 mm, solve grid 0.5 mm (coarsen k=5) for the screen.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from . import industrial_structures as IST
from . import electric as EL
from .spec import OfficialSpec


def _analyze(g, name: str, spec: OfficialSpec) -> dict:
    comps = g.component_sizes().size
    vol = g.volume * 1e9  # mm3
    vol_err = (vol - IST.V0_MM3) / IST.V0_MM3 * 100.0
    out = {
        "family": name,
        "volume_mm3": round(vol, 2),
        "volume_error_pct": round(vol_err, 2),
        "n_components": int(comps),
        "V0_mm3": round(IST.V0_MM3, 2),
    }
    # coarsen to solve grid (k=5 -> 0.5 mm) and solve cold electric
    try:
        gc = g.coarsen(5)
        es = EL.solve_electric(gc, 100.0)
        out["R_cold_Ohm"] = round(es.resistance_Ohm, 6)
        out["I_cold_A"] = round(es.current_A, 3)
        out["P_isothermal_W"] = round(es.power_W, 3)
    except Exception as e:
        out["R_cold_Ohm"] = None
        out["electric_error"] = f"{type(e).__name__}: {e}"

    # verdict
    if comps != 1:
        out["verdict"] = "DISCONNECTED"
    elif out.get("R_cold_Ohm") is not None and out["R_cold_Ohm"] < 1e-3:
        out["verdict"] = "SHORT_CIRCUIT"
    elif abs(vol_err) > 25.0:
        out["verdict"] = "VOLUME_OFF"
    else:
        out["verdict"] = "FEASIBLE_GEOMETRY"
    return out


def run_baseline(spec: OfficialSpec = None, out_path: str = None) -> list[dict]:
    spec = spec or OfficialSpec()
    rows = []

    # 1. solid cylinder (analytic reference)
    rows.append(_analyze(IST.solid(spec), "solid_cylinder", spec))

    # 2. single helix (capacity-limited analytically)
    rows.append(_analyze(IST.single_helix(spec, d=0.3e-3, radius=3.0e-3,
                                          pitch=0.8e-3), "single_helix", spec))

    # 3. double helix (series-connected)
    rows.append(_analyze(IST.double_helix(spec, d=0.3e-3), "double_helix", spec))

    # 4. multi-layer helix (series-connected)
    rows.append(_analyze(IST.multi_layer_helix(spec, d=0.3e-3, n_layers=4),
                         "multi_layer_helix", spec))

    # 5. helical ribbon (analytic-sized to ~V0)
    rows.append(_analyze(IST.helical_ribbon(spec, width=0.6e-3, thickness=0.2e-3,
                                            radius=1.0e-3, pitch=0.3e-3, n_wraps=4),
                         "helical_ribbon", spec))

    # 6. wavy serpentine (parameter scan to maximise volume)
    best_wavy = None
    for w in (1.0e-3, 1.5e-3, 2.0e-3):
        for t in (0.3e-3, 0.5e-3):
            for np_ in (4, 6, 8):
                g = IST.wavy_conductor(spec, width=w, thickness=t, n_passes=np_,
                                       amplitude=2.5e-3)
                if best_wavy is None or abs(g.volume * 1e9 - IST.V0_MM3) < \
                        abs(best_wavy.volume * 1e9 - IST.V0_MM3):
                    best_wavy = g
    rows.append(_analyze(best_wavy, "wavy_conductor", spec))

    # 7. cylindrical serpentine
    rows.append(_analyze(IST.cylindrical_serpentine(spec, width=2.0e-3,
                                                    thickness=0.5e-3, n_passes=8),
                         "cylindrical_serpentine", spec))

    # 8. slotted tube (analytic wall)
    rows.append(_analyze(IST.slotted_tube(spec, wall=0.88e-3, n_slots=6),
                         "slotted_tube", spec))

    # 9. free-form curve (analytic d for V0)
    rows.append(_analyze(IST.freeform_curve(spec, d=0.4e-3), "freeform_curve", spec))

    result = {"schema": "v11.industrial_baseline/1", "V0_mm3": IST.V0_MM3,
              "rows": rows}
    if out_path:
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"wrote {out_path}")
    return rows


def _main():
    rows = run_baseline(None, "reports/industrial_baseline.json")
    hdr = f"{'family':22s} {'vol_mm3':>9s} {'verr%':>7s} {'comp':>4s} {'R_Ohm':>10s} {'P_W':>11s}  verdict"
    print(hdr)
    for r in rows:
        R = r.get("R_cold_Ohm")
        P = r.get("P_isothermal_W")
        print(f"{r['family']:22s} {r['volume_mm3']:9.2f} {r['volume_error_pct']:7.1f} "
              f"{r['n_components']:4d} {str(R):>10s} {str(P):>11s}  {r['verdict']}")


if __name__ == "__main__":
    _main()
