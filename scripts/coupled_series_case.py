"""Full 100 V coupled solve for the independent series-path benchmark.

The 0.2 mm radiation mesh has 124k facets; the validated SPARSE view-factor
model (far_field_cells=4, n_rays=4; see phase9 radiation audit) is used and
its approximation is labelled explicitly.  Nothing here changes the official
100 V / 3273.15 K / tungsten / volume conditions.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official3d import coupled as CO  # noqa: E402
from naura_topopt.official3d import feasibility as FE  # noqa: E402
from naura_topopt.official3d import multires3d as MR  # noqa: E402
from naura_topopt.official3d import spec as SP  # noqa: E402
from naura_topopt.official3d import thermal as TH  # noqa: E402
from naura_topopt.official3d.radiation import RadiationModel  # noqa: E402
from naura_topopt.official3d import electric as EL  # noqa: E402

OUT = ROOT / "reports" / "coupled_series_case.json"


def main() -> int:
    spec = SP.default_spec()
    g = FE.boustrophedon(spec.design_resolution_m, 8e-3, 8e-3,
                         spec.height_m, 0.2e-3, 0.4e-3, envelope="box",
                         envelope_diameter=8e-3)
    # The official equality is an INTEGER lattice constraint: 296400 cells.
    # round(V_analytic / h^3) = 294524 would silently weaken that constraint.
    official_cells = int(MR.design_grid(spec).n_cells)
    gp, proj = g.match_cell_count(official_cells, freeze=g.meta["fixed"])
    if not proj.get("exact", False):
        raise RuntimeError(f"official cell projection failed: {proj}")
    cg, guard = MR.coarsen_guard(gp, 2, spec=spec)
    t0 = time.perf_counter()
    rad = RadiationModel(cg, n_rays=4, far_field_cells=4)
    rad_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    op = CO.solve_operating_point(cg, spec, rad=rad, n_outer=5, tol_K=1.0)
    steady_seconds = time.perf_counter() - t0
    out = {
        "schema": "official_rl.coupled_series_case/1",
        "structure": "S1_series_path / D8 box / endpoint pads (UNVERIFIED)",
        "mesh_mm": 0.2,
        "radiation_model": {
            "type": "sparse_view_factors", "n_rays": 4,
            "far_field_cells": 4, "facets": int(rad.n_facets),
            "sparse_nnz": int(rad.F.nnz),
            "validation_basis": ("phase9_radiation_objective_audit.md §4.3: "
                                 "cylinder 0.0015% and parallel plates "
                                 "0.0937% sparse-vs-dense on validated cases"),
            "build_seconds": round(rad_seconds, 2),
            "grading": "NUMERICALLY_SOLVED_APPROXIMATE_RADIATION",
        },
        "official_target_cells": official_cells,
        "integer_volume_projection": proj,
        "coarse_guard": {k: guard.get(k) for k in
                         ("phantom_edges", "topology_preserved", "shortcut_flag")},
        "steady": op.to_dict(),
        "steady_seconds": round(steady_seconds, 2),
        "transient": None,
        "integrity": {
            "official_voltage_modified": False,
            "temperature_limit_modified": False,
            "material_properties_modified": False,
            "volume_constraint_modified": False,
            "formal_reward_produced": False,
        },
    }
    if op.status == "OK" and op.T is not None:
        es = EL.solve_electric(cg, spec.voltage_V, T=op.T)
        q = es.q_volumetric(cg)
        t0 = time.perf_counter()
        # Fixed Joule source taken from the converged 100 V coupled field.
        # The electric solve is NOT repeated inside each thermal step, so this
        # is an electro-thermal snapshot transient, not a fully recoupled one.
        # Start from the official ambient temperature: starting from a uniform
        # T_max field makes q_out >> q_in and would not test the heating path.
        tr = TH.solve_transient(cg, q, rad, T_env=spec.T_env_K,
                                t_end=10.0, dt=1.0e-2,
                                T_init=spec.T_env_K,
                                T_cap_K=spec.T_limit_K, max_steps=1200,
                                inner_max=6, q_unit=EL.W_PER_M3)
        hist = {k: [float(x) for x in v] for k, v in tr["history"].items()}
        out["transient"] = {
            "t_cap_s": tr["t_cap_s"], "T_max_K": tr["T_max_K"],
            "steps": tr["steps"], "steady_reached": tr["steady_reached"],
            "energy_imbalance": tr["energy_imbalance"],
            "T_init_K": spec.T_env_K, "t_end_s": tr["t_end_s"],
            "source_model": ("FIXED_Q_FROM_100V_COUPLED_STEADY_"
                             "NOT_RECOUPLED_EACH_STEP"),
            "history": hist, "seconds": round(time.perf_counter() - t0, 2),
            "grading": ("NUMERICALLY_SOLVED_APPROXIMATE_RADIATION_"
                        "FIXED_Q_SNAPSHOT_TRANSIENT"),
        }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                   encoding="utf-8")
    print(json.dumps({"out": str(OUT), "status": op.status,
                      "T_max_K": op.T_max_K,
                      "R_Ohm": op.resistance_Ohm,
                      "P_W": op.power_W,
                      "energy_imbalance": op.energy_imbalance,
                      "transient_t_cap": (out["transient"] or {}).get("t_cap_s")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
