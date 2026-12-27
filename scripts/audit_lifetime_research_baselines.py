"""Audit archived evidence and run the inexpensive geometry/electric baselines."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from naura_topopt.official3d import electric, materials, multires3d
from naura_topopt.official3d import fixed_electrodes as electrodes
from naura_topopt.official3d.spec import default_spec
from naura_topopt.official3d.voxel import VoxelGrid
from naura_topopt.visualization.constraint_status import geometry_hash


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def static_geometry_baselines():
    spec = default_spec()
    rows = []
    evaluated = {}
    for name in ("v6best_start", "s1_series_box", "s1_base", "branch_stubs"):
        path = ROOT / "data" / "feasible_library" / name / "mask.npy"
        grid = electrodes.install_fixed_electrode(VoxelGrid(
            np.load(path, allow_pickle=False), electrodes.H_DESIGN_M,
            electrodes.CANONICAL_ORIGIN_M))
        design_hash = geometry_hash(grid)
        if design_hash not in evaluated:
            coarse, guard = multires3d.coarsen_guard(grid, 2, spec=spec, gap_diagnostics=False)
            resistance = None
            if guard["rankable_by_coarse_resistance"]:
                point = electric.solve_electric(coarse, spec.voltage_V,
                                                T=np.full(coarse.shape, spec.T_env_K))
                resistance = float(point.resistance_Ohm)
            evaluated[design_hash] = (name, coarse.h * 1e3, guard, resistance)
        evaluated_as, solve_mm, guard, resistance = evaluated[design_hash]
        rows.append({"candidate": name, "scope": "SCREEN_ONLY_ISOTHERMAL", "evaluated_as": evaluated_as,
                     "mask": str(path.relative_to(ROOT)), "design_hash": design_hash,
                     "design_cells": grid.n_cells, "design_volume_mm3": grid.volume * 1e9,
                     "components": int(grid.component_sizes().size),
                     "contact_cells_each_end": [int(grid.meta["fixed"][:, :, i].sum()) for i in (0, -1)],
                     "solve_mm": solve_mm, "isothermal_T_K": spec.T_env_K,
                     "coarse_guard_rankable": guard["rankable_by_coarse_resistance"],
                     "phantom_edges": guard["phantom_edges"], "cold_resistance_Ohm": resistance})
    return rows


def selected_geometry_comparison():
    run_dir = ROOT / "runs" / "official_rl_train" / "voxel_lifetime_02_s1"
    path = run_dir / "best_feasible_mask.npy"
    selected = np.load(path, allow_pickle=False).astype(bool, copy=False)
    start = np.load(ROOT / "data" / "feasible_library" / "v6best_start" / "mask.npy",
                    allow_pickle=False).astype(bool, copy=False)
    coords = np.nonzero(selected)
    grid = VoxelGrid(selected, electrodes.H_DESIGN_M, electrodes.CANONICAL_ORIGIN_M)
    run = read_json(run_dir / "result.json")
    best = run["best_feasible"]
    if best["design_geometry_hash"] != geometry_hash(grid):
        raise ValueError("Saved best mask does not match the archived geometry hash")
    initial = next(e for e in run["official_100v_evaluations"] if e["step"] == 0)
    if initial["design_geometry_hash"] != geometry_hash(
            VoxelGrid(start, grid.h, electrodes.CANONICAL_ORIGIN_M)):
        raise ValueError("Library start does not match the archived geometry hash")
    bbox = [int(axis.max() - axis.min() + 1) for axis in coords]
    outputs = ("step", "P_W", "R_Ohm", "T_max_K", "P_rad_band1_W", "radiation_grading")
    return {"selected_mask": str(path.relative_to(ROOT)), "design_hash": geometry_hash(grid),
            "design_volume_mm3": grid.volume * 1e9, "design_cell_mm": grid.h * 1e3,
            "occupied_bbox_xyz_mm": [n * grid.h * 1e3 for n in bbox],
            "occupied_fraction_of_bbox": grid.n_cells / math.prod(bbox),
            "components": int(ndimage.label(selected)[1]),
            "added_cells_vs_start": int(np.count_nonzero(selected & ~start)),
            "removed_cells_vs_start": int(np.count_nonzero(start & ~selected)),
            "same_terminal_slices_as_start": bool(np.array_equal(selected[:, :, (0, -1)],
                                                                  start[:, :, (0, -1)])),
            "steady_100V_screen": {k: best[k] for k in outputs},
            "starting_geometry_steady_100V_screen": {k: initial[k] for k in outputs},
            "band1_change_vs_engineering_start_fraction": best["P_rad_band1_W"] / initial["P_rad_band1_W"] - 1.0}


def archive_comparison():
    root = ROOT / "runs" / "official_rl_train"
    legacy = {}
    for label in ("old_sac", "new_sac", "random", "cmaes"):
        arms = [read_json(root / "v11_engineering_active" / f"v11_active_{label}_s{s}.json")
                for s in range(3)]
        legacy[label] = {
            "valid_move_rates": [r["valid_action_ratio"] for r in arms],
            "recheck_steps": [[e["step"] for e in r["official_100v_evaluations"]] for r in arms],
        }

    rows = []
    for seed in range(3):
        for edit in (1, 2):
            path = root / f"voxel_lifetime_0{edit}_s{seed}" / "result.json"
            run = read_json(path)
            records = [e for e in run["official_100v_evaluations"]
                       if e.get("feasible") and e.get("coupling_converged")
                       and e["lifetime_risk"]["cost"]["valid"]]
            if not records:
                raise ValueError(f"No eligible measured records: {path}")
            best = max(records, key=lambda e: e["P_rad_band1_W"])
            safe = [e for e in records if e["lifetime_risk"]["screen_pass"]]
            chosen = max(safe, key=lambda e: e["P_rad_band1_W"]) if safe else {}
            saved = run.get("best_feasible") or {}
            if chosen.get("design_geometry_hash") != saved.get("design_geometry_hash"):
                raise ValueError(f"Offline selection differs from saved selection: {path}")
            rows.append({"seed": seed, "edit_mm": 0.1 * edit, "valid_rechecks": len(records),
                         "passes": len(safe), "unrestricted_band1_W": best["P_rad_band1_W"],
                         "unrestricted_peak_K": best["T_max_K"],
                         "unrestricted_risk": best["lifetime_risk"]["cost"]["value"],
                         "screened_band1_W": chosen.get("P_rad_band1_W"),
                         "screened_risk": chosen.get("lifetime_risk", {}).get("cost", {}).get("value"),
                         "source": str(path.relative_to(ROOT))})
    return {"legacy_v11_recheck_coverage": legacy, "same_trajectory_posthoc_selection": rows,
            "actual_policy_training_ablation_completed": False,
            "fine_band1_mean_W": statistics.mean(r["screened_band1_W"] for r in rows if r["edit_mm"] == 0.1)}


def public_hardware_and_material_reference():
    # US4012659A, Example: 1.8 mil (milli-inch), not 1.8 mm.
    diameter_mm, length_mm = 1.8 * 0.0254, 536.0
    wire_volume = math.pi * diameter_mm ** 2 * length_mm / 4.0
    lamp = {"source": "https://patents.google.com/patent/US4012659A/en#description",
            "context": "manufactured gas-filled coiled-coil incandescent lamp, nameplate values",
            "nominal_V": 120, "nominal_W": 60, "wire_d_mm": diameter_mm,
            "wire_length_mm": length_mm, "finished_coil_body_length_mm": 18,
            "primary_TPI": 347, "secondary_TPI": 49, "wire_volume_mm3_derived": wire_volume,
            "nominal_hot_resistance_Ohm_derived": 120 ** 2 / 60,
            "wire_d_in_design_cells": diameter_mm / 0.1,
            "design_volume_to_lamp_wire_volume": 296.4 / wire_volume}
    nbs = []
    for T in (2600.0, 2800.0, 3000.0, 3100.0):
        # NBS Eq. 3 and the Langmuir conversion in Eq. 1 with alpha=1.
        pressure = 101325.0 * 10 ** (7.871 - 45385.0 / T)
        flux = pressure * math.sqrt(0.18384 / (2 * math.pi * 8.31446261815324 * T))
        physical = float(materials.evaporation_rate_kg_m2_s(T, "physical_sign"))
        literal = float(materials.evaporation_rate_kg_m2_s(T, "official_literal"))
        nbs.append({"T_K": T, "nbs_pressure_Pa": pressure, "nbs_vacuum_flux_kg_m2_s": flux,
                    "figure_1_sign_to_nbs_flux_ratio": physical / flux,
                    "printed_sign_to_nbs_log10_flux_ratio": math.log10(literal) - math.log10(flux)})
    return {"manufactured_coiled_coil": lamp,
            "nbs_material_reference": {"source": "https://doi.org/10.6028/jres.077A.015",
                                       "test_range_K": [2600, 3100], "assumed_alpha": 1.0,
                                       "comparisons": nbs}}


if __name__ == "__main__":
    output = ROOT / "reports" / "lifetime_research_baseline_evidence.json"
    data = {"static_baselines": static_geometry_baselines(),
            "selected_geometry": selected_geometry_comparison(),
            "archived_runs": archive_comparison(),
            "external_references": public_hardware_and_material_reference()}
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(output)
