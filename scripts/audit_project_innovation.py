"""Compare archived thermal candidates and reproduce the cold-field hotspot probe."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from naura_topopt.official3d import electric, fixed_electrodes as fe, multires3d
from naura_topopt.official3d.spec import default_spec
from naura_topopt.official3d.voxel import VoxelGrid
from naura_topopt.visualization.constraint_status import geometry_hash

RUNS = ROOT / "runs" / "official_rl_train"
PATTERNS = ("voxel_lifetime_0[12]_s*/result.json", "voxel_lifetime_w4_02_s*/result.json",
            "topology_policy_pilot_*_s*/result.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_archive():
    unique, counts = {}, {}
    for pattern in PATTERNS:
        counts[pattern] = 0
        for folder in sorted(RUNS.glob(pattern)):
            result = read(folder)
            for row in result.get("official_100v_evaluations", result.get("rechecks", [])):
                risk = row.get("lifetime_risk", {})
                if not (row.get("feasible") and row.get("coupling_converged")
                        and risk.get("cost", {}).get("valid") and row.get("P_rad_band1_W") is not None):
                    continue
                counts[pattern] += 1
                key = row["design_geometry_hash"]
                payload = {"power_W": row["P_W"], "band1_W": row["P_rad_band1_W"],
                           "steady_peak_K": row["T_max_K"],
                           "risk": risk["cost"]["value"], "physics_hash": risk["cost"]["physics_hash"],
                           "mesh_hash": risk["cost"]["mesh_hash"],
                           "chord": risk["limiting_chord"]}
                if key in unique and unique[key]["metrics"] != payload:
                    raise ValueError(f"Duplicate geometry has different evaluation data: {key}")
                unique.setdefault(key, {"metrics": payload,
                                        "source": str(folder.relative_to(ROOT)), "step": row["step"]})
    physics = {r["metrics"]["physics_hash"] for r in unique.values()}
    if len(physics) != 1:
        raise ValueError("Archive mixes differing physical models")
    hotspots = Counter(tuple(r["metrics"]["chord"]["low_cell"]) for r in unique.values())
    widths = Counter(r["metrics"]["chord"]["width_m"] for r in unique.values())
    return {"raw_records": sum(counts.values()), "records_per_source": counts,
            "unique_masks": len(unique),
            "hotspot_counts": [{"cell": cell, "count": n} for cell, n in hotspots.most_common()],
            "chord_width_m_counts": widths, "candidates": unique}


def audit_pair():
    points, grids = {}, {}
    for method in ("active_search", "hierarchical_rl"):
        folder = RUNS / f"topology_policy_pilot_{method}_s0"
        result = read(folder / "result.json")
        row, start = result["best_feasible"], result["rechecks"][0]
        mask = np.load(folder / "best_feasible_mask.npy", allow_pickle=False)
        grid = fe.install_fixed_electrode(VoxelGrid(mask, fe.H_DESIGN_M, fe.CANONICAL_ORIGIN_M))
        h = geometry_hash(grid)
        if h != row["design_geometry_hash"] or grid.n_cells != 296400:
            raise ValueError(f"Geometry evidence mismatch for {method}")
        grids[method] = grid
        risk = row["lifetime_risk"]
        P0, P1 = start["P_W"], row["P_W"]
        eta0, eta1 = start["P_rad_band1_W"] / P0, row["P_rad_band1_W"] / P1
        points[method] = {
            "hash": h, "step": row["step"], "band1_W": row["P_rad_band1_W"],
            "electric_input_W": P1, "steady_peak_K": row["T_max_K"], "risk": risk["cost"]["value"],
            "log10_relative_recession_s_1": risk["log10_fractional_loss_rate_by_variant"]["physical_sign"]["value"],
            "limiting_coarse_cell": risk["limiting_chord"]["low_cell"],
            "band1_increment_from_electric_input_W": (P1 - P0) * (eta0 + eta1) / 2,
            "band1_increment_from_conversion_fraction_W": (eta1 - eta0) * (P0 + P1) / 2,
            "source": str((folder / "result.json").relative_to(ROOT)),
        }

    a, b = (points[key] for key in ("active_search", "hierarchical_rl"))
    spec = default_spec(solve_resolution_m=0.0002)
    site = tuple(a["limiting_coarse_cell"])
    shifted = tuple(b["limiting_coarse_cell"])
    delta = np.argwhere(grids["active_search"].mask ^ grids["hierarchical_rl"].mask)
    q_cells = {}
    for method, grid in grids.items():
        coarse, guard = multires3d.coarsen_guard(grid, 2, spec=spec, gap_diagnostics=False)
        if not guard["rankable_by_coarse_resistance"]:
            raise ValueError(f"Topology guard failed for {method}")
        sol = electric.solve_electric(coarse, spec.voltage_V)
        coords = np.indices(coarse.shape)
        q_cells[method] = {}
        for cell in (site, shifted):
            distance = np.linalg.norm(coords - np.array(cell)[:, None, None, None], axis=0)
            frac = float(sol.q_joule[distance <= 3].sum() / sol.q_joule.sum())
            q_cells[method][str(cell)] = frac
    # The center of a coarse voxel is halfway between the two fine-voxel centers.
    nearest_change = float(np.linalg.norm(delta - (2 * np.array(site) + 0.5), axis=1).min() * 0.1)
    return {"candidates": points, "changed_design_cells": len(delta),
            "nearest_geometric_change_to_original_limiting_cell_mm": nearest_change,
            "band1_difference_W": b["band1_W"] - a["band1_W"],
            "relative_recession_rate_ratio_b_over_a": 10 ** (
                b["log10_relative_recession_s_1"] - a["log10_relative_recession_s_1"]),
            "cold_probe": {"scope": "300 K ISOTHERMAL SCREEN_ONLY", "solve_mm": 0.2,
                           "radius_mm": 0.6, "local_fraction_of_total_joule_power": q_cells}}


if __name__ == "__main__":
    output = ROOT / "reports" / "innovation_evidence.json"
    output.write_text(json.dumps({"archive": audit_archive(), "paired_probe": audit_pair()},
                                 ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(output)
