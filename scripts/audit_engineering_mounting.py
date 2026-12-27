"""Audit existing geometries against one explicit round-bore scenario."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from naura_topopt.official3d import design_eval, electric, fixed_electrodes as fe, multires3d
from naura_topopt.official3d.mounting import round_bore_check, round_bore_design_mask
from naura_topopt.official3d.spec import default_spec
from naura_topopt.official3d.voxel import VoxelGrid
from naura_topopt.visualization.constraint_status import geometry_hash

CONFIG = ROOT / "configs" / "engineering_mounting_screen.yaml"
OUT = ROOT / "runs" / "engineering_mounting_screen"
ARCHIVE = ROOT / "runs" / "official_rl_train"


def candidates(spec):
    yield "reference_billet", multires3d.design_grid(spec), "multires3d.design_grid", "REFERENCE_BILLET"
    lib = ROOT / "data" / "feasible_library"
    for entry in json.loads((lib / "index.json").read_text(encoding="utf-8")):
        path = lib / entry["mask_path"]
        mask = np.load(path, allow_pickle=False)
        # Noncanonical masks have no shared two-end fixture on this lattice.
        # Their box-centered sizes are valid for dimensional screening only.
        h = entry["mesh_m"]
        origin = (-mask.shape[0] * h / 2, -mask.shape[1] * h / 2, 0.0)
        yield entry["candidate_id"], VoxelGrid(mask, h, origin), str(path.relative_to(ROOT)), "LIBRARY"
    paths = [ROOT / "runs" / "current" / "best_shape.npy"]
    for pattern in ("voxel_lifetime_0[12]_s*/best_feasible_mask.npy",
                    "voxel_lifetime_w4_02_s*/best_feasible_mask.npy",
                    "topology_policy_pilot_*_s*/best_feasible_mask.npy"):
        paths.extend(sorted(ARCHIVE.glob(pattern)))
    for path in paths:
        grid = VoxelGrid(np.load(path, allow_pickle=False), fe.H_DESIGN_M, fe.CANONICAL_ORIGIN_M)
        yield path.parent.name, grid, str(path.relative_to(ROOT)), "RUN_ARCHIVE"


def diagnose_fit(settings):
    spec = default_spec(solve_resolution_m=0.0002)
    target = design_eval.official_cell_count(spec)
    reference = np.load(ROOT / "data" / "feasible_library" / "v6best_start" / "mask.npy",
                        allow_pickle=False)
    pads = fe.ELECTRODE_PAD_1MM
    scenario, clearance = settings["bore_mm"], settings["radial_clearance_mm"]
    seen = {}
    plot_grids = {}
    for name, grid, source, category in candidates(spec):
        h = geometry_hash(grid)
        if h in seen:
            seen[h]["source_aliases"].append({"name": name, "mask": source})
            continue
        if name in ("reference_billet", "v6best_start", "topology_policy_pilot_active_search_s1"):
            plot_grids[name] = grid
        sizes = grid.component_sizes()
        geom = round_bore_check(grid, scenario, clearance)
        common_pad = (grid.shape == reference.shape and
                      np.array_equal(grid.mask[pads], reference[pads]))
        row = {"name": name, "geometry_hash": h, "source": source, "category": category,
               "source_aliases": [], "height_mm": grid.shape[2] * grid.h * 1e3,
               "design_cells": grid.n_cells, "volume_mm3": grid.volume * 1e9,
               "components": int(sizes.size), "shared_project_contact": common_pad,
               "radial_check": geom,
               "required_bore_by_radial_clearance_mm": {
                   str(c): geom["body_diameter_mm"] + 2 * c
                   for c in settings["sensitivity_radial_clearances_mm"]}}
        if geom["outside_cells"]:
            allowed = round_bore_design_mask(grid.shape, grid.h, grid.origin, scenario, clearance)
            cut = VoxelGrid(grid.mask & allowed, grid.h, grid.origin)
            row["direct_crop_only"] = {"retained_cells": cut.n_cells,
                                       "volume_mm3": cut.volume * 1e9,
                                       "components": int(cut.component_sizes().size)}
        qualifies = (geom["fits_geometrically"] and grid.n_cells == target
                     and sizes.size == 1 and (bool(common_pad) or category == "REFERENCE_BILLET"))
        row["eligible_for_cold_screen"] = bool(qualifies)
        if qualifies:
            electrical = grid if category == "REFERENCE_BILLET" else fe.install_fixed_electrode(grid)
            coarse, guard = multires3d.coarsen_guard(electrical, 2, spec=spec, gap_diagnostics=False)
            if guard["rankable_by_coarse_resistance"]:
                op = electric.solve_electric(coarse, spec.voltage_V)
                row["diagnostic_cold_screen"] = {"basis": "ISOTHERMAL_300_K_NOT_OPERATING",
                                                 "solve_mm": 0.2, "resistance_Ohm": op.resistance_Ohm}
            else:
                row["diagnostic_cold_screen"] = {"basis": "BLOCKED_TOPOLOGY_GUARD"}
        seen[h] = row
    return list(seen.values()), plot_grids


def render_projection(grids, settings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Patch

    bore = settings["bore_mm"]
    clearance = settings["radial_clearance_mm"]
    fig, axes = plt.subplots(1, len(grids), figsize=(12, 4.8), layout="constrained")
    labels = {"reference_billet": "Initial billet", "v6best_start": "Engineering start",
              "topology_policy_pilot_active_search_s1": "349.32 W screened candidate"}
    for ax, (name, grid) in zip(np.atleast_1d(axes), grids.items(), strict=True):
        inside = round_bore_design_mask(grid.shape, grid.h, grid.origin, bore, clearance)
        footprint = grid.mask.any(axis=2)
        pixels = footprint.astype(np.uint8) + (footprint & ~inside[:, :, 0]).astype(np.uint8)
        h = grid.h * 1e3
        x, y = np.asarray(grid.origin[:2]) * 1e3
        ax.imshow(pixels.T, origin="lower", interpolation="nearest", vmin=0, vmax=2,
                  cmap=matplotlib.colors.ListedColormap(["#ffffff", "#187a9b", "#c25325"]),
                  extent=[x, x + grid.shape[0]*h, y, y + grid.shape[1]*h])
        ax.add_patch(Circle((0, 0), bore/2-clearance, fill=False, linestyle="--", ec="#242629", lw=1.4))
        ax.set(xlim=(-5.8, 5.8), ylim=(-5.8, 5.8), xlabel="X (mm)", ylabel="Y (mm)")
        ax.set_title(labels[name])
        ax.set_aspect("equal")
    axes[0].legend(handles=[Patch(color="#187a9b", label="Fits here"),
                            Patch(color="#c25325", label="Crosses bore limit")],
                   loc="lower center", fontsize=8)
    fig.suptitle(f"Coaxial mounting screen   |   Bore diameter {bore:g} mm   |   "
                 f"Radial allowance {clearance:g} mm\nOccupied XY projection through the complete part · diagnostic scenario")
    fig.savefig(OUT / "bore_comparison.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=CONFIG)
    args = p.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rows, grids = diagnose_fit(settings)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "mounting_screen.json"
    path.write_text(json.dumps({"settings": settings, "rows": rows},
                               ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    render_projection(grids, settings)
    print(path)
    print("Unique grids:", len(rows))
    for r in rows:
        g = r["radial_check"]
        print(r["name"], round(g["body_diameter_mm"], 4), g["outside_cells"], r["components"],
              r.get("direct_crop_only"), r.get("diagnostic_cold_screen"))


if __name__ == "__main__":
    main()
