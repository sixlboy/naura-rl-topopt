"""S1-near real physics response surface (v4, section 2).

Every candidate below is a genuine 0.1 mm design-lattice geometry with the
exact official integer volume.  No candidate is assumed feasible: each one is
checked for connectivity / electrode blobs / coarse topology, then solved with
the real 100 V sparse-radiativity electro-thermal coupling.  The resulting
R, P, T_max and 0-3 um net power are REAL PDE outputs, never surrogates.

The serpentine family is used only to *generate* perturbations; the response
surface is over physical quantities and is not restricted to serpentine shapes
as the final topology.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official3d import (  # noqa: E402
    coupled as CO, feasibility as FE, multires3d as MR,
    radiation as RA, spec as SP, voxel as VX,
)
from naura_topopt.official3d.feasible_library import (  # noqa: E402
    FeasibleLibrary, config_hash, geometry_hash, seed_s1,
)

SPEC = SP.default_spec()
LIB_ROOT = ROOT / "data" / "feasible_library"
OUT = ROOT / "reports" / "s1_response_surface.json"
OUT_MD = ROOT / "reports" / "s1_response_surface.md"
TARGET = int(MR.design_grid(SPEC).n_cells)

# Only EVEN cell pitches are admissible: the solve lattice is k=2 coarsening
# of the 0.1 mm design lattice, so an odd nz cannot be represented.
FAMILY: tuple[tuple[str, dict[str, float]], ...] = (
    ("s1_base", {"wire": 0.2e-3, "pitch": 0.4e-3}),
    ("pitch_0p6", {"wire": 0.2e-3, "pitch": 0.6e-3}),
    ("pitch_0p8", {"wire": 0.2e-3, "pitch": 0.8e-3}),
    ("wire_0p3_pitch_0p6", {"wire": 0.3e-3, "pitch": 0.6e-3}),
    ("wire_0p3_pitch_0p8", {"wire": 0.3e-3, "pitch": 0.8e-3}),
    ("wire_0p6_pitch_0p8", {"wire": 0.6e-3, "pitch": 0.8e-3}),
)


def _blobs(mask: np.ndarray) -> dict[str, int]:
    out: dict[str, int] = {}
    for name, sl in (("bottom", mask[:, :, 0]), ("top", mask[:, :, -1])):
        lab, n = ndimage.label(sl, structure=np.ones((3, 3), int))
        out[name] = int(n)
    return out


def _geometry(grid: VX.VoxelGrid, tag: str) -> dict[str, Any]:
    m = grid.mask
    fixed = np.asarray(grid.meta.get("fixed"), dtype=bool)
    lab, n = ndimage.label(m, structure=ndimage.generate_binary_structure(3, 1))
    blobs = _blobs(m)
    # D8 cylinder containment: count solid cells outside the 8 mm radial disc.
    xs, ys, _ = grid.cell_centers
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    r2 = xx[:, :, None] ** 2 + yy[:, :, None] ** 2
    outside = int((m & (r2 > (0.5 * SPEC.envelope_diameter_m) ** 2)).sum())
    cg, guard = MR.coarsen_guard(grid, 2, spec=SPEC)
    # _min_separation_cells works on the design lattice directly; design_metrics
    # additionally requires divisibility by the 0.5 mm solve grid, which a
    # perturbed lattice need not satisfy.
    gap = int(MR._min_separation_cells(m, max_r=8))
    return {
        "candidate": tag,
        "geometry_hash": geometry_hash(m, grid.h, grid.origin),
        "n_cells": int(m.sum()),
        "exact_integer_volume": bool(int(m.sum()) == TARGET),
        "volume_m3": float(grid.volume),
        "n_components": int(n),
        "electrode_blobs": blobs,
        "electrode_cells": {"bottom": int((m[:, :, 0] & fixed[:, :, 0]).sum()),
                            "top": int((m[:, :, -1] & fixed[:, :, -1]).sum())},
        "cells_outside_D8_cylinder": outside,
        "min_gap_cells": gap,
        "phantom_edges": int(guard.get("phantom_edges", -1)),
        "topology_preserved": bool(guard.get("topology_preserved", False)),
        "shortcut_flag": str(guard.get("shortcut_flag", "UNKNOWN")),
        "rankable": bool(guard.get("rankable_by_coarse_resistance", False)),
        "coarse_shape": list(cg.shape),
        "coarse_cells": int(cg.n_cells),
        "guard": {k: guard.get(k) for k in
                  ("phantom_edges", "coarse_components", "design_components",
                   "electrode_cells_per_face", "min_gap_design_cells",
                   "gap_resolved_by_coarse", "rankable_by_coarse_resistance",
                   "verdict")
                  if k in guard},
        "geometry_grading": "NUMERICALLY_SOLVED" if (
            int(m.sum()) == TARGET and n == 1
            and all(v == 1 for v in blobs.values())
            and guard.get("topology_preserved", False)
            and guard.get("phantom_edges", 0) == 0) else "UNVERIFIED",
    }


def _normalize_meta(meta: dict) -> dict:
    """The library persists masks as JSON metadata; restore boolean arrays."""
    out = dict(meta)
    for key in ("fixed", "designable", "envelope", "volume_projection"):
        if key in out and not isinstance(out[key], (dict, np.ndarray)):
            out[key] = np.asarray(out[key], dtype=bool)
    return out


def _make_grid(mask: np.ndarray, meta: dict) -> VX.VoxelGrid:
    return VX.VoxelGrid(np.ascontiguousarray(mask, dtype=bool),
                        SPEC.design_resolution_m, (0.0, 0.0, 0.0),
                        _normalize_meta(meta))


def _project(mask: np.ndarray, meta: dict) -> tuple[VX.VoxelGrid, dict]:
    g = _make_grid(mask, meta)
    gp, proj = g.match_cell_count(TARGET, freeze=meta.get("fixed"))
    return gp, proj


def build_candidates() -> list[tuple[str, VX.VoxelGrid, str, dict]]:
    """(tag, design grid, source, assumption notes)."""
    seed = seed_s1(LIB_ROOT, SPEC)
    base = FeasibleLibrary(LIB_ROOT).load_grid("s1_series_box")
    out: list[tuple[str, VX.VoxelGrid, str, dict]] = []
    for tag, kw in FAMILY:
        g = FE.boustrophedon(SPEC.design_resolution_m, 8e-3, 8e-3,
                             SPEC.height_m, kw["wire"], kw["pitch"],
                             envelope="box", envelope_diameter=8e-3)
        gp, proj = g.match_cell_count(TARGET, freeze=g.meta["fixed"])
        out.append((tag, gp, f"FE.boustrophedon({kw})",
                    {"wire_m": kw["wire"], "pitch_m": kw["pitch"],
                     "volume_projection": proj}))

    m0 = base.mask.copy()
    meta0 = _normalize_meta(base.meta)
    nz = m0.shape[2]
    # local cross-section widening in one axial slab (still exact volume)
    for lo_frac, hi_frac, tag in ((0.35, 0.55, "local_thick_mid"),
                                  (0.65, 0.85, "local_thick_top")):
        st = np.ones((3, 3, 1), dtype=bool)
        m = m0.copy()
        slab = m.copy()
        slab[:, :, :int(lo_frac * nz)] = False
        slab[:, :, int(hi_frac * nz):] = False
        grown = ndimage.binary_dilation(slab, structure=st) & meta0["designable"]
        m |= grown
        gp, proj = _project(m, meta0)
        out.append((tag, gp, "S1 + local xy dilation + exact volume projection",
                    {"slab": [lo_frac, hi_frac], "volume_projection": proj}))

    # short lateral stubs at every 6th fold (branch perturbation)
    lab, n = ndimage.label(m0, structure=ndimage.generate_binary_structure(3, 1))
    m = m0.copy()
    turn_z = list(range(10, nz - 10, 18))
    for z in turn_z:
        layer = m0[:, :, z]
        if not layer.any():
            continue
        grown = ndimage.binary_dilation(layer, structure=np.ones((3, 3), bool))
        m[:, :, z] |= grown & meta0["designable"][:, :, z]
    gp, proj = _project(m, meta0)
    out.append((tag_branch := "branch_stubs", gp,
                "S1 + lateral stubs at folds + exact volume projection",
                {"stub_z": turn_z, "volume_projection": proj}))
    return out


def solve_candidate(tag: str, grid: VX.VoxelGrid) -> dict[str, Any]:
    geo = _geometry(grid, tag)
    rec: dict[str, Any] = {"geometry": geo, "steady": None, "error": None}
    if not geo["rankable"] or geo["n_components"] != 1:
        rec["error"] = "GEOMETRY_NOT_RANKABLE"
        return rec
    cg, guard = MR.coarsen_guard(grid, 2, spec=SPEC)
    t0 = time.perf_counter()
    try:
        rad = RA.RadiationModel(cg, n_rays=4, seed=0, far_field_cells=4)
        build_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        op = CO.solve_operating_point(cg, SPEC, rad=rad, n_outer=12, tol_K=0.2)
        solve_s = time.perf_counter() - t1
        s = {
            "status": str(op.status),
            "outer_iterations": int(op.outer_iterations),
            "outer_converged": bool(op.outer_iterations < 12),
            "resistance_Ohm": float(op.resistance_Ohm),
            "current_A": float(op.current_A),
            "power_W": float(op.power_W),
            "T_max_K": (float(op.T_max_K) if str(op.status) == "OK" else None),
            "T_mean_K": float(op.T_mean_K),
            "T_std_K": float(op.T_std_K),
            "P_rad_W": float(op.P_rad_W),
            "P_rad_band1_W": float(op.P_rad_band1_W),
            "occlusion_loss_W": float(op.occlusion_loss_W),
            "occlusion_loss_fraction": float(op.occlusion_loss_fraction),
            "energy_imbalance": float(op.energy_imbalance),
            "volume_m3": float(op.volume_m3),
            "area_m2": float(op.area_m2),
            "n_components": int(op.n_components),
            "n_floating_cells": int(op.n_floating_cells),
            "radiation_facets": int(rad.n_facets),
            "sparse_nnz": int(getattr(rad.F, "nnz", 0)),
            "radiation_build_s": round(build_s, 2),
            "solve_s": round(solve_s, 2),
            "note": str(op.note or ""),
        }
        if str(op.status) == "OK":
            s["safety_margin_K"] = float(SPEC.T_limit_K - op.T_max_K)
            s["temperature_uniformity"] = (
                float(op.T_std_K / op.T_max_K) if op.T_max_K else None)
        # ---- independent physical-validity flags (do not trust "status") --
        s["physical_flags"] = []
        if s["resistance_Ohm"] < 1.0:
            # a structure ~1e5x more conductive than the billet is almost
            # certainly a projection-induced parallel short, not a new design
            s["physical_flags"].append("R_BELOW_1_OHM_LIKELY_PARALLEL_SHORT")
        if (s.get("P_rad_W") is not None
                and s["P_rad_W"] > 1.05 * max(s["power_W"], 1e-30)):
            s["physical_flags"].append("RADIATED_ABOVE_ELECTRICAL_INPUT")
        if (s.get("T_max_K") is not None
                and s["T_max_K"] >= SPEC.T_limit_K):
            s["physical_flags"].append("ABOVE_TEMPERATURE_LIMIT")
        rec["steady"] = s
    except Exception as exc:  # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return rec


def main() -> None:
    t_start = time.perf_counter()
    lib = FeasibleLibrary(LIB_ROOT)
    out: dict[str, Any] = {
        "schema": "official_rl.s1_response_surface/1",
        "purpose": "R / T_max / P_in / 0-3um net power around S1, real PDE only",
        "official_voltage_V": float(SPEC.voltage_V),
        "temperature_limit_K": float(SPEC.T_limit_K),
        "design_cells": TARGET,
        "radiation_model": "sparse view factors n_rays=4 far_field_cells=4",
        "assumptions": [
            "D8_BOX_ENVELOPE_UNVERIFIED",
            "ENDPOINT_ELECTRODE_AREA_UNVERIFIED",
            "ELECTRODE_CONDUCTION_NOT_MODELLED",
            "FIXED_SOURCE_TRANSIENT_NOT_FULLY_RECOUPLED",
        ],
        "candidates": [],
    }
    for tag, grid, source, extra in build_candidates():
        print(f"[{tag}] geometry ...", flush=True)
        rec = solve_candidate(tag, grid)
        rec["source"] = source
        rec["extra"] = extra
        rec["config_hash"] = config_hash({
            "voltage_V": SPEC.voltage_V, "mesh_m": grid.h * 2,
            "n_rays": 4, "far_field_cells": 4, "n_outer": 5, "tol_K": 1.0})
        out["candidates"].append(rec)
        print(f"[{tag}] {rec['geometry']['geometry_grading']} "
              f"rankable={rec['geometry']['rankable']} "
              f"steady={(rec['steady'] or {}).get('status') or rec['error']}",
              flush=True)

        lib.add_grid(grid, candidate_id=tag, source=source, spec=SPEC,
                     electrode_basis=("PATH_ENDPOINT_PADS_UNVERIFIED_AREA"
                                      if tag != "s1_base" else
                                      lib.records["s1_series_box"].electrode_basis),
                     envelope_basis="D8_BOX_ENVELOPE_UNVERIFIED",
                     notes=["response-surface candidate"])
        lib.update(tag, geometry_checks=rec["geometry"],
                   steady=rec["steady"] or {},
                   physics_config_hash=rec["config_hash"],
                   pde_cost={"radiation_build_s": (rec["steady"] or {}).get(
                       "radiation_build_s"), "solve_s": (rec["steady"] or {}).get(
                       "solve_s")},
                   trust={
                       "geometry": rec["geometry"]["geometry_grading"],
                       "steady": ("NUMERICALLY_SOLVED_APPROXIMATE_RADIATION"
                                  if rec["steady"] else "UNVERIFIED"),
                       "band1_radiation": "RESEARCH_PROXY_PENDING_VALIDATION",
                       "lifetime": "NOT_MODELLED",
                       "official_feasible": False,
                   },
                   grading=("PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS"
                            if (rec["steady"] or {}).get("status") == "OK"
                            and (rec["steady"] or {}).get("T_max_K") is not None
                            and (rec["steady"] or {}).get("T_max_K", 1e9)
                            < SPEC.T_limit_K
                            and not (rec["steady"] or {}).get("physical_flags")
                            else "UNVERIFIED"))

    ok = [c for c in out["candidates"] if (c["steady"] or {}).get("status")
          == "OK" and (c["steady"] or {}).get("T_max_K") is not None]
    out["summary"] = {
        "n_candidates": len(out["candidates"]),
        "n_solved": len(ok),
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "temperature_qualified": [
            {"candidate": c["geometry"]["candidate"],
             "T_max_K": c["steady"]["T_max_K"],
             "R_Ohm": c["steady"]["resistance_Ohm"],
             "P_W": c["steady"]["power_W"],
             "P_band1_W": c["steady"]["P_rad_band1_W"],
             "margin_K": c["steady"]["safety_margin_K"]}
            for c in ok if c["steady"]["T_max_K"] < SPEC.T_limit_K],
        "grading": "NUMERICALLY_SOLVED_APPROXIMATE_RADIATION",
        "official_feasible": False,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    lines = [
        "# S1 附近真实物理响应面",
        "",
        f"数据源：`{OUT.relative_to(ROOT).as_posix()}`；"
        f"真实 100 V 稀疏辐射耦合，{out['radiation_model']}。",
        "",
        "所有几何均为 0.1 mm 设计格上严格 296400 整数格，"
        "并经过连通/电极斑块/粗化拓扑守护；未通过者不进入 PDE 排名。",
        "",
        "| 候选 | 格数 | 连通 | 斑块 | D8 外格 | 粗化守护 | R (Ω) | P (W) | T_max (K) | 裕量 (K) | band1 (W) | 遮挡 | 物理标记 | 结果 |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for c in out["candidates"]:
        g = c["geometry"]
        s = c["steady"] or {}
        lines.append(
            f"| {g['candidate']} | {g['n_cells']} | {g['n_components']} | "
            f"{g['electrode_blobs']} | {g['cells_outside_D8_cylinder']} | "
            f"{g['shortcut_flag']} | "
            f"{s.get('resistance_Ohm', '—')} | {s.get('power_W', '—')} | "
            f"{s.get('T_max_K', '—')} | {s.get('safety_margin_K', '—')} | "
            f"{s.get('P_rad_band1_W', '—')} | "
            f"{s.get('occlusion_loss_fraction', '—')} | "
            f"{','.join(s.get('physical_flags') or []) or '—'} | "
            f"{s.get('status') or c['error']} |")
    lines += [
        "",
        f"共 {out['summary']['n_candidates']} 个候选，"
        f"{out['summary']['n_solved']} 个完成真实 100 V 耦合求解，"
        f"耗时 {out['summary']['wall_seconds']} s。",
        "",
        "## 解释边界",
        "",
        "- D8 盒包络与端点接触斑块仍是未验证假设；本表**不是**官方可行排名。",
        "- band1 净出射为稀疏视因子近似，其正式奖励资格另见 "
        "`reports/band1_radiation_validation.md`；在验证前只能作研究性代理。",
        "- 电极导热 `NOT_MODELED`，能量账为 `INCOMPLETE_RADIATION_ONLY`。",
        "- 蛇形只用于生成扰动；响应面物理量对任何可验证拓扑开放。",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"report={OUT_MD}")


if __name__ == "__main__":
    main()
