"""v7 final physical-boundary audit (Codex task).

Question: did the previous ``axis_anchor_grid`` step actually move the
electrode contact *relative to the tungsten structure*, or was it only a
coordinate translation?  These are physically different claims and the report
must not conflate them.

The audit compares, cell-index by cell-index:

* which cells carry Dirichlet potential (``_active_and_pads`` pads),
* the world coordinates of those cells,
* the electrode/structure centroid offset (translation invariant),
* R, I, Joule field and temperature field from an INDEPENDENT 100 V solve.

It then builds a genuine "axis-relative" candidate: keep the v6-best tungsten
mask fixed, but redefine the pad cells to a disc at the STRUCTURE centroid
(an electrode moved relative to the structure).  If that candidate is a legal
single-connected conducting design, it is re-solved from scratch -- no result
is copied from the corner-pad model.

Output is written into ``runs/current/result.json`` under
``v7_electrode_boundary_audit`` (result metadata, no extra intermediate JSON).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_v6_radiation_mechanism import solve_with_fields  # noqa: E402
from naura_topopt.official3d import electric as EL  # noqa: E402
from naura_topopt.official3d.feasible_library import FeasibleLibrary  # noqa: E402
from naura_topopt.official3d.geometry_domains import axis_anchor_grid  # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid  # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402


def _as_grid(grid: VoxelGrid) -> VoxelGrid:
    """Normalise meta fixed/designable to ndarray (JSON/npy reload turns them into lists)."""
    meta = dict(grid.meta)
    for k in ("fixed", "designable"):
        v = meta.get(k)
        if v is not None and not isinstance(v, np.ndarray):
            meta[k] = np.asarray(v, bool)
    return VoxelGrid(np.asarray(grid.mask, bool), grid.h, grid.origin, meta)


def pad_cells(grid: VoxelGrid):
    active, padA, padB, floating = EL._active_and_pads(_as_grid(grid))
    return {
        "padA_ijk": np.argwhere(padA),
        "padB_ijk": np.argwhere(padB),
        "active_cells": int(active.sum()),
        "floating": int(floating),
    }


def centroid_xyz(grid: VoxelGrid, cells: np.ndarray) -> np.ndarray:
    if len(cells) == 0:
        return np.full(3, np.nan)
    xyz = np.asarray(grid.origin) + (cells + 0.5) * grid.h
    return xyz.mean(axis=0)


def solve_record(grid: VoxelGrid, spec) -> dict:
    r = solve_with_fields(grid, spec)
    es, ts, sol = r["es"], r["ts"], r["sol"]
    coarse = r["coarse"]
    m = np.asarray(coarse.mask, bool)
    T = np.asarray(ts.T)
    q = es.q_joule
    return {
        "status": str(ts.status),
        "R_Ohm": float(es.resistance_Ohm),
        "I_A": float(es.current_A),
        "i_in_A": float(es.i_in_A),
        "i_out_A": float(es.i_out_A),
        "current_imbalance": float(es.current_imbalance),
        "power_imbalance": float(es.power_imbalance),
        "P_in_W": float(es.power_W),
        "T_max_K": float(T[m].max()) if m.any() else None,
        "T_mean_K": float(T[m].mean()) if m.any() else None,
        "P_rad_band1_W": float(sol.P_net_band1_W),
        "n_active": int(es.n_active),
        # fields kept only as hashable summaries to detect any real field change
        "V_hash": _hash(es.V),
        "q_hash": _hash(q),
        "T_hash": _hash(T),
    }


def _hash(a: np.ndarray) -> str:
    import hashlib
    b = np.ascontiguousarray(np.asarray(a, float))
    return hashlib.sha256(b.tobytes()).hexdigest()[:16]


def main() -> None:
    spec = official_problem_spec()
    lib = FeasibleLibrary(ROOT / "data" / "feasible_library")
    s1 = lib.load_grid("s1_series_box")
    mask = np.load(ROOT / "runs" / "current" / "best_shape.npy")
    s1 = _as_grid(s1)
    original = _as_grid(VoxelGrid(np.ascontiguousarray(mask, bool), s1.h,
                                  s1.origin, dict(s1.meta)))
    anchored = _as_grid(axis_anchor_grid(original))

    audit: dict = {"question": ("Does axis re-anchoring change the electrode "
                                "contact relative to the tungsten structure?"),
                   "cases": {}}

    for name, grid in (("corner_original", original), ("corner_anchored", anchored)):
        p = pad_cells(grid)
        struct_ijk = np.argwhere(grid.mask)
        A_c = centroid_xyz(grid, p["padA_ijk"])
        B_c = centroid_xyz(grid, p["padB_ijk"])
        S_c = centroid_xyz(grid, struct_ijk)
        audit["cases"][name] = {
            "origin_mm": (np.asarray(grid.origin) * 1e3).round(4).tolist(),
            "padA_n_cells": int(len(p["padA_ijk"])),
            "padB_n_cells": int(len(p["padB_ijk"])),
            "padA_centroid_mm": np.round(A_c * 1e3, 4).tolist(),
            "padB_centroid_mm": np.round(B_c * 1e3, 4).tolist(),
            "padA_cells_hash": _hash(p["padA_ijk"].astype(float).ravel()),
            "padB_cells_hash": _hash(p["padB_ijk"].astype(float).ravel()),
            "contact_area_mm2": float((len(p["padA_ijk"]) + len(p["padB_ijk"])) * grid.h**2 * 1e6),
            "structure_centroid_mm": np.round(S_c * 1e3, 4).tolist(),
            # translation-invariant: electrode offset from the structure itself
            "padA_offset_from_structure_mm": np.round((A_c - S_c) * 1e3, 4).tolist(),
            "padB_offset_from_structure_mm": np.round((B_c - S_c) * 1e3, 4).tolist(),
        }
        audit["cases"][name]["solve"] = solve_record(grid, spec)

    a, b = audit["cases"]["corner_original"], audit["cases"]["corner_anchored"]
    same_cells = (a["padA_cells_hash"] == b["padA_cells_hash"] and
                  a["padB_cells_hash"] == b["padB_cells_hash"])
    same_relative = all(
        np.allclose(a[k], b[k], atol=1e-3)
        for k in ("padA_offset_from_structure_mm", "padB_offset_from_structure_mm"))
    sa, sb = a["solve"], b["solve"]
    fields_same = all(sa[k] == sb[k] for k in
                      ("R_Ohm", "I_A", "P_rad_band1_W", "V_hash", "q_hash", "T_hash"))
    world_shift = np.round(
        (np.array(b["padA_centroid_mm"]) - np.array(a["padA_centroid_mm"])), 4).tolist()

    verdict = {
        "mask_bitwise_identical": bool(np.array_equal(np.asarray(original.mask),
                                                       np.asarray(anchored.mask))),
        "fixed_pad_cells_identical": bool(same_cells),
        "electrode_relative_to_structure_identical": bool(same_relative),
        "R_I_J_T_band1_fields_identical": bool(fields_same),
        "pad_world_translation_mm": world_shift,
        "classification": (
            "COORDINATE_TRANSLATION_ONLY" if (same_cells and same_relative and fields_same)
            else "ELECTRODE_MOVED_RELATIVE_TO_STRUCTURE"),
    }
    audit["verdict"] = verdict

    # ---- genuine relative-electrode candidate -------------------------------
    # Keep tungsten mask; redefine pads at the STRUCTURE centroid end faces.
    # This is the configuration the official figure suggests (axis connection).
    struct_ijk = np.argwhere(original.mask)
    cx, cy, _ = centroid_xyz(original, struct_ijk)
    h = original.h
    X = np.asarray(original.origin[0]) + (np.arange(original.shape[0]) + 0.5) * h
    Y = np.asarray(original.origin[1]) + (np.arange(original.shape[1]) + 0.5) * h
    disc = (X[None, :] - cx) ** 2 + (Y[:, None] - cy) ** 2 <= (1.0e-3) ** 2
    pad = np.zeros_like(original.mask)
    pad[:, :, 0] = disc.T & original.mask[:, :, 0]
    pad[:, :, -1] = disc.T & original.mask[:, :, -1]
    meta = dict(original.meta)
    meta["fixed"] = pad
    meta["electrode_anchor"] = "STRUCTURE_CENTROID_DISC_1MM"
    centered = _as_grid(VoxelGrid(original.mask.copy(), original.h,
                                  original.origin, meta))
    cands = pad_cells(centered)
    try:
        centered_sol = solve_record(centered, spec)
        legal = (centered_sol["status"] == "OK" and
                 cands["floating"] == 0 and
                 centered_sol["P_rad_band1_W"] > 0)
    except Exception as exc:  # noqa: BLE001
        centered_sol = {"error": f"{type(exc).__name__}: {exc}"[:200]}
        legal = False
    audit["axis_relative_candidate"] = {
        "construction": ("v6-best tungsten mask unchanged; Dirichlet pads moved "
                         "to a 1 mm-radius disc at the STRUCTURE centroid on both "
                         "end faces; independent 100 V re-solve"),
        "padA_n_cells": int(len(cands["padA_ijk"])),
        "padB_n_cells": int(len(cands["padB_ijk"])),
        "floating_cells": int(cands["floating"]),
        "legal_single_connected_conductor": bool(legal),
        "solve": centered_sol,
    }

    # ---- like-for-like gains under BOTH electrode models --------------------
    # A gain is only meaningful if start and best share the SAME electrode
    # model.  Never compare a corner-pad start with an axis-pad best.
    s1_grid = _as_grid(VoxelGrid(np.ascontiguousarray(s1.mask, bool), s1.h,
                                 s1.origin, dict(s1.meta)))
    s1_corner = solve_record(s1_grid, spec)
    # axis-relative S1: same tungsten mask, pads at its own structure centroid
    s1_struct = np.argwhere(s1_grid.mask)
    scx, scy, _ = centroid_xyz(s1_grid, s1_struct)
    s1_disc = (X[None, :] - scx) ** 2 + (Y[:, None] - scy) ** 2 <= (1.0e-3) ** 2
    s1_pad = np.zeros_like(s1_grid.mask)
    s1_pad[:, :, 0] = s1_disc.T & s1_grid.mask[:, :, 0]
    s1_pad[:, :, -1] = s1_disc.T & s1_grid.mask[:, :, -1]
    smeta = dict(s1_grid.meta)
    smeta["fixed"] = s1_pad
    smeta["electrode_anchor"] = "STRUCTURE_CENTROID_DISC_1MM"
    s1_axis_grid = _as_grid(VoxelGrid(s1_grid.mask.copy(), s1_grid.h,
                                      s1_grid.origin, smeta))
    s1_axis = solve_record(s1_axis_grid, spec)

    def _gain(base: dict, best_sol: dict) -> float | None:
        if base.get("P_rad_band1_W") and best_sol.get("P_rad_band1_W"):
            return 100.0 * (best_sol["P_rad_band1_W"] / base["P_rad_band1_W"] - 1.0)
        return None

    audit["like_for_like_gains"] = {
        "corner_pad_model": {
            "start_band1_W": s1_corner["P_rad_band1_W"],
            "best_band1_W": sa["P_rad_band1_W"],
            "gain_pct": _gain(s1_corner, sa),
            "start_status": s1_corner["status"],
            "best_status": sa["status"],
        },
        "axis_relative_pad_model": {
            "start_band1_W": s1_axis["P_rad_band1_W"],
            "best_band1_W": centered_sol.get("P_rad_band1_W"),
            "gain_pct": _gain(s1_axis, centered_sol),
            "start_status": s1_axis["status"],
            "best_status": centered_sol.get("status"),
            "note": ("same structure-centroid pad definition for start and best; "
                     "no result copied from the corner-pad model"),
        },
    }

    out = ROOT / "runs" / "current" / "result.json"
    data = json.loads(out.read_text(encoding="utf-8"))
    data["v7_electrode_boundary_audit"] = audit
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    print("verdict:", json.dumps(verdict, ensure_ascii=False))
    for name in ("corner_original", "corner_anchored"):
        s = audit["cases"][name]["solve"]
        print(name, "R", round(s["R_Ohm"], 6), "I", round(s["I_A"], 4),
              "Tmax", round(s["T_max_K"], 2), "band1", round(s["P_rad_band1_W"], 4),
              "imbalance", round(s["current_imbalance"], 12))
    print("axis_relative:", json.dumps(audit["axis_relative_candidate"], ensure_ascii=False))


if __name__ == "__main__":
    main()
