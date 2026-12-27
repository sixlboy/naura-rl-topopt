"""v9 physics-limit scan: R -> P_in -> T_max -> band1 response at fixed
100 V, fixed global electrode, fixed equal volume.

Starting from v6-best (R=31.5 Ohm, T_max=1674 K, band1=240.92 W) we build a
family of equal-volume structures by successively thickening the conductor
(morphological closing), which shortens the current path and lowers R.  Each
is solved with the SAME real 100 V coupled electro-thermal-radiation model.
This establishes (a) whether band1 can exceed 240.92 W and by how much, and
(b) where the temperature limit (3273 K) binds -- i.e. the performance ceiling
under the project's fixed-electrode / D8 assumptions.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_v6_radiation_mechanism import solve_with_fields  # noqa: E402
from naura_topopt.official3d.feasible_library import FeasibleLibrary  # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid  # noqa: E402
from naura_topopt.official3d.fixed_electrodes import (  # noqa: E402
    ELECTRODE_PAD_1MM, CANONICAL_ORIGIN_M, H_DESIGN_M, NX, NY, NZ,
    install_fixed_electrode,
)
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402
from naura_topopt.official_rl.topology_actions import path_distance  # noqa: E402

TARGET_CELLS = 296400
STRUCT26 = ndimage.generate_binary_structure(3, 3)
STRUCT6 = ndimage.generate_binary_structure(3, 1)
OUT = ROOT / "reports" / "v9_physics_scan.json"
spec = official_problem_spec()


def _largest_component(x: np.ndarray) -> np.ndarray:
    lab, nc = ndimage.label(x, STRUCT6)
    if nc <= 1:
        return x
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    return lab == int(sizes.argmax())


def exact_volume(m: np.ndarray) -> VoxelGrid:
    pad = ELECTRODE_PAD_1MM
    m = np.asarray(m, bool).copy() | pad
    m = _largest_component(m) | pad
    if int(m.sum()) > TARGET_CELLS:
        excess = int(m.sum()) - TARGET_CELLS
        idx = np.argwhere(m & ~pad)
        order = np.argsort(-np.abs(idx[:, 1] - NX / 2))
        drop = idx[order[:excess]]
        m[drop[:, 0], drop[:, 1], drop[:, 2]] = False
        m = _largest_component(m) | pad
    elif int(m.sum()) < TARGET_CELLS:
        need = TARGET_CELLS - int(m.sum())
        grown = m.copy()
        while int(grown.sum()) < int(m.sum()) + need:
            nxt = ndimage.binary_dilation(grown, STRUCT6) & ~grown
            if not nxt.any():
                break
            grown |= nxt
        add = np.argwhere(grown & ~m)[:need]
        m[add[:, 0], add[:, 1], add[:, 2]] = True
        m = _largest_component(m) | pad
    if int(m.sum()) != TARGET_CELLS:
        raise ValueError(f"volume {int(m.sum())} != {TARGET_CELLS}")
    g = VoxelGrid(np.ascontiguousarray(m), H_DESIGN_M, CANONICAL_ORIGIN_M,
                  {"kind": "v9_scan", "designable": np.ones((NX, NY, NZ), bool),
                   "envelope": np.ones((NX, NY, NZ), bool)})
    return install_fixed_electrode(g)


def evaluate(name: str, grid: VoxelGrid) -> dict:
    t0 = time.time()
    m = np.asarray(grid.mask, bool)
    fixed = np.asarray(grid.meta["fixed"], bool)
    hops = int(path_distance(m, fixed).max())
    try:
        r = solve_with_fields(grid, spec)
        es, ts, sol = r["es"], r["ts"], r["sol"]
        coarse = r["coarse"]
        Tm = float(np.asarray(ts.T)[np.asarray(coarse.mask, bool)].max()) if ts.T is not None else float("nan")
        Tm = float(np.nanmax(ts.T)) if np.asarray(ts.T).size else float("nan")
        rec = {
            "name": name, "status": ts.status, "R_Ohm": float(es.resistance_Ohm),
            "P_in_W": float(es.power_W), "T_max_K": Tm,
            "T_limit_K": 3273.15,
            "band1_W": float(sol.P_net_band1_W),
            "n_solve_cells": int(np.asarray(coarse.mask).sum()),
            "path_hops": hops, "seconds": round(time.time() - t0, 1),
        }
    except Exception as exc:  # noqa: BLE001
        rec = {"name": name, "status": f"ERROR:{type(exc).__name__}",
               "error": str(exc)[:200], "path_hops": hops,
               "seconds": round(time.time() - t0, 1)}
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


def main() -> int:
    lib = FeasibleLibrary(ROOT / "data" / "feasible_library")
    base = np.asarray(lib.load_grid("s1_series_box").mask, bool)

    records = []
    # baseline: v6best from current delivery
    v6mask = np.load(ROOT / "runs" / "current" / "best_shape.npy")
    g0 = VoxelGrid(np.ascontiguousarray(v6mask, bool), H_DESIGN_M,
                   CANONICAL_ORIGIN_M,
                   {"kind": "v6best", "designable": np.ones((NX, NY, NZ), bool),
                    "envelope": np.ones((NX, NY, NZ), bool)})
    records.append(evaluate("v6best", install_fixed_electrode(g0)))

    # thickening family: binary closing with increasing iterations, then
    # exact-volume trim.  Closingwelds nearby serpentine walls -> shorter path.
    for it in (1, 2, 3, 4, 6):
        thick = ndimage.binary_closing(base, STRUCT26, iterations=it)
        try:
            g = exact_volume(thick)
            records.append(evaluate(f"thick_close_{it}", g))
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"name": f"thick_close_{it}",
                              "status": f"BUILD_ERROR:{type(exc).__name__}",
                              "error": str(exc)[:200]}), flush=True)

    # solid-core family: central column of increasing radius (straight path,
    # lowest R), trimmed to equal volume with fins for radiating area.
    yy, xx = np.mgrid[0:NX, 0:NY]
    r = np.sqrt((xx - (NX - 1) / 2) ** 2 + (yy - (NY - 1) / 2) ** 2)
    for rad in (10, 14, 18, 22, 26):
        m = np.zeros((NX, NY, NZ), bool)
        m[r <= rad] = True
        try:
            g = exact_volume(m)
            records.append(evaluate(f"core_r{rad}", g))
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"name": f"core_r{rad}",
                              "status": f"BUILD_ERROR:{type(exc).__name__}",
                              "error": str(exc)[:200]}), flush=True)

    OUT.write_text(json.dumps({"schema": "v9.physics_scan/1",
                               "records": records}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
