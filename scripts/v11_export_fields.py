"""Export the converged steady-state physics fields of v9_sac_s2 for visualisation.

Produces runs/current/fields.npz with, on the 0.2 mm solve lattice:
  T       temperature field (K)
  J       current-density magnitude (A/m^2)  -- recomputed from potential gradient
  qJ      Joule heat density (W/m^3)
  qrad    net radiative flux density on facets (W/m^2) -> scattered to cells
  mask    solid mask
plus the electrode pad mask and the full 0.1 mm design mask (for the viewer).

Also writes the surface-voxel list for the interactive viewer (integer coords).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from naura_topopt.official3d import electric as EL            # noqa: E402
from naura_topopt.official3d import fixed_electrodes as FE    # noqa: E402
from naura_topopt.official3d import multires3d as MR          # noqa: E402
from naura_topopt.official3d import radiation as RA           # noqa: E402
from naura_topopt.official3d import thermal as TH             # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid           # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402

MASK = ROOT / "runs" / "official_rl_train" / "v9_sac_fixed_s2" / "best_feasible_mask.npy"
OUT = ROOT / "runs" / "current" / "fields.npz"
OUT_JSON = ROOT / "runs" / "current" / "surface_int.json"


def current_density_magnitude(es, grid):
    """|J| in A/m^2 from the potential field via face gradients (cell-centred)."""
    V = es.V
    idx = es.idx
    h = grid.h
    mask = grid.mask
    J = np.zeros(mask.shape)
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax] = slice(0, -1)
        b[ax] = slice(1, None)
        both = (idx[tuple(a)] >= 0) & (idx[tuple(b)] >= 0)
        if not both.any():
            continue
        dV = V[idx[tuple(a)][both]] - V[idx[tuple(b)][both]]
        sigma = EL.materials.sigma_e(300.0)  # magnitude on cold conductivity (indicative)
        # use local sigma via T if available; here approximate with 300 K for the field map
        Jc = np.abs(sigma * dV / h)
        # scatter to both cells (mean)
        Ja = np.zeros(mask.shape)
        Jb = np.zeros(mask.shape)
        Ja[tuple(a)][both] = Jc
        Jb[tuple(b)][both] = Jc
        J += (Ja + Jb) / 2.0
    return J


def main() -> int:
    mask = np.load(MASK)
    grid = VoxelGrid(np.ascontiguousarray(mask, bool), FE.H_DESIGN_M,
                     FE.CANONICAL_ORIGIN_M,
                     {"designable": np.ones((FE.NX, FE.NY, FE.NZ), bool),
                      "envelope": np.ones((FE.NX, FE.NY, FE.NZ), bool)})
    spec = official_problem_spec()
    g = FE.install_fixed_electrode(grid)
    phs = spec.spec
    coarse, guard = MR.coarsen_guard(g, 2, spec=phs, gap_diagnostics=False)
    try:
        rad = RA.RadiationModel(coarse, n_rays=4, far_field_cells=4)
    except ValueError:
        rad = RA.RadiationModel(coarse, n_rays=4)

    T_env = phs.T_env_K
    T = np.full(coarse.shape, T_env)
    for it in range(1, 9):
        es = EL.solve_electric(coarse, phs.voltage_V, T=T)
        ts = TH.solve_steady(coarse, es.q_volumetric(coarse), rad, T_env=T_env,
                             T_init=T, tol_K=0.5, max_iter=40, T_abort_K=8000.0,
                             q_unit=EL.W_PER_M3)
        if ts.status != "OK":
            break
        dT = float(np.max(np.abs(ts.T - T)))
        T = ts.T
        if dT < 0.5:
            break

    T3 = np.asarray(ts.T)
    J = current_density_magnitude(es, coarse)
    qJ = es.q_volumetric(coarse)  # W/m^3
    sol = rad.solve(T3, T_env, with_reference=True)
    # scatter facet net radiation to cells
    qrad_cell = TH._scatter_cells(coarse.shape, coarse.mask,
                                  rad.facets.cells, sol.q_net_W / np.maximum(rad.facets.areas, 1e-30))

    cm = np.asarray(coarse.mask, bool)
    np.savez_compressed(OUT, T=T3, J=J, qJ=qJ, qrad=qrad_cell, mask=cm,
                        design_mask=np.asarray(mask, bool),
                        fixed=np.asarray(g.meta.get("fixed"), bool))
    print("wrote", OUT)
    print("  T max", float(T3[cm].max()), "J max", float(J[cm].max()),
          "qJ max", float(qJ[cm].max()), "band1", float(sol.P_net_band1_W))

    # surface-voxel integer list (full design lattice) for the viewer
    m = np.asarray(mask, bool)
    from scipy import ndimage
    p = np.pad(m, 1)
    cnt = (p[:-2,1:-1,1:-1].astype(int)+p[2:,1:-1,1:-1].astype(int)+
           p[1:-1,:-2,1:-1].astype(int)+p[1:-1,2:,1:-1].astype(int)+
           p[1:-1,1:-1,:-2].astype(int)+p[1:-1,1:-1,2:].astype(int))
    surface = m & (cnt < 6)
    xs, ys, zs = np.nonzero(surface)
    nx, ny, nz = m.shape
    out = {"x": xs.astype(np.uint16).tolist(),
           "y": ys.astype(np.uint16).tolist(),
           "z": zs.astype(np.uint16).tolist(),
           "grid": [nx, ny, nz]}
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("wrote", OUT_JSON, "surface voxels", len(xs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
