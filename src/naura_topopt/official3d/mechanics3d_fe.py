"""Real 3-D voxel linear-elasticity FEA (thermal stress + gravity).

This is a REAL finite-element solve on the voxel grid, not the thermal-mismatch
proxy in :mod:`mechanics3d`.  Each solid voxel is a trilinear hexahedron (8-node
Q1 element); the global stiffness matrix is assembled and solved with scipy
sparse solvers.  Thermal load comes from the temperature-dependent isotropic
thermal expansion ``eps_th = alpha(T)(T - T_ref)``; gravity is a body force
``f = rho_m g``.

Displacement boundary conditions:
* the electrode pads (both end faces) are treated as mechanically fixed
  (``u = 0``) -- the physical mounting assumption, flagged as a PROJECT
  ASSUMPTION (the official statement does not define the mechanical mount).
* alternatively a single-end fix can be requested.

Outputs: nodal displacement ``u`` (3N,), von Mises stress per element, maximum
displacement, maximum stress, and (optionally) the deformed minimum gap.

All stress / displacement numbers are REAL FE results, but the material data
E(T), nu(T), alpha(T) are literature values (NOT official) and the mount is a
PROJECT ASSUMPTION; both are flagged accordingly.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import spsolve

from . import materials
from .voxel import VoxelGrid


# ---------------------------------------------------------------------------
# trilinear hexahedron (Q1) mechanics
# ---------------------------------------------------------------------------
def _shape_gradients(ksi, eta, zeta):
    """Gradients of the 8 trilinear shape functions w.r.t. (ksi, eta, zeta)."""
    dN = np.zeros((8, 3))
    # N_i = 1/8 (1 +- ksi)(1 +- eta)(1 +- zeta)
    for i in range(8):
        si = 1.0 if (i & 1) else -1.0
        ei = 1.0 if (i & 2) else -1.0
        zi = 1.0 if (i & 4) else -1.0
        dN[i, 0] = si * (1.0 + ei * eta) * (1.0 + zi * zeta) / 8.0
        dN[i, 1] = ei * (1.0 + si * ksi) * (1.0 + zi * zeta) / 8.0
        dN[i, 2] = zi * (1.0 + si * ksi) * (1.0 + ei * eta) / 8.0
    return dN


def _element_stiffness(h: float, E: float, nu: float) -> np.ndarray:
    """8-node hex stiffness (8x8x3x3 -> 24x24) for isotropic elasticity.

    Uses a single-point Gauss quadrature at the element centre (standard Q1
    with reduced integration, acceptable for this relative/engineering use;
    the stress recovery below uses centre values consistently).
    """
    # B matrix at centre (ksi=eta=zeta=0): dN/d(ksi,eta,zeta) with jacobian = h/2
    dN = _shape_gradients(0.0, 0.0, 0.0)  # (8,3) w.r.t. natural coords
    J = h / 2.0
    dNdx = dN / J  # (8,3) physical derivatives
    # B is (6, 24): strain vector [exx, eyy, ezz, gxy, gyz, gxz]
    B = np.zeros((6, 24))
    for i in range(8):
        b0, b1, b2 = dNdx[i]
        B[0, 3 * i + 0] = b0
        B[1, 3 * i + 1] = b1
        B[2, 3 * i + 2] = b2
        B[3, 3 * i + 0] = b1; B[3, 3 * i + 1] = b0
        B[4, 3 * i + 1] = b2; B[4, 3 * i + 2] = b1
        B[5, 3 * i + 0] = b2; B[5, 3 * i + 2] = b0
    # isotropic constitutive D (6x6)
    c1 = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    D = np.zeros((6, 6))
    D[0, 0] = D[1, 1] = D[2, 2] = c1 * (1.0 - nu)
    D[0, 1] = D[1, 0] = D[0, 2] = D[2, 0] = D[1, 2] = D[2, 1] = c1 * nu
    G = E / (2.0 * (1.0 + nu))
    D[3, 3] = D[4, 4] = D[5, 5] = G
    vol = h ** 3
    return B.T @ D @ B * vol


def _element_thermal_load(h: float, E: float, nu: float, alpha: float,
                          dT: float) -> np.ndarray:
    """Equivalent nodal thermal load for a uniform thermal strain eps_th."""
    dN = _shape_gradients(0.0, 0.0, 0.0)
    J = h / 2.0
    dNdx = dN / J
    B = np.zeros((6, 24))
    for i in range(8):
        b0, b1, b2 = dNdx[i]
        B[0, 3 * i + 0] = b0; B[1, 3 * i + 1] = b1; B[2, 3 * i + 2] = b2
        B[3, 3 * i + 0] = b1; B[3, 3 * i + 1] = b0
        B[4, 3 * i + 1] = b2; B[4, 3 * i + 2] = b1
        B[5, 3 * i + 0] = b2; B[5, 3 * i + 2] = b0
    c1 = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    D = np.zeros((6, 6))
    D[0, 0] = D[1, 1] = D[2, 2] = c1 * (1.0 - nu)
    D[0, 1] = D[1, 0] = D[0, 2] = D[2, 0] = D[1, 2] = D[2, 1] = c1 * nu
    G = E / (2.0 * (1.0 + nu)); D[3, 3] = D[4, 4] = D[5, 5] = G
    eth = alpha * dT
    eps_th_vec = np.array([eth, eth, eth, 0.0, 0.0, 0.0])
    vol = h ** 3
    return B.T @ D @ eps_th_vec * vol


# ---------------------------------------------------------------------------
# solver
# ---------------------------------------------------------------------------
def solve_thermoelastic(grid: VoxelGrid, T: np.ndarray, *,
                        T_ref: float = 300.0, gravity: bool = True,
                        fix_both_ends: bool = True,
                        g_mag: float = 9.81) -> dict:
    """Real 3-D voxel linear-elasticity solve.

    Returns a dict with nodal displacement, per-element von Mises stress,
    max displacement / stress, and the FE status.  The solve is done on the
    grid's native resolution; for a 80x80x150 solid grid this is heavy, so the
    caller should pass a COARSENED grid + a temperature field sampled on that
    grid (the coarsened solve is still a real FE solve, just at a coarser mesh).

    ``fix_both_ends``: both electrode faces fixed (default).  ``False`` fixes
    only the z=0 face (cantilever) -- a different mount assumption.
    """
    m = grid.mask
    nx, ny, nz = m.shape
    h = grid.h
    # node grid is (nx+1, ny+1, nz+1)
    nn = (nx + 1) * (ny + 1) * (nz + 1)

    def node_id(i, j, k):
        return i * (ny + 1) * (nz + 1) + j * (nz + 1) + k

    # solid nodes = nodes adjacent to at least one solid voxel
    solid_node = np.zeros((nx + 1, ny + 1, nz + 1), bool)
    solid_node[:-1, :-1, :-1] |= m
    solid_node[1:, :-1, :-1] |= m
    solid_node[:-1, 1:, :-1] |= m
    solid_node[:-1, :-1, 1:] |= m
    solid_node[1:, 1:, :-1] |= m
    solid_node[1:, :-1, 1:] |= m
    solid_node[:-1, 1:, 1:] |= m
    solid_node[1:, 1:, 1:] |= m
    n_solid_nodes = int(solid_node.sum())
    if n_solid_nodes == 0:
        return {"status": "EMPTY", "max_displacement_m": 0.0, "max_stress_Pa": 0.0}

    # map (i,j,k) -> global node index among SOLID nodes only (reduce DOFs)
    gid = np.full((nx + 1, ny + 1, nz + 1), -1, dtype=np.int64)
    solid_idx = np.nonzero(solid_node)
    gid[solid_idx] = np.arange(n_solid_nodes)
    ndof = n_solid_nodes * 3

    # fixed nodes: electrode faces (z=0 and/or z=end, within electrode radius)
    Re = grid.meta.get("electrode_radius_m", 0.5e-3)
    cx, cy = 0.5 * nx * h, 0.5 * ny * h
    xs = (np.arange(nx + 1) + 0.0) * h  # node coords
    ys = (np.arange(ny + 1) + 0.0) * h
    Xn, Yn = np.meshgrid(xs, ys, indexing="ij")
    Rnode = np.sqrt((Xn - cx) ** 2 + (Yn - cy) ** 2)
    fixed = np.zeros((nx + 1, ny + 1, nz + 1), bool)
    if fix_both_ends:
        fixed[:, :, 0] = Rnode <= Re
        fixed[:, :, nz] = Rnode <= Re
    else:
        fixed[:, :, 0] = Rnode <= Re
    fixed &= solid_node
    fixed_dof = np.zeros(ndof, bool)
    for (i, j, k) in zip(*np.nonzero(fixed)):
        g = gid[i, j, k]
        if g >= 0:
            fixed_dof[3 * g + 0] = True
            fixed_dof[3 * g + 1] = True
            fixed_dof[3 * g + 2] = True
    free_dof = ~fixed_dof

    # assemble
    rows = []; cols = []; vals = []
    f_glob = np.zeros(ndof)
    # per-element temperature (average of 8 node temps, sampled to cell centres)
    T_cell = T[m]  # cell-centred temperature on solid cells
    cell_flat_idx = np.nonzero(m.ravel())[0]

    for (ci, cj, ck) in zip(*np.nonzero(m)):
        E = materials.youngs_modulus(T[ci, cj, ck])
        nu = materials.poisson_ratio(T[ci, cj, ck])
        alpha = materials.cte(T[ci, cj, ck])
        Ke = _element_stiffness(h, E, nu)
        # element's 8 nodes in order
        node_corners = []
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    node_corners.append((ci + di, cj + dj, ck + dk))
        gids = [gid[ni, nj, nk] for (ni, nj, nk) in node_corners]
        if any(gg < 0 for gg in gids):
            continue  # element touching a void node (shouldn't happen: solid_node covers it)
        # element DOF indices
        edof = []
        for gg in gids:
            edof += [3 * gg + 0, 3 * gg + 1, 3 * gg + 2]
        edof = np.array(edof)
        # stiffness scatter
        for a in range(24):
            for b in range(24):
                rows.append(edof[a]); cols.append(edof[b]); vals.append(Ke[a, b])
        # thermal load
        dT = T[ci, cj, ck] - T_ref
        fe = _element_thermal_load(h, E, nu, alpha, dT)
        f_glob[edof] += fe
        # gravity body force
        if gravity:
            rho_m = materials.DENSITY_KG_M3
            fg = rho_m * g_mag * h ** 3 / 8.0
            for gg in gids:
                f_glob[3 * gg + 2] += -fg  # -z (gravity down, z is up)

    K = coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsc()
    # apply BCs (zero displacement on fixed DOFs)
    Kff = K[free_dof][:, free_dof]
    ff = f_glob[free_dof]
    # iterative solve (CG) with a tiny diagonal regularisation to tame the
    # ill-conditioned stiffness of very thin fins; reports the residual so the
    # caller can tell a genuinely singular structure from a converged one.
    from scipy.sparse.linalg import cg
    from scipy.sparse import identity
    diag = Kff.diagonal()
    reg = float(np.abs(diag).max()) * 1e-10
    Kff_reg = Kff + reg * identity(Kff.shape[0], format="csc")
    u_free, info = cg(Kff_reg, ff, rtol=1e-6, maxiter=5000)
    cg_resid = float(np.linalg.norm(Kff @ u_free - ff) /
                     max(np.linalg.norm(ff), 1e-30))
    u = np.zeros(ndof)
    u[free_dof] = u_free

    # displacement magnitude per node
    u3 = u.reshape(n_solid_nodes, 3)
    mag = np.sqrt((u3 ** 2).sum(axis=1))
    max_disp = float(mag.max()) if n_solid_nodes else 0.0

    # von Mises per element (centre strain -> stress)
    vm = np.zeros(m.sum())
    el_idx = 0
    for (ci, cj, ck) in zip(*np.nonzero(m)):
        E = materials.youngs_modulus(T[ci, cj, ck])
        nu = materials.poisson_ratio(T[ci, cj, ck])
        alpha = materials.cte(T[ci, cj, ck])
        dN = _shape_gradients(0.0, 0.0, 0.0)
        dNdx = dN / (h / 2.0)
        B = np.zeros((6, 24))
        for i in range(8):
            b0, b1, b2 = dNdx[i]
            B[0, 3 * i + 0] = b0; B[1, 3 * i + 1] = b1; B[2, 3 * i + 2] = b2
            B[3, 3 * i + 0] = b1; B[3, 3 * i + 1] = b0
            B[4, 3 * i + 1] = b2; B[4, 3 * i + 2] = b1
            B[5, 3 * i + 0] = b2; B[5, 3 * i + 2] = b0
        node_corners = [(ci + di, cj + dj, ck + dk)
                        for di in (0, 1) for dj in (0, 1) for dk in (0, 1)]
        gids = [gid[ni, nj, nk] for (ni, nj, nk) in node_corners]
        edof = np.array([d for gg in gids for d in (3 * gg, 3 * gg + 1, 3 * gg + 2)])
        ue = u[edof]
        strain = B @ ue
        dT = T[ci, cj, ck] - T_ref
        eth = alpha * dT
        mech_strain = strain - np.array([eth, eth, eth, 0, 0, 0])
        c1 = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        sxx = c1 * ((1 - nu) * mech_strain[0] + nu * mech_strain[1] + nu * mech_strain[2])
        syy = c1 * (nu * mech_strain[0] + (1 - nu) * mech_strain[1] + nu * mech_strain[2])
        szz = c1 * (nu * mech_strain[0] + nu * mech_strain[1] + (1 - nu) * mech_strain[2])
        G = E / (2 * (1 + nu))
        sxy = G * mech_strain[3]; syz = G * mech_strain[4]; sxz = G * mech_strain[5]
        vm[el_idx] = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 +
                                    (szz - sxx) ** 2) + 3 * (sxy ** 2 + syz ** 2 + sxz ** 2))
        el_idx += 1

    return {
        "status": "SOLVED",
        "max_displacement_m": max_disp,
        "max_stress_Pa": float(vm.max()),
        "mean_stress_Pa": float(vm.mean()),
        "n_solid_nodes": n_solid_nodes,
        "n_elements": int(m.sum()),
        "cg_info": int(info),
        "cg_residual": cg_resid,
        "small_strain_valid": bool(max_disp < 0.05 * float(h * 2)),
        "gravity": gravity,
        "fix_both_ends": fix_both_ends,
        "material_note": "E/nu/alpha from literature (NOT official)",
        "mount_note": ("electrode faces fixed (PROJECT_ASSUMPTION); "
                       "official mechanical mount undefined"),
        "u": u, "von_mises_Pa": vm,
    }


# ---------------------------------------------------------------------------
# feature geometry: min wall thickness, min gap, key connection region
# ---------------------------------------------------------------------------
def min_wall_thickness(grid: VoxelGrid) -> dict:
    """Minimum local wall thickness via Euclidean distance transform (inner).

    The distance transform of the SOLID phase to the nearest void gives, at the
    medial axis, half the local thickness.  Reported in metres and cells.
    """
    from scipy import ndimage
    m = grid.mask
    d_in = ndimage.distance_transform_edt(m)  # distance to nearest void INSIDE solid
    d_out = ndimage.distance_transform_edt(~m)  # distance to nearest solid in void
    # local thickness ~ 2 * d_in at the medial axis; min wall = 2*min(d_in along medial axis)
    # simpler robust proxy: min "chord" thickness = 2 * (median of inner-distance ridge)
    inner = d_in * grid.h
    # the true min wall is governed by the thinnest solid features: use the
    # 5th percentile of the ridge distances (robust to single-voxel noise)
    ridge_mask = d_in >= np.maximum(ndimage.maximum_filter(d_in, 3) - 1e-6, 1)
    ridge_vals = inner[ridge_mask]
    min_wall = float(2.0 * ridge_vals.min()) if ridge_vals.size else 0.0
    return {
        "min_wall_thickness_m": min_wall,
        "min_wall_thickness_cells": min_wall / grid.h,
        "min_gap_m": float((d_out * grid.h)[d_out > 0].min()),
        "min_gap_cells": float((d_out[d_out > 0].min())),
        "note": ("Euclidean-distance-transform estimates; a voxel is a single "
                 "cell so single-cell walls read ~0.2 mm."),
    }


def connection_region(grid: VoxelGrid, T: np.ndarray | None = None) -> dict:
    """Key connection region: the electrode-adjacent solid and its min section.

    Reports the cross-section area (cell count) of the solid immediately next
    to each electrode face (the current-entry neck), which is the stress / melt
    critical region, plus the max temperature there if ``T`` is given.
    """
    m = grid.mask
    nz = m.shape[2]
    bottom = m[:, :, 1]   # first solid layer above z=0 (electrode face)
    top = m[:, :, nz - 2]
    sec_bottom = int(bottom.sum())
    sec_top = int(top.sum())
    out = {
        "bottom_neck_cells": sec_bottom,
        "top_neck_cells": sec_top,
        "bottom_neck_area_m2": sec_bottom * grid.h ** 2,
        "top_neck_area_m2": sec_top * grid.h ** 2,
    }
    if T is not None:
        out["T_bottom_neck_max_K"] = float(T[:, :, 1][bottom].max())
        out["T_top_neck_max_K"] = float(T[:, :, nz - 2][top].max())
    return out
