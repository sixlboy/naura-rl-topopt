"""2D linear-elastic thermo-structural FEM (CST triangles, SIMP E-interpolation).

Solves  div(sigma) = 0  with  sigma = C : (eps - eps_th),
eps_th = alpha * (T - T_ref) * I  (isotropic thermal expansion).

Discretisation: each structured-grid quadrilateral is split into two constant-
strain triangles (CST).  Plane stress OR plane strain is selected explicitly.
Nodal displacement BCs come from ``geom.clamp``; a concrete clamped set is
required (rigid-body modes must be removed) or the solver reports failure.

All quantities SI: E in Pa, alpha in 1/K, T in K, stress in Pa, disp in m.
NOT validated against an official COMSOL model — thermal-structural results
carry ``data_validity=DEMO`` until high-fidelity verification is done.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..config import GeometryConfig, PhysicsConfig
from ..geometry.demo_2d import DemoGeometry


@dataclass
class StructuralSolution:
    u: np.ndarray                 # (2N,) nodal displacement [m]
    stress_vm: np.ndarray         # (n_elem,) von Mises per element [Pa]
    stress_xx: np.ndarray
    stress_yy: np.ndarray
    stress_xy: np.ndarray
    max_stress: float             # Pa
    max_displacement: float       # m
    equilibrium_residual: float   # ||K u - f|| / ||f||
    converged: bool
    plane: str
    n_elem: int

    def summary(self) -> dict[str, float | str | bool | int]:
        return {
            "max_von_mises_Pa": self.max_stress,
            "max_displacement_m": self.max_displacement,
            "equilibrium_residual": self.equilibrium_residual,
            "converged": self.converged, "plane": self.plane,
            "n_elem": self.n_elem,
        }


class ThermoElasticSolver:
    """Reusable 2D thermo-elastic FEM bound to a geometry + physics config."""

    def __init__(self, geom: DemoGeometry, cfg: PhysicsConfig,
                 plane: str | None = None, clamp_mask: np.ndarray | None = None,
                 ux_mask: np.ndarray | None = None,
                 uy_mask: np.ndarray | None = None):
        self.geom = geom
        self.cfg = cfg
        self.plane = (plane or cfg.structural_plane).lower()
        if self.plane not in ("stress", "strain"):
            raise ValueError("structural_plane must be 'stress' or 'strain'")
        self.n = geom.n_nodes
        self.ndof = 2 * self.n
        self._build_mesh()
        # Direction-resolved displacement BCs.  If ux_mask/uy_mask are given,
        # they take precedence (needed for minimal rigid-mode-only benchmarks);
        # otherwise clamp_mask fixes both DOFs at each clamped node.
        if ux_mask is not None or uy_mask is not None:
            self.fixed_dof = np.zeros(self.ndof, dtype=bool)
            if ux_mask is not None:
                self.fixed_dof[0::2] = np.asarray(ux_mask, dtype=bool).ravel()
            if uy_mask is not None:
                self.fixed_dof[1::2] = np.asarray(uy_mask, dtype=bool).ravel()
        else:
            cm = (geom.clamp.copy() if clamp_mask is None
                  else np.asarray(clamp_mask, dtype=bool).ravel())
            self.clamp_mask = cm
            self.fixed_dof = np.zeros(self.ndof, dtype=bool)
            fn = np.flatnonzero(cm)
            self.fixed_dof[2 * fn] = True
            self.fixed_dof[2 * fn + 1] = True

    def _build_mesh(self) -> None:
        g = self.geom
        idx = np.arange(self.n).reshape(g.ny, g.nx)
        tris: list[tuple[int, int, int]] = []
        for iy in range(g.ny - 1):
            for ix in range(g.nx - 1):
                n00, n01 = idx[iy, ix], idx[iy, ix + 1]
                n10, n11 = idx[iy + 1, ix], idx[iy + 1, ix + 1]
                tris.append((n00, n01, n11))
                tris.append((n00, n11, n10))
        self.tris = np.asarray(tris, dtype=int)       # (ne, 3)
        self.ne = len(tris)
        # element node coordinates
        tri = self.tris
        xe = g.xs[tri % g.nx].astype(float)           # (ne, 3)
        ye = g.ys[tri // g.nx].astype(float)
        # CST shape-function gradients: b_i = y_j - y_k, c_i = x_k - x_j
        b = np.empty_like(xe); c = np.empty_like(xe)
        b[:, 0] = ye[:, 1] - ye[:, 2]; c[:, 0] = xe[:, 2] - xe[:, 1]
        b[:, 1] = ye[:, 2] - ye[:, 0]; c[:, 1] = xe[:, 0] - xe[:, 2]
        b[:, 2] = ye[:, 0] - ye[:, 1]; c[:, 2] = xe[:, 1] - xe[:, 0]
        twoA = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
        self.area = 0.5 * np.abs(twoA)
        if np.any(self.area <= 0):
            raise RuntimeError("Degenerate CST element (zero area). "
                               "Fix: check geometry grid spacing.")
        sign = np.sign(twoA)
        b = b * sign[:, None]; c = c * sign[:, None]   # ensure CCW
        # B matrix (ne, 3, 6): rows [eps_xx, eps_yy, gamma_xy]
        B = np.zeros((self.ne, 3, 6), dtype=float)
        denom = 2.0 * self.area
        for a in range(3):
            B[:, 0, 2 * a] = b[:, a] / denom
            B[:, 1, 2 * a + 1] = c[:, a] / denom
            B[:, 2, 2 * a] = c[:, a] / denom
            B[:, 2, 2 * a + 1] = b[:, a] / denom
        self.B = B
        self.thickness = g.cfg.thickness
        # global DOF indices per element (ne, 6)
        self.edof = np.empty((self.ne, 6), dtype=int)
        for a in range(3):
            self.edof[:, 2 * a] = 2 * tri[:, a]
            self.edof[:, 2 * a + 1] = 2 * tri[:, a] + 1

    def _constitutive(self, E: np.ndarray) -> np.ndarray:
        """Plane stress/strain constitutive matrix C (ne, 3, 3)."""
        nu = self.cfg.poisson
        ne = E.size
        C = np.zeros((ne, 3, 3), dtype=float)
        if self.plane == "stress":
            f = E / (1.0 - nu ** 2)
            C[:, 0, 0] = f; C[:, 1, 1] = f
            C[:, 0, 1] = C[:, 1, 0] = nu * f
            C[:, 2, 2] = f * (1.0 - nu) / 2.0
        else:  # strain
            f = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
            C[:, 0, 0] = C[:, 1, 1] = f * (1.0 - nu)
            C[:, 0, 1] = C[:, 1, 0] = f * nu
            C[:, 2, 2] = f * (1.0 - 2.0 * nu) / 2.0
        return C

    def modulus(self, rho: np.ndarray, p_e: float) -> np.ndarray:
        """SIMP interpolation of Young's modulus at element centroids."""
        rho = np.clip(np.asarray(rho, dtype=float).ravel(), 0.0, 1.0)
        rho_e = rho[self.tris].mean(axis=1)
        return (self.cfg.E_void
                + (self.cfg.E_solid - self.cfg.E_void) * rho_e ** p_e)

    def solve(self, rho: np.ndarray, T: np.ndarray, p_e: float = 3.0,
              T_ref: float | None = None) -> StructuralSolution:
        """Solve thermo-elastic equilibrium.

        rho : (N,) nodal density field (physical/post-projection)
        T   : (N,) nodal temperature field [K]
        p_e : SIMP penalty for Young's modulus
        T_ref : reference temperature (default cfg.T_ref)
        """
        rho = np.asarray(rho, dtype=float).ravel()
        T = np.asarray(T, dtype=float).ravel()
        if rho.size != self.n or T.size != self.n:
            raise ValueError(f"rho/T must be length {self.n}")
        T0 = float(self.cfg.T_ref if T_ref is None else T_ref)
        E = self.modulus(rho, p_e)
        C = self._constitutive(E)
        # element stiffness Ke = A*t*B^T C B
        CB = C @ self.B                                   # (ne,3,6)
        Ke = np.einsum("eij,ejk->eik", self.B.transpose(0, 2, 1), CB)
        Ke *= (self.area * self.thickness)[:, None, None]
        rows = np.repeat(self.edof, 6, axis=1).ravel()
        cols = np.tile(self.edof, (1, 6)).ravel()
        K = sp.coo_matrix((Ke.ravel(), (rows, cols)),
                          shape=(self.ndof, self.ndof)).tocsr()
        # thermal strain eps_th = alpha*(T_e - T_ref)*[1,1,0]
        Te = T[self.tris].mean(axis=1)
        eth = self.cfg.alpha * (Te - T0)
        eth_vec = np.zeros((self.ne, 3)); eth_vec[:, 0] = eth; eth_vec[:, 1] = eth
        # equivalent nodal thermal load f = A*t*B^T C eth
        Ceth = np.einsum("eij,ej->ei", C, eth_vec)         # (ne,3)
        fth = np.einsum("eji,ej->ei", self.B, Ceth) * (self.area * self.thickness)[:, None]
        f = np.zeros(self.ndof)
        np.add.at(f, self.edof.ravel(), fth.ravel())
        # displacement BC from precomputed fixed DOF mask
        fixed_dof = self.fixed_dof
        free = ~fixed_dof
        if not free.any():
            raise RuntimeError("All DOFs clamped; no free node to solve.")
        n_fixed_dof = int(fixed_dof.sum())
        if n_fixed_dof < 3:
            raise RuntimeError(
                f"Rigid-body modes not restrained: only {n_fixed_dof} fixed DOF(s). "
                "Fix: set geometry.clamp_window to cover >=2 nodes (or supply "
                "ux_mask/uy_mask removing all 3 rigid modes).")
        u = np.zeros(self.ndof)
        try:
            u[free] = spla.spsolve(K[free][:, free], f[free])
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Structural solve failed ({type(exc).__name__}: {exc}). "
                "Fix: check clamp BC removes rigid modes; E_void>0.") from exc
        if not np.all(np.isfinite(u)):
            raise RuntimeError("Structural solve produced non-finite displacement.")
        # stresses sigma = C (B u - eth)
        ue = u[self.edof]
        eps = np.einsum("eij,ej->ei", self.B, ue) - eth_vec
        sig = np.einsum("eij,ej->ei", C, eps)              # (ne,3)
        sxx, syy, sxy = sig[:, 0], sig[:, 1], sig[:, 2]
        if self.plane == "stress":
            vm = np.sqrt(sxx ** 2 - sxx * syy + syy ** 2 + 3.0 * sxy ** 2)
        else:
            nu = self.cfg.poisson
            szz = nu * (sxx + syy)
            vm = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2
                                 + (szz - sxx) ** 2) + 3.0 * sxy ** 2)
        vm = np.maximum(vm, 0.0)
        udisp = u.reshape(self.n, 2)
        mag = np.sqrt(np.sum(udisp ** 2, axis=1))
        # Equilibrium residual is measured ONLY on free DOFs; fixed DOFs carry
        # reaction forces so their (K u - f) entries are legitimately nonzero.
        R = K @ u - f
        resid = float(np.linalg.norm(R[free]) / max(np.linalg.norm(f[free]), 1e-30))
        converged = bool(np.all(np.isfinite(vm)) and np.isfinite(resid)
                         and resid < 1e-6)
        return StructuralSolution(
            u=u, stress_vm=vm, stress_xx=sxx, stress_yy=syy, stress_xy=sxy,
            max_stress=float(vm.max()), max_displacement=float(mag.max()),
            equilibrium_residual=resid, converged=converged,
            plane=self.plane, n_elem=self.ne)


def solver_from_geometry(geom: DemoGeometry, cfg: PhysicsConfig,
                         plane: str | None = None,
                         clamp_mask: np.ndarray | None = None) -> ThermoElasticSolver:
    return ThermoElasticSolver(geom, cfg, plane=plane, clamp_mask=clamp_mask)
