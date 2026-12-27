"""Low-dimensional RBF / B-spline material-field parameterisation.

SAC controls ``n_basis`` (16-32) continuous parameters ``z``; the full density
field is ``rho = projection(b + sum_i z_i phi_i(x))``.  A volume-projection
bisection adjusts ``b`` so the design region hits the target volume fraction,
making every candidate feasible by construction before hard masks are applied.
"""
from __future__ import annotations

import numpy as np

from ..geometry.demo_2d import DemoGeometry


class RBFField:
    def __init__(self, geom: DemoGeometry, n_basis: int = 24,
                 kind: str = "gaussian_rbf", sharpness: float = 4.0):
        self.geom = geom
        self.n_basis = int(n_basis)
        self.kind = kind
        self.sharpness = sharpness
        X, Y = geom.meshgrid()
        # centres uniformly spread over the design window (fractions of domain)
        x0, x1, y0, y1 = geom.cfg.design_window
        side = int(np.ceil(np.sqrt(self.n_basis)))
        cxs = np.linspace(x0, x1, side)
        cys = np.linspace(y0, y1, side)
        centers = [(cx, cy) for cy in cys for cx in cxs][:self.n_basis]
        fx = ((X - geom.xs[0]) / (geom.xs[-1] - geom.xs[0])).ravel()
        fy = ((Y - geom.ys[0]) / (geom.ys[-1] - geom.ys[0])).ravel()
        self.phi = np.zeros((self.n_basis, geom.n_nodes))
        sigma = max(0.55 / side, 0.06)
        for i, (cx, cy) in enumerate(centers):
            d2 = (fx - cx) ** 2 + (fy - cy) ** 2
            if kind == "bspline":
                r = np.sqrt(d2) / (2 * sigma)
                self.phi[i] = np.clip(1 - r, 0, 1) ** 2
            else:
                self.phi[i] = np.exp(-d2 / (2 * sigma ** 2))
        self.phi = self.phi.reshape(self.n_basis, -1)

    def signal(self, z: np.ndarray) -> np.ndarray:
        return self.phi.T @ np.asarray(z, dtype=float)

    def field(self, z: np.ndarray, target_volume: float = 0.5,
              n_bisect: int = 30) -> np.ndarray:
        """Map design parameters to a full nodal density field [0,1]."""
        sig = self.signal(z)
        free = self.geom.free_design_idx

        def density(b: float) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-np.clip(
                self.sharpness * (sig + b), -50, 50)))

        lo, hi = -10.0, 10.0
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            v = float(density(mid)[free].mean())
            if v < target_volume:
                lo = mid
            else:
                hi = mid
        rho = density(0.5 * (lo + hi))
        rho = np.clip(rho, 0.0, 1.0)
        rho[self.geom.fixed_solid] = 1.0
        rho[self.geom.fixed_void] = 0.0
        return rho
