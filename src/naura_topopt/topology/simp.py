"""SIMP interpolation helpers, density filter and Heaviside projection."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..geometry.demo_2d import DemoGeometry


class DensityFilter:
    """Convolution (PDE-free) density filter: rho_f = W @ rho.

    W is row-normalised with a compactly supported conical kernel of radius r
    (in grid cells).  The gradient flows back as W.T @ grad — implemented in
    :meth:`chain` so the chain rule is explicit and testable.
    """

    def __init__(self, geom: DemoGeometry, radius: float):
        self.geom = geom
        self.radius = float(radius)
        n = geom.n_nodes
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        idx = np.arange(n).reshape(geom.ny, geom.nx)
        r = max(self.radius, 1e-6)
        for iy in range(geom.ny):
            for ix in range(geom.nx):
                i = idx[iy, ix]
                j0 = max(0, int(np.floor(ix - r)))
                j1 = min(geom.nx - 1, int(np.ceil(ix + r)))
                k0 = max(0, int(np.floor(iy - r)))
                k1 = min(geom.ny - 1, int(np.ceil(iy + r)))
                for ky in range(k0, k1 + 1):
                    for kx in range(j0, j1 + 1):
                        d = np.hypot(kx - ix, ky - iy)
                        if d <= r:
                            w = max(0.0, r - d)
                            rows.append(i); cols.append(idx[ky, kx]); vals.append(w)
        W = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        s = np.asarray(W.sum(axis=1)).ravel()
        s[s == 0] = 1.0
        self.W = sp.diags(1.0 / s) @ W

    def apply(self, rho: np.ndarray) -> np.ndarray:
        return np.asarray(self.W @ np.asarray(rho, dtype=float)).ravel()

    def chain(self, grad_filtered: np.ndarray) -> np.ndarray:
        return np.asarray(self.W.T @ np.asarray(grad_filtered, dtype=float)).ravel()


def heaviside(rho: np.ndarray, beta: float, eta: float) -> np.ndarray:
    """Smooth Heaviside projection mapping [0,1] -> [0,1]."""
    b = max(float(beta), 1e-6)
    num = np.tanh(b * eta) + np.tanh(b * (rho - eta))
    den = np.tanh(b * eta) + np.tanh(b * (1.0 - eta))
    return num / den


def heaviside_grad(rho: np.ndarray, beta: float, eta: float) -> np.ndarray:
    b = max(float(beta), 1e-6)
    den = np.tanh(b * eta) + np.tanh(b * (1.0 - eta))
    return b * (1.0 - np.tanh(b * (rho - eta)) ** 2) / den


def simp_k(rho: np.ndarray, k_void: float, k_solid: float, p: float) -> np.ndarray:
    return k_void + (k_solid - k_void) * np.clip(rho, 0.0, 1.0) ** p
