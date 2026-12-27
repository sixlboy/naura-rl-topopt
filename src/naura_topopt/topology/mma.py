"""Method of Moving Asymptotes (MMA) — conservative separable convex approximation.

Self-contained CCSA implementation following Svanberg's MMA idea: build a
convex separable approximation matching (f, grad f), then solve its dual by
bisection on the single inequality constraint.  NOT SLSQP / NOT L-BFGS / NOT OC.

Reference: K. Svanberg, "A class of globally convergent optimization methods
based on conservative convex separable approximations", SIAM J. Optim., 2002.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MMAState:
    low: np.ndarray
    up: np.ndarray
    x_prev: np.ndarray | None = None
    iter: int = 0


class MMA:
    """Minimise f0(x) subject to f1(x) <= 0, xmin <= x <= xmax.

    Gradients ``df0`` and ``df1`` must be analytic (adjoint where applicable).

    Algorithm identity (audited in ``topology/mma_verification.py``)
    ---------------------------------------------------------------
    This is a **CCSA-family one-sided variant**, NOT textbook two-sided MMA:

    * the subproblem keeps only the upper rational term ``p/(U-x)`` plus a
      linear ``c*x`` term — there is NO lower-asymptote ``q/(x-L)`` term;
    * ``L``/``U`` use a FIXED band ``asymptote * (xmax-xmin)`` rather than
      adapting from ``x_k - x_{k-1}``;
    * the move fraction is fixed.

    It is still a consistent first-order separable-convex approximation: the
    subproblem value and slope match (f, df) at the expansion point, and the
    single-constraint dual is solved by bisection.  Do NOT describe it as
    "standard MMA" in reports; use the ``variant`` label below.
    """

    variant = ("CCSA one-sided, fixed-asymptote, fixed-move variant of "
               "Svanberg MMA (NOT standard two-sided MMA)")

    def __init__(self, xmin: np.ndarray, xmax: np.ndarray,
                 move: float = 0.2, asymptote: float = 0.6):
        self.xmin = np.asarray(xmin, dtype=float)
        self.xmax = np.asarray(xmax, dtype=float)
        self.move = float(move)
        self.asymptote = float(asymptote)
        self.state: MMAState | None = None

    def _asymptotes(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        span = self.xmax - self.xmin
        band = self.asymptote * span + 1e-9
        up = np.maximum(x + band, self.xmax + 0.1 * span)
        low = np.minimum(x - band, self.xmin - 0.1 * span)
        return low, up

    @staticmethod
    def _coeffs(f: float, df: np.ndarray, U: np.ndarray,
                x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        c = np.minimum(0.0, df)            # convexity: c <= df  =>  p >= 0
        p = (U - x) ** 2 * (df - c)
        r = float(f - np.sum(p / (U - x) + c * x))
        return p, c, r

    def step(self, x: np.ndarray, f0: float, df0: np.ndarray,
             f1: float, df1: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        df0 = np.asarray(df0, dtype=float)
        df1 = np.asarray(df1, dtype=float)
        low, up = self._asymptotes(x)

        xmin_e = np.maximum(self.xmin, x - self.move * (self.xmax - self.xmin))
        xmax_e = np.minimum(self.xmax, x + self.move * (self.xmax - self.xmin))

        p0, c0, r0 = self._coeffs(f0, df0, up, x)
        p1, c1, r1 = self._coeffs(f1, df1, up, x)

        def solve_x(lam: float) -> np.ndarray:
            P = p0 + lam * p1
            C = c0 + lam * c1
            xi = np.empty_like(x)
            zero = P <= 1e-300
            neg = (~zero) & (C < -1e-300)
            pos = (~zero) & (C >= -1e-300)
            xi[zero] = np.where(C[zero] < 0, xmax_e[zero], xmin_e[zero])
            xi[neg] = up[neg] - np.sqrt(-P[neg] / C[neg])
            xi[pos] = xmin_e[pos]
            return np.clip(xi, xmin_e, xmax_e)

        def h_of_lam(lam: float) -> float:
            xi = solve_x(lam)
            return float(r1 + np.sum(p1 / (up - xi) + c1 * xi))

        lam = 0.0
        if h_of_lam(0.0) > 0.0:
            hi = 1.0
            for _ in range(80):
                if h_of_lam(hi) <= 0.0:
                    break
                hi *= 2.0
            lo = 0.0
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                if h_of_lam(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            lam = 0.5 * (lo + hi)

        self.state = MMAState(low=low, up=up, x_prev=x.copy(),
                              iter=(self.state.iter + 1) if self.state else 1)
        return solve_x(lam)
