"""Lightweight CMA-ES baseline for the fairness comparison (task 8.5).

Re-implements the core CMA-ES loop (covariance-matrix adaptation) in pure NumPy
so the comparison needs no external dependency and runs in the same action
space as the SAC agent.  The fitness is the *same* physical-evaluation budget
used by SAC and local search: the cold electric screen plus the official 100 V
re-check where available.

This is a baseline, not a claimed optimal solver: it optimises over the same
v9 multi-scale action vector (thicken/widen/open parameters) that the SAC agent
uses, so the comparison is on identical action authority.
"""
from __future__ import annotations

import numpy as np


class CMAES:
    """Minimal (mu/mu_w, lambda)-CMA-ES on a box [-1, 1]^d."""

    def __init__(self, dim, popsize=None, seed=0, sigma=0.3, bounds=(-1.0, 1.0)):
        self.dim = int(dim)
        self.rng = np.random.default_rng(seed)
        self.lam = popsize or (4 + int(3 * np.log(self.dim)))
        self.mu = self.lam // 2
        self.weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights /= self.weights.sum()
        self.mueff = 1.0 / (self.weights ** 2).sum()
        self.sigma = sigma
        self.mean = np.zeros(self.dim)
        self.C = np.eye(self.dim)
        self.pc = np.zeros(self.dim)
        self.ps = np.zeros(self.dim)
        self.cc = 4.0 / (self.dim + 4.0)
        self.cs = (self.mueff + 2.0) / (self.dim + self.mueff + 5.0)
        self.c1 = 2.0 / ((self.dim + 1.3) ** 2 + self.mueff)
        self.cmu = min(1.0 - self.c1, 2.0 * (self.mueff - 2.0 + 1.0 / self.mueff)
                       / ((self.dim + 2.0) ** 2 + self.mueff))
        self.damps = 1.0 + 2.0 * max(0.0, np.sqrt((self.mueff - 1.0) / (self.dim + 1.0)) - 1.0) + self.cs
        self.bounds = bounds
        self.chiN = np.sqrt(self.dim) * (1.0 - 1.0 / (4.0 * self.dim) + 1.0 / (21.0 * self.dim ** 2))
        self.evals = 0

    def ask(self):
        z = self.rng.standard_normal((self.lam, self.dim))
        # eigen decomposition of C
        w, B = np.linalg.eigh(self.C)
        D = np.sqrt(np.maximum(w, 1e-300))
        y = (B @ (D[:, None] * z.T)).T
        x = self.mean + self.sigma * y
        x = np.clip(x, *self.bounds)
        return x, y, z

    def tell(self, y, z, fitness):
        order = np.argsort(fitness)   # ascending (minimise)
        y_sel = y[order[:self.mu]]
        z_sel = z[order[:self.mu]]
        yw = np.sum(self.weights[:, None] * y_sel, axis=0)
        mean_old = self.mean
        self.mean = mean_old + self.sigma * yw
        # step-size adaptation
        w, B = np.linalg.eigh(self.C)
        D = np.sqrt(np.maximum(w, 1e-300))
        inv_sqrt_C = (B @ (1.0 / D[:, None] * B.T))
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * (inv_sqrt_C @ yw)
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1.0))
        self.pc = (1 - self.cc) * self.pc + np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        # covariance update
        Cmu = np.zeros_like(self.C)
        for i in range(self.mu):
            Cmu += self.weights[i] * np.outer(y_sel[i], y_sel[i])
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * np.outer(self.pc, self.pc)
                  + self.cmu * Cmu)
        # enforce symmetry / positive diagonal
        self.C = 0.5 * (self.C + self.C.T)
        self.evals += self.lam


def cmaes_search(dim, fitness_fn, *, seed=0, sigma=0.3, max_generations=30,
                 popsize=None) -> dict:
    """Run CMA-ES minimising ``fitness_fn(x) -> float``.

    Returns the best solution found and the convergence trace.  ``fitness_fn``
    is the *same* physical-evaluation oracle the SAC/local-search comparison
    uses, so the budget is comparable per call.
    """
    es = CMAES(dim, popsize=popsize, seed=seed, sigma=sigma)
    best_x = None
    best_f = np.inf
    trace = []
    for g in range(max_generations):
        x, y, z = es.ask()
        f = np.array([fitness_fn(xi) for xi in x])
        es.tell(y, z, f)
        i = int(np.argmin(f))
        if f[i] < best_f:
            best_f = float(f[i])
            best_x = x[i].copy()
        trace.append({"generation": g, "best_f": best_f,
                      "mean_f": float(f.mean()), "sigma": float(es.sigma)})
    return {"best_x": best_x, "best_f": best_f, "trace": trace,
            "n_evals": es.evals, "dim": dim}


def _main():
    # smoke test on a simple quadratic
    def f(x):
        return float(np.sum((x - 0.3) ** 2))
    res = cmaes_search(5, f, seed=0, max_generations=20)
    print("best_f", res["best_f"], "best_x", np.round(res["best_x"], 3),
          "evals", res["n_evals"])


if __name__ == "__main__":
    _main()
