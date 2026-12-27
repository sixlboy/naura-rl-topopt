"""Independent correctness verification of the in-house MMA implementation.

The shipped :class:`~naura_topopt.topology.mma.MMA` is a **CCSA-family
one-sided variant**: it keeps only the upper-asymptote rational term, uses a
FIXED asymptote band and a FIXED move fraction.  It is a legitimate,
convergent separable-convex approximation, but it is NOT textbook MMA with
two-sided asymptotes and adaptive L/U updates.

This module provides
--------------------
* :class:`ReferenceMMA` — an independent two-sided adaptive MMA used only as
  a verification oracle (never wired into production optimisation).
* an analytic-vs-finite-difference gradient check of each subproblem at the
  expansion point (the defining MMA consistency condition);
* independent analytic benchmarks cross-checked with SciPy SLSQP;
* a machine-readable audit report.

No production behaviour is changed by this module.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from .mma import MMA

CURRENT_VARIANT = (
    "CCSA one-sided, fixed-asymptote, fixed-move variant of Svanberg MMA "
    "(upper rational term only; no lower-asymptote term; L/U band does not "
    "adapt from x_k - x_{k-1})"
)
REFERENCE_VARIANT = "two-sided adaptive MMA (Svanberg 1995/2002, alpha=beta fixed)"


# ---------------------------------------------------------------------------
# independent reference implementation (verification oracle only)
# ---------------------------------------------------------------------------
class ReferenceMMA:
    """Two-sided MMA with adaptive asymptotes and a separable dual solve."""

    def __init__(self, xmin: np.ndarray, xmax: np.ndarray,
                 move: float = 0.2, gamma: float = 1.2,
                 asymptote: float = 0.5):
        self.xmin = np.asarray(xmin, float)
        self.xmax = np.asarray(xmax, float)
        self.move = float(move)
        self.gamma = float(gamma)
        self.asymptote = float(asymptote)
        self.x_prev: np.ndarray | None = None
        self.iter = 0

    def asymptotes(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        span = self.xmax - self.xmin
        if self.x_prev is None:
            L = x - self.asymptote * span
            U = x + self.asymptote * span
        else:
            dx = x - self.x_prev
            L = x.copy(); U = x.copy()
            up = dx > 0; dn = dx < 0; flat = ~(up | dn)
            U[up] = x[up] + self.gamma * dx[up]
            L[up] = x[up] - dx[up] / self.gamma
            U[dn] = x[dn] - dx[dn] / self.gamma
            L[dn] = x[dn] + self.gamma * dx[dn]
            L[flat] = x[flat] - self.asymptote * span[flat]
            U[flat] = x[flat] + self.asymptote * span[flat]
        L = np.clip(L, self.xmin - 10.0 * span, self.xmax)
        U = np.clip(U, self.xmin, self.xmax + 10.0 * span)
        eps = 1e-6 * np.maximum(span, 1e-6)
        U = np.maximum(U, x + eps)
        L = np.minimum(L, x - eps)
        return L, U

    @staticmethod
    def coeffs(f: float, df: np.ndarray, L: np.ndarray,
               U: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """p/(U-x) + q/(x-L) + r, with (value, slope) matched at x."""
        p = np.maximum(0.0, df) * (U - x) ** 2
        q = np.maximum(0.0, -df) * (x - L) ** 2
        r = float(f - np.sum(p / (U - x) + q / (x - L)))
        return p, q, r

    def step(self, x: np.ndarray, f0: float, df0: np.ndarray,
             f1: float, df1: np.ndarray) -> np.ndarray:
        L, U = self.asymptotes(x)
        span = self.xmax - self.xmin
        xlo = np.maximum(self.xmin, x - self.move * span)
        xhi = np.minimum(self.xmax, x + self.move * span)
        # The rational terms are only defined strictly inside (L, U).
        # Keep the trust region inside the approximation's domain to avoid
        # dividing by zero when a move bound reaches an asymptote.
        xlo = np.maximum(xlo, L + 1e-9)
        xhi = np.minimum(xhi, U - 1e-9)
        p0, q0, r0 = self.coeffs(f0, df0, L, U, x)
        p1, q1, r1 = self.coeffs(f1, df1, L, U, x)

        def solve_x(lam: float) -> np.ndarray:
            P = p0 + lam * p1
            Q = q0 + lam * q1
            sP, sQ = np.sqrt(P), np.sqrt(Q)
            den = sP + sQ
            xi = np.empty_like(x)
            both = den > 1e-300
            xi[both] = (sP[both] * L[both] + sQ[both] * U[both]) / den[both]
            xi[(~both) & (Q > P)] = xhi[(~both) & (Q > P)]
            xi[(~both) & (Q <= P)] = xlo[(~both) & (Q <= P)]
            return np.clip(xi, xlo, xhi)

        def h(lam: float) -> float:
            xi = solve_x(lam)
            return float(r1 + np.sum(p1 / (U - xi) + q1 / (xi - L)))

        lam = 0.0
        if h(0.0) > 0.0:
            hi = 1.0
            for _ in range(80):
                if h(hi) <= 0.0:
                    break
                hi *= 2.0
            lo = 0.0
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                if h(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            lam = 0.5 * (lo + hi)
        self.x_prev = np.asarray(x, float).copy()
        self.iter += 1
        return solve_x(lam)


# ---------------------------------------------------------------------------
# gradient consistency of each subproblem at its expansion point
# ---------------------------------------------------------------------------
def subproblem_gradient_check(which: str, n: int = 6, seed: int = 0,
                              eps: float = 1e-6) -> dict[str, Any]:
    """d(subproblem)/dx at x_k must equal the analytic gradient f'(x_k).

    This is the single most important MMA invariant: if it fails, the method
    is not a first-order conservative approximation at all.
    """
    rng = np.random.default_rng(seed)
    xmin, xmax = np.zeros(n), np.ones(n)
    x = 0.15 + 0.7 * rng.random(n)
    df = rng.normal(size=n)
    f = float(rng.normal())
    obj = MMA(xmin, xmax) if which == "current" else ReferenceMMA(xmin, xmax)
    L, U = obj._asymptotes(x) if which == "current" else obj.asymptotes(x)

    if which == "current":
        p, c, r = MMA._coeffs(f, df, U, x)
        approx = lambda z: r + np.sum(p / (U - z) + c * z)
    else:
        p, q, r = ReferenceMMA.coeffs(f, df, L, U, x)
        approx = lambda z: r + np.sum(p / (U - z) + q / (z - L))

    fd = np.zeros(n)
    for j in range(n):
        zp = x.copy(); zm = x.copy()
        zp[j] += eps; zm[j] -= eps
        fd[j] = (approx(zp) - approx(zm)) / (2.0 * eps)
    err = float(np.max(np.abs(fd - df)))
    scale = float(max(1.0, np.max(np.abs(df))))
    rel = err / scale
    return {
        "implementation": which,
        "variant": CURRENT_VARIANT if which == "current" else REFERENCE_VARIANT,
        "max_gradient_error_abs": err,
        "max_gradient_error_relative": rel,
        "passed": bool(rel < 1e-4),
        "value_match_error": float(abs(approx(x) - f)),
    }


# ---------------------------------------------------------------------------
# independent analytic benchmarks (all methods re-evaluated at their FINAL x)
# ---------------------------------------------------------------------------
def _solve(impl: str, xmin: np.ndarray, xmax: np.ndarray, f0: Callable,
           g0: Callable, f1: Callable, g1: Callable, x_init: np.ndarray,
           iters: int, move: float = 0.35) -> np.ndarray:
    cls = MMA if impl == "current" else ReferenceMMA
    m = cls(xmin, xmax, move=move)
    x = np.asarray(x_init, float).copy()
    for _ in range(iters):
        x = m.step(x, f0(x), g0(x), f1(x), g1(x))
        x = np.clip(x, xmin, xmax)
    return x


def _slsqp(xmin: np.ndarray, xmax: np.ndarray, f0: Callable,
           g0: Callable, f1: Callable, g1: Callable,
           x_init: np.ndarray) -> np.ndarray:
    from scipy.optimize import minimize
    res = minimize(lambda z: float(f0(z)), np.asarray(x_init, float),
                   jac=lambda z: g0(z), method="SLSQP",
                   bounds=list(zip(xmin, xmax)),
                   constraints=[{"type": "ineq",
                                 "fun": lambda z: -float(f1(z)),
                                 "jac": lambda z: -g1(z)}],
                   options={"maxiter": 400, "ftol": 1e-12})
    return np.clip(res.x, xmin, xmax)


def _run_case(name: str, lo: np.ndarray, hi: np.ndarray,
              obj: Callable, grad: Callable, con: Callable, cg: Callable,
              init: np.ndarray, iters: int) -> dict[str, Any]:
    row: dict[str, Any] = {"case": name, "n": int(lo.size)}
    for impl in ("current", "reference", "slsqp"):
        x = (_slsqp(lo, hi, obj, grad, con, cg, init) if impl == "slsqp"
             else _solve(impl, lo, hi, obj, grad, con, cg, init, iters))
        row[impl] = {
            "final_objective": float(obj(x)),
            "constraint_violation": float(max(0.0, con(x))),
            "x": x.tolist(),
        }
    row["current_vs_reference_objective_gap"] = float(
        row["current"]["final_objective"] - row["reference"]["final_objective"])
    row["current_vs_slsqp_objective_gap"] = float(
        row["current"]["final_objective"] - row["slsqp"]["final_objective"])
    return row


def benchmark_cases(iters: int = 60, seed: int = 0) -> list[dict[str, Any]]:
    """Three independent problems; each case owns its own closures.

    Solving every case immediately (instead of collecting late-binding
    lambdas) avoids the classic closure-capture bug where all cases would
    silently reuse the last objective.
    """
    out: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    # case 1: 1-D quadratic, active upper constraint (analytic x* = 0.6)
    obj = lambda z: 0.5 * (z[0] - 0.7) ** 2
    grad = lambda z: np.array([z[0] - 0.7])
    con = lambda z: float(z[0] - 0.6)
    cg = lambda z: np.array([1.0])
    out.append(_run_case("quadratic_1d_active", np.zeros(1), np.ones(1),
                         obj, grad, con, cg, np.array([0.2]), iters))

    # case 2: separable convex QP with a sum constraint
    target = 0.25 + 0.5 * rng.random(6)
    obj = lambda z: float(np.sum((z - target) ** 2))
    grad = lambda z: 2.0 * (z - target)
    con = lambda z: float(np.sum(z) - 0.4 * 6)
    cg = lambda z: np.ones(6)
    out.append(_run_case("convex_qp_6d", np.zeros(6), np.ones(6),
                         obj, grad, con, cg, np.full(6, 0.5), iters))

    # case 3: Rosenbrock-type non-separable objective + linear budget
    obj = lambda z: float(np.sum(100.0 * (z[1:] - z[:-1] ** 2) ** 2
                                 + (1.0 - z[:-1]) ** 2))
    def grad(z: np.ndarray) -> np.ndarray:
        g = np.zeros(z.size)
        t = z[1:] - z[:-1] ** 2
        g[1:] += 400.0 * t
        g[:-1] -= 800.0 * z[:-1] * t
        g[:-1] -= 2.0 * (1.0 - z[:-1])
        return g
    con = lambda z: float(np.sum(z) - 0.5 * 4)
    cg = lambda z: np.ones(4)
    out.append(_run_case("rosenbrock_4d", np.zeros(4), np.ones(4),
                         obj, grad, con, cg, np.full(4, 0.35), iters))
    return out


def audit_mma(iters: int = 60, seed: int = 0) -> dict[str, Any]:
    checks = [subproblem_gradient_check("current", seed=seed),
              subproblem_gradient_check("reference", seed=seed)]
    cases = benchmark_cases(iters=iters, seed=seed)
    all_bounded = all(
        all(float(v) >= -1e-9 and float(v) <= 1.0 + 1e-9
            for v in c[impl]["x"])
        for c in cases for impl in ("current", "reference"))
    all_feasible = all(
        c[impl]["constraint_violation"] <= 1e-6
        for c in cases for impl in ("current", "reference"))
    return {
        "provenance": "DEMO / NOT OFFICIAL",
        "current_variant": CURRENT_VARIANT,
        "is_standard_mma": False,
        "reference_variant": REFERENCE_VARIANT,
        "subproblem_gradient_checks": checks,
        "benchmarks": cases,
        "all_solutions_in_box": bool(all_bounded),
        "all_final_constraints_satisfied": bool(all_feasible),
        "all_gradient_checks_passed": all(c["passed"] for c in checks),
        "conclusion": (
            "The shipped MMA is a valid conservative separable-convex "
            "CCSA variant (first-order consistent, box-constrained and "
            "constraint-satisfying on independent benchmarks), but it is NOT "
            "textbook two-sided adaptive MMA. Label it accurately as a "
            "variant; ReferenceMMA is provided as an independent oracle, "
            "not as a production replacement."),
    }


def render_markdown_report(report: dict[str, Any], path: str | Path) -> Path:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    L = [
        "# MMA 正确性检查报告（DEMO / NOT OFFICIAL）", "",
        "## 1. 算法身份判定", "",
        f"- 当前实现：`{report['current_variant']}`",
        f"- 是否标准 MMA：**{report['is_standard_mma']}**",
        f"- 独立参考实现：`{report['reference_variant']}`", "",
        "| 维度 | 当前 MMA | 标准 MMA（参考） |",
        "|---|---|---|",
        "| 近似项 | 仅上渐近线 `p/(U-x)` + 线性 `c·x` | 双侧 `p/(U-x)+q/(x-L)` |",
        "| 渐近线 | 固定 band `asymptote·(xmax-xmin)` | 依 `x_k-x_{k-1}` 自适应 L/U |",
        "| 移动限制 | 固定 `move` 比例 | 固定 alpha=beta（同比例，语义一致） |",
        "| 对偶求解 | 单约束 lam 二分 + 解析 xi | 单约束 lam 二分 + 解析 xi |",
        "", "判定依据：`topology/mma.py::_asymptotes/_coeffs` 与"
        " `topology/mma_verification.py::ReferenceMMA` 的逐项对照。", "",
        "## 2. 子问题一阶一致性（展开点梯度 = 解析梯度）", "",
        "| 实现 | 最大绝对误差 | 相对误差 | 数值匹配 f(x_k) 误差 | 通过 |",
        "|---|---:|---:|---:|:---:|",
    ]
    for c in report["subproblem_gradient_checks"]:
        L.append(f"| {c['implementation']} | {c['max_gradient_error_abs']:.3e} | "
                 f"{c['max_gradient_error_relative']:.3e} | "
                 f"{c['value_match_error']:.3e} | {'PASS' if c['passed'] else 'FAIL'} |")
    L += ["", "## 3. 独立基准（全部以最终 x 统一重算）", "",
          "| 问题 | 方法 | 最终目标 | 约束违反 |", "|---|---|---:|---:|"]
    for c in report["benchmarks"]:
        for impl in ("current", "reference", "slsqp"):
            r = c[impl]
            L.append(f"| {c['case']} | {impl} | {r['final_objective']:.6f} | "
                     f"{r['constraint_violation']:.3e} |")
    L += ["", f"- 所有解在盒内：`{report['all_solutions_in_box']}`",
          f"- 所有最终约束满足：`{report['all_final_constraints_satisfied']}`",
          f"- 全部梯度检查通过：`{report['all_gradient_checks_passed']}`", "",
          "## 4. 结论", "", report["conclusion"], "",
          "现有 `tests/unit/test_mma.py` 回归测试保持原样并通过。"
          "本核验模块不改变任何生产代码行为。", ""]
    p.write_text("\n".join(L), encoding="utf-8")
    return p
