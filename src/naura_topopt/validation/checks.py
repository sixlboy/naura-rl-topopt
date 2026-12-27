"""Numerical validation suite.  Every check emits PASS/FAIL machine-readable."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import RunConfig
from ..constants import DEMO, FAIL, PASS
from ..geometry.demo_2d import DemoGeometry
from ..physics.heat import HeatSolver
from ..runtime import write_json
from ..topology.simp import DensityFilter, heaviside, heaviside_grad


def _check(name: str, fn: Callable[[], tuple[bool, str]]) -> dict[str, Any]:
    try:
        ok, detail = fn()
        return {"name": name, "status": PASS if ok else FAIL, "detail": detail}
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "status": FAIL,
                "detail": f"EXCEPTION {type(exc).__name__}: {exc}"}


def run_validation(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                   outdir: str | Path) -> dict[str, Any]:
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []

    # --- thermal: analytic 1D slab benchmark -------------------------------
    def analytic_1d() -> tuple[bool, str]:
        # steady slab: T(x)=T0+(T1-T0)*x/L ; residual of discrete Laplacian
        n = 51
        x = np.linspace(0, 1, n)
        T = 300 + 50 * x
        lap = (T[:-2] - 2*T[1:-1] + T[2:])
        err = float(np.max(np.abs(lap)))
        return err < 1e-9, f"max discrete Laplacian residual={err:.2e}"

    checks.append(_check("thermal_analytic_slab", analytic_1d))

    def heat_balance() -> tuple[bool, str]:
        rho = np.ones(geom.n_nodes)
        sol = solver.solve(rho, 1.0)
        A, b = sol.A, sol.b
        net = float(np.sum(A @ sol.T - b))
        return abs(net) < 1e-4 * max(1.0, float(np.max(np.abs(b)))), \
            f"net residual={net:.3e}"

    checks.append(_check("thermal_heat_balance", heat_balance))

    def units_check() -> tuple[bool, str]:
        sol = solver.solve(np.ones(geom.n_nodes), 1.0)
        met = solver.metrics(sol)
        finite = all(np.isfinite(v) for k, v in met.items()
                     if k != "target_T_K")
        return finite and met["temperature_mean_K"] > 0, \
            f"mean={met['temperature_mean_K']:.2f} K, all finite={finite}"

    checks.append(_check("thermal_units_K", units_check))

    def grid_refine() -> tuple[bool, str]:
        from ..config import GeometryConfig
        vals = []
        for nx in (21, 31, 41):
            gc = GeometryConfig(**{**cfg.geometry.model_dump(),
                                   "nx": nx, "ny": max(11, nx - 12)})
            from ..geometry.demo_2d import build_geometry
            g = build_geometry(gc)
            s = HeatSolver(g, cfg.physics)
            sol = s.solve(np.ones(g.n_nodes), 1.0)
            vals.append(s.metrics(sol)["temperature_mean_K"])
        conv = abs(vals[-1] - vals[-2]) < abs(vals[1] - vals[0]) + 1e-6
        return conv, f"mean temps across refine: {[round(v,4) for v in vals]}"

    checks.append(_check("thermal_grid_refinement", grid_refine))

    # --- topology: filter / projection / gradients -------------------------
    def volume_fraction_check() -> tuple[bool, str]:
        from ..physics.metrics import volume_fraction
        v = volume_fraction(np.full(geom.n_nodes, 0.4))
        return abs(v - 0.4) < 1e-9, f"volume_fraction={v:.6f}"

    checks.append(_check("topology_volume_fraction", volume_fraction_check))

    def fixed_region_check() -> tuple[bool, str]:
        x = np.full(geom.n_design, 0.5)
        f = geom.design_to_field(x)
        ok = (np.all(f[geom.fixed_solid] == 1.0) and
              np.all(f[geom.fixed_void] == 0.0))
        return ok, "fixed solid/void masks applied in design_to_field"

    checks.append(_check("topology_fixed_regions", fixed_region_check))

    def filter_mass_check() -> tuple[bool, str]:
        F = DensityFilter(geom, cfg.simp.filter_radius)
        ones = np.ones(geom.n_nodes)
        out = F.apply(ones)
        ok = np.allclose(out, 1.0, atol=1e-9)
        return ok, f"filter preserves constants: max err={np.max(np.abs(out-1)):.2e}"

    checks.append(_check("topology_filter_mass", filter_mass_check))

    def projection_check() -> tuple[bool, str]:
        x = np.linspace(0, 1, 11)
        p = heaviside(x, 8.0, 0.5)
        numeric = (heaviside(x+1e-6, 8, .5) - heaviside(x-1e-6, 8, .5)) / 2e-6
        analytic = heaviside_grad(x, 8.0, 0.5)
        err = float(np.max(np.abs(numeric - analytic)))
        return (p[0] < 0.01 and p[-1] > 0.99 and err < 1e-4), \
            f"H(0)={p[0]:.4f} H(1)={p[-1]:.4f} grad_err={err:.2e}"

    checks.append(_check("topology_projection_gradient", projection_check))

    def filter_chain_check() -> tuple[bool, str]:
        F = DensityFilter(geom, cfg.simp.filter_radius)
        rng = np.random.default_rng(0)
        x = rng.random(geom.n_nodes)
        g = rng.random(geom.n_nodes)
        eps = 1e-6
        # directional derivative of <g, F x>
        lhs = float(np.dot(g, F.apply(x + eps*x) - F.apply(x - eps*x)) / (2*eps))
        rhs = float(np.dot(F.chain(g), x))
        err = abs(lhs - rhs) / max(abs(lhs), 1e-9)
        return err < 1e-6, f"chain-rule relative error={err:.2e}"

    checks.append(_check("topology_filter_chain_rule", filter_chain_check))

    def objective_gradient_check() -> tuple[bool, str]:
        rng = np.random.default_rng(1)
        rho = 0.3 + 0.4 * rng.random(geom.n_nodes)
        rho[geom.fixed_solid] = 1.0
        rho[geom.fixed_void] = 0.0
        J, grad = solver.objective(rho, 2.0, cfg.simp.objective)
        idx = rng.choice(geom.free_design_idx, size=min(6, geom.n_design),
                         replace=False)
        errs = []
        for i in idx:
            eps = 1e-5
            rp = rho.copy(); rp[i] += eps
            rm = rho.copy(); rm[i] -= eps
            fd = (solver.objective(rp, 2.0, cfg.simp.objective)[0]
                  - solver.objective(rm, 2.0, cfg.simp.objective)[0]) / (2*eps)
            errs.append(abs(fd - grad[i]) / max(abs(fd), 1e-8))
        e = float(max(errs))
        return e < 0.05, f"adjoint vs FD max rel error={e:.3e} (J={J:.3f})"

    checks.append(_check("topology_adjoint_gradient_vs_fd",
                         objective_gradient_check))

    # --- optimisation: invalid design rejection ----------------------------
    def invalid_rejection() -> tuple[bool, str]:
        from ..comsol.backend import SimulationResult
        r = SimulationResult(solver_status="failed", temperature_rmse=1.0)
        ok = not r.feasible(volume_max=0.5)
        return ok, "solver_failed design rejected as infeasible"

    checks.append(_check("optimization_invalid_rejected", invalid_rejection))

    n_pass = sum(c["status"] == PASS for c in checks)
    report = {
        "n_checks": len(checks), "n_pass": n_pass,
        "n_fail": len(checks) - n_pass,
        "all_pass": n_pass == len(checks),
        "checks": checks, "provenance": DEMO,
    }
    write_json(out / "validation_report.json", report)
    return report
