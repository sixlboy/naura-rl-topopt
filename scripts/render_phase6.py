"""Re-render every phase-6 figure from saved run artifacts.

Usage (PowerShell):
    E:\\Apps\\Python312\\python.exe scripts\\render_phase6.py
    E:\\Apps\\Python312\\python.exe scripts\\render_phase6.py --runs runs --prefix phase6_

The script never invents data: each figure is built from the JSON/NPY written by
``mesh-study`` / ``thermal-audit`` / ``objective-study`` / ``v2-bench``.  Missing
artifacts produce an explicit "DATA UNAVAILABLE" panel.  DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.config import load_config                       # noqa: E402
from naura_topopt.geometry.demo_2d import build_geometry           # noqa: E402
from naura_topopt.geometry.demo_2d_v2 import build_geometry_v2     # noqa: E402
from naura_topopt.physics.heat import HeatSolver                   # noqa: E402
from naura_topopt.visualization.phase6_figures import (            # noqa: E402
    fig_geometry_maps, fig_headroom, fig_mesh_convergence,
    fig_objective_sweeps, fig_temperature_flux, fig_v2_benchmark,
    fig_v2_designs,
)


def _latest(root: Path, pattern: str) -> Path | None:
    hits = sorted(glob.glob(str(root / pattern)), key=lambda p: Path(p).stat().st_mtime)
    return Path(hits[-1]) if hits else None


def _load(p: Path | None) -> dict:
    if not p or not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures/phase6")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    runs = Path(a.runs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = a.prefix

    cfg = load_config("configs/demo_2d.yaml")
    cfg2 = load_config("configs/demo_2d_v2.yaml")

    mesh_dir = _latest(runs, "mesh_*/mesh_study.json")
    mesh = _load(mesh_dir)
    fig_mesh_convergence(mesh, out / f"{p}01_mesh_convergence.png")

    g21 = build_geometry(cfg.geometry.model_copy(update={"nx": 21, "ny": 15}))
    g41 = build_geometry(cfg.geometry.model_copy(update={"nx": 41, "ny": 29}))
    g2 = build_geometry_v2(cfg2.geometry, cfg2.phase6.source_rect,
                           cfg2.phase6.design_x, cfg2.phase6.cold_band)
    fig_geometry_maps({"v1 21x15 (ring fragments)": g21,
                       "v1 41x29 (ring closed)": g41,
                       f"v2 {g2.nx}x{g2.ny}": g2},
                      out / f"{p}02_geometry_consistency.png")

    th_dir = _latest(runs, "thermal_*/thermal_audit.json")
    audit = _load(th_dir)
    if th_dir:
        for name, (geom, scfg) in {
                "v1_41x29": (g41, cfg.physics),
                "v2_61x43": (g2, cfg2.physics)}.items():
            solver = HeatSolver(geom, scfg)
            rho = np.zeros(geom.n_nodes); rho[geom.fixed_solid] = 1.0
            sol = solver.solve(rho, 3.0)
            fig_temperature_flux(sol.T, geom,
                                 out / f"{p}03_temperature_flux_{name}.png",
                                 flux_profile=solver.vertical_flux_profile(sol),
                                 title=f"{name}: Original (design empty), "
                                       f"Q={np.sum(solver.source_q):.3f} W")
    obj_dir = _latest(runs, "objective_*/objective_study.json")
    obj = _load(obj_dir)
    fig_objective_sweeps(obj, out / f"{p}04_objective_sweeps.png")
    fig_headroom(obj.get("headroom", {}), out / f"{p}05_layout_headroom.png")

    vb_dir = _latest(runs, "v2bench_*/v2_benchmark.json")
    bench = _load(vb_dir)
    fig_v2_benchmark(bench, out / f"{p}06_v2_benchmark.png")
    if vb_dir:
        designs = {q.stem.replace("design_", ""): np.load(q)
                   for q in sorted(vb_dir.parent.glob("design_*.npy"))}
        fig_v2_designs(designs, g2, out / f"{p}07_v2_designs.png")

    print(f"figures -> {out}")
    for f in sorted(out.glob("*.png")):
        print("  ", f.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
