"""Render every phase-7 figure from the artifacts in one pipeline directory.

    python scripts/render_phase7.py --dir runs/phase7_probe

Nothing is recomputed: the script reads the JSON / NPY files that the
v3-audit / v3-mesh / v3-bench / v3-layout / v3-conditions / v3-admission
commands wrote.  A missing artifact produces an explicit DATA UNAVAILABLE panel.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.config import load_config_for                     # noqa: E402
from naura_topopt.physics.model_v3 import lattice_case, make_case    # noqa: E402
from naura_topopt.visualization import phase7_figures as F           # noqa: E402


def _j(d: Path, name: str):
    p = d / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="runs/phase7_probe",
                    help="pipeline directory written by the v3-* commands")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="figure directory (default <dir>/figures)")
    a = ap.parse_args()
    d = Path(a.dir)
    out = Path(a.out) if a.out else d / "figures"
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config_for("v3-audit", a.config)
    made: list[str] = []

    # 1 geometry comparison
    try:
        from naura_topopt.geometry.demo_2d_v2 import build_geometry_v2
        cfg2 = load_config_for("freeze-v2", None)
        g2 = build_geometry_v2(cfg2.geometry, cfg2.phase6.source_rect,
                               cfg2.phase6.design_x, cfg2.phase6.cold_band)
    except Exception:                                          # noqa: BLE001
        g2 = None
    lat = lattice_case(cfg)
    made += F.fig_geometry_compare(g2, lat.geom, out / "p7_01_geometry.png")

    # 2 heat paths
    try:
        case = make_case(cfg, cfg.p7.verify_cells)
        made += F.fig_heat_paths(case, out / "p7_02_heat_paths.png")
    except Exception as exc:                                   # noqa: BLE001
        print(f"[render] heat paths failed: {exc}")

    # 3 fields for a few layouts
    try:
        from naura_topopt.topology.heuristics_v3 import heuristic_family
        fam = heuristic_family(cfg, cfg.p7.volume_cap_design)
        want = ["H0-original", "H1-trace-die2", "H8-stepped-slab",
                "H9-slab-plus-riser"]
        c = make_case(cfg, cfg.p7.verify_cells)
        fields = {}
        for k in want:
            f = fam.get(k)
            if f is None:
                continue
            fields[k.replace("H", "").split("-")[0] + " " + k.split("-", 1)[-1]] = \
                c.solve(f).T
        made += F.fig_layout_fields(fields, c.geom, out / "p7_03_layout_fields.png")
    except Exception as exc:                                   # noqa: BLE001
        print(f"[render] layout fields failed: {exc}")

    # 4 + 5 mesh
    mesh = _j(d, "v3_mesh.json")
    made += F.fig_mesh_convergence(mesh, out / "p7_04_mesh_convergence.png")
    made += F.fig_balance_error(mesh, out / "p7_05_balance_error.png")

    # 6 + 10 layout
    layout = _j(d, "v3_layout.json")
    made += F.fig_volume_resistance(layout, out / "p7_06_volume_resistance.png")
    made += F.fig_gain_waterfall(layout, out / "p7_10_gain_waterfall.png")

    # 7 + 9 bench
    bench = _j(d, "v3_benchmark.json")
    made += F.fig_resistance_hotspot(bench, out / "p7_07_resistance_hotspot.png")
    made += F.fig_rule_vs_optimiser(bench, out / "p7_09_rule_vs_optimiser.png")

    # 8 gallery
    designs = {}
    for p in sorted(d.glob("design_*.npy")):
        designs[p.stem.replace("design_", "")] = np.load(p)
    made += F.fig_design_gallery(designs, lat.geom, out / "p7_08_designs.png")

    # 11 conditions
    made += F.fig_conditions(_j(d, "v3_conditions.json"),
                             out / "p7_11_conditions.png")

    # 12 admission
    made += F.fig_admission(_j(d, "v3_admission.json"),
                            out / "p7_12_admission.png")

    for m in made:
        print("  " + m)
    print(f"[render] {len(made)} figures -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
