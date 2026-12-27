"""Phase-6 figures.  Every panel is drawn from a real run artifact.

Nothing is interpolated, smoothed or invented: if an artifact is missing the
caller writes an explicit "DATA UNAVAILABLE" panel instead of a fake curve.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .plots import COLORS, _MPL, _save, plt, unavailable

__all__ = [
    "fig_mesh_convergence", "fig_geometry_maps", "fig_temperature_flux",
    "fig_objective_sweeps", "fig_headroom", "fig_v2_benchmark", "fig_v2_designs",
]


def _ok(path: Path) -> bool:
    return _MPL and path.exists()


# ---------------------------------------------------------------------------
def fig_mesh_convergence(mesh: dict[str, Any], path: str | Path) -> list[str]:
    if not _MPL:
        return []
    p = Path(path)
    if not mesh:
        return unavailable(p, "mesh_study.json missing")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    labels = {"A0": "A0 v1 as-shipped", "A1": "A1 + area-weighted load",
              "A2": "A2 + fixed-line metric", "A3": "A3 v2 geometry (v1 physics)",
              "V2": "V2 v2 model (corrected physics)"}
    # panel 1: the v1 family only (same physics, 300-340 K)
    for i, v in enumerate(("A0", "A1", "A2")):
        if v not in mesh["cases"]:
            continue
        cases = mesh["cases"][v]
        h = np.array([c["h_mm"] for c in cases])
        key = "line_mean_K" if v in {"A2", "A3"} else "legacy_mean_K"
        y = np.array([c[key] for c in cases])
        axes[0].plot(h, y, "o-", ms=4, lw=1.4, color=COLORS[i % len(COLORS)],
                     label=labels.get(v, v))
    axes[0].set_xlabel("cell size h [mm]")
    axes[0].set_ylabel("mean chip-surface T [K]")
    axes[0].set_title("v1: no refinement sequence (wanders, 22 K spread)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False)
    # panel 2: first-order convergence of the corrected models
    for i, v in enumerate(("A3", "V2")):
        if v not in mesh["cases"]:
            continue
        s = mesh["summary"][v]
        tinf = s["convergence"]["T_inf_K"]
        if tinf is None:
            continue
        h = np.array([c["h_mm"] for c in mesh["cases"][v]])
        key = s["metric"]
        err = np.abs(np.array([c[key] for c in mesh["cases"][v]]) - tinf)
        axes[1].loglog(h, np.maximum(err, 1e-2), "o-", ms=4, lw=1.3,
                       color=COLORS[(i + 2) % len(COLORS)],
                       label=f"{labels.get(v, v)}  q={s['convergence']['order_q']:.2f}")
    hh = np.array([1.0, 8.0])
    axes[1].loglog(hh, 4.0 * hh / hh[0], "k--", lw=0.9, label="slope 1 reference")
    axes[1].set_xlabel("cell size h [mm]")
    axes[1].set_ylabel(r"$|T(h)-T_\infty|$ [K]")
    axes[1].set_title("corrected models: first-order convergence")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return _save(fig, p)


def _mask_rgb(geom) -> np.ndarray:
    ny, nx = geom.ny, geom.nx
    img = np.zeros((ny, nx, 3))
    img[:] = (0.93, 0.93, 0.95)
    img[geom.design.reshape(ny, nx)] = (0.62, 0.75, 0.90)
    img[geom.fixed_solid.reshape(ny, nx)] = (0.25, 0.35, 0.50)
    img[geom.source.reshape(ny, nx)] = (0.85, 0.35, 0.25)
    if getattr(geom, "cold", None) is not None:
        img[geom.cold.reshape(ny, nx)] = (0.20, 0.55, 0.70)
    ev = geom.eval_surface.reshape(ny, nx)
    img[ev] = (0.95, 0.80, 0.15)
    return img


def fig_geometry_maps(geoms: dict[str, Any], path: str | Path) -> list[str]:
    if not _MPL:
        return []
    p = Path(path)
    if not geoms:
        return unavailable(p, "no geometry")
    n = len(geoms)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 3.2))
    axes = np.atleast_1d(axes)
    for ax, (name, g) in zip(axes, geoms.items()):
        ax.imshow(_mask_rgb(g), origin="lower", aspect="auto",
                  extent=[0, g.cfg.length * 1e3, 0, g.cfg.width * 1e3])
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("x [mm]")
        ax.grid(False)
    axes[0].set_ylabel("y [mm]")
    fig.suptitle("design (blue) / fixed solid (navy) / source (red) / sink (teal) / eval (yellow)",
                 fontsize=9)
    fig.tight_layout()
    return _save(fig, p)


def fig_temperature_flux(T: np.ndarray, geom, path: str | Path,
                         flux_profile: Sequence[float] | None = None,
                         title: str = "") -> list[str]:
    if not _MPL:
        return []
    p = Path(path)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    im = axes[0].imshow(T.reshape(geom.ny, geom.nx), origin="lower",
                        aspect="auto", cmap="inferno",
                        extent=[0, geom.cfg.length * 1e3, 0, geom.cfg.width * 1e3])
    fig.colorbar(im, ax=axes[0], label="T [K]")
    axes[0].set_title(title or "temperature field")
    axes[0].set_xlabel("x [mm]"); axes[0].set_ylabel("y [mm]")
    if flux_profile is not None and len(flux_profile):
        ys = 0.5 * (geom.ys[:-1] + geom.ys[1:]) * 1e3
        axes[1].plot(np.asarray(flux_profile), ys, "-o", ms=2.5, lw=1.2,
                     color=COLORS[0])
        axes[1].axvline(0, color="#888888", lw=0.8, ls=":")
        axes[1].set_xlabel("net upward heat flow [W]")
        axes[1].set_ylabel("y [mm]")
        axes[1].set_title("vertical flux across each row interface")
    else:
        axes[1].text(0.5, 0.5, "flux profile unavailable", ha="center",
                     va="center", transform=axes[1].transAxes, color="#888888")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, p)


def fig_objective_sweeps(study: dict[str, Any], path: str | Path) -> list[str]:
    if not _MPL:
        return []
    p = Path(path)
    if not study or not study.get("cases"):
        return unavailable(p, "objective_study.json missing")
    cases = study["cases"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    keys = [("excess_K", "excess temperature [K]"),
            ("std_K", "eval-surface std [K]"),
            ("mean_K", "mean chip temperature [K]")]
    for ax, (k, lab) in zip(axes, keys):
        for i, (name, c) in enumerate(cases.items()):
            V = [r["design_fill"] for r in c["volume_sweep"]]
            y = [r[k] for r in c["volume_sweep"]]
            ax.plot(V, y, "o-", ms=3.5, lw=1.3, color=COLORS[i % len(COLORS)],
                    label=name)
        ax.set_xlabel("uniform design-domain fill V")
        ax.set_ylabel(lab)
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_title("excess temperature vs uniform fill")
    axes[1].set_title("uniformity: sub-kelvin range (not discriminative)")
    axes[2].set_title("mean chip temperature vs uniform fill")
    fig.tight_layout()
    return _save(fig, p)


def fig_headroom(head: dict[str, Any], path: str | Path) -> list[str]:
    if not _MPL:
        return []
    p = Path(path)
    if not head or not head.get("contrasts"):
        return unavailable(p, "headroom study missing")
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for i, (k, c) in enumerate(head["contrasts"].items()):
        rows = [r for r in c["rows"] if r["design"].startswith("fins")]
        rows = sorted(rows, key=lambda r: r["design_fill"])
        ax.plot([r["design_fill"] for r in rows],
                [max(r["excess_K"], 1e-3) for r in rows], "o-", ms=4, lw=1.4,
                color=COLORS[i % len(COLORS)],
                label=f"k ratio {c['k_ratio']:.0f} (headroom {c['headroom_K']:.2f} K)")
    ax.set_yscale("log")
    ax.set_xlabel("design-domain fill fraction")
    ax.set_ylabel("excess chip temperature [K]")
    ax.set_title("layout headroom collapses as the material contrast grows")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return _save(fig, p)


def fig_v2_benchmark(bench: dict[str, Any], path: str | Path) -> list[str]:
    if not _MPL:
        return []
    p = Path(path)
    if not bench or not bench.get("rows"):
        return unavailable(p, "v2_benchmark.json missing")
    rows = bench["rows"]
    names = [r["method"] for r in rows]
    vals = [r["excess_K"] for r in rows]
    cols = [COLORS[2] if r["state"] == "continuous" else COLORS[0] for r in rows]
    def _fine(m: dict) -> float:
        v = m.get("objective_K_2x")
        return np.nan if v is None else float(v) - 300.0

    fine = {r["method"]: _fine(r) for r in bench["grid_refinement"]["rows"]}
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    x = np.arange(len(names))
    ax.bar(x - 0.19, vals, width=0.36, color=cols, label="61x43")
    fine_vals = [fine.get(n, np.nan) for n in names]
    ax.bar(x + 0.19, fine_vals, width=0.36, color="#B0B0B0",
           label="121x85 (2x upsampled solid)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("excess chip temperature [K]")
    ax.set_title("model v2: all methods, identical budget and objective")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _save(fig, p)


def fig_v2_designs(designs: dict[str, np.ndarray], geom, path: str | Path
                   ) -> list[str]:
    if not _MPL:
        return []
    p = Path(path)
    if not designs:
        return unavailable(p, "no designs")
    n = len(designs)
    fig, axes = plt.subplots(1, n, figsize=(2.9 * n, 3.2))
    axes = np.atleast_1d(axes)
    ny, nx = geom.ny, geom.nx
    for ax, (name, f) in zip(axes, designs.items()):
        img = np.asarray(f, dtype=float).reshape(ny, nx)
        ax.imshow(img, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=1,
                  extent=[0, geom.cfg.length * 1e3, 0, geom.cfg.width * 1e3])
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("x [mm]")
        ax.grid(False)
    axes[0].set_ylabel("y [mm]")
    fig.tight_layout()
    return _save(fig, p)
