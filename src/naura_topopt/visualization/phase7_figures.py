"""Phase-7 figures.  Every panel is drawn from a real run artifact.

If an artifact is missing the panel says DATA UNAVAILABLE — no curve is ever
invented, smoothed into existence or hand-tuned.

Panels
------
 1  v2 vs v3 geometry / boundary-condition comparison
 2  v3 multi-source heat-flow paths (row and column flux profiles)
 3  temperature fields for different conduction-path layouts
 4  four-level nested mesh convergence + Richardson T_inf
 5  global heat balance error per level
 6  volume vs thermal resistance
 7  thermal resistance vs hotspot rise
 8  design gallery (topology comparison)
 9  best rule vs best optimiser (same grid, same volume)
10  gain decomposition waterfall
11  multi-condition optimal-layout differences
12  RL admission status
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .plots import COLORS, _MPL, _save, plt, unavailable

__all__ = [
    "fig_geometry_compare", "fig_heat_paths", "fig_layout_fields",
    "fig_mesh_convergence", "fig_balance_error", "fig_volume_resistance",
    "fig_resistance_hotspot", "fig_design_gallery", "fig_rule_vs_optimiser",
    "fig_gain_waterfall", "fig_conditions", "fig_admission",
]


def _mask_rgb(geom) -> np.ndarray:
    ny, nx = geom.ny, geom.nx
    img = np.ones((ny, nx, 3))
    img[geom.design.reshape(ny, nx)] = [0.62, 0.74, 0.88]
    img[geom.fixed_solid.reshape(ny, nx)] = [0.35, 0.35, 0.35]
    img[geom.fixed_void.reshape(ny, nx)] = [0.95, 0.95, 0.95]
    img[geom.source.reshape(ny, nx)] = [0.72, 0.16, 0.16]
    c = getattr(geom, "cold", None)
    if c is not None and np.any(c):
        img[c.reshape(ny, nx)] = [0.16, 0.42, 0.65]
    return img


# ---------------------------------------------------------------------------
def fig_geometry_compare(g2, g3, path) -> list[str]:
    if not _MPL:
        return []
    if g2 is None or g3 is None:
        return unavailable(path, "v2 and/or v3 geometry unavailable")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))
    for ax, g, t in ((axes[0], g2, "v2 (frozen reference)"),
                     (axes[1], g3, "v3 (dual die, side sink)")):
        ax.imshow(_mask_rgb(g), origin="lower", aspect="auto")
        ax.set_title(f"{t}\n{np.shape(g.source.reshape(g.ny, g.nx))[1]}x{g.ny} nodes")
        ax.set_xlabel("x [node]"); ax.set_ylabel("y [node]")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in
               ([0.62, 0.74, 0.88], [0.35, 0.35, 0.35], [0.95, 0.95, 0.95],
                [0.72, 0.16, 0.16], [0.16, 0.42, 0.65])]
    fig.legend(handles, ["design domain", "fixed solid", "fixed void / obstacle",
                         "heat source", "Dirichlet cold sink"],
               loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle("v2 vs v3 physical scene (DEMO / NOT OFFICIAL)", fontsize=10, y=1.03)
    return _save(fig, path)


def fig_heat_paths(case, path) -> list[str]:
    if not _MPL:
        return []
    if case is None:
        return unavailable(path, "v3 case unavailable")
    from ..physics.model_v3 import full_design
    cfg = case.cfg
    f = full_design(cfg)                      # lattice-shaped design
    sol = case.solve(f)                       # V3Case replicates it internally
    vert = case.solver.vertical_flux_profile(sol)
    horiz = case.solver.horizontal_flux_profile(sol)
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0))
    im = axes[0].imshow(sol.T.reshape(case.geom.ny, case.geom.nx), origin="lower",
                        cmap="inferno", aspect="auto")
    fig.colorbar(im, ax=axes[0], label="T [K]")
    axes[0].set_title("full-solid temperature field")
    axes[1].plot(vert, color=COLORS[0], lw=1.6)
    axes[1].set_title("upward heat flow per row interface")
    axes[1].set_xlabel("row j"); axes[1].set_ylabel("Q [W]")
    axes[2].plot(horiz, color=COLORS[1], lw=1.6)
    axes[2].set_title("rightward heat flow per column interface")
    axes[2].set_xlabel("column i"); axes[2].set_ylabel("Q [W]")
    for ax in axes[1:]:
        ax.grid(alpha=0.25)
    fig.suptitle("v3 heat paths: two dies -> side cold wall (DEMO / NOT OFFICIAL)",
                 fontsize=10, y=1.03)
    return _save(fig, path)


def fig_layout_fields(fields: dict[str, np.ndarray], geom, path) -> list[str]:
    if not _MPL:
        return []
    if not fields:
        return unavailable(path, "no temperature fields recorded")
    n = len(fields)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 3.6), squeeze=False)
    vmin = min(float(np.min(T)) for T in fields.values())
    vmax = max(float(np.max(T)) for T in fields.values())
    for ax, (k, T) in zip(axes[0], fields.items()):
        im = ax.imshow(T.reshape(geom.ny, geom.nx), origin="lower", cmap="inferno",
                       aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_title(k, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes[0].tolist(), label="T [K]", shrink=0.8)
    fig.suptitle("same heat load, different conduction path layout "
                 "(DEMO / NOT OFFICIAL)", fontsize=10, y=1.03)
    return _save(fig, path)


def fig_mesh_convergence(mesh: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not mesh:
        return unavailable(path, "v3_mesh.json missing")
    conv = mesh["convergence"]
    levels = mesh["levels"]
    hs = [levels[k]["h_mm"] for k in levels]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))
    for i, (name, c) in enumerate(conv.items()):
        axes[0].plot(hs, c["values_K"], "o-", ms=4, lw=1.4,
                     color=COLORS[i % len(COLORS)], label=name)
        axes[0].axhline(c["T_inf_K"], ls=":", lw=1.0, color=COLORS[i % len(COLORS)])
    axes[0].set_xlabel("h [mm]"); axes[0].set_ylabel("J_hotspot [K]")
    axes[0].set_title("absolute convergence (dotted = Richardson T_inf)")
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.25)
    det = mesh.get("difference_vs_original", {}).get("detail", {})
    for i, (name, d) in enumerate(det.items()):
        axes[1].plot(hs, d["series_K"], "s-", ms=4, lw=1.4,
                     color=COLORS[i % len(COLORS)], label=name)
        axes[1].axhline(d["T_inf_K"], ls=":", lw=1.0, color=COLORS[i % len(COLORS)])
    axes[1].set_xlabel("h [mm]"); axes[1].set_ylabel("J(Original) - J(design) [K]")
    axes[1].set_title("differences vs Original (what rankings rest on)")
    axes[1].legend(fontsize=7); axes[1].grid(alpha=0.25)
    fig.suptitle("v3 four-level nested mesh convergence (DEMO / NOT OFFICIAL)",
                 fontsize=10, y=1.03)
    return _save(fig, path)


def fig_balance_error(mesh: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not mesh:
        return unavailable(path, "v3_mesh.json missing")
    bal = mesh["balance"]
    levels = [int(l) for l in mesh["levels"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i, (name, d) in enumerate(bal.items()):
        ax.semilogy(levels, [max(d[str(l)], 1e-18) for l in levels],
                    "o-", ms=4, color=COLORS[i % len(COLORS)], label=name)
    ax.axhline(1e-10, ls="--", lw=1.0, color="k")
    ax.text(levels[0], 1.4e-10, "target 1e-10", fontsize=7)
    ax.set_xlabel("evaluation grid [cells]"); ax.set_ylabel("relative energy imbalance")
    ax.set_title("global heat balance per grid level")
    ax.legend(fontsize=7); ax.grid(alpha=0.25, which="both")
    fig.suptitle("energy conservation (DEMO / NOT OFFICIAL)", fontsize=10, y=1.03)
    return _save(fig, path)


def fig_volume_resistance(layout: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    va = (layout or {}).get("volume_attribution")
    if not va:
        return unavailable(path, "volume attribution missing")
    rows = va["rows"]
    caps = [r["cap_design"] for r in rows]
    J = [r["objective_K"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(caps, J, "o-", color=COLORS[0], lw=1.6, ms=5)
    for x, y, r in zip(caps, J, rows):
        ax.annotate(r["rule"].split("-")[0], (x, y), textcoords="offset points",
                    xytext=(4, 5), fontsize=7)
    ax.set_xlabel("design-domain volume cap [-]")
    ax.set_ylabel("J_hotspot [K]")
    ax.set_title("more material helps, but it is not the whole story\n"
                 f"slope = {va.get('K_per_unit_fill')}")
    ax.grid(alpha=0.25)
    fig.suptitle("volume vs hotspot (DEMO / NOT OFFICIAL)", fontsize=10, y=1.03)
    return _save(fig, path)


def fig_resistance_hotspot(bench: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not bench:
        return unavailable(path, "v3_benchmark.json missing")
    rows = [r for r in bench["rows"] if r.get("R_th_max_K_W") is not None]
    if not rows:
        return unavailable(path, "no R_th recorded")
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for r in rows:
        col = {"heuristic": COLORS[5], "reference": COLORS[4],
               "control": COLORS[3]}.get(r["class"], COLORS[1])
        ax.scatter(r["R_th_max_K_W"], r["objective_K"], s=26, color=col, zorder=3)
        ax.annotate(r["method"], (r["R_th_max_K_W"], r["objective_K"]),
                    textcoords="offset points", xytext=(4, 3), fontsize=6.5)
    ax.set_xlabel("R_th from max temperature [K/W]")
    ax.set_ylabel("J_hotspot [K]")
    ax.set_title("the two objectives are proportional on this problem, so the "
                 "choice of J does not change the ranking")
    ax.grid(alpha=0.25)
    fig.suptitle("R_th vs hotspot (DEMO / NOT OFFICIAL)", fontsize=10, y=1.03)
    return _save(fig, path)


def fig_design_gallery(designs: dict[str, np.ndarray], geom, path) -> list[str]:
    if not _MPL:
        return []
    if not designs:
        return unavailable(path, "no designs saved")
    keys = list(designs)
    n = min(len(keys), 8)
    ny, nx = geom.ny, geom.nx
    des = geom.design.reshape(ny, nx)
    fs = geom.fixed_solid.reshape(ny, nx)
    fv = geom.fixed_void.reshape(ny, nx)
    src = geom.source.reshape(ny, nx)
    fig, axes = plt.subplots(1, n, figsize=(2.35 * n, 3.3), squeeze=False)
    for ax, k in zip(axes[0], keys[:n]):
        f = (np.asarray(designs[k], dtype=float).reshape(ny, nx) >= 0.5).astype(float)
        img = np.ones((ny, nx, 3))
        img[des] = [0.90, 0.93, 0.97]            # design domain, empty
        img[fs] = [0.45, 0.48, 0.52]             # fixed solid structure
        img[fv] = [0.97, 0.97, 0.97]             # obstacle / keep-out
        solid = des & (f >= 0.5)
        img[solid] = [0.10, 0.22, 0.42]          # optimised material
        img[src] = [0.75, 0.20, 0.18]            # heat source
        ax.imshow(img, origin="lower", aspect="auto")
        fill = float(f[des].mean()) if des.any() else 0.0
        ax.set_title(f"{k.replace('heuristic:', '')}\nfill={fill:.3f}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("v3 lattice designs at one volume budget — dark = material, "
                 "red = die (DEMO / NOT OFFICIAL)", fontsize=9.5, y=1.06)
    return _save(fig, path)


def fig_rule_vs_optimiser(bench: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not bench:
        return unavailable(path, "v3_benchmark.json missing")
    rows = sorted(bench["rows"], key=lambda r: r["objective_K"])
    names = [r["method"] for r in rows]
    J = [r["objective_K"] for r in rows]
    cols = {"heuristic": COLORS[5], "reference": COLORS[4], "control": COLORS[3]
            }.get
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.barh(range(len(rows)), J,
            color=[cols(r["class"], COLORS[1]) for r in rows], height=0.72)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(names, fontsize=7.5)
    ax.invert_yaxis()
    bh = bench["best_heuristic"]
    ax.axvline(bh["objective_K"], ls="--", lw=1.2, color=COLORS[5])
    ax.text(bh["objective_K"], -0.7, f" best rule: {bh['name']}",
            fontsize=7, color=COLORS[5])
    ax.set_xlabel("J_hotspot [K]  (lower is better)")
    ax.set_title(f"strong baselines on one grid, one volume\n"
                 f"layout gain = {bench['layout_gain_K']:.3f} K, "
                 f"optimiser spread = {bench['optimiser_spread_K']:.3f} K")
    ax.grid(alpha=0.2, axis="x")
    fig.suptitle("rule-based vs PDE-search layouts (DEMO / NOT OFFICIAL)", fontsize=10, y=1.03)
    return _save(fig, path)


def fig_gain_waterfall(layout: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not layout:
        return unavailable(path, "v3_layout.json missing")
    steps = layout["decomposition"]
    labels = ["connectivity", "path count", "width/length", "rule shape",
              "true topology"]
    vals = [s["gain_K"] for s in steps]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    run = 0.0
    for i, (lab, v) in enumerate(zip(labels, vals)):
        ax.bar(i, v, bottom=run, color=COLORS[0] if i < 4 else COLORS[1],
               width=0.62)
        ax.text(i, run + v / 2, f"{v:+.3f}", ha="center", va="center",
                color="w", fontsize=8)
        run += v
    ax.bar(len(vals), run, color=COLORS[2], width=0.62)
    ax.text(len(vals), run / 2, f"{run:.3f}", ha="center", va="center",
            color="w", fontsize=8)
    ax.set_xticks(range(len(vals) + 1))
    ax.set_xticklabels(labels + ["total"], fontsize=8, rotation=18)
    ax.set_ylabel("gain vs unconnected baseline [K]")
    u = layout.get("numerical_uncertainty_K")
    r = layout.get("gain_to_uncertainty_ratio")
    ax.set_title("where the improvement comes from (every rung at equal volume)\n"
                 f"true topology = {layout['layout_gain_K']:.3f} K, "
                 f"uncertainty = {u:.4f} K, ratio = "
                 f"{'n/a' if r is None else f'{r:.1f}'}", fontsize=9.5)
    ax.grid(alpha=0.2, axis="y")
    fig.suptitle("layout-gain decomposition (DEMO / NOT OFFICIAL)", fontsize=10,
                 y=1.02)
    return _save(fig, path)


def fig_conditions(cond: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not cond:
        return unavailable(path, "v3_conditions.json missing")
    M = np.array(cond["cross_evaluation_K"]["matrix"], dtype=float)
    ids = cond["cross_evaluation_K"]["ids"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    im = axes[0].imshow(M, cmap="magma")
    axes[0].set_xticks(range(len(ids))); axes[0].set_xticklabels(ids, rotation=45,
                                                                 fontsize=7)
    axes[0].set_yticks(range(len(ids))); axes[0].set_yticklabels(ids, fontsize=7)
    axes[0].set_xlabel("evaluated in case"); axes[0].set_ylabel("design from case")
    axes[0].set_title("cross-evaluation J [K]")
    fig.colorbar(im, ax=axes[0])
    P = np.array(cond["cross_evaluation_K"]["penalty_vs_own_case_K"], dtype=float)
    im2 = axes[1].imshow(P, cmap="RdBu_r", vmin=-abs(P).max(), vmax=abs(P).max())
    axes[1].set_xticks(range(len(ids))); axes[1].set_xticklabels(ids, rotation=45,
                                                                 fontsize=7)
    axes[1].set_yticks(range(len(ids))); axes[1].set_yticklabels(ids, fontsize=7)
    axes[1].set_title(f"penalty vs own-case optimum (max {cond['max_penalty_K']:.3f} K, "
                      f"{100 * (cond.get('relative_max_penalty') or 0):.2f} %)")
    fig.colorbar(im2, ax=axes[1])
    fig.suptitle("does the optimal layout depend on the load case? "
                 "(DEMO / NOT OFFICIAL)", fontsize=10, y=1.03)
    return _save(fig, path)


def fig_admission(adm: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not adm:
        return unavailable(path, "v3_admission.json missing")
    res = adm["criteria_results"]
    keys = list(res)
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    for i, k in enumerate(keys):
        ok = res[k]["status"] == "PASS"
        ax.barh(i, 1.0, color=COLORS[2] if ok else COLORS[1], height=0.62)
        ax.text(0.02, i, f"{k}  {res[k]['status']}", va="center", color="w",
                fontsize=9, fontweight="bold")
        ax.text(1.02, i, adm["criteria_definitions"][k]["rule"], va="center",
                fontsize=7)
    ax.set_xlim(0, 3.4); ax.set_yticks([]); ax.invert_yaxis()
    ax.set_title(f"RL admission: {adm['overall']}  "
                 f"(SAC authorised: {adm['sac_authorised']})")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xticks([])
    fig.suptitle("C1-C5 gate for model v3 (DEMO / NOT OFFICIAL)", fontsize=10, y=1.03)
    return _save(fig, path)
