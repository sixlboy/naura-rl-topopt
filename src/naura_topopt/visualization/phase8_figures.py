"""Phase-8 figures.  Every panel is drawn from a real run artifact.

If the artifact is missing the panel says DATA UNAVAILABLE — nothing is
smoothed into existence.  All numbers come from the JSON that the corresponding
command wrote, so a figure can always be traced back to a run.

Panels
------
 1  v4 geometry and thermal boundary conditions
 2  multi-source condition family (the 15 frozen cases)
 3  left/right sink switching
 4  temperature fields per condition
 5  optimal topology per condition
 6  topology IoU matrix
 7  cross-case performance matrix
 8  specialised vs common design
 9  worst-case performance change
10  PDE cost vs performance
11  RL admission status
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .plots import COLORS, _MPL, _save, plt, unavailable

__all__ = [
    "fig_geometry", "fig_conditions", "fig_sink_switch", "fig_fields",
    "fig_topologies", "fig_iou", "fig_cross_matrix", "fig_specialised_vs_common",
    "fig_worst_case", "fig_pde_vs_performance", "fig_admission",
]


def _mask_rgb(geom) -> np.ndarray:
    ny, nx = geom.ny, geom.nx
    img = np.ones((ny, nx, 3))
    img[geom.design.reshape(ny, nx)] = [0.62, 0.74, 0.88]
    img[geom.fixed_solid.reshape(ny, nx)] = [0.35, 0.35, 0.35]
    img[geom.fixed_void.reshape(ny, nx)] = [0.95, 0.95, 0.95]
    img[geom.source.reshape(ny, nx)] = [0.72, 0.16, 0.16]
    img[np.asarray(geom.eval_surface).reshape(ny, nx)] = [0.95, 0.55, 0.15]
    c = getattr(geom, "cold", None)
    if c is not None and np.any(c):
        img[np.asarray(c).reshape(ny, nx)] = [0.16, 0.42, 0.65]
    return img


def _design_overlay(geom, f, ax) -> None:
    ny, nx = geom.ny, geom.nx
    img = _mask_rgb(geom)
    d = np.asarray(f, dtype=float).reshape(ny, nx)
    solid = (d >= 0.5) & np.asarray(geom.design).reshape(ny, nx)
    img[solid] = [0.12, 0.12, 0.12]
    ax.imshow(img, origin="lower", aspect="auto", interpolation="nearest")


# ---------------------------------------------------------------- 1 geometry
def fig_geometry(cfg, path) -> list[str]:
    if not _MPL:
        return []
    from ..physics import model_v4 as M
    from ..physics.cases_v4 import load_conditions
    conds = load_conditions(cfg)
    sym = next(c for c in conds if c.id == "A6-uniform")
    case = M.make_case(cfg, cfg.p8.working_cells, sym)
    g = case.geom
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    axes[0].imshow(_mask_rgb(g), origin="lower", aspect="auto",
                   interpolation="nearest")
    axes[0].set_title("v4 geometry (30 die slots -> 3, dual switchable sinks)")
    axes[0].set_xlabel("lattice column (4 mm)"); axes[0].set_ylabel("row")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[
        Patch(color=[0.62, 0.74, 0.88], label="design domain"),
        Patch(color=[0.35, 0.35, 0.35], label="fixed solid (must keep)"),
        Patch(color=[0.95, 0.95, 0.95], label="fixed void"),
        Patch(color=[0.72, 0.16, 0.16], label="heat source (active dies)"),
        Patch(color=[0.95, 0.55, 0.15], label="working surface"),
        Patch(color=[0.16, 0.42, 0.65], label="wall metal (Robin face)"),
    ], loc="upper center", ncol=3, fontsize=7, framealpha=0.9)

    # right: the Robin groups actually applied
    names, gtot, nodes = [], [], []
    for grp in case.solver.robin:
        names.append(grp["name"]); gtot.append(grp["g_total"])
        nodes.append(int(grp["idx"].size))
    y = np.arange(len(names))
    axes[1].barh(y, gtot, color=COLORS[:len(names)], height=0.5)
    for i, (v, n) in enumerate(zip(gtot, nodes)):
        axes[1].text(v * 1.01, i, f"{v:.2f} W/K on {n} nodes",
                     va="center", fontsize=8)
    axes[1].set_yticks(y); axes[1].set_yticklabels(names)
    axes[1].set_xlabel("equivalent conductance h*A [W/K]")
    axes[1].set_title(f"Robin boundary groups (T_inf = "
                      f"{cfg.p8.T_coolant_K:.0f} K, A = "
                      f"{cfg.p8.wall_area_m2 * 1e4:.1f} cm^2)")
    axes[1].set_xlim(0, max(gtot) * 1.45 if gtot else 1)
    return _save(fig, path)


# -------------------------------------------------------------- 2 conditions
def fig_conditions(cfg, path) -> list[str]:
    if not _MPL:
        return []
    from ..physics.cases_v4 import load_conditions, load_splits
    conds = load_conditions(cfg)
    splits = load_splits(cfg, conds)
    where = {m: k for k, v in splits.items() for m in v}
    ids = [c.id for c in conds]
    P = np.array([[c.sources_W[k] for c in conds] for k in range(3)])
    fig, axes = plt.subplots(2, 1, figsize=(12.6, 6.4),
                             gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax = axes[0]
    bottom = np.zeros(len(ids))
    for k in range(3):
        ax.bar(range(len(ids)), P[k], bottom=bottom,
               color=COLORS[k], label=f"die {k + 1}")
        bottom += P[k]
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels([f"{i}\n{where.get(i, '?')}" for i in ids],
                       rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("die power [W]")
    ax.set_title("frozen condition family: A = position at constant total, "
                 "B = total power, C = sink switching")
    ax.legend(ncol=3, fontsize=8)
    for fam, col in (("source_position", "#2E5A88"), ("total_power", "#3C8C5A"),
                     ("sink_switch", "#C88A2A")):
        idx = [i for i, c in enumerate(conds) if c.family == fam]
        if idx:
            ax.axvspan(min(idx) - 0.5, max(idx) + 0.5, color=col, alpha=0.07)
    ax2 = axes[1]
    tot = [c.total_power_W for c in conds]
    ax2.plot(range(len(ids)), tot, "o-", color=COLORS[0], lw=1.2)
    for i, c in enumerate(conds):
        ax2.annotate(f"{c.total_power_W:.3g}", (i, tot[i]), fontsize=6,
                     ha="center", va="bottom")
    ax2.set_xticks(range(len(ids))); ax2.set_xticklabels([])
    ax2.set_ylabel("total power [W]")
    ax2.set_title("total input power per condition (A is flat by construction, "
                  "B carries the magnitude, C varies only the sinks)", fontsize=9)
    return _save(fig, path)


# ------------------------------------------------------------- 3 sink switch
def fig_sink_switch(audit: dict[str, Any], path) -> list[str]:
    """Per-wall heat rejection for every condition (shows the switching).

    Requires ``v4_audit.json`` because W4 is the only place where the per-wall
    split is recorded for every condition.
    """
    if not _MPL:
        return []
    if not audit:
        return unavailable(path, "v4_audit.json missing — run v4-audit first")
    w4 = None
    for c in audit.get("checks_v4_specific", []):
        if c["id"] == "W4":
            w4 = c["detail"]["per_condition"]
    if not w4:
        return unavailable(path, "audit check W4 has no per-condition detail")
    ids = list(w4)
    left = [w4[k].get("out_left_W") or 0.0 for k in ids]
    right = [w4[k].get("out_right_W") or 0.0 for k in ids]
    fig, ax = plt.subplots(figsize=(12.2, 4.2))
    x = np.arange(len(ids))
    ax.bar(x, left, color=COLORS[0], label="rejected at left cold plate")
    ax.bar(x, right, bottom=left, color=COLORS[2],
           label="rejected at right cold plate")
    ax.plot(x, [w4[k]["heat_in_W"] for k in ids], "k_", ms=16,
            label="total injected power")
    ax.set_xticks(x); ax.set_xticklabels(ids, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("heat [W]")
    ax.set_title("where the heat actually leaves (Robin split per condition); "
                 "a switched-off sink receives exactly zero")
    ax.legend(fontsize=8)
    return _save(fig, path)


# ----------------------------------------------------------------- 4 fields
def fig_fields(cfg, outdir: Path, path) -> list[str]:
    if not _MPL:
        return []
    from ..physics import model_v4 as M
    from ..physics.cases_v4 import load_conditions
    conds = load_conditions(cfg)
    pick = [c for c in conds if c.id in
            ("A1-left", "A2-right", "A3-center", "A6-uniform",
             "B3-high", "C1-left-only")]
    if not pick:
        return unavailable(path, "conditions missing")
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.0))
    for ax, c in zip(axes.ravel(), pick):
        case = M.make_case(cfg, cfg.p8.verify_cells, c)
        f = M.best_lattice_design(cfg, c) if hasattr(M, "best_lattice_design") \
            else M.full_design(cfg, c)
        sol = case.solve(f)
        ny, nx = case.geom.ny, case.geom.nx
        T = sol.T.reshape(ny, nx) - float(cfg.p8.T_coolant_K)
        im = ax.imshow(T, origin="lower", aspect="auto", cmap="inferno")
        ax.set_title(f"{c.id}  P={c.total_power_W:.2f} W", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("temperature rise above the coolant [K] — full-solid design, "
                 "1 mm grid", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


# -------------------------------------------------------------- 5 topologies
def fig_topologies(cfg, outdir: Path, caseopt: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not caseopt:
        return unavailable(path, "v4_caseopt.json missing")
    from ..physics import model_v4 as M
    from ..physics.cases_v4 import load_conditions
    conds = {c.id: c for c in load_conditions(cfg)}
    ids = list(caseopt["conditions"])
    n = len(ids)
    ncol = 5
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.9 * ncol, 2.5 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.set_axis_off()
    for ax, cid in zip(axes, ids):
        e = caseopt["conditions"][cid]
        p = Path(outdir) / f"design_{cid}__{e['best_optimiser']['name']}.npy"
        if not p.exists():
            ax.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=7)
            ax.set_axis_off(); continue
        f = np.load(p)
        case = M.make_case(cfg, cfg.p8.working_cells, conds[cid])
        _design_overlay(case.geom, case.to_field(f), ax)
        ax.set_title(f"{cid}\nJ={e['best_optimiser']['objective_K']:.3f} K  "
                     f"{e['best_optimiser']['name']}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("optimal binary topology per condition (black = solid, "
                 "same material budget, same 1 mm evaluation grid)", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


# -------------------------------------------------------------------- 6 IoU
def fig_iou(cross: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not cross:
        return unavailable(path, "v4_cross.json missing")
    ids = cross["iou_matrix"]["ids"]
    Mx = np.array(cross["iou_matrix"]["matrix"], dtype=float)
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(Mx, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(ids))); ax.set_xticklabels(ids, rotation=60,
                                                       ha="right", fontsize=7)
    ax.set_yticks(range(len(ids))); ax.set_yticklabels(ids, fontsize=7)
    for i in range(len(ids)):
        for j in range(len(ids)):
            ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center",
                    fontsize=5.5,
                    color="white" if Mx[i, j] < 0.5 else "black")
    ax.set_xlabel("condition the design is evaluated in")
    ax.set_ylabel("condition the design was optimised for")
    ax.set_title(f"binary-layout IoU (mean off-diagonal "
                 f"{cross['mean_offdiag_iou']:.3f})", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, path)


# ------------------------------------------------------------ 7 cross matrix
def fig_cross_matrix(cross: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not cross:
        return unavailable(path, "v4_cross.json missing")
    ids = cross["regret_matrix_K"]["ids"]
    J = np.array(cross["objective_matrix_K"]["matrix"], dtype=float)
    R = np.array(cross["regret_matrix_K"]["matrix"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.0))
    for ax, Mx, t, cmap in ((axes[0], J, "J [K] re-solved in the evaluated "
                                              "condition", "magma"),
                            (axes[1], R, "regret vs that condition's own "
                                         "optimum [K]", "cividis")):
        im = ax.imshow(Mx, cmap=cmap)
        ax.set_xticks(range(len(ids)))
        ax.set_xticklabels(ids, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(ids))); ax.set_yticklabels(ids, fontsize=7)
        for i in range(len(ids)):
            for j in range(len(ids)):
                ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center",
                        fontsize=5.5,
                        color="white" if Mx[i, j] < np.nanpercentile(Mx, 60)
                        else "black")
        ax.set_title(t, fontsize=9)
        ax.set_xlabel("evaluated condition")
        ax.set_ylabel("condition the design was optimised for")
        fig.colorbar(im, ax=ax, fraction=0.046)
    mr = cross["max_regret"]
    fig.suptitle(f"cross-case performance: worst pair {mr['from']} -> {mr['on']} "
                 f"= {mr['value_K']:.3f} K, uncertainty {mr['uncertainty_K']:.3f} K "
                 f"(ratio {mr['ratio']:.0f})", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


# ------------------------------------------- 8 specialised vs common design
def fig_specialised_vs_common(robust: dict[str, Any], caseopt: dict[str, Any],
                              path) -> list[str]:
    if not _MPL:
        return []
    if not robust:
        return unavailable(path, "v4_robust.json missing")
    modes = robust.get("modes") or {}
    if not modes:
        return unavailable(path, "no robust modes recorded")
    names = list(modes)
    mean = [modes[k]["evaluation"]["mean_K"] for k in names]
    mx = [modes[k]["evaluation"]["max_K"] for k in names]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))
    ax = axes[0]
    x = np.arange(len(names)); w = 0.38
    ax.bar(x - w / 2, mean, w, color=COLORS[0], label="mean over conditions")
    ax.bar(x + w / 2, mx, w, color=COLORS[1], label="worst case")
    sp = robust.get("specialised") or {}
    if sp.get("available"):
        ax.axhline(sp["mean_best_per_condition_K"], ls="--", color=COLORS[2],
                   label="plan A: per-condition optimum (mean)")
        ax.axhline(sp["max_best_per_condition_K"], ls=":", color=COLORS[2],
                   label="plan A: per-condition optimum (max)")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right",
                                         fontsize=8)
    ax.set_ylabel("J [K]")
    ax.set_title("plan B (one fixed layout per aggregator) vs plan A "
                 "(one layout per condition)", fontsize=9)
    ax.legend(fontsize=7)

    ax2 = axes[1]
    if sp.get("available"):
        rm = np.array(sp["regret_matrix_K"]["matrix"], dtype=float)
        ids = sp["regret_matrix_K"]["ids"]
        im = ax2.imshow(rm, cmap="cividis")
        ax2.set_xticks(range(len(ids)))
        ax2.set_xticklabels(ids, rotation=60, ha="right", fontsize=7)
        ax2.set_yticks(range(len(ids))); ax2.set_yticklabels(ids, fontsize=7)
        ax2.set_title("regret of a case-specific design used elsewhere [K]",
                      fontsize=9)
        fig.colorbar(im, ax=ax2, fraction=0.046)
    else:
        ax2.text(0.5, 0.5, "plan A not available\n(run v4-caseopt first)",
                 ha="center", va="center", transform=ax2.transAxes, fontsize=10)
        ax2.set_axis_off()
    fig.tight_layout()
    return _save(fig, path)


# ------------------------------------------------------------ 9 worst case
def fig_worst_case(robust: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not robust:
        return unavailable(path, "v4_robust.json missing")
    modes = robust.get("modes") or {}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4))
    ax = axes[0]
    for i, (k, v) in enumerate(modes.items()):
        vals = v["evaluation"]["objectives_K"]
        ids = list(vals)
        ax.plot(range(len(ids)), [vals[c] for c in ids], "o-", ms=3,
                color=COLORS[i % len(COLORS)], label=k)
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels(ids, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("J [K]"); ax.legend(fontsize=7)
    ax.set_title("per-condition objective of each common design", fontsize=9)

    ax2 = axes[1]
    names = list(modes)
    worst = [modes[k]["evaluation"]["max_K"] for k in names]
    mean = [modes[k]["evaluation"]["mean_K"] for k in names]
    ax2.scatter(mean, worst, s=46, c=[COLORS[i % len(COLORS)]
                                      for i in range(len(names))])
    for i, n in enumerate(names):
        ax2.annotate(n, (mean[i], worst[i]), fontsize=7,
                     xytext=(4, 4), textcoords="offset points")
    ax2.set_xlabel("mean J over conditions [K]")
    ax2.set_ylabel("worst-case J [K]")
    ax2.set_title("the mean/worst-case trade-off frontier", fontsize=9)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


# -------------------------------------------------------- 10 PDE vs benefit
def fig_pde_vs_performance(caseopt: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not caseopt:
        return unavailable(path, "v4_caseopt.json missing")
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    seen: dict[str, dict[str, list]] = {}
    for cid, e in caseopt["conditions"].items():
        best = e["best_optimiser"]["objective_K"]
        for r in e["rows"]:
            seen.setdefault(r["method"], {"pde": [], "gain": []})
            seen[r["method"]]["pde"].append(r["pde_calls"])
            seen[r["method"]]["gain"].append(r["objective_K"] - best)
    for i, (m, d) in enumerate(seen.items()):
        x = np.array(d["pde"], dtype=float)
        y = np.array(d["gain"], dtype=float)
        xj = x + (np.arange(x.size) % 5) * 0.4          # de-overlap
        ax.scatter(xj, y, s=22, color=COLORS[i % len(COLORS)], label=m)
    ax.set_xlabel("PDE solves spent on this condition")
    ax.set_ylabel("excess over the best optimiser [K]")
    ax.set_title("cost vs performance (each point is one method on one "
                 "condition; 0 PDE methods sit on the left)", fontsize=9)
    ax.legend(fontsize=6.5, ncol=2)
    ax.grid(alpha=0.3)
    return _save(fig, path)


# ---------------------------------------------------------- 11 RL admission
def fig_admission(adm: dict[str, Any], path) -> list[str]:
    if not _MPL:
        return []
    if not adm:
        return unavailable(path, "v4_admission.json missing")
    res = adm["results"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4))
    ax = axes[0]
    names = list(res)
    vals = [res[k]["value"] if isinstance(res[k]["value"], (int, float))
            else 0.0 for k in names]
    cols = [COLORS[2] if res[k]["status"] == "PASS" else
            (COLORS[1] if res[k]["status"] == "FAIL" else COLORS[5])
            for k in names]
    ax.bar(range(len(names)), vals, color=cols)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{k}\n{res[k]['status']}" for k in names], fontsize=8)
    ax.set_yscale("symlog")
    ax.set_ylabel("measured value (units differ; see report)")
    ax.set_title(f"scale-free admission criteria — {adm['n_pass']}/{len(res)} PASS",
                 fontsize=9)
    for i, k in enumerate(names):
        txt = f"{vals[i]:.3g}\n{res[k]['unit']}"
        ax.text(i, vals[i], txt, rotation=0, fontsize=6, ha="center",
                va="bottom")
    ax2 = axes[1]
    q = adm.get("value_checks") or []
    ax2.axis("off")
    import textwrap
    lines = [f"VERDICT: {adm['verdict']}", ""]
    for c in q:
        body = textwrap.wrap(c["verdict"], 74) or [""]
        lines.append(f"{c['id']}: {body[0]}")
        lines += [f"     {b}" for b in body[1:]]
    lines += ["", f"SAC authorised: {adm['sac_authorised']}"]
    ax2.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=7.5,
             transform=ax2.transAxes, family="monospace")
    fig.tight_layout()
    return _save(fig, path)
