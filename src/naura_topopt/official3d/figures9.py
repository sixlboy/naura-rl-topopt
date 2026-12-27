"""Phase-9 figures (matplotlib, headless)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from . import materials

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 130,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    fig.tight_layout()
    fig.savefig(p)
    plt.close(fig)
    return p


def _midplane(grid, field, axis=0):
    i = grid.shape[axis] // 2
    return np.take(field, i, axis=axis).T


def fig_geometry(grid, spec, out: Path):
    fig = plt.figure(figsize=(9.6, 4.2))
    ax = fig.add_subplot(121, projection="3d")
    m = grid.mask
    ax.voxels(m, facecolors="#b9c6d6", edgecolor="#7b8b9e", linewidth=0.15)
    fixed = grid.meta.get("fixed")
    if fixed is not None and fixed.any():
        ax.voxels(fixed, facecolors="#c0392b", edgecolor="#7b1f14", linewidth=0.3)
    ax.set_xlabel("x [cell]")
    ax.set_ylabel("y [cell]")
    ax.set_zlabel("z [cell]")
    ax.set_title(f"initial billet: D {spec.diameter_m*1e3:.1f} mm x "
                 f"H {spec.height_m*1e3:.1f} mm\n"
                 f"envelope D {spec.envelope_diameter_m*1e3:.1f} mm "
                 f"(ENVELOPE_UNVERIFIED)", fontsize=9)
    ax.view_init(elev=18, azim=-58)

    ax2 = fig.add_subplot(122)
    h = grid.h
    z = (np.arange(grid.shape[2]) + 0.5) * h * 1e3
    xc = ((np.arange(grid.shape[0]) + 0.5) * h - 0.5 * grid.shape[0] * h) * 1e3
    sec = m[:, grid.shape[1] // 2, :]            # (nx, nz): C[Y, X]
    ax2.pcolormesh(z, xc, sec, cmap="Blues", shading="nearest")
    ax2.axhline(0.5 * spec.diameter_m * 1e3, color="k", lw=0.6, ls="--")
    ax2.axhline(-0.5 * spec.diameter_m * 1e3, color="k", lw=0.6, ls="--")
    ax2.set_xlabel("z [mm]")
    ax2.set_ylabel("x [mm]")
    ax2.set_title(f"mid-plane section (h = {h*1e3:.2f} mm)\n"
                  f"V = {grid.volume*1e9:.1f} mm3, "
                  f"{grid.n_cells} cells", fontsize=9)
    ax2.set_aspect("equal")
    return _save(fig, out, "phase9_01_geometry.png")


def fig_area_model(geom, spec, out: Path):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    rows = geom["rows"]
    h = [r["h_m"] * 1e3 for r in rows]
    raw = [r["area_raw_m2"] * 1e6 for r in rows]
    cor = [r["lateral_area_subcell_m2"] * 1e6 for r in rows]
    ana = spec.lateral_area_m2 * 1e6
    ax.plot(h, raw, "o--", label="raw staircase area")
    ax.plot(h, cor, "s-", label="sub-cell corrected")
    ax.axhline(ana, color="k", lw=1.2, ls=":", label=f"analytic {ana:.1f} mm2")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("solver cell size h [mm]")
    ax.set_ylabel("lateral area [mm$^2$]")
    ax.set_title("voxel surface area: raw vs sub-cell corrected", fontsize=9)
    ax.legend(fontsize=8)
    for x, y in zip(h, cor):
        ax.annotate(f"{100*(y/ana-1):+.1f}%", (x, y), textcoords="offset points",
                    xytext=(0, -12), fontsize=7, ha="center", color="C1")
    return _save(fig, out, "phase9_02_area_model.png")


def fig_electric(grid, sol, out: Path):
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.9))
    nx, ny, nz = grid.shape
    V = np.full(grid.shape, np.nan)
    V[grid.mask] = sol.V[sol.idx[grid.mask]]
    axs[0].pcolormesh(_midplane(grid, V), cmap="coolwarm")
    axs[0].set_title(f"potential V on the x mid-plane\n"
                     f"U = {sol.voltage_V:.3g} V, I = {sol.current_A:.3e} A", fontsize=9)
    axs[0].set_xlabel("z")
    axs[0].set_ylabel("y")
    axs[0].set_aspect("equal")

    Q = np.where(grid.mask, sol.q_joule, np.nan)
    pc = axs[1].pcolormesh(_midplane(grid, Q), cmap="inferno",
                           norm=LogNorm(vmin=max(np.nanmax(Q) * 1e-6, 1e-30),
                                        vmax=np.nanmax(Q)))
    fig.colorbar(pc, ax=axs[1], label="q [W per cell]")
    axs[1].set_title(f"Joule heat density\nP = {sol.power_W:.3e} W, "
                     f"R = {sol.resistance_Ohm:.4e} Ohm", fontsize=9)
    axs[1].set_xlabel("z")
    axs[1].set_ylabel("y")
    axs[1].set_aspect("equal")
    return _save(fig, out, "phase9_03_electric.png")


def fig_radiation(rad, sol, out: Path):
    """Where the radiative power actually leaves, and how it splits by band."""
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.9))
    f = rad.facets
    z = f.centers[:, 2] * 1e3
    phi = np.degrees(np.arctan2(f.centers[:, 1], f.centers[:, 0]))
    q = sol.q_net_W / np.maximum(f.areas, 1e-30) / 1e4
    sc = axs[0].scatter(z, q, c=phi, s=7, cmap="twilight", vmin=-180, vmax=180)
    fig.colorbar(sc, ax=axs[0], label="azimuth [deg]")
    axs[0].set_xlabel("z [mm]")
    axs[0].set_ylabel("net radiative flux [W/cm$^2$]")
    axs[0].set_title(f"net flux per facet (time-mean $\\epsilon$ from the two-band "
                     f"split)\nP(0-3um) = {sol.P_net_band1_W:.2f} W, "
                     f"P(tot) = {sol.P_net_W:.2f} W", fontsize=9)

    labels = ["emitted", "absorbed", "net", "of which 0-3 um", "lost to\nown surface"]
    vals = [sol.P_emit_W, sol.P_absorbed_W, sol.P_net_W, sol.P_net_band1_W,
            sol.occlusion_loss_W]
    cols = ["#c0392b", "#2980b9", "#27ae60", "#8e44ad", "#7f8c8d"]
    y = np.arange(len(labels))
    axs[1].barh(y, vals, color=cols)
    axs[1].set_yticks(y)
    axs[1].set_yticklabels(labels, fontsize=8)
    axs[1].invert_yaxis()
    axs[1].set_xlabel("power [W]")
    for yy, v in zip(y, vals):
        axs[1].text(v, yy, f"  {v:.2f}", va="center", fontsize=7.5)
    axs[1].set_xlim(0, max(vals) * 1.28)
    axs[1].set_title(f"radiation budget: eps_eff(0-3um) = {sol.eps_eff_band1:.3f}\n"
                     f"self-occlusion loses {100*sol.occlusion_loss_fraction:.1f}% "
                     f"of band 1", fontsize=9)
    return _save(fig, out, "phase9_04_radiation.png")


def fig_viewfactor(vf_rows, out: Path):
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.6))
    names = [r["label"] for r in vf_rows]
    num = [r["F_numeric"] for r in vf_rows]
    ana = [r["F_analytic"] for r in vf_rows]
    x = np.arange(len(names))
    axs[0].bar(x - 0.18, num, 0.36, label="ray traced")
    axs[0].bar(x + 0.18, ana, 0.36, label="analytic")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(names, fontsize=8)
    axs[0].set_ylabel("view factor")
    axs[0].legend(fontsize=8)
    axs[0].set_title("plate-to-plate view factor", fontsize=9)

    occl = [r for r in vf_rows if "shielded" in r["label"].lower()
            or "unshielded" in r["label"].lower()]
    if occl:
        axs[1].bar([r["label"] for r in occl], [max(r["F_numeric"], 1e-12)
                                                for r in occl],
                   color=["#c0392b", "#27ae60"][:len(occl)])
        axs[1].set_yscale("log")
        axs[1].set_ylabel("view factor (log)")
        axs[1].set_title("shield test: geometric occlusion", fontsize=9)
        axs[1].tick_params(axis="x", labelsize=8)
    return _save(fig, out, "phase9_05_viewfactor.png")


def fig_temperature(grid, T, out: Path, title: str):
    """Field plot plus the *deviation* from the minimum, because tungsten makes
    the absolute span tiny and a plot of 2902..2914 K hides the whole story."""
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.6))
    Tm = np.where(grid.mask, T, np.nan)
    tmin = float(np.nanmin(Tm))
    pc = axs[0].pcolormesh(_midplane(grid, Tm - tmin), cmap="inferno",
                           shading="nearest")
    fig.colorbar(pc, ax=axs[0], label="T - T_min [K]")
    axs[0].set_title(f"{title}\nabsolute span only "
                     f"{tmin:.0f}-{float(np.nanmax(Tm)):.0f} K", fontsize=9)
    axs[0].set_xlabel("z")
    axs[0].set_ylabel("y")
    axs[0].set_aspect("equal")

    z = (np.arange(grid.shape[2]) + 0.5) * grid.h * 1e3
    ny = grid.shape[1] // 2
    axs[1].plot(z, Tm[grid.shape[0] // 2, ny, :] - tmin, "-o", ms=2.5)
    axs[1].set_xlabel("z [mm]")
    axs[1].set_ylabel("T - T_min [K]")
    axs[1].set_title("along the axis", fontsize=9)

    xc = ((np.arange(grid.shape[0]) + 0.5) * grid.h - 0.5 * grid.shape[0] * grid.h) * 1e3
    jz = grid.shape[2] // 2
    axs[2].plot(xc, Tm[:, ny, jz] - tmin, "-s", ms=2.5, color="C1")
    axs[2].set_xlabel("x [mm] at mid-height")
    axs[2].set_ylabel("T - T_min [K]")
    axs[2].set_title(f"across the radius\npeak-to-peak {np.nanmax(Tm)-tmin:.1f} K",
                     fontsize=9)
    return _save(fig, out, "phase9_06_temperature.png")


def fig_convergence(rows, spec, out: Path):
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.5))
    h = [r["h_mm"] for r in rows]
    axs[0].plot(h, [r["R_Ohm"] for r in rows], "o-")
    axs[0].axhline(materials.rho_e(300.0) * spec.height_m / spec.end_area_m2,
                   color="k", ls=":", lw=1, label="continuum rho H/A")
    axs[0].set_xscale("log")
    axs[0].invert_xaxis()
    axs[0].set_xlabel("h [mm]")
    axs[0].set_ylabel("R [Ohm]")
    axs[0].legend(fontsize=7)
    axs[0].set_title("DC resistance", fontsize=9)

    axs[1].plot(h, [r["P_band1_W"] for r in rows], "s-", color="C3")
    axs[1].set_xscale("log")
    axs[1].invert_xaxis()
    axs[1].set_xlabel("h [mm]")
    axs[1].set_ylabel("P(0-3um) at 2800 K [W]")
    axs[1].set_title("band-1 radiative power", fontsize=9)

    axs[2].plot(h, [100 * r["area_err_vs_analytic"] for r in rows], "^-",
                color="C2")
    axs[2].axhline(0, color="k", lw=0.8)
    axs[2].set_xscale("log")
    axs[2].invert_xaxis()
    axs[2].set_xlabel("h [mm]")
    axs[2].set_ylabel("area error [%]")
    axs[2].set_title("surface area vs analytic", fontsize=9)
    return _save(fig, out, "phase9_07_convergence.png")


def fig_evaporation(audit, out: Path):
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    T = np.linspace(1800, 3100, 400)
    for variant, style in (("official_literal", "r--"), ("physical_sign", "b-")):
        y = materials.evaporation_rate_g_cm2_s(T, variant)
        ax.plot(T, np.clip(y, 1e-40, 1e40), style,
                label=f"{variant} (B={materials.EVAPORATION_VARIANTS[variant]['B']:+.3e})")
    obs = np.array([[r["T_K"], r["figure1_reading_g_cm2_s"]] for r in audit["rows"]])
    ax.plot(obs[:, 0], obs[:, 1], "ko", ms=7, label="official figure 1 readings")
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 1e36)
    ax.set_xlabel("T [K]")
    ax.set_ylabel("evaporation rate [g cm$^{-2}$ s$^{-1}$]")
    ax.set_title("official evaporation formula: the printed sign is unusable", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    ax.axvspan(materials.T_MELT_K, 3300, color="grey", alpha=0.15)
    return _save(fig, out, "phase9_08_evaporation.png")


def fig_headroom(head, spec, out: Path):
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    L = np.logspace(-3, 2.0, 200)
    rho = head["rho_e_Ohm_m"]
    R = rho * L ** 2 / spec.volume_m3
    ax.loglog(L, R, "b-", label="R = rho L$^2$/V  (fixed volume)")
    ax.axhline(head["R_required_Ohm"], color="r", ls="--",
               label=f"needed for {head['power_target_W']:.0f} W "
                     f"({head['R_required_Ohm']:.2f} Ohm)")
    ax.axhline(head["R_solid_billet_Ohm"], color="k", ls=":",
               label=f"solid billet ({head['R_solid_billet_Ohm']:.2e} Ohm)")
    ax.axvline(head["path_length_max_m"], color="g", ls="-.",
               label=f"L_max = V/h$^2$ = {head['path_length_max_m']:.1f} m")
    ax.set_xlabel("electrical path length L [m]")
    ax.set_ylabel("resistance [Ohm]")
    ax.set_title("resistance headroom at fixed material volume", fontsize=9)
    ax.legend(fontsize=7)
    return _save(fig, out, "phase9_09_headroom.png")


def fig_over_temperature(bound, out: Path):
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    U = np.logspace(-2, 2.2, 240)
    T = [materials.equilibrium_temperature((u ** 2 / bound["resistance_300K_Ohm"])
                                           / bound["radiating_area_m2"])
         for u in U]
    ax.loglog(U, T, "b-")
    ax.axvline(100.0, color="r", ls="--", label="official 100 V")
    ax.axhline(3273.15, color="k", ls=":", label="3000 degC limit")
    ax.axhline(materials.T_MELT_K, color="grey", ls="-.",
               label="W melting point 3695 K")
    ax.set_ylim(300, 1e6)
    ax.set_xlabel("terminal voltage [V]")
    ax.set_ylabel("equilibrium surface temperature [K]")
    ax.set_title("the solid billet at 100 V has no solution below 3273 K", fontsize=9)
    ax.legend(fontsize=7)
    ax.annotate(f"{bound['power_over_capacity']:.0f}x the radiative capacity",
                xy=(100, 3e5), xytext=(2.2, 2e5), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    return _save(fig, out, "phase9_10_over_temperature.png")


def fig_ripple(rip, out: Path):
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4))
    x = np.linspace(0, rip["period_m"] * 2, 400)
    y = 0.5 * rip["amplitude_m"] * np.sin(2 * np.pi * x / rip["period_m"])
    axs[0].plot(x * 1e6, y * 1e6, "b-")
    axs[0].axhline(0, color="k", lw=0.8, ls=":")
    axs[0].set_xlabel("along the surface [um]")
    axs[0].set_ylabel("height [um]")
    axs[0].set_title(f"official ripple: amp {rip['amplitude_m']*1e6:.0f} um, "
                     f"period {rip['period_m']*1e6:.0f} um\n"
                     f"area ratio {rip['area_ratio_analytic']:.3f}", fontsize=9)
    axs[1].bar(["model", "analytic"],
               [rip["area_ratio_model"], rip["area_ratio_analytic"]],
               color=["#4c72b0", "#95a5a6"])
    axs[1].axhline(1.0, color="k", ls=":", lw=1)
    axs[1].set_ylabel("area ratio (rippled / flat)")
    axs[1].set_title(f"unit cell at h={rip['h_m']*1e6:.0f} um "
                     f"({rip['cells_per_period']:.1f} cells/period)", fontsize=9)
    return _save(fig, out, "phase9_11_ripple.png")


def fig_resistance_references(mesh_rows, out: Path):
    """1-D series reference vs the 3-D solve vs the closed form.

    The point of the figure is that the closed form is *not* the answer the
    governing equation gives: it is the answer a 1-D model gives.  Both are
    plotted, and the gap between them is the part of the resistance that comes
    from current having to turn.
    """
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.7))
    amps = sorted({r["amplitude"] for r in mesh_rows})
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, max(len(amps), 1)))
    for a, c in zip(amps, colors):
        rows = sorted([r for r in mesh_rows if r["amplitude"] == a],
                      key=lambda r: -r["h_m"])
        h = [r["h_m"] * 1e3 for r in rows]
        axs[0].plot(h, [r["R_over_billet"] for r in rows], "o-", color=c,
                    label=f"3-D FV, a={a:+.2f}")
        axs[0].plot(h, [r["R_series_over_billet"] for r in rows], "s--", color=c,
                    alpha=0.55, ms=4)
        axs[0].axhline(rows[0]["R_analytic_over_billet"], color=c, ls=":", lw=1)
    axs[0].set_xscale("log")
    axs[0].invert_xaxis()
    axs[0].set_xlabel("solver cell size h [mm]")
    axs[0].set_ylabel("R / R_billet")
    axs[0].set_title("solid: 3-D FV   dashed: 1-D series   dotted: closed form",
                     fontsize=9)
    axs[0].legend(fontsize=7)

    for a, c in zip(amps, colors):
        rows = sorted([r for r in mesh_rows if r["amplitude"] == a],
                      key=lambda r: -r["h_m"])
        axs[1].plot([r["h_m"] * 1e3 for r in rows],
                    [100 * r["three_d_excess"] for r in rows], "o-", color=c,
                    label=f"a={a:+.2f}")
    axs[1].axhline(0, color="k", lw=1)
    axs[1].set_xscale("log")
    axs[1].invert_xaxis()
    axs[1].set_xlabel("solver cell size h [mm]")
    axs[1].set_ylabel("(R_3d / R_series - 1) [%]")
    axs[1].set_title("3-D excess over the 1-D reference\n"
                     "must stay positive and must not vanish with h", fontsize=9)
    axs[1].legend(fontsize=7)
    return _save(fig, out, "phase9_12_resistance_references.png")


# ---------------------------------------------------------------------------
# one entry point
# ---------------------------------------------------------------------------
def render_all(root: Path, out: Path | None = None) -> list[Path]:
    """Regenerate every phase-9 figure from the JSON artifacts only."""
    import json

    from . import phase9 as P
    from .radiation import RadiationModel
    from .spec import default_spec

    data = P.load_all(root)
    spec = default_spec()
    out = Path(out) if out else Path(root) / "phase9" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figs: list[Path] = []

    g = P._billet(spec, 0.25e-3)
    figs.append(fig_geometry(g, spec, out))
    if "geometry" in data:
        figs.append(fig_area_model(data["geometry"], spec, out))

    g5 = P._billet(spec)
    sol = None
    try:
        from . import electric as el
        sol = el.solve_electric(g5, 1.0)
        figs.append(fig_electric(g5, sol, out))
    except Exception:                                   # pragma: no cover
        pass

    if "thermal" in data:
        from .coupled import solve_prescribed_power
        rad = RadiationModel(g5, n_rays=96, seed=3)
        op = solve_prescribed_power(g5, spec, 300.0, rad=rad)
        figs.append(fig_temperature(g5, op.T, out,
                                    f"prescribed 300 W, T_max = {op.T_max_K:.0f} K "
                                    f"({op.T_max_C:.0f} degC)"))
        figs.append(fig_transient(data["thermal"]["transient"], out))
        if "radiation" in data:
            figs.append(fig_radiation(rad, rad.solve(op.T, spec.T_env_K), out))

    if "radiation" in data:
        figs.append(fig_viewfactor(data["radiation"]["view_factor_benchmarks"], out))

    if "verify" in data and data["verify"].get("mesh_rows"):
        figs.append(fig_convergence(data["verify"]["mesh_rows"], spec, out))

    if "eval" in data and data["eval"].get("resistance_mesh_table"):
        figs.append(fig_resistance_references(data["eval"]["resistance_mesh_table"], out))

    if "evaporation" in data:
        figs.append(fig_evaporation(data["evaporation"]["audit"], out))
        figs.append(fig_ripple(data["evaporation"]["ripple_unit_cell"], out))

    if "electric" in data:
        figs.append(fig_headroom(data["electric"]["headroom"], spec, out))
        figs.append(fig_over_temperature(data["electric"]["feasibility_bound"], out))
    return figs


def fig_transient(tr: dict, out: Path):
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    hist = tr["history"]
    t = hist.get("t_s") or hist.get("t") or []
    T = hist.get("T_max") or []
    if t and T:
        ax.plot(t, T, "-o", ms=3)
    ax.axhline(3273.15, color="k", ls=":", label="3000 degC limit")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("T_max [K]")
    ax.set_title(f"transient response, steady reached: {tr['steady_reached']}",
                 fontsize=9)
    ax.legend(fontsize=8)
    return _save(fig, out, "phase9_13_transient.png")
