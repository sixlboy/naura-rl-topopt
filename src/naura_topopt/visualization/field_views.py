"""Per-structure field views: geometry, temperature, Joule heat, potential.

Every panel is drawn from a solved field or from a JSON artefact.  When a field
does not exist the module writes an explicit placeholder figure
(``DATA UNAVAILABLE`` / ``NO STEADY STATE SOLUTION``) instead of a blank or --
much worse -- a plausible-looking gradient.  A missing number must look missing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from . import render_3d as R

#: every figure in this phase carries this footer unless it is a real history
DEMO_FOOTER = "DEMO / NOT TRUE OPTIMIZATION TRAJECTORY"

CMAP_T = "inferno"
CMAP_Q = "magma"
CMAP_PHI = "coolwarm"


@dataclass
class Panel:
    """What was written, for the manifest and the HTML page."""

    key: str
    path: str
    status: str               # "OK" | "DATA UNAVAILABLE" | "NO STEADY STATE SOLUTION"
    note: str = ""
    structure: str = ""

    def as_dict(self) -> dict:
        return {"key": self.key, "path": self.path, "status": self.status,
                "note": self.note, "structure": self.structure}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def pick_slice(mask: np.ndarray, axis: int = 1) -> int:
    """The index of the plane that cuts through the most material.

    Ties are common -- a serpentine that folds along one axis fills every plane
    of that axis equally -- so the *middle* of the tied run is used.  Picking
    ``argmax`` would silently return plane 0, i.e. the clamp face, which shows
    the electrode instead of the structure.
    """
    other = tuple(a for a in (0, 1, 2) if a != axis)
    counts = np.asarray(mask.sum(axis=other))
    best = np.flatnonzero(counts == counts.max())
    return int(best[len(best) // 2])


def _extent_mm(shape, h, origin, axis: int, j: int):
    nx, ny, nz = shape
    o = np.asarray(origin, float)
    if axis == 1:
        return (o[0] * 1e3, (o[0] + nx * h) * 1e3,
                o[2] * 1e3, (o[2] + nz * h) * 1e3)
    raise ValueError("only y-normal slices are supported")


def _slice2d(field: np.ndarray, axis: int, j: int) -> np.ndarray:
    if axis == 1:
        return np.asarray(field)[:, j, :]
    raise ValueError("only y-normal slices are supported")


def _draw_slice(ax, field2d, mask2d, extent, *, cmap, norm, label,
                show_contour=True, contour_levels=8):
    """One 2-D cut: colour only where material exists, outline it, no lies."""
    F = np.ma.masked_where(~mask2d, field2d)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(R.C_VOID)
    im = ax.imshow(F.T, origin="lower", extent=extent, cmap=cm, norm=norm,
                   interpolation="nearest", aspect="equal")
    if show_contour and mask2d.any():
        xs = np.linspace(extent[0], extent[1], mask2d.shape[0])
        zs = np.linspace(extent[2], extent[3], mask2d.shape[1])
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        ax.contour(X, Z, mask2d.astype(float), levels=[0.5], colors="#333333",
                   linewidths=0.7)
    ax.set_xlabel("x [mm]", fontsize=8)
    ax.set_ylabel("z [mm]", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(label, fontsize=8.6)
    return im


def _outline(ax, mask2d, extent):
    xs = np.linspace(extent[0], extent[1], mask2d.shape[0])
    zs = np.linspace(extent[2], extent[3], mask2d.shape[1])
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    ax.contour(X, Z, mask2d.astype(float), levels=[0.5], colors="#333333",
               linewidths=0.7)


# ---------------------------------------------------------------------------
# 1. geometry only
# ---------------------------------------------------------------------------
def render_geometry(grid, path, *, name: str, subtitle: str = "",
                    electrode_mask=None, badges=(), camera=None,
                    footer: str | None = DEMO_FOOTER,
                    verdict: str | None = None,
                    verdict_color: str = "#4A4A4A") -> Panel:
    fig = R.new_figure()
    ax = fig.add_axes([0.02, 0.10, 0.96, 0.80], projection="3d")
    R.setup_axes(ax, grid.shape, grid.h, grid.origin, camera=camera)
    _, _ = R.draw_solid(ax, grid.mask, grid.h, grid.origin,
                        electrode_mask=electrode_mask, camera=camera,
                        linewidth=0.22)
    R.mark_electrodes(ax, grid.mask, grid.h, grid.origin,
                      electrode_mask=electrode_mask)
    R.title(fig, name, subtitle)
    for i, b in enumerate(badges[:1]):
        R.badge(fig, b, xy=(0.985, 0.988), fontsize=8.0)
    R.stamp(fig, top_left=None, bottom=footer)
    _info(fig, grid, note=verdict, note_color=verdict_color)
    R.save(fig, path)
    return Panel("geometry", str(path), "OK", structure=name)


# ---------------------------------------------------------------------------
# 1b. one frame of a REAL accepted-design history
# ---------------------------------------------------------------------------
HIST_FOOTER = ("ACTUAL OPTIMIZATION HISTORY · "
               "one frame = one structure the searcher actually produced")


def render_history_frame(grid, path, *, name: str, step: int, accepted: int,
                         rows, status: str, source: str = "",
                         electrode_mask=None, camera=None,
                         footer: str | None = HIST_FOOTER,
                         series: dict | None = None,
                         x_range: tuple | None = None,
                         best: dict | None = None) -> Panel:
    """A single accepted design.  Nothing is interpolated between frames.

    ``rows`` is a list of ``(label, text)`` pairs printed as the metrics block --
    the caller passes values read from the history, so this module never invents
    a number.  The footer carries the provenance string, which for a synthetic
    fixture says so.
    """
    fig = R.new_figure(figsize=(7.6, 6.6))
    ax = fig.add_axes([0.02, 0.10, 0.58, 0.80], projection="3d")
    R.setup_axes(ax, grid.shape, grid.h, grid.origin, camera=camera)
    R.draw_solid(ax, grid.mask, grid.h, grid.origin,
                 electrode_mask=electrode_mask, camera=camera, linewidth=0.22)
    R.mark_electrodes(ax, grid.mask, grid.h, grid.origin,
                      electrode_mask=electrode_mask)

    ax.tick_params(labelsize=7)
    # Right column has three stacked zones, deliberately non-overlapping:
    #   header (best + step/accepted) y >= 0.86
    #   metric rows                  0.44 <= y <= 0.82
    #   curve axes                   0.08 <= y <= 0.25
    if best:
        fig.text(0.625, 0.990, "best so far", fontsize=7.6, color="#6B6F76")
        fig.text(0.625, 0.968,
                 f"step {best.get('step', '—')} · "
                 f"{best.get('detail', 'no feasible design yet')}",
                 fontsize=8.2, color="#1B1D21")
    fig.text(0.625, 0.905, "step", fontsize=8.0, color="#6B6F76")
    fig.text(0.625, 0.868, f"{step}", fontsize=16, color="#1B1D21",
             fontweight="bold")
    fig.text(0.735, 0.905, "accepted #", fontsize=8.0, color="#6B6F76")
    fig.text(0.735, 0.868, f"{accepted}", fontsize=16, color="#1B1D21",
             fontweight="bold")
    y = 0.835
    shown = 0
    for label, text in rows:
        if y < 0.47:
            fig.text(0.625, y, f"(+{len(rows) - shown} more in CSV)",
                     fontsize=7.4, color="#6B6F76")
            break
        fig.text(0.625, y, label, fontsize=7.6, color="#6B6F76")
        fig.text(0.625, y - 0.025, str(text), fontsize=9.0, color="#1B1D21")
        y -= 0.062
        shown += 1
    col = "#2F6B4F" if status == "OK" else "#B23A3A"
    fig.text(0.625, 0.405, "status", fontsize=8.0, color="#6B6F76")
    fig.text(0.625, 0.365, status, fontsize=10.5, color=col,
             fontweight="bold")

    # An actual search trail carries two extra evidences: the prefix of each
    # measured curve and the best candidate found so far.  Neither is invented
    # here -- the caller passes values read from the real history file.
    if series:
        ax2 = fig.add_axes([0.625, 0.075, 0.35, 0.20])
        plotted = 0
        want_log = all(bool(v.get("logy")) for v in series.values())
        for key, spec in series.items():
            vals = spec.get("values") or []
            if not vals:
                continue
            # x MUST be the real env step, not the position inside the
            # (possibly None-filtered) prefix list, otherwise the axis lies
            # about where in the run the measurement was taken.
            xs = spec.get("x")
            if xs is None or len(xs) != len(vals):
                xs = list(range(1, len(vals) + 1))
            keep = np.array([v is not None for v in vals], dtype=bool)
            if not keep.any():
                continue
            xv = np.asarray(xs, dtype=float)[keep]
            yv = np.asarray(vals, dtype=float)[keep]
            # A one-point prefix has no line segment to draw; a marker keeps
            # the very first frames from showing an empty panel.
            ax2.plot(xv, yv, linewidth=1.3, marker="o" if xv.size <= 3 else None,
                     markersize=2.4, color=spec.get("color", "#3A5F8A"),
                     label=spec.get("label", key))
            plotted += 1
        if plotted:
            if x_range and x_range[1] > x_range[0]:
                ax2.set_xlim(float(x_range[0]), float(x_range[1]))
            if want_log:
                ax2.set_yscale("log")
            ax2.set_xlabel("env step", fontsize=7)
            ax2.set_ylabel("measured", fontsize=7)
            ax2.tick_params(labelsize=6.5)
            ax2.grid(alpha=0.25)
            ax2.legend(loc="best", fontsize=6.2, frameon=False)
    R.title(fig, name, source)
    R.stamp(fig, bottom=footer)
    R.save(fig, path)
    return Panel("history_frame", str(path), "OK",
                 note=f"step {step} / accepted {accepted}", structure=name)


def _wrap(text: str, width: int = 88) -> str:
    """Hard-wrap at word boundaries; matplotlib will not do it for ``fig.text``."""
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def _info(fig, grid, y: float = 0.072, note: str | None = None,
          note_color: str = "#4A4A4A") -> None:
    """The lattice line plus, optionally, the verdict it belongs to.

    Kept above y=0.05 so the footer banner never covers it.  The verdict sits
    directly under the geometry line on purpose: a reader who looks at a
    temperature panel must not have to scroll to find out that the shape it
    shows is *infeasible*.
    """
    txt = (f"{grid.n_cells} cells · h = {grid.h*1e3:.2f} mm · "
           f"V = {grid.volume*1e9:.1f} mm³")
    fig.text(0.012, y, txt, fontsize=7.6, color="#4A4A4A")
    if note:
        fig.text(0.012, y - 0.020, _wrap(note, 118), fontsize=7.6,
                 color=note_color)


# ---------------------------------------------------------------------------
# 2. temperature on the surface
# ---------------------------------------------------------------------------
def render_temperature_surface(grid, T, path, *, name: str, subtitle: str = "",
                               electrode_mask=None, badges=(), camera=None,
                               footer: str | None = DEMO_FOOTER,
                               clim=None, key: str = "temperature_surface",
                               verdict: str | None = None,
                               verdict_color: str = "#4A4A4A") -> Panel:
    if T is None:
        return render_placeholder(path, name, "NO STEADY STATE SOLUTION",
                                  "the coupled solve has no fixed point below "
                                  "the abort temperature; no field is invented",
                                  key=key, verdict=verdict,
                                  verdict_color=verdict_color, footer=footer)
    fig = R.new_figure()
    ax = fig.add_axes([0.02, 0.10, 0.84, 0.80], projection="3d")
    R.setup_axes(ax, grid.shape, grid.h, grid.origin, camera=camera)
    _, m = R.draw_solid(ax, grid.mask, grid.h, grid.origin, values=T,
                        cmap=CMAP_T, clim=clim, electrode_mask=electrode_mask,
                        camera=camera, linewidth=0.16)
    R.mark_electrodes(ax, grid.mask, grid.h, grid.origin,
                      electrode_mask=electrode_mask)
    R.add_colorbar(fig, m, "T [K]  (surface of the solid)", ax=ax)
    R.title(fig, name, subtitle)
    for i, b in enumerate(badges[:1]):
        R.badge(fig, b, xy=(0.985, 0.988), fontsize=8.0)
    R.stamp(fig, bottom=footer)
    _info(fig, grid,
          note=(verdict or "") + (
              f"   ·   T_max = {np.nanmax(T[grid.mask]):.0f} K  ·  "
              f"T_mean = {np.nanmean(T[grid.mask]):.0f} K"),
          note_color=verdict_color)
    R.save(fig, path)
    return Panel(key, str(path), "OK", structure=name)


# ---------------------------------------------------------------------------
# 3. a cut through a field: 3-D context on the left, the slice on the right
# ---------------------------------------------------------------------------
def render_field_cut(grid, field, path, *, name: str, field_label: str,
                     cmap: str, subtitle: str = "", electrode_mask=None,
                     badges=(), footer: str | None = DEMO_FOOTER,
                     clim=None, slice_axis: int = 1, key: str = "cut",
                     verdict: str | None = None,
                     verdict_color: str = "#4A4A4A") -> Panel:
    if field is None:
        return render_placeholder(path, name, "NO STEADY STATE SOLUTION",
                                  "no converged field to cut", key=key,
                                  verdict=verdict, verdict_color=verdict_color,
                                  footer=footer)
    j = pick_slice(grid.mask, axis=slice_axis)
    f2 = _slice2d(field, slice_axis, j)
    m2 = _slice2d(grid.mask, slice_axis, j)
    v = np.asarray(field, float)[grid.mask]
    vmin, vmax = (float(np.nanmin(v)), float(np.nanmax(v))) if clim is None else clim
    norm = Normalize(vmin=vmin, vmax=vmax if vmax > vmin else vmin + 1.0)

    fig = R.new_figure(figsize=(9.4, 6.4))
    ax3 = fig.add_axes([0.0, 0.11, 0.46, 0.79], projection="3d")
    R.setup_axes(ax3, grid.shape, grid.h, grid.origin)
    R.draw_solid(ax3, grid.mask, grid.h, grid.origin, values=field, cmap=cmap,
                 clim=(vmin, vmax), electrode_mask=electrode_mask,
                 linewidth=0.12, alpha=0.55)
    R.mark_cut_plane(ax3, grid.shape, grid.h, grid.origin, j)
    R.mark_electrodes(ax3, grid.mask, grid.h, grid.origin,
                      electrode_mask=electrode_mask)

    ax2 = fig.add_axes([0.52, 0.16, 0.30, 0.70])
    extent = _extent_mm(grid.shape, grid.h, grid.origin, slice_axis, j)
    im = _draw_slice(ax2, f2, m2, extent, cmap=cmap, norm=norm,
                     label=f"cut at y = {(grid.origin[1] + (j + 0.5) * grid.h) * 1e3:.2f} mm")

    cb = fig.colorbar(im, ax=ax2, fraction=0.05, pad=0.03, shrink=0.9)
    cb.set_label(field_label, fontsize=8.6)
    cb.ax.tick_params(labelsize=7)

    R.title(fig, name, subtitle)
    for i, b in enumerate(badges[:1]):
        R.badge(fig, b, xy=(0.985, 0.988), fontsize=8.0)
    R.stamp(fig, bottom=footer)
    _info(fig, grid, note=verdict, note_color=verdict_color)
    R.save(fig, path)
    return Panel(key, str(path), "OK",
                 note=f"y-slice index {j}", structure=name)


# ---------------------------------------------------------------------------
# 4. potential and current density in the same cut
# ---------------------------------------------------------------------------
def render_potential_current(grid, es, path, *, name: str, subtitle: str = "",
                            badges=(), footer: str | None = DEMO_FOOTER,
                            slice_axis: int = 1,
                            key: str = "potential_or_current",
                            verdict: str | None = None,
                            verdict_color: str = "#4A4A4A") -> Panel:
    if es is None or not es.converged:
        return render_placeholder(path, name, "DATA UNAVAILABLE",
                                  "no converged electric solution", key=key,
                                  verdict=verdict, verdict_color=verdict_color,
                                  footer=footer)
    phi = np.full(grid.shape, np.nan)
    ok = es.idx >= 0
    phi[ok] = es.V[es.idx[ok]]

    j = pick_slice(grid.mask, axis=slice_axis)
    extent = _extent_mm(grid.shape, grid.h, grid.origin, slice_axis, j)
    phi2 = _slice2d(phi, slice_axis, j)
    m2 = _slice2d(grid.mask, slice_axis, j)

    # in-plane current density from the potential gradient (sigma is a scalar
    # here because the cut is a single phase: solid only)
    from naura_topopt.official3d import materials
    sig = float(materials.sigma_e(300.0))
    gx, gz = np.gradient(phi2, grid.h, grid.h)         # d/dx, d/dz on this cut
    jx = -sig * gx                                      # J = -sigma grad(phi)
    jz = -sig * gz

    fig = R.new_figure(figsize=(9.4, 6.4))
    ax3 = fig.add_axes([0.0, 0.11, 0.46, 0.79], projection="3d")
    R.setup_axes(ax3, grid.shape, grid.h, grid.origin)
    R.draw_solid(ax3, grid.mask, grid.h, grid.origin, values=phi,
                 cmap=CMAP_PHI, electrode_mask=None, linewidth=0.12, alpha=0.55)
    R.mark_cut_plane(ax3, grid.shape, grid.h, grid.origin, j)

    ax2 = fig.add_axes([0.52, 0.16, 0.30, 0.70])
    v = phi[grid.mask]
    norm = Normalize(vmin=float(np.nanmin(v)), vmax=float(np.nanmax(v)))
    im = _draw_slice(ax2, phi2, m2, extent, cmap=CMAP_PHI, norm=norm,
                     label=f"potential φ [V], cut at y = "
                           f"{(grid.origin[1] + (j + 0.5) * grid.h) * 1e3:.2f} mm")
    # equipotentials + in-plane current arrows
    xs = np.linspace(extent[0], extent[1], m2.shape[0])
    zs = np.linspace(extent[2], extent[3], m2.shape[1])
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    ax2.contour(X, Z, np.ma.masked_where(~m2, phi2), levels=8, colors="k",
                linewidths=0.4, alpha=0.55)
    step = max(1, m2.shape[0] // 12)
    ax2.quiver(X[::step, ::step], Z[::step, ::step],
               jx[::step, ::step] / 1e6, jz[::step, ::step] / 1e6,
               color="#12355B", scale_units="xy", angles="xy",
               pivot="mid", width=0.004, alpha=0.8)
    ax2.set_title(ax2.get_title() + "\narrows: in-plane J [MA/m²]", fontsize=8.0)

    cb = fig.colorbar(im, ax=ax2, fraction=0.05, pad=0.03, shrink=0.9)
    cb.set_label("φ [V]", fontsize=8.6)
    cb.ax.tick_params(labelsize=7)

    R.title(fig, name, subtitle)
    for i, b in enumerate(badges[:1]):
        R.badge(fig, b, xy=(0.985, 0.988), fontsize=8.0)
    R.stamp(fig, bottom=footer)
    _info(fig, grid,
          note=(verdict or "") + (
              f"   ·   I = {es.current_A:.4g} A · R = {es.resistance_Ohm:.4g} Ω "
              f"· P = {es.power_W:.4g} W · Σq = "
              f"{es.joule_integral_W(grid):.4g} W"),
          note_color=verdict_color)
    R.save(fig, path)
    return Panel(key, str(path), "OK", structure=name)


# ---------------------------------------------------------------------------
# 5. the placeholder that must never be replaced by a fake field
# ---------------------------------------------------------------------------
def render_placeholder(path, name: str, message: str, why: str = "",
                       footer: str | None = DEMO_FOOTER,
                       key: str = "placeholder",
                       verdict: str | None = None,
                       verdict_color: str = "#B23A3A") -> Panel:
    fig = R.new_figure(figsize=(7.2, 4.2))
    fig.patch.set_facecolor("#FFFFFF")
    fig.text(0.5, 0.62, message, ha="center", va="center", fontsize=17,
             color="#B23A3A", fontweight="bold")
    fig.text(0.5, 0.44, name, ha="center", va="center", fontsize=11,
             color="#333333")
    if why:
        fig.text(0.5, 0.30, why, ha="center", va="center", fontsize=8.4,
                 color="#555555", wrap=True)
    fig.text(0.5, 0.08, "no field is drawn because no field exists",
             ha="center", va="center", fontsize=8, color="#777777", style="italic")
    if verdict:
        # a missing field must not read as "unknown, maybe fine": the same page
        # carries the verdict that explains why the field is missing.  Wrapped
        # because a 4.2 inch figure is narrower than the verdict string.
        fig.text(0.5, 0.185, _wrap(verdict, 88), ha="center", va="center",
                 fontsize=7.8, color=verdict_color, fontweight="bold",
                 linespacing=1.45)
    if footer:
        R.stamp(fig, bottom=footer)
    R.save(fig, path)
    return Panel(key, str(path), message, note=why, structure=name)


# ---------------------------------------------------------------------------
# 6. the radiation metric, read from JSON and never recomputed here
# ---------------------------------------------------------------------------
def render_radiation_metrics(rows, path, *, title_text: str, subtitle: str = "",
                             footer: str | None = None,
                             key: str = "radiation_metric",
                             verdict: str | None = None,
                             verdict_color: str = "#B23A3A") -> Panel:
    """``rows`` = [{name, P_all, P_band1, share, occlusion_loss_fraction}]."""
    rows = [r for r in rows if r]
    if not rows:
        return render_placeholder(path, title_text, "DATA UNAVAILABLE",
                                  "no radiation artefact for these structures",
                                  footer=footer, key=key,
                                  verdict=verdict, verdict_color=verdict_color)
    names = [r["name"] for r in rows]
    band1 = [r["P_band1_W"] for r in rows]
    rest = [max(r["P_all_W"] - r["P_band1_W"], 0.0) for r in rows]
    y = np.arange(len(names))

    fig = R.new_figure(figsize=(8.6, 4.6))
    ax = fig.add_axes([0.30, 0.16, 0.60, 0.58])
    ax.barh(y, band1, color="#B23A3A", label="0–3 µm band (the objective)")
    ax.barh(y, rest, left=band1, color="#C9CDD2",
            label="> 3 µm band (not the objective)")
    for i, r in enumerate(rows):
        ax.text(band1[i] + rest[i] + max(band1) * 0.015, i,
                f"{r['P_band1_W']:.1f} W  ({100*r['share']:.1f}%)",
                va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.4)
    ax.set_xlabel("net radiative power crossing the enclosure [W]", fontsize=8.6)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.95)
    ax.set_title("P_radiation_all decomposes into the band that is scored and "
                 "the band that is not", fontsize=8.8)
    ax.grid(axis="x", alpha=0.25)
    R.title(fig, title_text, subtitle)
    if verdict:
        fig.text(0.30, 0.815, verdict, fontsize=8.0, color=verdict_color,
                 fontweight="bold")
    if footer:
        R.stamp(fig, bottom=footer)
    R.save(fig, path)
    return Panel(key, str(path), "OK", structure=",".join(names))
