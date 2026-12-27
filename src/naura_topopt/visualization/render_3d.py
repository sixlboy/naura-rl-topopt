"""3-D rendering of a binary voxel solid with Matplotlib only.

Why not pyvista / trimesh?  Neither is installed on this machine, and both need
an OpenGL context for off-screen rendering, which is exactly the kind of hidden
dependency that turns a deliverable into "works on my machine".  Everything here
is ``Poly3DCollection`` + NumPy: deterministic, headless, and slow enough to
notice but fast enough for 50 frames of a 2 400-cell lattice.

The renderer is deliberately literal:

* the geometry is the **binary voxel mask**, drawn as its exposed faces -- no
  marching cubes, no smoothing, no sub-voxel fiction;
* every face is shaded by a fixed key light, so a staircase reads as a staircase
  instead of a smudge;
* back faces are culled before drawing, which is what makes a 1-voxel-wide
  meander legible at all.

Axis convention follows :class:`naura_topopt.official3d.voxel.VoxelGrid`: ``x``
and ``y`` are radial, ``z`` is the cylinder axis, and the envelope is a box
centred on ``x = y = 0`` spanning ``z in [0, H]``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

import matplotlib
matplotlib.use("Agg")                                    # headless, always
import matplotlib.pyplot as plt
from matplotlib.colors import Colormap, Normalize
try:                                                 # matplotlib >= 3.9
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
except ImportError:                                  # pragma: no cover
    from matplotlib.collections import Poly3DCollection

#: one house style, shared by every figure in this module
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "figure.dpi": 118,
    "savefig.dpi": 118,
    "axes.grid": False,
    "figure.facecolor": "#F7F7F7",
    "axes.facecolor": "#F7F7F7",
    "savefig.facecolor": "#F7F7F7",
}

#: fixed camera, identical for every structure and every frame
CAMERA = {"elev": 16.0, "azim": -68.0}

#: fixed key light direction (unit-ish), in the same frame as the axes
_LIGHT = np.array([0.42, -0.55, 0.72])

#: the axes are drawn in millimetres (a 15 mm part); the surface geometry is
#: computed in metres because that is what the physics uses.  One conversion,
#: in one place, both ways: ``surface()`` -> metres, ``draw_solid()`` -> mm.
MM = 1.0e3

#: colours
C_SOLID = np.array([0.62, 0.66, 0.70])
C_ELECTRODE = np.array([0.72, 0.16, 0.16])
C_EDGE = (0.15, 0.17, 0.20, 0.55)
C_VOID = "#FFFFFF"


def apply_style() -> None:
    plt.rcParams.update(STYLE)


# ---------------------------------------------------------------------------
# geometry -> exposed faces
# ---------------------------------------------------------------------------
#: (axis, sign) for the six face directions
_DIRS = ((0, +1), (0, -1), (1, +1), (1, -1), (2, +1), (2, -1))


@dataclass
class Surface:
    """The exposed faces of a binary voxel solid.

    ``quads`` are the four corners of each exposed face in metres, ``normals``
    the outward unit normal, ``cells`` the ``(i, j, k)`` index of the solid cell
    the face belongs to (so a per-cell field can be painted onto it).
    """

    quads: np.ndarray                    # (n, 4, 3) in metres
    normals: np.ndarray                  # (n, 3)
    cells: np.ndarray                    # (n, 3) int
    area_m2: float = 0.0
    n_faces: int = 0
    meta: dict = field(default_factory=dict)


def surface(mask: np.ndarray, h: float, origin=(0.0, 0.0, 0.0)) -> Surface:
    """Every cell face that borders void or the outside of the lattice.

    Vertices are first collected as **integer lattice corners** and merged there,
    so the mesh is genuinely closed (each interior edge is shared by exactly two
    quads) and its winding is outward.  Doing the same merge in floating point
    leaves sub-ulp mismatches along shared edges, which shows up as hairline
    holes in the render and as a wrong signature volume in any check.
    """
    mask = np.asarray(mask, dtype=bool)
    nx, ny, nz = mask.shape
    o = np.asarray(origin, dtype=float)
    quads, normals, cells = [], [], []

    for axis, sign in _DIRS:
        # neighbour one cell towards the face direction; outside == void.
        #   sign > 0: neighbour of cell i is i+1  ->  nb[:-1] = mask[1:]
        #   sign < 0: neighbour of cell i is i-1  ->  nb[1:]  = mask[:-1]
        nb = np.zeros_like(mask)
        if sign > 0:
            nb[tuple(slice(0, -1) if a == axis else slice(None) for a in range(3))] = \
                mask[tuple(slice(1, None) if a == axis else slice(None) for a in range(3))]
        else:
            nb[tuple(slice(1, None) if a == axis else slice(None) for a in range(3))] = \
                mask[tuple(slice(0, -1) if a == axis else slice(None) for a in range(3))]
        exposed = mask & ~nb
        if not exposed.any():
            continue
        idx = np.argwhere(exposed)                       # (n,3) cell indices

        # the face sits on the cell corner plane: +1 for a positive face
        plane = idx.copy()
        plane[:, axis] += 1 if sign > 0 else 0
        u_ax, v_ax = [a for a in (0, 1, 2) if a != axis]

        # the four corners are offsets 0/1 from the cell's LOWER corner in the
        # two transverse axes -- offsets +-1 around the centre would make every
        # face twice as wide as its cell and leave T-junctions at every edge
        order = [(0, 0), (1, 0), (1, 1), (0, 1)]
        # (u, v) are the two axes in ascending order, so u_hat x v_hat = +axis
        # only for axis 0 and 2; for axis 1 it is -y.  Getting this wrong leaves
        # a mesh that is closed but only has a third of its volume.
        if (axis == 1) != (sign < 0):
            order = order[::-1]
        corners = np.empty((idx.shape[0], 4, 3), dtype=np.int64)
        for k, (du, dv) in enumerate(order):
            corners[:, k, :] = plane
            corners[:, k, u_ax] += du
            corners[:, k, v_ax] += dv

        n = np.zeros((idx.shape[0], 3))
        n[:, axis] = float(sign)
        quads.append(corners)
        normals.append(n)
        cells.append(idx)

    if not quads:                                        # empty mask
        return Surface(np.zeros((0, 4, 3)), np.zeros((0, 3)),
                       np.zeros((0, 3), dtype=int), 0.0, 0, {"empty": True})

    corners_lat = np.concatenate(quads)                  # integer lattice corners
    q = o + corners_lat.astype(float) * h                # metres
    return Surface(q, np.concatenate(normals), np.concatenate(cells),
                   area_m2=float(corners_lat.shape[0]) * h * h,
                   n_faces=int(corners_lat.shape[0]),
                   meta={"corners_lattice": corners_lat})


def signature_volume(surf: "Surface") -> float:
    """Volume enclosed by the face set, via the divergence theorem (m^3).

    For a closed, outward-wound mesh this equals ``n_cells * h^3``; that is the
    check that keeps the renderer honest, because an open mesh can still *look*
    like a solid from most angles.
    """
    q = surf.quads
    if q.size == 0:
        return 0.0
    # a quad is two triangles (v0,v1,v2) + (v0,v2,v3); using only the first one
    # gives exactly one sixth of the volume, which is how this bug announced
    # itself the first time
    v0, v1, v2, v3 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    t1 = np.einsum("ij,ij->i", v0, np.cross(v1, v2))
    t2 = np.einsum("ij,ij->i", v0, np.cross(v2, v3))
    return float((t1 + t2).sum() / 6.0)


def watertight(surf: "Surface") -> tuple[bool, int]:
    """Every edge shared by exactly two quads?  Returns (ok, bad_edge_count)."""
    lat = surf.meta.get("corners_lattice")
    if lat is None or lat.size == 0:
        return False, -1
    key = lat.reshape(-1, 3)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    f = inv.reshape(-1, 4)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 3]], f[:, [3, 0]]])
    e = np.sort(e, axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    bad = int((counts != 2).sum())
    return bad == 0, bad


def view_direction(elev: float, azim: float) -> np.ndarray:
    """Unit vector pointing from the origin *towards* the camera."""
    e, a = math.radians(elev), math.radians(azim)
    return np.array([math.cos(e) * math.cos(a),
                     math.cos(e) * math.sin(a),
                     math.sin(e)])


def _shade(normals: np.ndarray, camera: np.ndarray) -> np.ndarray:
    """Lambert shading with a fixed key light and a small ambient floor."""
    light = _LIGHT / np.linalg.norm(_LIGHT)
    diff = np.clip(normals @ light, 0.0, None)
    # rim term: faces that turn away from the camera still get some fill light
    rim = np.clip(normals @ camera, 0.0, None)
    return np.clip(0.42 + 0.46 * diff + 0.18 * rim, 0.0, 1.15)


# ---------------------------------------------------------------------------
# axes setup
# ---------------------------------------------------------------------------
def setup_axes(ax, shape, h, origin=(0.0, 0.0, 0.0), *, pad_mm: float = 0.6,
               camera: dict | None = None, show_floor: bool = True) -> None:
    """Equal aspect, no ticks, fixed camera.  Called before any drawing."""
    cam = dict(CAMERA if camera is None else camera)
    nx, ny, nz = shape
    x0, y0, z0 = origin
    lo = np.array([x0, y0, z0]) * 1e3
    hi = np.array([x0 + nx * h, y0 + ny * h, z0 + nz * h]) * 1e3
    lo -= pad_mm
    hi += pad_mm

    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
    ax.view_init(elev=cam["elev"], azim=cam["azim"])
    ax.set_axis_off()
    ax.set_proj_type("ortho")                            # orthographic: no fake perspective

    if show_floor:
        _draw_floor(ax, lo, hi)


def _draw_floor(ax, lo, hi, alpha: float = 0.10) -> None:
    """A faint ground plane at z = 0 so the part does not float in nothing."""
    z = max(lo[2], 0.0) - 1e-9
    xs = np.linspace(lo[0] - 1.0, hi[0] + 1.0, 2)
    ys = np.linspace(lo[1] - 1.0, hi[1] + 1.0, 2)
    X, Y = np.meshgrid(xs, ys)
    Z = np.full_like(X, z)
    ax.plot_surface(X, Y, Z, color="#888888", alpha=alpha, linewidth=0,
                    antialiased=False, shade=False, zorder=0)


# ---------------------------------------------------------------------------
# the workhorse
# ---------------------------------------------------------------------------
def draw_solid(ax, mask, h, origin=(0.0, 0.0, 0.0), *, values=None,
               cmap: str | Colormap = "inferno", clim=None,
               base_color=C_SOLID, electrode_mask=None,
               cull: bool = True, camera: dict | None = None,
               vmin=None, vmax=None, linewidth: float = 0.18,
               alpha: float = 1.0, offset: float = 0.0) -> tuple[Surface, object]:
    """Paint the exposed faces of ``mask``; return the surface and the mappable.

    ``values`` is a per-cell field on the same lattice (e.g. temperature).  When
    given, each face takes the value of the solid cell behind it -- the face is
    a cell boundary, not a cell, so any other choice would be inventing data.
    """
    cam_cfg = dict(CAMERA)
    if camera:
        cam_cfg.update(camera)
    cam = view_direction(cam_cfg["elev"], cam_cfg["azim"])
    s = surface(mask, h, origin)
    if s.n_faces == 0:
        return s, None

    keep = np.ones(s.n_faces, dtype=bool)
    if cull:
        keep = (s.normals @ cam) > -1e-9               # drop faces pointing away

    if values is None:
        base = np.broadcast_to(np.asarray(base_color, float), (s.n_faces, 3)).copy()
        if electrode_mask is not None:
            is_e = np.asarray(electrode_mask, dtype=bool)[tuple(s.cells.T)]
            base[is_e] = C_ELECTRODE          # must index the FULL array:
        mappable = None                       # base[keep] is a copy, not a view
        norm = None
    else:
        flat = np.asarray(values, dtype=float)[tuple(s.cells.T)]
        vmin = np.nanmin(flat) if vmin is None else vmin
        vmax = np.nanmax(flat) if vmax is None else vmax
        norm = Normalize(vmin=vmin, vmax=vmax if vmax > vmin else vmin + 1.0)
        cm = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
        base = cm(norm(np.nan_to_num(flat, nan=vmin)))
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=cm)
        mappable.set_array(flat)

    shade = np.ones((s.n_faces, 1))
    if values is None:
        # Shading is a *shape* cue: it separates faces that share a colour.  It
        # must never touch a mapped colour, because multiplying a 3300 K cell by
        # a 0.42 light factor turns it into something that reads as 1500 K on an
        # inferno scale -- the colourbar would then be lying about the field.
        # Fields are drawn flat and separated by their edge lines instead.
        shade = _shade(s.normals, cam)[:, None]
    rgb = np.clip(base[:, :3] * shade * 1.0, 0.0, 1.0)
    rgba = np.concatenate([rgb, np.full((len(rgb), 1), alpha)], axis=1)

    quads = s.quads[keep].copy() * MM                  # metres -> millimetres
    if offset:
        quads += s.normals[keep][:, None, :] * offset

    coll = Poly3DCollection(quads, facecolors=rgba[keep], edgecolors=C_EDGE,
                            linewidths=linewidth, zsort="average")
    ax.add_collection3d(coll)
    return s, mappable


def add_colorbar(fig, mappable, label: str, *, ax=None, fraction: float = 0.032,
                 pad: float = 0.02, fmt: str | None = None):
    """A colorbar that carries its unit; the unit is part of ``label``."""
    if mappable is None:
        return None
    kw = dict(fraction=fraction, pad=pad, shrink=0.62)
    if ax is not None:
        kw["ax"] = ax
    cb = fig.colorbar(mappable, **kw)
    cb.set_label(label, fontsize=9)
    cb.ax.tick_params(labelsize=8)
    if fmt:
        cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter(fmt))
    cb.outline.set_linewidth(0.5)
    return cb


# ---------------------------------------------------------------------------
# overlays: electrodes, cut plane, status badges
# ---------------------------------------------------------------------------
def mark_electrodes(ax, mask, h, origin=(0.0, 0.0, 0.0), *,
                    labels=("A  +50 V", "B  −50 V"),
                    electrode_mask=None) -> None:
    """Label the two contact faces.  The pads are already red in ``draw_solid``.

    The terminal is a Dirichlet boundary of the problem, not a property of the
    material, so a design that no longer touches the clamp face still gets its
    label -- placed on the outermost occupied plane in that direction.  Dropping
    the label would leave a frame with an unmarked anode, which is worse than a
    label that sits one cell inside.
    """
    nx, ny, nz = mask.shape
    solid = np.asarray(mask, bool)
    m = solid if electrode_mask is None else electrode_mask
    occupied = np.flatnonzero(solid.any(axis=(0, 1)))
    for k, (label, zk) in enumerate(zip(labels, (0, nz - 1))):
        sl = m[:, :, zk]
        if not sl.any():
            # the design no longer touches the clamp face: keep the label on the
            # terminal plane (the boundary still exists) and borrow x/y from the
            # outermost plane that does have material
            if occupied.size == 0:
                continue
            sl = m[:, :, int(occupied[0] if k == 0 else occupied[-1])]
            if not sl.any():
                sl = solid[:, :, int(occupied[0] if k == 0 else occupied[-1])]
            if not sl.any():
                continue
        i, j = np.argwhere(sl).mean(axis=0)
        x = (origin[0] + (i + 0.5) * h) * 1e3
        y = (origin[1] + (j + 0.5) * h) * 1e3
        z = (origin[2] + (zk + 0.5) * h) * 1e3
        dz = -1.9 if k == 0 else 1.9
        ax.text(x, y - 1.0, z + dz, label, color="#8C1D1D", fontsize=8,
                ha="center", va="center", zorder=20,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#8C1D1D",
                          lw=0.6, alpha=0.92))
        ax.plot([x], [y - 0.4], [z], marker="o", ms=3.0, color="#8C1D1D",
                zorder=20)


def mark_cut_plane(ax, shape, h, origin, j: int, *, color="#1F4E79") -> None:
    """Outline the slice plane used by the 2-D cut panels."""
    nx, ny, nz = shape
    y = (origin[1] + (j + 0.5) * h) * 1e3
    x0 = origin[0] * 1e3
    x1 = (origin[0] + nx * h) * 1e3
    z0 = origin[2] * 1e3
    z1 = (origin[2] + nz * h) * 1e3
    ax.plot([x0, x1, x1, x0, x0], [y] * 5, [z0, z0, z1, z1, z0],
            color=color, lw=0.9, ls=(0, (4, 3)), zorder=15)


def badge(fig, text: str, *, loc="upper right", color="#B23A3A",
          xy=(0.985, 0.975), fontsize: float = 8.5) -> None:
    """A status stamp: ``OVER_TEMPERATURE``, ``NO STEADY STATE SOLUTION``, ..."""
    ha = "right" if "right" in loc else "left"
    fig.text(xy[0], xy[1], text, ha=ha, va="top", fontsize=fontsize,
             color="white", zorder=50,
             bbox=dict(boxstyle="round,pad=0.45", fc=color, ec="none", alpha=0.94))


def stamp(fig, top_left: str | None = None, bottom: str | None = None,
          *, color_bottom="#6B3FA0") -> None:
    """The two bands every frame of this module carries."""
    if top_left:
        fig.text(0.012, 0.985, top_left, ha="left", va="top", fontsize=9,
                 family="monospace", color="#222222")
    if bottom:
        fig.text(0.5, 0.012, bottom, ha="center", va="bottom", fontsize=8.5,
                 color="white",
                 bbox=dict(boxstyle="round,pad=0.35", fc=color_bottom, ec="none",
                           alpha=0.92))


def title(fig, main: str, sub: str | None = None, *, top: float = 0.972) -> None:
    """Title block.  ``top`` moves it down when a top-left stamp is present."""
    fig.text(0.012, top, main, ha="left", va="top", fontsize=12.5,
             fontweight="bold", color="#1A1A1A")
    if sub:
        # multi-line is expected: line 1 is the condition, line 2 the numbers
        fig.text(0.012, top - 0.034, sub, ha="left", va="top", fontsize=8.4,
                 color="#4A4A4A", linespacing=1.35)


# ---------------------------------------------------------------------------
# saving
# ---------------------------------------------------------------------------
def new_figure(figsize=(5.4, 6.6)):
    apply_style()
    fig = plt.figure(figsize=figsize)
    return fig


def save(fig, path) -> str:
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(p)
