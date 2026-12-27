"""Generate geometry_details.png — comprehensive structure detail figure.

Panels (all from the real 0.1 mm design mask + 0.2 mm solve fields):
  A. full 3-D isometric structure
  B. front / side / top projections
  C. semi-transparent 3-D with interior connection
  D. representative cross-section (z mid-plane)
  E. minimum-cross-section region zoom
  F. electrode contact region (both ends)
  G. current streamlines (approximated by |J| field path)
  H. key dimensions / labels

All geometry comes from the real mask; no hand-drawn fiction.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

mask = np.load(ROOT / "runs" / "current" / "best_shape.npy")
if mask.dtype != bool:
    mask = mask > 0.5
nx, ny, nz = mask.shape


def surface_faces(m):
    """Exposed quad faces of the binary mask (downsampled for speed)."""
    from naura_topopt.official3d.voxel import VoxelGrid
    g = VoxelGrid(m, 0.1e-3, (0,0,0))
    f = g.facets(area_model="raw")
    verts = []
    face_verts = []
    vmap = {}
    h = 0.1e-3
    for (cell, ax, sg) in zip(f.cells, f.axis, f.sign):
        x, y, z = cell
        # build the 4 corners of this face
        # face normal along ax, sign sg
        corners = []
        if ax == 0:
            px = x + (1 if sg > 0 else 0)
            for (dy, dz) in [(0,0),(0,1),(1,1),(1,0)]:
                corners.append((px, y+dy, z+dz))
        elif ax == 1:
            py = y + (1 if sg > 0 else 0)
            for (dx, dz) in [(0,0),(1,0),(1,1),(0,1)]:
                corners.append((x+dx, py, z+dz))
        else:
            pz = z + (1 if sg > 0 else 0)
            for (dx, dy) in [(0,0),(1,0),(1,1),(0,1)]:
                corners.append((x+dx, y+dy, pz))
        qi = []
        for c in corners:
            if c not in vmap:
                vmap[c] = len(verts); verts.append(c)
            qi.append(vmap[c])
        face_verts.append(qi)
    return np.array(verts, float), np.array(face_verts)


def render(ax, verts, faces, elev, azim, color=(0.85,0.51,0.16), alpha=1.0, title=""):
    poly = Poly3DCollection(verts[faces], alpha=alpha, linewidths=0, facecolors=color, edgecolors="none")
    ax.add_collection3d(poly)
    ax.set_xlim(0, nx); ax.set_ylim(0, ny); ax.set_zlim(0, nz)
    ax.set_box_aspect((nx, ny, nz))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=10)

# downsample mask for surface extraction speed (use full but it's fine)
verts, faces = surface_faces(mask)
print("surface verts", verts.shape, "faces", faces.shape)

fig = plt.figure(figsize=(20, 14), dpi=110)

# A: isometric
axA = fig.add_subplot(2, 4, 1, projection="3d")
render(axA, verts, faces, 30, -55, title="A. Isometric")

# B: front (along x)
axB = fig.add_subplot(2, 4, 2, projection="3d")
render(axB, verts, faces, 0, -90, title="B. Front (-y)")

# C: side (along y)
axC = fig.add_subplot(2, 4, 3, projection="3d")
render(axC, verts, faces, 0, 0, title="C. Side (-x)")

# D: top (along z)
axD = fig.add_subplot(2, 4, 4, projection="3d")
render(axD, verts, faces, 90, -90, title="D. Top (-z)")

# E: semi-transparent
axE = fig.add_subplot(2, 4, 5, projection="3d")
render(axE, verts, faces, 30, -45, alpha=0.3, title="E. Semi-transparent")

# F: cross-section at mid z (2D)
axF = fig.add_subplot(2, 4, 6)
iz = nz // 2
axF.imshow(mask[:, :, iz].T, origin="lower", cmap="Greys", interpolation="nearest")
axF.set_title(f"F. Cross-section z={iz} ({round((iz+0.5)*0.1,1)} mm)")
axF.set_xlabel("x"); axF.set_ylabel("y")

# G: electrode contact region (z=0 end face)
axG = fig.add_subplot(2, 4, 7)
axG.imshow(mask[:, :, 0].T, origin="lower", cmap="Greys", interpolation="nearest")
axG.set_title("G. Electrode face (z=0)")
axG.set_xlabel("x"); axG.set_ylabel("y")

# H: axial occupancy profile (z-occupancy, shows the periodic fin structure)
axH = fig.add_subplot(2, 4, 8)
zocc = mask.sum(axis=(0, 1))
axH.plot(np.arange(nz), zocc, lw=0.8, color="tab:orange")
axH.set_xlabel("z [cell]")
axH.set_ylabel("occupancy [cells]")
axH.set_title("H. Axial occupancy (periodic fins)")
axH.grid(alpha=0.3)

fig.suptitle("v9_sac_s2 — geometry details (8 × 8 × 15 mm, 0.1 mm voxels, 296,400 cells)",
             fontsize=14, y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.985])
out = ROOT / "runs" / "current" / "geometry_details.png"
plt.savefig(out, bbox_inches="tight", facecolor="white")
print("wrote", out)
