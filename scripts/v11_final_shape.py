"""Generate final_shape.png — the annotated isometric of the final structure.

Real isometric view with the full annotation block the task requires:
structure, electrodes, dimensions, volume, band1, steady/transient peak T,
verification status.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import LightSource

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

mask = np.load(ROOT / "runs" / "current" / "best_shape.npy")
if mask.dtype != bool:
    mask = mask > 0.5
nx, ny, nz = mask.shape

from naura_topopt.official3d.voxel import VoxelGrid
g = VoxelGrid(mask, 0.1e-3, (0,0,0))
f = g.facets(area_model="raw")

# build verts/faces with lighting
verts, face_verts, vmap = [], [], {}
for (cell, ax, sg) in zip(f.cells, f.axis, f.sign):
    x, y, z = cell
    if ax == 0:
        px = x + (1 if sg > 0 else 0)
        corners = [(px,y,z),(px,y,z+1),(px,y+1,z+1),(px,y+1,z)]
    elif ax == 1:
        py = y + (1 if sg > 0 else 0)
        corners = [(x,py,z),(x+1,py,z),(x+1,py,z+1),(x,py,z+1)]
    else:
        pz = z + (1 if sg > 0 else 0)
        corners = [(x,y,pz),(x+1,y,pz),(x+1,y+1,pz),(x,y+1,pz)]
    qi = []
    for c in corners:
        if c not in vmap:
            vmap[c] = len(verts); verts.append(c)
        qi.append(vmap[c])
    face_verts.append(qi)
verts = np.array(verts, float); faces = np.array(face_verts)

fig = plt.figure(figsize=(12, 10), dpi=120)
ax = fig.add_subplot(111, projection="3d")
poly = Poly3DCollection(verts[faces], linewidths=0, edgecolors="none")
light = np.array([0.45, 0.55, 0.7]); light /= np.linalg.norm(light)
nf = len(faces); c = np.empty((nf, 3))
for i, fq in enumerate(faces):
    p = verts[fq]
    n = np.cross(p[1]-p[0], p[2]-p[0]); n /= np.linalg.norm(n)+1e-9
    c[i] = (n+1)/2
lum = c @ light
base = np.array([0.85, 0.51, 0.16])
cols = np.clip(base[None,:]*(0.28+0.95*lum[:,None]), 0, 1)
poly.set_facecolors(cols)
ax.add_collection3d(poly)
ax.set_xlim(0, nx); ax.set_ylim(0, ny); ax.set_zlim(0, nz)
ax.set_box_aspect((nx, ny, nz))
ax.view_init(elev=30, azim=-55)
ax.set_axis_off()

# annotation block
info = (
    "FINAL STRUCTURE  v9_sac_s2\n"
    "─────────────────────────────\n"
    "envelope      8 × 8 × 15 mm\n"
    "voxel         0.1 mm (296,400 cells)\n"
    "material      pure tungsten (W)\n"
    "volume        294.52 mm³ (equal-volume)\n"
    "electrode     fixed pad, r=1 mm, both ends\n"
    "─────────────────────────────\n"
    "R (hot)       13.63 Ω\n"
    "P_in          733.6 W\n"
    "band1         649.53 W  (623.14 W fine-mesh)\n"
    "T_steady      2986.8 K\n"
    "T_transient   3142.8 K  (< 3273.15 K, safe)\n"
    "─────────────────────────────\n"
    "verdict       TRANSIENT-SAFE ENGINEERING PICK\n"
    "gain vs v6    +169.7 %"
)
ax.text2D(0.02, 0.98, info, transform=ax.transAxes, fontsize=9,
          family="monospace", va="top", ha="left",
          bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.5", alpha=0.9))

out = ROOT / "runs" / "current" / "final_shape.png"
plt.savefig(out, bbox_inches="tight", facecolor="white")
print("wrote", out)
