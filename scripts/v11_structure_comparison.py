"""Generate structure_comparison.png — original vs industrial vs final topology.

Shows, at the same scale and viewing direction:
  A. original solid cylinder (D5 x H15)
  B. best industrial baseline (multi-layer helix / slotted tube)
  C. v9_sac_s2 free topology (final pick)
  D. added/removed/retained diff vs v6best start

All from real masks; the industrial baseline is the slotted tube (the closest
to a manufacturable industrial form that reaches meaningful volume).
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

from naura_topopt.official3d import industrial_structures as ist
from naura_topopt.official3d.spec import OfficialSpec
from naura_topopt.official3d.voxel import VoxelGrid


def surface_faces(m, h=0.1e-3):
    g = VoxelGrid(m, h, (0,0,0))
    f = g.facets(area_model="raw")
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
    return np.array(verts, float), np.array(face_verts)


def render(ax, verts, faces, elev, azim, color, title):
    poly = Poly3DCollection(verts[faces], alpha=1.0, linewidths=0, facecolors=color, edgecolors="none")
    ax.add_collection3d(poly)
    ax.set_box_aspect((80, 80, 150))
    ax.set_xlim(0, 80); ax.set_ylim(0, 80); ax.set_zlim(0, 150)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)


# final pick
final = np.load(ROOT / "runs" / "current" / "best_shape.npy")
if final.dtype != bool:
    final = final > 0.5

# original solid cylinder on the same 80x80x150 lattice
spec = OfficialSpec()
cyl = ist.solid(spec)
# pad to same shape
cyl_m = np.zeros((80, 80, 150), bool)
c = cyl.mask
sh = c.shape
x0 = (80 - sh[0]) // 2; y0 = (80 - sh[1]) // 2
cyl_m[x0:x0+sh[0], y0:y0+sh[1], :sh[2]] = c

# industrial baseline: slotted tube (downsample to same lattice approx)
st = ist.slotted_tube(spec, n_slots=4, wall=0.6e-3)
st_m = np.zeros((80, 80, 150), bool)
c2 = st.mask
sh2 = c2.shape
x0 = (80 - sh2[0]) // 2; y0 = (80 - sh2[1]) // 2
st_m[x0:x0+sh2[0], y0:y0+sh2[1], :sh2[2]] = c2

# v6best start
v6 = np.load(ROOT / "runs" / "official_rl_train" / "v6_sac_rad_s0" / "best_shape.npy")
if v6.dtype != bool:
    v6 = v6 > 0.5

fig = plt.figure(figsize=(16, 10), dpi=110)

v1, f1 = surface_faces(cyl_m)
axA = fig.add_subplot(2, 3, 1, projection="3d")
render(axA, v1, f1, 30, -55, (0.6,0.6,0.6), "A. Original solid cylinder")

v2, f2 = surface_faces(st_m)
axB = fig.add_subplot(2, 3, 2, projection="3d")
render(axB, v2, f2, 30, -55, (0.4,0.6,0.9), "B. Slotted tube (industrial)")

v3, f3 = surface_faces(final)
axC = fig.add_subplot(2, 3, 3, projection="3d")
render(axC, v3, f3, 30, -55, (0.85,0.51,0.16), "C. v9_sac_s2 (final)")

# D/E/F: diff vs v6best
added = final & ~v6
removed = v6 & ~final
retained = v6 & final

va, fa = surface_faces(added)
vr, fr = surface_faces(removed)
vret, fret = surface_faces(retained)

axD = fig.add_subplot(2, 3, 4, projection="3d")
if len(fa):
    render(axD, va, fa, 30, -55, (0.2,0.8,0.3), f"D. Added ({added.sum():,} cells)")
else:
    axD.set_title(f"D. Added (0 cells)")

axE = fig.add_subplot(2, 3, 5, projection="3d")
if len(fr):
    render(axE, vr, fr, 30, -55, (0.9,0.3,0.3), f"E. Removed ({removed.sum():,} cells)")
else:
    axE.set_title(f"E. Removed (0 cells)")

axF = fig.add_subplot(2, 3, 6, projection="3d")
if len(fret):
    render(axF, vret, fret, 30, -55, (0.7,0.7,0.7), f"F. Retained ({retained.sum():,} cells)")
else:
    axF.set_title("F. Retained")

fig.suptitle("Structure comparison — original vs industrial vs free topology (same scale & view)",
             fontsize=14, y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.985])
out = ROOT / "runs" / "current" / "structure_comparison.png"
plt.savefig(out, bbox_inches="tight", facecolor="white")
print("wrote", out)
print("added", added.sum(), "removed", removed.sum(), "retained", retained.sum())
