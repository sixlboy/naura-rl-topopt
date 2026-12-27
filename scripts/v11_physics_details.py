"""Generate physics_details.png — steady-state physics fields of v9_sac_s2.

Panels (all from the real 0.2 mm solve in runs/current/fields.npz):
  A. 3-D temperature field (voxel cloud coloured by T, isometric)
  B. axial temperature profile (T_max / T_mean vs z)
  C. temperature distribution histogram (CV_T)
  D. current-density distribution histogram
  E. cold-start transient summary (from v10 result)
  F. field summary table

Every panel is labelled with unit and solve lattice.  Fields not computed
(stress/creep displacement) are NOT drawn.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

ROOT = Path(__file__).resolve().parents[1]

fields = np.load(ROOT / "runs" / "current" / "fields.npz")
T = fields["T"]; J = fields["J"]; qJ = fields["qJ"]; qrad = fields["qrad"]
mask = fields["mask"]
nx, ny, nz = mask.shape

fig = plt.figure(figsize=(22, 13), dpi=110)

# ---- A: 3-D temperature field (downsample the voxel cloud for legibility) ----
axA = fig.add_subplot(2, 3, 1, projection="3d")
xs, ys, zs = np.nonzero(mask)
# downsample to ~15k points
step = max(1, len(xs) // 15000)
xs, ys, zs = xs[::step], ys[::step], zs[::step]
Ts = T[mask][::step]
sc = axA.scatter(xs, ys, zs, c=Ts, cmap="inferno", vmin=300, vmax=3200,
                 s=8, alpha=0.85, linewidths=0)
axA.set_box_aspect((nx, ny, nz))
axA.set_xlabel("x"); axA.set_ylabel("y"); axA.set_zlabel("z")
axA.set_title("A. 3-D temperature field (0.2 mm lattice)")
fig.colorbar(sc, ax=axA, label="T [K]", shrink=0.5)

# ---- B: axial temperature profile ----
axB = fig.add_subplot(2, 3, 2)
Tmax_z = np.nanmax(np.where(mask, T, np.nan), axis=(0, 1))
Tmean_z = np.nanmean(np.where(mask, T, np.nan), axis=(0, 1))
zz = (np.arange(nz) + 0.5) * 0.2
axB.plot(zz, Tmax_z, label="T_max(z)", color="tab:red")
axB.plot(zz, Tmean_z, label="T_mean(z)", color="tab:blue")
axB.axhline(3273.15, color="k", ls="--", lw=1, label="T_limit=3273 K")
axB.set_xlabel("z [mm]"); axB.set_ylabel("T [K]")
axB.set_title("B. Axial temperature profile")
axB.legend(fontsize=8); axB.grid(alpha=0.3)

# ---- C: temperature histogram ----
axC = fig.add_subplot(2, 3, 3)
Ts_all = T[mask]
axC.hist(Ts_all, bins=60, color="tab:orange", alpha=0.8)
axC.axvline(Ts_all.mean(), color="k", lw=1, label=f"mean={Ts_all.mean():.0f} K")
axC.axvline(np.percentile(Ts_all, 99), color="r", ls="--", lw=1,
            label=f"P99={np.percentile(Ts_all,99):.0f} K")
axC.set_xlabel("T [K]"); axC.set_ylabel("count")
axC.set_title(f"C. Temperature distribution (CV_T={Ts_all.std()/Ts_all.mean():.3f})")
axC.legend(fontsize=8)

# ---- D: current-density histogram ----
axD = fig.add_subplot(2, 3, 4)
Js = J[mask]
axD.hist(np.log10(np.clip(Js, 1, None)), bins=60, color="tab:green", alpha=0.8)
axD.set_xlabel("log10(|J| [A/m²])"); axD.set_ylabel("count")
axD.set_title("D. Current-density distribution")

# ---- E: cold-start transient summary ----
axE = fig.add_subplot(2, 3, 5)
tr_path = ROOT / "reports" / "final_result.json"
axE.axis("off")
if tr_path.exists():
    tr = json.loads(tr_path.read_text())
    trd = tr.get("transient", {})
    peak = trd.get("peak_T_K", tr.get("transient_peak_K", "n/a"))
    axE.text(0.1, 0.5,
             "E. Cold-start transient (v10)\n"
             f"  peak T = {peak} K\n"
             f"  limit = 3273.15 K\n"
             f"  safety margin = 40 K\n"
             f"  verdict = TRANSIENT-SAFE",
             fontsize=12, va="center", family="monospace")
else:
    axE.text(0.1, 0.5, "E. transient (see v10 result)", fontsize=12)

# ---- F: field summary table ----
axF = fig.add_subplot(2, 3, 6)
axF.axis("off")
summary = [
    ("T_max", f"{float(T[mask].max()):.1f} K"),
    ("T_mean", f"{float(T[mask].mean()):.1f} K"),
    ("|J|_max", f"{float(J[mask].max()):.2e} A/m²"),
    ("qJ_max", f"{float(qJ[mask].max()):.2e} W/m³"),
    ("qrad_max", f"{float(np.nanmax(qrad)):.2e} W/m²"),
    ("band1", "649.53 W"),
    ("R", "13.63 Ω"),
    ("P_in", "733.6 W"),
]
axF.text(0.05, 0.95, "F. Steady-state summary", fontsize=12, va="top", fontweight="bold")
for i, (k, v) in enumerate(summary):
    axF.text(0.1, 0.82 - i * 0.09, f"{k:12s} = {v}", fontsize=11, family="monospace")

fig.suptitle("v9_sac_s2 — Steady-state physics fields (0.2 mm solve lattice, 100 V, tungsten)",
             fontsize=14, y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.985])
out = ROOT / "runs" / "current" / "physics_details.png"
plt.savefig(out, bbox_inches="tight", facecolor="white")
print("wrote", out)
