"""Render pairwise edit-voxel morphology comparisons from the saved masks."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from naura_topopt.official3d import fixed_electrodes as fe
from naura_topopt.official3d.voxel import _neighbour_count_of
from naura_topopt.visualization import render_3d as render
from naura_topopt.visualization.final_shape import ISOMETRIC_CAMERA

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

OUT = ROOT / "runs" / "official_rl_train" / "voxel_scale_study"
FONT = FontProperties(fname=str(Path("C:/Windows/Fonts/msyh.ttc")))
H_MM = fe.H_DESIGN_M * 1e3
ORIGIN_MM = np.asarray(fe.CANONICAL_ORIGIN_M) * 1e3
ADD, REMOVE, SOLID = "#007E87", "#BE4717", "#798898"


def load_mask(path):
    m = np.load(ROOT / Path(path), allow_pickle=False)
    if m.dtype != bool or m.shape != (fe.NX, fe.NY, fe.NZ) or m.sum() != 296400:
        raise ValueError(f"Unexpected design mask: {path}")
    return m


def draw_geometry(ax, mask):
    render.setup_axes(ax, mask.shape, fe.H_DESIGN_M, fe.CANONICAL_ORIGIN_M,
                      camera=ISOMETRIC_CAMERA, show_floor=False)
    contact = mask & fe.ELECTRODE_PAD_1MM
    render.draw_solid(ax, mask, fe.H_DESIGN_M, fe.CANONICAL_ORIGIN_M,
                      electrode_mask=contact, camera=ISOMETRIC_CAMERA, linewidth=0.035)
    render.mark_electrodes(ax, mask, fe.H_DESIGN_M, fe.CANONICAL_ORIGIN_M,
                           labels=("A", "B"), electrode_mask=contact)


def draw_projection(ax, add, remove, dim):
    for cells, color, marker in ((remove, REMOVE, "x"), (add, ADD, "+")):
        xz = np.argwhere(cells.any(axis=1 - dim))
        pts = (xz + 0.5) * H_MM + ORIGIN_MM[[dim, 2]]
        ax.scatter(pts[:, 0], pts[:, 1], s=12, c=color, marker=marker, linewidths=0.8)
    ax.set(xlim=(-4, 4), ylim=(0, 15), xticks=(-4, 0, 4), yticks=(0, 5, 10, 15),
           xlabel=f"{'XY'[dim]}  (mm)")
    ax.set_aspect("equal")
    ax.grid(True, linewidth=0.45, color="#DFE4E9")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, length=2, colors="#4B5563")
    for spine in ax.spines.values():
        spine.set_color("#C9D1D8")


def overview(rows, mask_field, fname):
    selected = mask_field == "final_mask"
    fig = plt.figure(figsize=(12.3, 12.2), facecolor="white")
    axes = fig.add_gridspec(3, 4, left=0.055, right=0.96, top=0.87, bottom=0.095,
                            width_ratios=(1.35, 1.35, 0.78, 0.78), hspace=0.24, wspace=0.28)
    title = "稳态筛选选中的最终结构" if selected else "训练末轮保留的结构"
    fig.text(0.051, 0.969, title, fontproperties=FONT, fontsize=23, color="#182432")
    fig.text(0.052, 0.931, "三对等体积结构 · 左右模型使用同一视角和比例 · 设计格 0.1 mm",
             fontproperties=FONT, fontsize=11.0, color="#48586A")
    for idx, (fine, coarse) in enumerate(zip(rows[::2], rows[1::2])):
        before, after = load_mask(fine[mask_field]), load_mask(coarse[mask_field])
        add, rem = after & ~before, before & ~after
        expected = "modified_design_cells" if selected else "retained_modified_design_cells"
        for col, (row, mask) in enumerate(((fine, before), (coarse, after))):
            ax = fig.add_subplot(axes[idx, col], projection="3d")
            draw_geometry(ax, mask)
            if idx == 0:
                ax.set_title(f"{row['edit_voxel_mm']:.1f} mm 编辑", fontproperties=FONT,
                             fontsize=13, weight="bold", y=1.045)
            ax.text2D(0.5, -0.022, f"相对起点改动 {row[expected]:,} 格", transform=ax.transAxes,
                      ha="center", fontproperties=FONT, fontsize=9.5, color="#3C4D60")
            if col == 0:
                ax.text2D(0.01, 0.50, f"种子 {row['seed']}", transform=ax.transAxes,
                          fontproperties=FONT, fontsize=10, color="#14283B", rotation=90)
        for dim in (0, 1):
            ax = fig.add_subplot(axes[idx, dim + 2])
            draw_projection(ax, add, rem, dim)
            if dim == 0:
                ax.set_ylabel("Z  (mm)", fontsize=9)
            else:
                ax.tick_params(labelleft=False)
            if idx == 0:
                ax.set_title(f"差异投影  {'XY'[dim]}–Z", fontproperties=FONT, fontsize=11, pad=8)
    handles = [Line2D([], [], color=ADD, marker="+", linestyle="None", markersize=9),
               Line2D([], [], color=REMOVE, marker="x", linestyle="None", markersize=7)]
    fig.legend(handles, ["仅 0.2 mm 组有材料", "仅 0.1 mm 组有材料"], loc="lower left",
               bbox_to_anchor=(0.045, 0.033), ncol=2, frameon=False, prop=FONT)
    fig.text(0.053, 0.023, "差异图沿另一横轴投影，重叠点可能来自不同深度。A / B 为电极。",
             fontproperties=FONT, fontsize=9, color="#48586A")
    fig.savefig(OUT / fname, dpi=170, facecolor="white")
    plt.close(fig)


def blocks(mask):
    nx, ny, nz = mask.shape
    return mask.reshape(nx // 2, 2, ny // 2, 2, nz // 2, 2)


def describe_selected(before, after, seed):
    added, removed = after & ~before, before & ~after
    changed = blocks(added).all(axis=(1, 3, 5))
    still_full = blocks(before & after).all(axis=(1, 3, 5))
    bridges = []
    for axis in range(3):
        full = np.moveaxis(still_full, axis, 0)
        changed_ax = np.moveaxis(changed, axis, 0)
        bridge = np.zeros_like(changed_ax)
        bridge[1:-1] = changed_ax[1:-1] & full[:-2] & full[2:]
        bridges.append(np.moveaxis(bridge, 0, axis))
    whole = int(changed.sum())
    if added.sum() != whole * 8 or removed.sum() != added.sum():
        raise ValueError("Expected whole, equal-volume blocks in the selected coarse edit")
    summary = {"seed": seed, "added_cells": int(added.sum()),
               "removed_cells": int(removed.sum()), "added_blocks": whole,
               "bridge_blocks_union": int(np.logical_or.reduce(bridges).sum()),
               "bridge_blocks_xyz": [int(b.sum()) for b in bridges],
               "removed_exposed_cells": int((removed & (_neighbour_count_of(before) < 6)).sum()),
               "changed_contact_cells": int(((before ^ after) & fe.ELECTRODE_PAD_1MM).sum())}
    return summary, bridges[2]


def draw_bridge(before, after, bridges_z):
    sites = np.argwhere(bridges_z)
    center = (np.asarray(bridges_z.shape) - 1) / 2
    chosen = sites[np.argmin(np.linalg.norm(sites - center, axis=1))]
    ix, iy, iz = (2 * chosen).tolist()
    x0, x1 = max(0, ix - 11), min(before.shape[0], ix + 13)
    z0, z1 = max(0, iz - 9), min(before.shape[2], iz + 11)
    start = before[x0:x1, iy, z0:z1].T
    end = after[x0:x1, iy, z0:z1].T
    extent = (ORIGIN_MM[0] + x0 * H_MM, ORIGIN_MM[0] + x1 * H_MM, z0 * H_MM, z1 * H_MM)
    x, z = ORIGIN_MM[0] + ix * H_MM, iz * H_MM
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.4), facecolor="white")
    fig.subplots_adjust(left=0.085, right=0.965, top=0.76, bottom=0.18, wspace=0.28)
    fig.text(0.065, 0.932, "局部放大｜种子 1 的层间连接", fontproperties=FONT, fontsize=19,
             color="#182432")
    fig.text(0.066, 0.855, f"同一 X–Z 切片 · Y = {ORIGIN_MM[1] + (iy + 0.5) * H_MM:.2f} mm",
             fontproperties=FONT, fontsize=10.5, color="#48586A")
    cmap = ListedColormap(["#FFFFFF", SOLID, ADD, REMOVE])
    for ax, pixels, name, outline in zip(
            axs, (start.astype(int) + 2 * (start & ~end), end.astype(int) + (end & ~start)),
            ("0.1 mm 编辑 · 层间有空隙", "0.2 mm 编辑 · 新增材料连接两层"), ("#33465C", ADD)):
        ax.imshow(pixels, extent=extent, origin="lower", cmap=cmap, vmin=0, vmax=3,
                  interpolation="nearest")
        ax.add_patch(Rectangle((x, z), 2 * H_MM, 2 * H_MM, fill=False,
                               edgecolor=outline, linewidth=1.6, linestyle="--"))
        ax.set_title(name, fontproperties=FONT, fontsize=11, pad=8)
        ax.set(xlabel="X  (mm)", ylabel="Z  (mm)")
        ax.tick_params(labelsize=9)
    fig.text(0.065, 0.035, "灰色为两组共有材料，青色为 0.2 mm 组新增材料，橙色为 0.2 mm 组删除的材料。",
             fontproperties=FONT, fontsize=9, color="#48586A")
    fig.savefig(OUT / "voxel_scale_bridge_seed1.png", dpi=170, facecolor="white")
    plt.close(fig)
    return {"seed": 1, "design_y_index": iy, "roi_x_cell_bounds": [x0, x1],
            "roi_z_cell_bounds": [z0, z1], "marked_block_origin_design_idx": [ix, iy, iz]}


def main():
    source = OUT / "voxel_scale_report.json"
    report = json.loads(source.read_text(encoding="utf-8"))
    if report["status"] != "COMPLETE":
        raise ValueError("Three completed pairs are required")
    rows = sorted(report["runs"], key=lambda r: (r["seed"], r["edit_voxel_mm"]))
    records = []
    for fine, coarse in zip(rows[::2], rows[1::2]):
        before, after = load_mask(fine["final_mask"]), load_mask(coarse["final_mask"])
        stats, axial_bridges = describe_selected(before, after, fine["seed"])
        stats.update(selected_masks=[str(ROOT / row["final_mask"]) for row in (fine, coarse)],
                     retained_masks=[str(ROOT / row["retained_mask"]) for row in (fine, coarse)])
        records.append(stats)
        if fine["seed"] == 1:
            close_up = draw_bridge(before, after, axial_bridges)
    overview(rows, "final_mask", "voxel_scale_selected_shapes.png")
    overview(rows, "retained_mask", "voxel_scale_retained_shapes.png")
    (OUT / "voxel_scale_shape_comparison.json").write_text(json.dumps({
        "report": str(source), "design_resolution_mm": H_MM, "camera": ISOMETRIC_CAMERA,
        "projection": "Binary occupancy of changed voxel centers projected along X or Y",
        "bridge_definition": "Added full 2×2×2 block with two opposite full blocks retained",
        "selected_pair_differences": records, "bridge_cut": close_up,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
