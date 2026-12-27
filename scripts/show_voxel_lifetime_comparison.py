"""Place the six archived shape renders and their design-mask differences together."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from naura_topopt.official3d.fixed_electrodes import CANONICAL_ORIGIN_M, H_DESIGN_M
from naura_topopt.official3d.voxel import VoxelGrid
from naura_topopt.visualization.constraint_status import geometry_hash

RUNS = ROOT / "runs" / "official_rl_train"
OUTPUT = RUNS / "voxel_lifetime_study" / "shape_comparison.png"
SOURCE = ROOT / "data" / "feasible_library" / "v6best_start" / "mask.npy"
FONT = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
BOLD = FontProperties(fname="C:/Windows/Fonts/msyhbd.ttc")
COLORS = ["#f4f4f5", "#00699e", "#b44916", "#713d8c"]


def load_best(edit_cells, seed):
    folder = RUNS / f"voxel_lifetime_0{edit_cells}_s{seed}"
    run = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    best = run["best_feasible"]
    mask = np.load(folder / "best_feasible_mask.npy", allow_pickle=False)
    grid = VoxelGrid(mask, H_DESIGN_M, CANONICAL_ORIGIN_M)
    if geometry_hash(grid) != best["design_geometry_hash"]:
        raise ValueError(f"Best geometry hash mismatch in {folder.name}")
    return folder, best, grid.mask


def main():
    start = np.load(SOURCE, allow_pickle=False)
    if start.dtype != bool:
        start = start.astype(bool)
    h_mm = H_DESIGN_M * 1000
    x0, _, z0 = np.array(CANONICAL_ORIGIN_M) * 1000
    nx, _, nz = start.shape
    extent = (z0, z0 + nz * h_mm, x0, x0 + nx * h_mm)
    fig, axes = plt.subplots(3, 3, figsize=(16, 14), facecolor="white",
                            gridspec_kw={"height_ratios": (1, 1, 0.43)})
    fig.subplots_adjust(left=0.063, right=0.979, top=0.9, bottom=0.11,
                        hspace=0.31, wspace=0.10)
    fig.text(0.06, 0.976, "寿命风险筛查后入选的六组结构", fontproperties=BOLD,
             fontsize=24, ha="left", va="top", color="#152434")
    fig.text(0.06, 0.941, "100 V DC 稳态数值筛查  |  设计格 0.1 mm  |  求解格 0.2 mm",
             fontproperties=FONT, fontsize=13, ha="left", va="top", color="#3d4b59")
    source_dirs = []
    for seed in range(3):
        for edit_cells in (1, 2):
            folder, best, mask = load_best(edit_cells, seed)
            if edit_cells == 1 and not np.array_equal(mask, start):
                raise ValueError(f"0.1 mm geometry differs from the expected start in {folder.name}")
            if edit_cells == 2:
                added = mask & ~start
                removed = start & ~mask
            source_dirs.append(folder.name)
            ax = axes[edit_cells - 1, seed]
            ax.imshow(plt.imread(folder / "final_shape.png"))
            ax.set_axis_off()
            title = (f"{edit_cells * h_mm:.1f} mm 编辑 · 种子 {seed}  |  "
                     f"{best['P_rad_band1_W']:.1f} W")
            ax.set_title(title, fontproperties=BOLD, fontsize=14, pad=6)

        projected = added.any(axis=1).astype(np.uint8)
        projected += 2 * removed.any(axis=1).astype(np.uint8)
        ax = axes[2, seed]
        ax.imshow(projected, cmap=ListedColormap(COLORS),
                  norm=BoundaryNorm(np.arange(5) - 0.5, 4),
                  extent=extent, origin="lower", interpolation="nearest")
        ax.set_title(f"0.2 mm 入选相对起点  +{added.sum()} / −{removed.sum()} 格",
                     fontproperties=FONT, fontsize=13)
        ax.set_xticks([0, 5, 10, 15], labels=["0", "5", "10", "15"])
        ax.set_yticks([-4, 0, 4], labels=["−4", "0", "4"])
        ax.set_xlabel("Z (mm)")
        ax.set_ylabel("X (mm)")
        for spine in ax.spines.values():
            spine.set_color("#7e858e")

    fig.legend(handles=[Patch(facecolor=c, label=label) for c, label in
                       zip(COLORS[1:], ("新增体素", "移除体素", "两者沿 Y 投影重合"))],
               loc="lower center", bbox_to_anchor=(0.51, 0.054), ncol=3,
               frameon=False, prop=FONT)
    fig.text(0.06, 0.037, "功率为 0–3 µm 近似净出射。差异图沿 Y 投影，只显示发生变化的位置。",
             fontproperties=FONT, fontsize=12, color="#3d4b59")
    fig.text(0.06, 0.015, "三个 0.1 mm 入选掩码均与起点完全相同。绝对服役寿命待验证。",
             fontproperties=FONT, fontsize=12, color="#3d4b59")
    fig.savefig(OUTPUT, dpi=145, metadata={"Description": (
        "Archived final_shape.png rendered at the same size. X-Z projections of "
        "added and removed best_feasible_mask.npy cells vs library v6best_start. "
        "Source directories under runs/official_rl_train: " + ", ".join(source_dirs))})
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
