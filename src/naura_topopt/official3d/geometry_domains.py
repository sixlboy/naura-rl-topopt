"""Official-vs-project geometry domains and electrode anchoring (v7 normalisation).

This module exists to stop a category error: the *initial billet* described by
the official statement is not automatically the *final design domain*, and a
silent official text ("no outer bound was given") is not the same thing as a
prohibition.  Every claim here carries an explicit status:

* ``CONFIRMED`` -- the sentence or figure is in the official source;
* ``UNSPECIFIED`` -- the official source is silent or ambiguous;
* ``PROJECT_ASSUMPTION`` -- a modelling choice made by this project;
* ``DERIVED`` -- a mathematical consequence, not an official sentence.

The original image and its faithful transcription live in
``research/official_problem/``; locators below point to that evidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .voxel import VoxelGrid

CONFIRMED = "CONFIRMED"
UNSPECIFIED = "UNSPECIFIED"
PROJECT_ASSUMPTION = "PROJECT_ASSUMPTION"
DERIVED = "DERIVED"

STATUSES = (CONFIRMED, UNSPECIFIED, PROJECT_ASSUMPTION, DERIVED)


@dataclass(frozen=True)
class GeometryClaim:
    key: str
    question: str
    official_text: str
    locator: str
    status: str
    interpretation: str


OFFICIAL_GEOMETRY_CLAIMS: tuple[GeometryClaim, ...] = (
    GeometryClaim(
        "initial_billet",
        "官方是否定义了初始圆柱坯料？",
        "给定一个初始的圆柱形钨金属坯料；初始圆柱坯料建议参数：直径 5 mm，高度 15 mm。",
        "official_transcription.md §四.1 / §四.2(2)，part_003、part_007",
        CONFIRMED,
        "D5×H15 是官方写出的初始/建议坯料；'建议参数'不是把 D5 定为最终设计域。",
    ),
    GeometryClaim(
        "grid_resolution",
        "网格分辨率是否固定？",
        "固定体系/网格分辨率为 0.1mm。",
        "official_transcription.md §四.2(2)，part_007",
        CONFIRMED,
        "0.1 mm 是固定的设计/离散分辨率；求解网格可以是其整数粗化。",
    ),
    GeometryClaim(
        "final_design_domain",
        "最终设计域是否等同初始坯料域？",
        "几何模型应支持参数化驱动变形或基于体系/网格的直接变形；参赛团队需要自主选择体系/网格形状。",
        "official_transcription.md §四.2(2)，part_007",
        UNSPECIFIED,
        "官方没有写'最终结构必须留在初始圆柱内'，也没有给最终空间边界；把二者等同是额外解释。",
    ),
    GeometryClaim(
        "outer_envelope",
        "是否存在明确的优化后空间边界？",
        "全文未出现外扩边界、D8、最大包络尺寸等表述。",
        "official_transcription.md §四.2(2)–§四.2(4)，part_007–part_008",
        UNSPECIFIED,
        "没有明确边界不等于明确禁止外扩；也不能从沉默推出某个具体包络是官方许可。",
    ),
    GeometryClaim(
        "additive_redistribution",
        "是否允许材料重新分布到初始圆柱之外？",
        "动作空间：定义一组能够改变部件局部或整体形状的操作，例如：在指定区域进行材料'增材'或'减材'、"
        "生成内部流道或空腔、创建肋片或针状结构、调整局部厚度或进行扭转、螺旋等。",
        "official_transcription.md §四.2(3)，part_007",
        UNSPECIFIED,
        "原文明确把'增材'列为开放示例，因此项目外扩方案不与文字直接冲突；但外扩到多大仍未核准。",
    ),
    GeometryClaim(
        "electrode_relative_position",
        "电极固定的是中心、相对位置、接触面还是完整端面？",
        "电极（与外部电路的连接点）的相对空间位置保持不变。",
        "official_transcription.md §四.2(4) 约束 d，part_008",
        CONFIRMED,
        "CONFIRMED 的对象只有'相对空间位置不变'；电极面积、形状、热阻、是否覆盖完整端面均未给。",
    ),
    GeometryClaim(
        "electrode_axis_and_area",
        "电极是否明确为端面轴心/完整端面覆盖？",
        "图 2/图 4 在圆柱两端画出电极 A/B 连接块；正文未给接触面积或覆盖比例。",
        "official_transcription.md §四.2 图 2/图 4，part_006、part_009",
        UNSPECIFIED,
        "图示支持'端面轴心附近连接点'这一解释；'完整端面覆盖'和接触热边界都是项目假设。",
    ),
    GeometryClaim(
        "equal_volume",
        "等体积的精确含义是什么？",
        "优化后部件所用材料体积应与原材料体积严格相等。",
        "official_transcription.md §四.2(4) 约束 a，part_008",
        CONFIRMED,
        "严格相等是官方约束；工程上必须同时报告解析体积与 0.1 mm 离散格体积，二者不可混用。",
    ),
    GeometryClaim(
        "manufacturing_constraints",
        "是否有其他制造/尺寸约束？",
        "结构保持整体性，避免生成无法制造的孤立碎片；输出 STEP 与 STL。",
        "official_transcription.md §四.2(4) 约束 c / §四.2(5)，part_008–part_009",
        UNSPECIFIED,
        "除单连通、可导出 CAD/STL 外，未给最小特征、壁厚、最大外接尺寸等制造限值。",
    ),
    GeometryClaim(
        "confined_impossibility",
        "若设计域=初始圆柱且体积严格相等，能否做非平凡减材拓扑优化？",
        "数学推导：D_final=D_initial 且 V_final=V_initial、材料不可压缩时，"
        "体素集合必须等于初始集合（允许测度为零的边界差），因此没有非平凡拓扑自由度。",
        "DERIVED from §四.2(2) + §四.2(4)a；不是官方原文",
        DERIVED,
        "因此'留在初始圆柱内 + 等体积 + 非平凡拓扑优化'三者不能同时成立；"
        "外扩或换设计域不是由 D5 包络直接推翻，而是让约束组有解的必要建模选择。",
    ),
)


@dataclass(frozen=True)
class GeometryDomains:
    """Three domains that must never be conflated."""

    initial_material_domain: dict[str, Any]
    design_space_domain: dict[str, Any]
    electrode_fixed_region: dict[str, Any]
    status_register: tuple[GeometryClaim, ...] = OFFICIAL_GEOMETRY_CLAIMS

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status_register"] = [asdict(c) for c in self.status_register]
        return d


def geometry_domains(*, envelope_lx_m: float = 8.0e-3,
                     envelope_ly_m: float = 8.0e-3,
                     height_m: float = 15.0e-3,
                     electrode_radius_m: float = 1.0e-3) -> GeometryDomains:
    """Return the normalised domains used by the v7 re-check.

    The project envelope is a box anchored at the electrode axis at one corner.
    This keeps the two electrodes on the official axis while allowing a large
    design domain; it is explicitly a ``PROJECT_ASSUMPTION``, not an official
    boundary.
    """
    return GeometryDomains(
        initial_material_domain={
            "kind": "solid_cylinder",
            "diameter_m": 5.0e-3,
            "height_m": height_m,
            "status": CONFIRMED,
            "note": "官方写出的初始/建议坯料，不自动等于最终设计域",
        },
        design_space_domain={
            "kind": "box_corner_anchored_at_electrode_axis",
            "lx_m": envelope_lx_m,
            "ly_m": envelope_ly_m,
            "lz_m": height_m,
            "status": PROJECT_ASSUMPTION,
            "note": "官方未给最终边界；D8 类盒仅为本项目的可设计空间假设",
        },
        electrode_fixed_region={
            "kind": "axis_centered_end_pads",
            "centers_xy_m": [0.0, 0.0],
            "z_m": [0.0, height_m],
            "radius_m": electrode_radius_m,
            "position_status": CONFIRMED,
            "area_status": PROJECT_ASSUMPTION,
            "note": "轴线端面连接点与图示一致；接触面积/热阻未给",
        },
    )


def axis_anchor_origin(grid: VoxelGrid, *, z_origin: float | None = None) -> tuple[float, float, float]:
    """Origin that puts the centroid of the z=0 electrode pad at x=y=0.

    Even 0.1 mm grids have no cell centre exactly at zero, so the pad centroid
    is used instead of a single cell.  Material occupancy and connectivity are
    untouched; this is a coordinate/electrode-frame correction.
    """
    fixed = np.asarray(grid.meta.get("fixed"), bool)
    idx = np.argwhere(fixed[:, :, 0])
    if idx.size == 0:
        raise ValueError("grid has no fixed electrode pad on z=0")
    h = float(grid.h)
    x_off = (float(idx[:, 0].mean()) + 0.5) * h
    y_off = (float(idx[:, 1].mean()) + 0.5) * h
    return (-x_off, -y_off, float(grid.origin[2] if z_origin is None else z_origin))


def axis_anchor_grid(grid: VoxelGrid, *, z_origin: float | None = None) -> VoxelGrid:
    """Re-anchor the coordinate origin so the z=0 pad centroid sits at x=y=0.

    IMPORTANT (v7 final boundary audit): this is a COORDINATE TRANSLATION only.
    ``mask`` and ``meta['fixed']`` are copied unchanged, so the electrode cells
    and their position relative to the tungsten structure are identical.  It
    does NOT move the contact to the structure axis -- see
    ``scripts/verify_v7_electrode_boundary.py`` (classification
    ``COORDINATE_TRANSLATION_ONLY``).  Do not describe this as an electrode
    contact fix.
    """
    origin = axis_anchor_origin(grid, z_origin=z_origin)
    meta = {k: (np.asarray(v, bool) if k in ("fixed", "designable")
                and isinstance(v, (list, tuple)) else v)
            for k, v in grid.meta.items()}
    meta["coordinate_frame"] = "PAD_CENTROID_AT_ORIGIN_COORDINATE_TRANSLATION_ONLY"
    meta["original_origin_m"] = tuple(float(v) for v in grid.origin)
    meta["axis_anchor_origin_m"] = origin
    return VoxelGrid(grid.mask.copy(), grid.h, origin, meta)
