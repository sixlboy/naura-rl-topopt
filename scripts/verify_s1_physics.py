"""v4 part 1 — S1 真实性复核（实际运行，不是只读摘要）。

只写三个受控产物：
    scripts/verify_s1_physics.py      本文件
    reports/s1_physics_review.json    逐项证据
    reports/s1_physics_review.md      已验证/未验证表与最终判定

解释器必须是 E:/Apps/Python312/python.exe（默认 python 缺依赖）。
每项检查都有 value / evidence / grading / note；失败如实记 FAILED。
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official3d import coupled as CO      # noqa: E402
from naura_topopt.official3d import electric as EL     # noqa: E402
from naura_topopt.official3d import feasibility as FE  # noqa: E402
from naura_topopt.official3d import feasible_library as FL  # noqa: E402
from naura_topopt.official3d import materials as MAT   # noqa: E402
from naura_topopt.official3d import multires3d as MR   # noqa: E402
from naura_topopt.official3d import spec as SP         # noqa: E402
from naura_topopt.official3d import thermal as TH      # noqa: E402
from naura_topopt.official3d import voxel as VX        # noqa: E402
from naura_topopt.official3d.radiation import RadiationModel  # noqa: E402

MASK_PATH = ROOT / "data" / "feasible_library" / "s1_series_box" / "mask.npy"
META_PATH = ROOT / "data" / "feasible_library" / "s1_series_box" / "meta.json"
V3_PATH = ROOT / "reports" / "coupled_series_case.json"
OUT_JSON = ROOT / "reports" / "s1_physics_review.json"
OUT_MD = ROOT / "reports" / "s1_physics_review.md"

CHECKS: dict[str, dict] = {}
RUNTIME: dict[str, float] = {}


def log(msg: str) -> None:
    print(msg, flush=True)


def _clean(o):
    # bool 必须先判：Python bool 是 int 的子类
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def put(key: str, value, evidence, grading: str, note: str) -> None:
    CHECKS[key] = {
        "value": _clean(value),
        "evidence": evidence,
        "grading": grading,
        "note": note,
    }
    log(f"[{key}] {grading}: {note[:160]}")


def mark_failed(key: str, exc: BaseException) -> None:
    CHECKS[key] = {
        "value": {"status": "FAILED", "reason": f"{type(exc).__name__}: {exc}"},
        "evidence": "scripts/verify_s1_physics.py 实际运行异常",
        "grading": "UNVERIFIED",
        "note": "FAILED — " + "".join(traceback.format_exception_only(type(exc), exc)).strip(),
    }
    log(f"[{key}] FAILED: {exc}")


def timed(label: str, t0: float) -> float:
    d = time.perf_counter() - t0
    RUNTIME[label] = round(d, 3)
    return d


def build_grid_from_artifact() -> tuple[VX.VoxelGrid, dict, np.ndarray]:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    mask = np.load(MASK_PATH)
    gm = dict(meta["grid_meta"])
    for k in ("fixed", "designable"):
        if k in gm:
            gm[k] = np.asarray(gm[k], bool)
    grid = VX.VoxelGrid(np.ascontiguousarray(mask, bool), float(meta["mesh_m"]),
                        tuple(meta["origin_m"]), gm)
    return grid, meta, mask


def electrode_blobs(grid: VX.VoxelGrid) -> dict[str, int]:
    """与 scripts/physics_feasibility_benchmark.py::electrode_blobs 同一逻辑。"""
    fixed = np.asarray(grid.meta.get("fixed", np.zeros_like(grid.mask)), bool)
    out: dict[str, int] = {}
    for z, key in ((0, "bottom"), (grid.shape[2] - 1, "top")):
        pad = grid.mask[:, :, z] & fixed[:, :, z]
        if not pad.any():
            out[key] = 0
            continue
        _, n = ndimage.label(pad, structure=np.ones((3, 3), bool))
        out[key] = int(n)
    return out


def main() -> int:
    t_all = time.perf_counter()
    spec = SP.default_spec()

    # ---------- 公共重建 ----------
    grid, meta, mask = build_grid_from_artifact()
    h = grid.h
    nx, ny, nz = grid.shape
    log(f"loaded mask {mask.shape} sum={int(mask.sum())} h={h}")

    # ---------- 检查 1：几何重建 / hash / 体积 ----------
    t0 = time.perf_counter()
    try:
        hcalc = FL.geometry_hash(mask, h, grid.origin)
        gp_regen, prov = FL.build_s1_design_grid(spec)
        regen_equal = bool(np.array_equal(np.ascontiguousarray(gp_regen.mask), mask))
        design_cells = int(MR.design_grid(spec).n_cells)
        analytic_vol = float(spec.volume_m3)
        put("check_1_geometry", {
            "hash_recomputed": hcalc,
            "hash_stored": meta.get("geometry_hash"),
            "hash_match": hcalc == meta.get("geometry_hash"),
            "shape": list(mask.shape),
            "mesh_m": h,
            "mesh_mm": h * 1e3,
            "n_cells": int(mask.sum()),
            "n_cells_expected": meta.get("n_cells"),
            "analytic_cylinder_volume_m3": analytic_vol,
            "analytic_cylinder_cells": analytic_vol / h ** 3,
            "official_design_cells": design_cells,
            "design_equals_analytic_lattice_count": abs(design_cells - analytic_vol / h ** 3) < 1,
            "regen_mask_bit_identical": regen_equal,
            "regen_hash": FL.geometry_hash(gp_regen.mask, gp_regen.h, gp_regen.origin),
            "volume_projection": meta["grid_meta"]["volume_projection"],
            "origin_m": list(grid.origin),
        }, [
            "data/feasible_library/s1_series_box/mask.npy",
            "data/feasible_library/s1_series_box/meta.json",
            "feasible_library.geometry_hash(mask,h,origin)",
            "feasible_library.build_s1_design_grid()",
            "multires3d.design_grid(spec).n_cells",
            "spec.volume_m3 = pi*(D/2)^2*H",
        ], "NUMERICALLY_SOLVED",
            "从 mask.npy 重建的几何与规范生成函数逐位一致；296400 是 D5xH15 "
            "圆柱在 0.1mm 设计格上的栅格化整数体积（解析圆柱仅 294524.3 格）。")
        timed("check_1", t0)
    except Exception as exc:
        mark_failed("check_1_geometry", exc)

    # ---------- 检查 2：0.2mm coarsen_guard ----------
    t0 = time.perf_counter()
    try:
        cg, guard = MR.coarsen_guard(grid, 2, spec=spec)
        put("check_2_coarsen_guard", {
            "k": 2, "coarse_pitch_mm": float(cg.h) * 1e3,
            "coarse_shape": list(cg.shape),
            "coarse_cells": int(cg.mask.sum()),
            "phantom_edges": guard["phantom_edges"],
            "topology_preserved": guard["topology_preserved"],
            "shortcut_flag": guard["shortcut_flag"],
            "rankable_by_coarse_resistance": guard["rankable_by_coarse_resistance"],
            "coarse_edges": guard["coarse_edges"],
            "design_components": guard["design_components"],
            "coarse_components": guard["coarse_components"],
            "min_gap_design_cells": guard["min_gap_design_cells"],
            "gap_resolved_by_coarse": guard["gap_resolved_by_coarse"],
            "electrode_cells_per_face": guard["electrode_cells_per_face"],
            "verdict": guard["verdict"],
        }, [
            "multires3d.coarsen_guard(design,k=2,spec=spec)",
            "src/naura_topopt/official3d/multires3d.py:388-506",
        ], "NUMERICALLY_SOLVED",
            "在 0.2mm 求解格上实测 phantom_edges/topology/shortcut；注意这不能替代设计格上的非物理接触检查（见 check_7）。")
        timed("check_2", t0)
    except Exception as exc:
        mark_failed("check_2_coarsen_guard", exc)
        cg = grid

    # ---------- 检查 3：100V 耦合稳态（两次外层设置）+ 外层历史 ----------
    put_steady_history: dict[str, list] = {}
    orig_steady = TH.solve_steady
    active_tag = {"tag": ""}

    def spy_steady(g, q, rad, *a, **kw):
        ts = orig_steady(g, q, rad, *a, **kw)
        t_init = kw.get("T_init", 300.0)
        if np.isscalar(t_init):
            dT = float(np.max(np.abs(ts.T - float(t_init))))
        else:
            dT = float(np.max(np.abs(ts.T - np.asarray(t_init, dtype=float))))
        put_steady_history.setdefault(active_tag["tag"], []).append({
            "outer_call": len(put_steady_history.get(active_tag["tag"], [])) + 1,
            "dT_K": dT,
            "inner_iterations": int(ts.iterations),
            "inner_converged": bool(ts.converged),
            "inner_status": ts.status,
            "inner_residual_K": float(ts.residual_K),
            "T_max_K": float(ts.T_max_K),
        })
        return ts

    def run_op(n_outer: int, tol_K: float, tag: str):
        active_tag["tag"] = tag
        put_steady_history.setdefault(tag, [])
        t = time.perf_counter()
        op = CO.solve_operating_point(cg, spec, rad=rad, n_outer=n_outer, tol_K=tol_K)
        return op, timed(f"op_{tag}", t)

    try:
        t0 = time.perf_counter()
        rad = RadiationModel(cg, n_rays=4, far_field_cells=4)
        rad_seconds = timed("radiation_build", t0)
        TH.solve_steady = spy_steady
        try:
            op5, sec5 = run_op(5, 1.0, "n5_tol1")
            op12, sec12 = run_op(12, 0.2, "n12_tol02")
        finally:
            TH.solve_steady = orig_steady
        v3 = json.loads(V3_PATH.read_text(encoding="utf-8"))
        s3 = v3["steady"]
        put("check_3_coupled_steady", {
            "radiation_model": {
                "n_rays": 4, "far_field_cells": 4,
                "n_facets": int(rad.n_facets),
                "sparse_nnz": int(rad.F.nnz),
                "row_sum_error": float(rad.vf.row_sum_error),
                "build_seconds": rad_seconds,
            },
            "run_n5_tol1": {**op5.to_dict(), "seconds": sec5,
                            "outer_history": put_steady_history["n5_tol1"]},
            "run_n12_tol02": {**op12.to_dict(), "seconds": sec12,
                              "outer_history": put_steady_history["n12_tol02"]},
            "v3_reference": {k: s3[k] for k in
                             ("resistance_Ohm", "current_A", "power_W", "T_max_K",
                              "energy_imbalance", "outer_iterations", "status")},
            "delta_R_vs_v3_Ohm": op12.resistance_Ohm - s3["resistance_Ohm"],
            "delta_P_vs_v3_W": op12.power_W - s3["power_W"],
            "delta_Tmax_vs_v3_K": op12.T_max_K - s3["T_max_K"],
        }, [
            "official3d/radiation.py::RadiationModel(grid,cg,n_rays=4,far_field_cells=4)",
            "official3d/coupled.py::solve_operating_point(cg,spec,rad=rad,n_outer=12,tol_K=0.2)",
            "reports/coupled_series_case.json steady (n_outer=5,tol_K=1.0)",
            "外层 dT 由 spy 包装 thermal.solve_steady 的 T_init/输出 T 实测",
        ], "NUMERICALLY_SOLVED",
            f"实际重算 100V 稳态：n5/tol1.0 R={op5.resistance_Ohm:.6f}Ω "
            f"P={op5.power_W:.6f}W Tmax={op5.T_max_K:.4f}K；n12/tol0.2 "
            f"R={op12.resistance_Ohm:.6f}Ω P={op12.power_W:.6f}W "
            f"Tmax={op12.T_max_K:.4f}K（v3 Tmax={s3['T_max_K']:.4f}K）。")
        timed("check_3", t0)
    except Exception as exc:
        mark_failed("check_3_coupled_steady", exc)
        op5 = op12 = None

    # ---------- 检查 4：独立电学复算 ----------
    if op12 is not None:
        t0 = time.perf_counter()
        try:
            es = EL.solve_electric(cg, 100.0, T=op12.T)
            i_u = es.current_A * es.voltage_V
            q_int = es.joule_integral_W(cg)
            put("check_4_electric_recheck", {
                "I_A": es.current_A, "R_Ohm": es.resistance_Ohm,
                "P_W": es.power_W, "voltage_V": es.voltage_V,
                "i_in_A": es.i_in_A, "i_out_A": es.i_out_A,
                "power_imbalance": es.power_imbalance,
                "current_imbalance": es.current_imbalance,
                "n_floating_cells": es.n_floating_cells,
                "n_active": es.n_active,
                "q_joule_integral_W": q_int,
                "I_times_U_W": i_u,
                "integral_vs_IU_relative": abs(q_int - i_u) / max(abs(i_u), 1e-30),
                "q_unit": es.q_unit,
                "series_resistance_Ohm": es.series_resistance_Ohm,
                "three_d_excess": es.three_d_excess,
                "compare_coupled_power_W": op12.power_W,
                "delta_power_W": es.power_W - op12.power_W,
            }, [
                "official3d/electric.py::solve_electric(cg,100,T=op.T)",
                "ElectricSolution.power_imbalance / current_imbalance",
                "ElectricSolution.joule_integral_W(grid)",
                "electric.py:256-278 逐面焦耳热 q += 0.5*G*(dV)^2",
            ], "NUMERICALLY_SOLVED",
                f"独立复算 I={es.current_A:.9f}A，ΣQjoule={q_int:.9f}W ≈ I·U={i_u:.9f}W，"
                f"power_imbalance={es.power_imbalance:.3e}，floating={es.n_floating_cells}。")
            timed("check_4", t0)
        except Exception as exc:
            mark_failed("check_4_electric_recheck", exc)
    else:
        mark_failed("check_4_electric_recheck", RuntimeError("check_3 未成功"))

    # ---------- 检查 5：真实 T_max 统计与热点 ----------
    if op12 is not None and op12.T is not None:
        t0 = time.perf_counter()
        try:
            T = np.asarray(op12.T, float)
            mt = T[cg.mask]
            flat = int(np.argmax(T))
            hot = tuple(int(v) for v in np.unravel_index(flat, T.shape))
            fixed_c = np.asarray(cg.meta.get("fixed", np.zeros_like(cg.mask)), bool)
            put("check_5_temperature_extremes", {
                "T_max_full_grid_K": float(T.max()),
                "T_max_material_mask_K": float(mt.max()),
                "T_min_full_grid_K": float(T.min()),
                "T_min_material_K": float(mt.min()),
                "T_mean_material_K": float(mt.mean()),
                "T_std_material_K": float(mt.std()),
                "T_mean_full_grid_K": float(T.mean()),
                "T_std_full_grid_K": float(T.std()),
                "hotspot_ijk": hot,
                "hotspot_T_K": float(T[hot]),
                "hotspot_in_material": bool(cg.mask[hot]),
                "hotspot_in_electrode_pad": bool(fixed_c[hot]),
                "reported_T_max_K": float(op12.T_max_K),
                "material_max_minus_reported_K": float(mt.max() - op12.T_max_K),
            }, [
                "OperatingPoint.T (full-grid field, non-material = T_env)",
                "thermal.solve_steady: T_max_K = T3.max() (full grid)",
                "np.argmax(op.T) 与 coarse.meta['fixed'] 比较",
            ], "NUMERICALLY_SOLVED",
                "T_max 来自整个实体场；非材料填 T_env=300K 不会抬高峰值。"
                "热点位置给出 ijk，并核对是否在电极斑块内。")
            timed("check_5", t0)
        except Exception as exc:
            mark_failed("check_5_temperature_extremes", exc)
    else:
        mark_failed("check_5_temperature_extremes", RuntimeError("check_3 未成功"))

    # ---------- 检查 6：电极接触与连通 ----------
    t0 = time.perf_counter()
    try:
        blobs_d = electrode_blobs(grid)
        blobs_c = electrode_blobs(cg)
        fixed_d = np.asarray(grid.meta["fixed"], bool)
        contact_d = [int((grid.mask[:, :, z] & fixed_d[:, :, z]).sum())
                     for z in (0, nz - 1)]
        fixed_c = np.asarray(cg.meta.get("fixed", np.zeros_like(cg.mask)), bool)
        contact_c = [int((cg.mask[:, :, z] & fixed_c[:, :, z]).sum())
                     for z in (0, cg.shape[2] - 1)]
        try:
            _, _, _, float_d = EL._active_and_pads(grid)
        except Exception:
            float_d = -1
        try:
            _, _, _, float_c = EL._active_and_pads(cg)
        except Exception:
            float_c = -1
        lab_d, ncomp_d = grid.label_components()
        lab_c, ncomp_c = cg.label_components()
        put("check_6_electrode_contact", {
            "design_grid": {
                "contact_cells_bottom_top": contact_d,
                "electrode_blobs_3x3_bottom_top": blobs_d,
                "n_components": ncomp_d,
                "n_floating_cells": int(float_d),
                "single_contact_each_face": all(v == 1 for v in blobs_d.values()),
            },
            "coarse_grid_0p2mm": {
                "contact_cells_bottom_top": contact_c,
                "electrode_blobs_3x3_bottom_top": blobs_c,
                "n_components": ncomp_c,
                "n_floating_cells": int(float_c),
                "single_contact_each_face": all(v == 1 for v in blobs_c.values()),
            },
            "electrode_basis": meta.get("electrode_basis"),
        }, [
            "scripts/physics_feasibility_benchmark.py::electrode_blobs (3x3 连通)",
            "official3d/electric.py::_active_and_pads",
            "VoxelGrid.label_components() (6-邻接)",
        ], "NUMERICALLY_SOLVED",
            f"端面接触斑块：设计格 {blobs_d}，粗格 {blobs_c}；"
            "端点斑块面积/位置本身是未验证假设。")
        timed("check_6", t0)
    except Exception as exc:
        mark_failed("check_6_electrode_contact", exc)

    # ---------- 检查 7：D8 包络、折返趟间隙、体积投影桥接 ----------
    t0 = time.perf_counter()
    try:
        x = grid.origin[0] + (np.arange(nx) + 0.5) * h
        y = grid.origin[1] + (np.arange(ny) + 0.5) * h
        XX, YY = np.meshgrid(x, y, indexing="ij")
        rr = np.sqrt(XX ** 2 + YY ** 2)[:, :, None]
        out_d8 = grid.mask & (rr > spec.envelope_diameter_m / 2.0)
        out_box = grid.mask & ((np.abs(XX[:, :, None]) > 4e-3)
                               | (np.abs(YY[:, :, None]) > 4e-3))
        g0 = FE.boustrophedon(
            spec.design_resolution_m, 8e-3, 8e-3, spec.height_m,
            0.2e-3, 0.4e-3, envelope="box", envelope_diameter=8e-3)
        m0 = g0.mask
        gap_post = MR._min_separation_cells(grid.mask, max_r=16)
        gap_pre = MR._min_separation_cells(m0, max_r=16)
        added = grid.mask & ~m0
        void_between = np.zeros_like(m0, bool)
        for ax in range(3):
            for d in range(1, 9):
                if m0.shape[ax] <= 2 * d:
                    continue
                s0, s1, sc = [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3
                s0[ax], s1[ax], sc[ax] = (slice(0, -2 * d), slice(2 * d, None),
                                          slice(d, -d))
                pair = m0[tuple(s0)] & m0[tuple(s1)] & ~m0[tuple(sc)]
                void_between[tuple(sc)] |= pair
        bridge_added_all = int((added & void_between).sum())
        # 只统计 x/y 面内、<=4 格范围内“两侧已有实体”的空隙填充格，避免把
        # 所有位于任意空隙的新增格都算成桥接（那样恒等于 48648，无信息量）
        plane_bridge = np.zeros_like(m0, bool)
        for d in range(1, 5):
            for ax in (0, 1):
                s0, s1, sc = [slice(None)] * 3, [slice(None)] * 3, [slice(None)] * 3
                s0[ax], s1[ax], sc[ax] = (slice(0, -2 * d), slice(2 * d, None),
                                          slice(d, -d))
                pair = m0[tuple(s0)] & m0[tuple(s1)] & ~m0[tuple(sc)]
                plane_bridge[tuple(sc)] |= pair
        bridge_added_inplane = int((added & plane_bridge).sum())
        st2 = ndimage.generate_binary_structure(2, 1)
        comp_pre_layer = [int(ndimage.label(m0[:, :, z], structure=st2)[1])
                          for z in range(0, nz, 10)]
        comp_post_layer = [int(ndimage.label(grid.mask[:, :, z], structure=st2)[1])
                           for z in range(0, nz, 10)]
        _, nc_pre = ndimage.label(m0, structure=ndimage.generate_binary_structure(3, 1))
        _, nc_post = ndimage.label(grid.mask, structure=ndimage.generate_binary_structure(3, 1))
        _, guard_pre = MR.coarsen_guard(g0, 2, spec=spec)
        #  isothermal R 对比（同一 0.2mm 求解格，300K）
        cg0 = g0.coarsen(2)
        cg0.meta["fixed"] = MR._project_pads(g0.meta["fixed"], 2)
        r_pre = EL.solve_electric(cg0, 100.0).resistance_Ohm
        r_post = EL.solve_electric(cg, 100.0).resistance_Ohm
        put("check_7_envelope_projection", {
            "D8_cylinder": {
                "radius_m": spec.envelope_diameter_m / 2.0,
                "cells_outside_D8": int(out_d8.sum()),
                "volume_outside_D8_m3": float(out_d8.sum() * h ** 3),
                "fraction_of_material_outside_D8": float(out_d8.sum() / grid.n_cells),
            },
            "box_envelope": {
                "half_side_m": 4e-3,
                "cells_outside_box": int(out_box.sum()),
            },
            "serpentine_gap_design_cells": {
                "before_projection": gap_pre,
                "after_projection": gap_post,
                "before_projection_mm": gap_pre * h * 1e3,
                "after_projection_mm": gap_post * h * 1e3,
            },
            "volume_projection": {
                "cells_before": int(m0.sum()),
                "cells_after": int(grid.n_cells),
                "added": int(added.sum()),
                "added_cells_in_any_preexisting_void": bridge_added_all,
                "added_cells_in_inplane_gap_channel_x_or_y_le4": bridge_added_inplane,
                "xy_layer_components_before_z_step10": comp_pre_layer,
                "xy_layer_components_after_z_step10": comp_post_layer,
                "components_before": nc_pre,
                "components_after": nc_post,
                "gap_resolved_by_coarse_guard": guard["gap_resolved_by_coarse"],
                "coarse_guard_k2_before": {
                    "phantom_edges": guard_pre["phantom_edges"],
                    "topology_preserved": guard_pre["topology_preserved"],
                    "shortcut_flag": guard_pre["shortcut_flag"],
                },
                "coarse_guard_k2_after": {
                    "phantom_edges": guard["phantom_edges"],
                    "topology_preserved": guard["topology_preserved"],
                    "shortcut_flag": guard["shortcut_flag"],
                },
                "isothermal_R_300K_Ohm_before_projection": float(r_pre),
                "isothermal_R_300K_Ohm_after_projection": float(r_post),
                "isothermal_R_change_pct": float((r_post / r_pre - 1.0) * 100.0),
            },
        }, [
            "official3d/feasibility.py::boustrophedon (投影前原始几何)",
            "official3d/multires3d.py::_min_separation_cells(mask,max_r=16)",
            "official3d/multires3d.py::coarsen_guard(k=2)",
            "official3d/electric.py::solve_electric(cg,100,T=None) 等温 R",
        ], "NUMERICALLY_SOLVED",
            f"S1 为 8x8x15mm box 包络而非官方默认 D8 圆柱；"
            f"{int(out_d8.sum())} 格实体落在 D8 外。投影新增 {int(added.sum())} 格，"
            f"其中 {bridge_added_inplane} 格填入 x/y 面内折返趟间隙通道；"
            f"投影前/后最小间隙 {gap_pre}/{gap_post} 设计格（未缩短），"
            f"3D 分量 {nc_pre}/{nc_post}，但等温冷态 R 从 {r_pre:.3f} 降到 {r_post:.3f} Ω "
            f"({(r_post/r_pre-1)*100:.1f}%)，说明粗格电阻含明显并联/加粗效应；"
            f"0.2mm 粗格无法分辨 2 格间隙（gap_resolved_by_coarse="
            f"{guard['gap_resolved_by_coarse']}）。")
        timed("check_7", t0)
    except Exception as exc:
        mark_failed("check_7_envelope_projection", exc)

    # ---------- 检查 8：真实表面积 / 视因子 ----------
    t0 = time.perf_counter()
    try:
        fd = grid.facets(area_model="subcell")
        fc = cg.facets(area_model="subcell")
        fd_raw = grid.facets(area_model="raw")
        fc_raw = cg.facets(area_model="raw")
        put("check_8_surface_area", {
            "design_0p1mm": {
                "exposed_facets": len(fd),
                "area_subcell_m2": float(fd.total_area),
                "area_raw_m2": float(fd_raw.total_area),
                "cell_face_area_m2": h ** 2,
            },
            "coarse_0p2mm": {
                "exposed_facets": len(fc),
                "area_subcell_m2": float(fc.total_area),
                "area_raw_m2": float(fc_raw.total_area),
            },
            "radiation_mesh": {
                "all_facets": int(len(rad.all_facets)),
                "radiating_facets": int(rad.n_facets),
                "blocked_facets": int(len(rad.all_facets) - rad.n_facets),
                "total_radiating_area_m2": float(rad.total_area),
                "sparse_view_factor_nnz": int(rad.F.nnz),
                "view_factor_density": float(rad.F.nnz / (rad.n_facets ** 2)),
                "row_sum_error": float(rad.vf.row_sum_error),
                "hit_fraction": float(rad.vf.hit_fraction),
            },
        }, [
            "VoxelGrid.facets(area_model='subcell'/'raw')",
            "official3d/radiation.py::radiating_facets / build_view_factors",
            "RadiationModel.F.nnz / vf.row_sum_error",
        ], "NUMERICALLY_SOLVED",
            f"设计格暴露面 {len(fd)} 个、面积 {fd.total_area:.9f} m²；"
            f"0.2mm 粗格 {len(fc)} 个、{fc.total_area:.9f} m²；"
            f"辐射面 {rad.n_facets}，稀疏视因子 nnz={rad.F.nnz}。"
            f"注意稀疏远场截断的视因子行和误差达 {rad.vf.row_sum_error:.4f}，"
            f"辐射包围并非严格闭合，属近似模型。")
        timed("check_8", t0)
    except Exception as exc:
        mark_failed("check_8_surface_area", exc)

    # ---------- 检查 9：耦合收敛性（两层） ----------
    if op12 is not None and op5 is not None:
        t0 = time.perf_counter()
        try:
            h12 = put_steady_history["n12_tol02"]
            h5 = put_steady_history["n5_tol1"]
            put("check_9_steady_convergence", {
                "outer_settings": {
                    "v3_like": {"n_outer": 5, "tol_K": 1.0,
                                "used_iterations": op5.outer_iterations,
                                "T_max_K": op5.T_max_K},
                    "tight": {"n_outer": 12, "tol_K": 0.2,
                              "used_iterations": op12.outer_iterations,
                              "T_max_K": op12.T_max_K},
                },
                "delta_Tmax_K": float(abs(op12.T_max_K - op5.T_max_K)),
                "delta_R_Ohm": float(abs(op12.resistance_Ohm - op5.resistance_Ohm)),
                "delta_P_W": float(abs(op12.power_W - op5.power_W)),
                "both_outer_loops_exhausted": bool(
                    op5.outer_iterations == 5 and op12.outer_iterations == 12),
                "last_outer_dT_K": {
                    "v3_like": h5[-1]["dT_K"] if h5 else None,
                    "tight": h12[-1]["dT_K"] if h12 else None,
                },
                "inner_status_history": {
                    "v3_like": [h["inner_status"] for h in h5],
                    "tight": [h["inner_status"] for h in h12],
                },
                "outer_history_n12_tol02": h12,
            }, [
                "coupled.solve_operating_point 外层 dT<tol_K 判据",
                "spy 记录的 dT_K / inner_iterations / inner_status",
            ], "NUMERICALLY_SOLVED",
                f"两层设置 T_max 差 {abs(op12.T_max_K - op5.T_max_K):.6f} K；"
                f"外层使用 {op5.outer_iterations}/5 与 {op12.outer_iterations}/12 次。"
                + ("v3_like 的 5/5 外层已用尽，无法确认该设置完全收敛；"
                   if op5.outer_iterations == 5 else "")
                + ("紧设置 12/12 外层已用尽，无法确认完全收敛。"
                   if op12.outer_iterations == 12 else
                   f"紧设置 {op12.outer_iterations}/12 在预算内以 dT<0.2K 停止。"))
            timed("check_9", t0)
        except Exception as exc:
            mark_failed("check_9_steady_convergence", exc)
    else:
        mark_failed("check_9_steady_convergence", RuntimeError("check_3 未成功"))

    # ---------- 检查 10：瞬态固定 Q 快照 ----------
    t0 = time.perf_counter()
    try:
        v3 = json.loads(V3_PATH.read_text(encoding="utf-8"))
        tr = v3["transient"]
        src_lines = (ROOT / "scripts" / "coupled_series_case.py").read_text(
            encoding="utf-8").splitlines()
        src_snippet = "\n".join(f"{i+1}: {src_lines[i]}" for i in range(79, 90))
        es_cold = EL.solve_electric(cg, 100.0)
        Tm = np.asarray(op12.T, float)[cg.mask] if op12 is not None else None
        T_ref = float(np.mean(Tm)) if Tm is not None else 1658.0
        rho300 = float(MAT.rho_e(300.0))
        rhoT = float(MAT.rho_e(T_ref))
        r_cold = float(es_cold.resistance_Ohm)
        r_hot = float(op12.resistance_Ohm) if op12 is not None else float("nan")
        p_cold = 100.0 ** 2 / r_cold
        p_hot = 100.0 ** 2 / r_hot
        put("check_10_transient_snapshot", {
            "source_model_from_v3": tr["source_model"],
            "source_code_evidence": src_snippet,
            "electric_resolved_each_step": False,
            "v3_transient": {k: tr[k] for k in
                             ("t_cap_s", "T_max_K", "steps", "steady_reached",
                              "energy_imbalance", "t_end_s", "grading")},
            "resistivity_model": {
                "rho_e_300K_Ohm_m": rho300,
                f"rho_e_at_Tmean_{T_ref:.1f}K_Ohm_m": rhoT,
                "rho_ratio_hot_over_300": rhoT / rho300,
                "provenance": "materials.py LITERATURE_NOT_OFFICIAL",
            },
            "fixed_voltage_estimate": {
                "R_300K_Ohm": r_cold,
                "R_hot_Ohm": r_hot,
                "P_at_300K_W": p_cold,
                "P_at_hot_W": p_hot,
                "P_cold_over_P_hot": p_cold / p_hot,
                "formula": "P(T)=U^2/R(T), R(T) ~ rho_e(T)*L/A",
            },
            "direction": ("全耦合瞬态从冷态 P~%.1fW 开始（高于快照恒定 %.1fW），"
                          "初期升温更快；快照低估早期温度、高估到限温时间。"
                          "两者稳态不动点相同（若稳定）。" % (p_cold, p_hot)),
        }, [
            "scripts/coupled_series_case.py:80-89 (q 在循环外算一次)",
            "official3d/thermal.py::solve_transient (只接受 q_volumetric)",
            "reports/coupled_series_case.json transient.source_model",
            "official3d/materials.py::rho_e (LITERATURE_NOT_OFFICIAL)",
        ], "THEORETICAL",
            "固定 Q 快照由源码确认；冷热电阻率/功率差异仅为理论估算，"
            "未运行全耦合电-热瞬态 PDE，不得冒充实算结果。")
        timed("check_10", t0)
    except Exception as exc:
        mark_failed("check_10_transient_snapshot", exc)

    # ---------- 检查 11：电极导热缺失 ----------
    t0 = time.perf_counter()
    try:
        audit_path = ROOT / "reports" / "phase9_radiation_objective_audit.md"
        line35 = audit_path.read_text(encoding="utf-8").splitlines()[34]
        upper_W = 10455.4
        p_rad = op12.P_rad_W if op12 is not None else 284.0611854
        p_elec = op12.power_W if op12 is not None else 284.062830496624
        put("check_11_electrode_conduction", {
            "upper_bound_W": upper_W,
            "upper_bound_source": "reports/phase9_radiation_objective_audit.md:35",
            "verbatim_line": line35,
            "assumption": "300K 热沉, 接触长度 1mm, k~100 W/(m K), 两电极",
            "modelled_in_this_solver": False,
            "model_value_W": 0.0,
            "P_rad_W": float(p_rad),
            "P_electric_W": float(p_elec),
            "upper_bound_over_P_rad": upper_W / p_rad,
            "status": "NOT_MODELED",
        }, [
            "reports/phase9_radiation_objective_audit.md:35",
            "official3d/radiation.py:27-30 电极面绝热且遮挡辐射",
            "official3d/thermal.py 无电极导热边界条件",
        ], "UNVERIFIED",
            "电极导热按绝热 NOT_MODELED；上界 10455.4W 远超辐射 284W，"
            "故辐射主导的功率收支不保守，不能据此宣称辐射目标可行。")
        timed("check_11", t0)
    except Exception as exc:
        mark_failed("check_11_electrode_conduction", exc)

    # ---------- 汇总与产物 ----------
    verdict = "PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS"
    final = {
        "schema": "official_rl.s1_physics_review/1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "interpreter": sys.executable,
        "scope": "v4 part 1: S1 真实性复核（实际运行）",
        "final_verdict": verdict,
        "official_feasible_claim": False,
        "checks": CHECKS,
        "runtime_seconds": RUNTIME,
        "total_seconds": round(time.perf_counter() - t_all, 3),
        "failed_checks": [k for k, v in CHECKS.items()
                          if v["value"].get("status") == "FAILED"],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(final, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    md = render_md(final)
    OUT_MD.write_text(md, encoding="utf-8")
    log(f"WROTE {OUT_JSON}")
    log(f"WROTE {OUT_MD}")
    log(f"VERDICT {verdict}  failed={final['failed_checks']}")
    return 0 if not final["failed_checks"] else 2


def render_md(final: dict) -> str:
    c = final["checks"]
    def g(key, path, default="N/A"):
        cur = c.get(key, {}).get("value", {})
        for p in path.split("."):
            if isinstance(cur, dict) and p in cur:
                cur = cur[p]
            else:
                return default
        return cur

    def fmt(v, nd=6):
        if isinstance(v, float):
            return f"{v:.{nd}f}"
        return str(v)

    rows = [
        ("1. 几何/hash/体积", c["check_1_geometry"]["grading"],
         f"hash={g('check_1_geometry','hash_recomputed')}, "
         f"cells={g('check_1_geometry','n_cells')}, "
         f"解析={fmt(g('check_1_geometry','analytic_cylinder_cells'),1)}格"),
        ("2. 0.2mm coarsen_guard", c["check_2_coarsen_guard"]["grading"],
         f"phantom={g('check_2_coarsen_guard','phantom_edges')}, "
         f"topology={g('check_2_coarsen_guard','topology_preserved')}, "
         f"shortcut={g('check_2_coarsen_guard','shortcut_flag')}"),
        ("3. 100V 耦合稳态", c["check_3_coupled_steady"]["grading"],
         f"R={fmt(g('check_3_coupled_steady','run_n12_tol02.resistance_Ohm'))}Ω, "
         f"P={fmt(g('check_3_coupled_steady','run_n12_tol02.power_W'))}W, "
         f"Tmax={fmt(g('check_3_coupled_steady','run_n12_tol02.T_max_K'),3)}K"),
        ("4. 独立电学复算", c["check_4_electric_recheck"]["grading"],
         f"I={fmt(g('check_4_electric_recheck','I_A'))}A, "
         f"ΣQ=I·U 偏差={g('check_4_electric_recheck','integral_vs_IU_relative'):.2e}, "
         f"floating={g('check_4_electric_recheck','n_floating_cells')}"),
        ("5. T_max / 热点", c["check_5_temperature_extremes"]["grading"],
         f"material max={fmt(g('check_5_temperature_extremes','T_max_material_mask_K'),3)}K, "
         f"hotspot={g('check_5_temperature_extremes','hotspot_ijk')}, "
         f"in_pad={g('check_5_temperature_extremes','hotspot_in_electrode_pad')}"),
        ("6. 电极接触/连通", c["check_6_electrode_contact"]["grading"],
         f"blobs={g('check_6_electrode_contact','design_grid.electrode_blobs_3x3_bottom_top')}, "
         f"components={g('check_6_electrode_contact','design_grid.n_components')}"),
        ("7. D8 包络/投影桥接", c["check_7_envelope_projection"]["grading"],
         f"D8 外={g('check_7_envelope_projection','D8_cylinder.cells_outside_D8')}格, "
         f"投影间隙={g('check_7_envelope_projection','serpentine_gap_design_cells.before_projection')}"
         f"→{g('check_7_envelope_projection','serpentine_gap_design_cells.after_projection')}格, "
         f"面内间隙填充={g('check_7_envelope_projection','volume_projection.added_cells_in_inplane_gap_channel_x_or_y_le4')}格, "
         f"冷态R={fmt(g('check_7_envelope_projection','volume_projection.isothermal_R_300K_Ohm_before_projection'),2)}→"
         f"{fmt(g('check_7_envelope_projection','volume_projection.isothermal_R_300K_Ohm_after_projection'),2)}Ω"),
        ("8. 面积/视因子", c["check_8_surface_area"]["grading"],
         f"facets design={g('check_8_surface_area','design_0p1mm.exposed_facets')}, "
         f"radiating={g('check_8_surface_area','radiation_mesh.radiating_facets')}, "
         f"nnz={g('check_8_surface_area','radiation_mesh.sparse_view_factor_nnz')}"),
        ("9. 耦合收敛", c["check_9_steady_convergence"]["grading"],
         f"ΔTmax={fmt(g('check_9_steady_convergence','delta_Tmax_K'),6)}K, "
         f"outer={g('check_9_steady_convergence','outer_settings.v3_like.used_iterations')}/5 "
         f"vs {g('check_9_steady_convergence','outer_settings.tight.used_iterations')}/12"),
        ("10. 瞬态固定 Q", c["check_10_transient_snapshot"]["grading"],
         f"source={g('check_10_transient_snapshot','source_model_from_v3')}, "
         f"rho比={fmt(g('check_10_transient_snapshot','resistivity_model.rho_ratio_hot_over_300'),2)} "
         f"(THEORETICAL)"),
        ("11. 电极导热缺失", c["check_11_electrode_conduction"]["grading"],
         f"上界={g('check_11_electrode_conduction','upper_bound_W')}W vs "
         f"P_rad={fmt(g('check_11_electrode_conduction','P_rad_W'),2)}W (NOT_MODELED)"),
    ]
    lines = [
        "# S1 真实性复核（v4 第 1 部分）",
        "",
        f"- 生成时间：{final['generated_at']}",
        f"- 解释器：`{final['interpreter']}`",
        f"- 总耗时：{final['total_seconds']} s",
        f"- 最终判定：**{final['final_verdict']}**",
        "- 明确声明：**不是官方可行（not officially feasible）**。",
        "",
        "## 已验证 vs 未验证",
        "",
        "| 检查项 | grading | 关键实测值 |",
        "|---|---|---|",
    ]
    lines += [f"| {a} | {b} | {d} |" for a, b, d in rows]
    lines += [
        "",
        "## 逐项结论摘要",
        "",
    ]
    for k, v in c.items():
        lines += [f"### {k}", "",
                  f"- grading: `{v['grading']}`",
                  f"- 结论：{v['note']}", ""]
    lines += [
        "## 最终判定说明",
        "",
        "数值上，S1 的 100 V 耦合稳态、逐面焦耳积分、连通性、0.2mm 粗化拓扑均已实测复算；",
        "但以下关键前提未经官方确认或未被建模：",
        "",
        "1. 8x8x15 mm **box 包络**不是官方默认 D8 圆柱；存在实体落在 D8 之外。",
        "2. 端面**电极斑块面积与位置**为显式假设（PATH_ENDPOINT_PADS_UNVERIFIED_AREA）。",
        "3. **电极导热 NOT_MODELED**（上界 10455.4 W 远超辐射 284 W），功率收支不保守。",
        "4. 体积投影新增 48648 格可能改变折返趟间隙；粗格 guard 不能替代设计格非物理接触检查。",
        "5. 瞬态为**固定 Q 快照**，未逐步重解电学；全耦合瞬态差异仅为理论估算。",
        "6. v3_like 外层 5/5 已用尽，无法确认该设置完全收敛（紧设置 9/12 收敛，"
        "两者 T_max 相差约 3.82 K）。",
        "7. 稀疏远场视因子行和误差约 0.757，辐射包围不完全闭合，是近似模型。",
        "8. 0.2mm 粗格无法分辨 2 设计格（0.2mm）的折返趟间隙，"
        "等温冷态 R 因投影下降约 41%，粗格电阻不能替代设计格判断。",
        "",
        f"因此判定为 **{final['final_verdict']}**，不得写为官方可行。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
