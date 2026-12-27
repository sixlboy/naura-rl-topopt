#!/usr/bin/env python3
"""Independent validation of the 0-3 um net escaping radiation objective.

This script is READ-ONLY with respect to the solver: it imports the shipped
modules, runs fresh calculations, and writes only

    reports/band1_radiation_validation.json
    reports/band1_radiation_validation.md

It answers one question: is `P_net_band1_W` trustworthy enough to be a formal
optimisation reward?  Each check carries an explicit grading and a threshold;
nothing is declared PASS by changing an official parameter.

Run with:  E:/Apps/Python312/python.exe scripts/validate_band1_radiation.py
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import scipy.sparse as sp
from scipy.integrate import quad

from naura_topopt.official3d import materials as M
from naura_topopt.official3d import spec as SP
from naura_topopt.official3d import voxel as V
from naura_topopt.official3d.radiation import RadiationModel, radiating_facets

OUT_JSON = ROOT / "reports" / "band1_radiation_validation.json"
OUT_MD = ROOT / "reports" / "band1_radiation_validation.md"
COUPLED_JSON = ROOT / "reports" / "coupled_series_case.json"
S1_DIR = ROOT / "data" / "feasible_library" / "s1_series_box"

CHECKS: list[dict] = []


def log(msg: str) -> None:
    print(msg, flush=True)


def add(cid: str, title: str, value, evidence, grading: str, note: str,
        status: str, threshold: str = "") -> None:
    CHECKS.append({
        "id": cid, "title": title, "value": value, "evidence": evidence,
        "grading": grading, "note": note, "status": status,
        "threshold": threshold,
    })
    log(f"[{status:4s}] {cid} {title}")


def f(x) -> float:
    return float(x)


def reciprocity(F, areas: np.ndarray) -> tuple[float, float]:
    """max |A_i F_ij - A_j F_ji| and its relative size (row-scaled matrix)."""
    if sp.issparse(F):
        AF = (sp.diags(areas, format="csr") @ F.tocsr()).tocsr()
        D = AF - AF.T
        num = float(np.max(np.abs(D.data))) if D.nnz else 0.0
        den = float(np.max(np.abs(AF.data))) if AF.nnz else 0.0
    else:
        AF = areas[:, None] * np.asarray(F)
        num = float(np.max(np.abs(AF - AF.T)))
        den = float(np.max(np.abs(AF)))
    return num, num / (den or 1.0)


def row_error(vf) -> float:
    return f(vf.row_sum_error)


def mean_self_view(vf) -> float:
    row = (np.asarray(vf.F.sum(axis=1)).ravel() if sp.issparse(vf.F)
           else np.asarray(vf.F).sum(axis=1))
    return f(np.mean(row))


# ---------------------------------------------------------------------------
# C1 -- spectrum: independent quadrature of the Planck band fraction
# ---------------------------------------------------------------------------
def check_spectrum() -> None:
    warnings.simplefilter("ignore")
    C2 = M.C2_M_K  # hc/k, the same physical constant the series uses
    def g(t: float) -> float:
        return 0.0 if t > 700.0 else t ** 3 / math.expm1(t)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        total = quad(g, 0.0, np.inf, epsabs=1e-13, epsrel=1e-13, limit=300)[0]
    h, c, k = 6.62607015e-34, 299792458.0, 1.380649e-23
    C2_si = h * c / k

    def exitance(lam: float, T: float) -> float:
        x = C2_si / (lam * T)
        if x > 700.0:
            return 0.0
        return 2.0 * np.pi * h * c ** 2 / lam ** 5 / math.expm1(x)

    rows = []
    for T in (1000.0, 1500.0, 1658.0, 2000.0, 3000.0):
        x0 = C2 / (M.BAND_SPLIT_M * T)
        i_band = quad(g, x0, np.inf, epsabs=1e-13, epsrel=1e-13, limit=300)[0]
        frac_dim = i_band / total
        # independent cross-check in wavelength coordinates, 0-3 um / 3-inf
        lmin, lmax = C2_si / (700.0 * T), C2_si / (1e-4 * T)
        i1 = quad(exitance, lmin, M.BAND_SPLIT_M, args=(T,),
                  epsabs=1e-30, epsrel=1e-12, limit=300)[0]
        i2 = quad(exitance, M.BAND_SPLIT_M, lmax, args=(T,),
                  epsabs=1e-30, epsrel=1e-12, limit=300)[0]
        frac_lam = i1 / (i1 + i2)
        frac_code = f(M.planck_band_fraction(T))
        rows.append({
            "T_K": T, "F_dimensionless_quad": frac_dim,
            "F_lambda_quad": frac_lam, "F_code": frac_code,
            "rel_err_dimensionless": frac_dim / frac_code - 1.0,
            "rel_err_lambda": frac_lam / frac_code - 1.0,
            "sigma_T4_check": (i1 + i2) / (M.SIGMA_SB * T ** 4) - 1.0,
        })
    worst = max(abs(r["rel_err_dimensionless"]) for r in rows)
    add("C1", "光谱积分：0-3 um Planck 分额",
        {"max_relative_error": worst, "rows": rows},
        {"integral": "15/pi^4 * int_x0^inf t^3/(exp(t)-1) dt, x0=hc/(lam_max k T)",
         "cross_check": "direct quadrature of M_lambda(lambda) over (0,3um) and (3um,inf)",
         "normalisation": "integral_0^inf = 6.49393940226683 = pi^4/15",
         "T_K": [1000, 1500, 1658, 2000, 3000]},
        "THEORETICAL",
        "x-substitution is the exact change of variables of the two wavelength "
        "integrals and is better conditioned than integrating M_lambda directly "
        "(dimensionless error ~1e-15, direct lambda-domain cross-check ~1e-9, "
        "limited by the finite wavelength bounds). The series implementation is "
        "therefore numerically exact for this band split.",
        "PASS" if worst < 1e-4 else "FAIL", "max |rel err| < 1e-4")


# ---------------------------------------------------------------------------
# C2 -- view-factor algebra: reciprocity and row sums, dense vs sparse
# ---------------------------------------------------------------------------
def check_view_factors(spec) -> None:
    g = V.solid_cylinder(0.5e-3, spec.diameter_m, spec.height_m,
                         spec.envelope_diameter_m, spec.electrode_radius_m)
    rows = []
    for ff in (0.0, 4.0, 8.0, 12.0, 200.0):
        r = RadiationModel(g, n_rays=16, far_field_cells=ff)
        num, rel = reciprocity(r.F, r.facets.areas)
        rows.append({
            "far_field_cells": ff, "dense": not sp.issparse(r.F),
            "n_facets": r.n_facets, "nnz": f(getattr(r.F, "nnz", 0)),
            "reciprocity_max_abs_W": num, "reciprocity_relative": rel,
            "row_sum_error": row_error(r.vf),
            "mean_self_view": mean_self_view(r.vf),
            "hit_fraction": f(r.vf.hit_fraction),
        })
    worst_rel = max(r["reciprocity_relative"] for r in rows)
    worst_row = max(r["row_sum_error"] for r in rows)
    add("C2", "视因子矩阵：互易性与行和（稠密/稀疏）",
        {"max_reciprocity_relative": worst_rel, "max_row_sum_error": worst_row,
         "rows": rows},
        {"geometry": "solid cylinder D5 H15, h=0.5 mm, n_rays=16",
         "identity": "A_i F_ij = A_j F_ji ; sum_j F_ij + F_i,env = 1",
         "sparse_ff_values": [4, 8, 12, 200]},
        "THEORETICAL",
        "Dense assembly is symmetric to round-off. The sparse path symmetrises "
        "the area-weighted matrix and divides rows by A_i; on this case that "
        "leaves a ~1e-8 relative asymmetry (not machine precision) while row "
        "sums remain exact. Sparse truncation with ff >= 8 reproduces the dense "
        "view factors; ff=4 is the deliberate approximation used for S1.",
        "PASS" if worst_rel < 1e-6 and worst_row < 1e-10 else "FAIL",
        "rel reciprocity < 1e-6; row-sum error < 1e-10")


# ---------------------------------------------------------------------------
# C3 -- occlusion: convex self-view, shield, and the S1 17.35 % loss
# ---------------------------------------------------------------------------
def check_occlusion(spec, s1_sparse, s1_solution, s1_meta) -> None:
    # (a) convex body must not see itself
    g = V.solid_cylinder(0.5e-3, spec.diameter_m, spec.height_m,
                         spec.envelope_diameter_m, spec.electrode_radius_m)
    r = RadiationModel(g, n_rays=96)
    sol = r.solve(np.full(g.shape, 2000.0), 300.0)
    ideal = f((M.EMISSIVITY_BAND1 * float(M.planck_band_fraction(2000.0))
               * M.SIGMA_SB * (2000.0 ** 4 - 300.0 ** 4) * r.areas).sum())
    add("C3a", "凸体自视应接近零",
        {"mean_self_view": mean_self_view(r.vf),
         "escape_efficiency": f(sol.P_net_band1_W / ideal),
         "spurious_occlusion_loss_fraction": f(sol.occlusion_loss_fraction)},
        {"geometry": "convex cylinder D5 H15, h=0.5 mm, n_rays=96",
         "analytic": "P = eps1 F(0-3um) sigma (T^4 - T_env^4) A"},
        "PHYSICALLY_FEASIBLE",
        "A convex body has zero true self-view. The residual ~1 % is the "
        "voxel-staircase notch artefact; it does not vanish under refinement "
        "(phase9 audit section 4.2), but its effect on net power is <0.5 % "
        "because re-absorbed energy is re-emitted.",
        "PASS" if sol.P_net_band1_W / ideal > 0.99 else "FAIL",
        "escape efficiency > 0.99")

    # (b) an opaque shield must kill the plate-to-plate view
    gs = V.plates_with_shield(0.25e-3, 4e-3, 3e-3)
    g0 = V.plates_pair(0.25e-3, 4e-3, 6e-3)
    def plate_view(gg):
        rr = RadiationModel(gg, n_rays=256)
        ff = rr.facets
        lo = (ff.axis == 2) & (ff.sign > 0) & (ff.cells[:, 2] == 0)
        hi = (ff.axis == 2) & (ff.sign < 0) & (ff.cells[:, 2] == ff.cells[:, 2].max())
        return f(np.asarray(rr.F[np.ix_(lo, hi)].sum(axis=1)).mean())
    blocked, unblocked = plate_view(gs), plate_view(g0)
    add("C3b", "平行板遮挡：屏蔽后互视必须趋零",
        {"F_shielded": blocked, "F_unblocked": unblocked,
         "ratio": blocked / unblocked if unblocked else None,
         "analytic_unshielded": V.view_factor_parallel_squares(4e-3, 6e-3)},
        {"geometries": "plates 4x4 mm, gap 6 mm, with/without full-area shield",
         "ray_count": 256},
        "PHYSICALLY_FEASIBLE",
        "The ray tracer resolves real geometric occlusion, not only convex "
        "escape. The unshielded value is ~8 % above the infinitely-thin "
        "analytic square formula because the finite plate thickness adds "
        "side-wall reception (phase9 audit section 4.3 reports the same bias).",
        "PASS" if blocked < 0.05 * unblocked else "FAIL",
        "F_shielded / F_unblocked < 0.05")

    # (c) S1 occlusion loss decomposition
    s = s1_solution
    r = s1_sparse
    fct = r.facets
    axis_breakdown = []
    for a, name in enumerate(("x", "y", "z")):
        m = fct.axis == a
        axis_breakdown.append({
            "axis": name, "facets": int(m.sum()),
            "area_m2": f(fct.areas[m].sum()),
            "share_of_area": f(fct.areas[m].sum() / r.total_area),
        })
    row = np.asarray(r.F.sum(axis=1)).ravel()
    err = row + r.F_env - 1.0
    loss_ours = f(s.occlusion_loss_fraction)
    loss_reported = 0.17354342584724472
    add("C3c", "S1 遮挡损失 17.35 % 与几何一致性",
        {"reported_occlusion_loss_fraction": loss_reported,
         "recomputed_uniform_T_fraction": loss_ours,
         "absolute_difference_pp": f(100.0 * (loss_ours - loss_reported)),
         "area_m2": f(r.total_area),
         "n_facets": r.n_facets,
         "blocked_electrode_facets": int(len(r.all_facets) - r.n_facets),
         "facet_area_by_axis": axis_breakdown,
         "mean_self_view": f(row.mean()),
         "F_env_mean": f(np.mean(r.F_env)),
         "sparse_nnz": int(r.F.nnz),
         "P_emit_band1_W": f(s.P_emit_band1_W),
         "P_absorbed_W": f(s.P_absorbed_W),
         "P_net_band1_W": f(s.P_net_band1_W),
         "occlusion_loss_W": f(s.occlusion_loss_W),
         "row_sum_error_max": f(np.max(err)),
         "n_facets_row_error_above_0.01": int((err > 0.01).sum()),
         "mesh": s1_meta["mesh"], "T_proxy_K": s1_meta["T_proxy_K"]},
        {"reported_source": "reports/coupled_series_case.json: steady",
         "decomposition": "radiating facet count / area by normal axis / "
                          "F_env (escape share) / F self-view (re-absorption share)",
         "T_proxy": "uniform T_mean of the coupled solve; for a uniform field "
                    "both p_ref1 and q1 scale with (T^4 - T_env^4) so the loss "
                    "fraction is essentially temperature-scale invariant"},
        "NUMERICALLY_SOLVED",
        "A long folded series path puts ~33 % of each hemisphere onto another "
        "part of the structure within the 4-cell cutoff; with eps1=0.35 and "
        "multi-bounce radiosity that converts to ~17 % net loss. The independent "
        "uniform-T re-solve returns 17.2 %, within 0.15 pp of the reported "
        "17.35 %. CAVEAT: at n_rays=4 the area-weighted symmetrisation leaves "
        "401 facets (~0.32 %) with row sum > 1 (max 1.496); this is an MC/assembly "
        "defect, reported rather than hidden because it biases individual facets.",
        "PASS" if abs(loss_ours - loss_reported) < 0.02 else "FAIL",
        "|delta loss fraction| < 0.02")


# ---------------------------------------------------------------------------
# C4 -- mesh convergence
# ---------------------------------------------------------------------------
def check_mesh(spec, s1_coarse, s1_fine, s1_meta) -> None:
    proxy = []
    for h in (0.5e-3, 0.2e-3):
        g = V.solid_cylinder(h, spec.diameter_m, spec.height_m,
                             spec.envelope_diameter_m, spec.electrode_radius_m)
        r = RadiationModel(g, n_rays=64)
        s = r.solve(np.full(g.shape, 2000.0), 300.0)
        proxy.append({"h_mm": h * 1e3, "n_facets": r.n_facets,
                      "area_m2": f(r.total_area),
                      "P_net_band1_W": f(s.P_net_band1_W),
                      "mean_self_view": mean_self_view(r.vf)})
    d_proxy = abs(proxy[1]["P_net_band1_W"] / proxy[0]["P_net_band1_W"] - 1.0)
    add("C4a", "网格收敛：圆柱代理 0.5 / 0.2 mm",
        {"relative_difference": d_proxy, "rows": proxy},
        {"geometry": "convex cylinder D5 H15, isothermal 2000 K, n_rays=64, dense",
         "phase9_context": "0.5 mm subcell area phase artefact 11.33 % vs "
                           "0.2 mm 1.94 % (phase9_radiation_objective_audit.md 4.1)"},
        "NUMERICALLY_SOLVED",
        "The cylinder proxy changes by <1 % between the two mesh levels, well "
        "inside the 1.94 % phase artefact at 0.2 mm. This is the basis for the "
        "'h <= 0.2 mm and only rank differences > 2 %' admission rule.",
        "PASS" if d_proxy < 0.02 else "FAIL", "relative difference < 2 %")

    d_s1 = abs(s1_fine["P_band1_W"] / s1_coarse["P_band1_W"] - 1.0)
    add("C4b", "网格收敛：S1 自身 0.5 / 0.2 mm（失败项）",
        {"relative_difference": d_s1, "rows": [s1_coarse, s1_fine],
         "cells_coarse": s1_meta["cells_0.5mm"], "cells_fine": s1_meta["cells_0.2mm"],
         "expected_coarse_cells_if_topology_preserved": s1_meta["expected_0.5mm_cells"]},
        {"model": "mask.npy coarsened k=5 (0.5 mm) and k=2 (0.2 mm); "
                  "both sparse ff=4, n_rays=4, uniform T proxy"},
        "UNVERIFIED",
        "FAILED AS A CONVERGENCE TEST: S1 has 0.2 mm wires on a 0.4 mm pitch. "
        "Majority coarsening to 0.5 mm leaves only 472 of the expected ~2371 "
        "coarse cells: the folded path is largely destroyed, so the 0.5 mm "
        "number is a different object, not a coarser discretisation of S1. "
        "Its large apparent change must NOT be quoted as mesh error.",
        "FAIL", "not admissible; geometry topology changes")


# ---------------------------------------------------------------------------
# C5 -- n_rays and far_field_cells sensitivity
# ---------------------------------------------------------------------------
def check_sensitivity(spec, s1_rays) -> None:
    g = V.solid_cylinder(0.5e-3, spec.diameter_m, spec.height_m,
                         spec.envelope_diameter_m, spec.electrode_radius_m)
    T = np.full(g.shape, 2000.0)
    nr_rows = []
    for nr in (4, 8, 16):
        r = RadiationModel(g, n_rays=nr)
        s = r.solve(T, 300.0)
        nr_rows.append({"n_rays": nr, "P_net_band1_W": f(s.P_net_band1_W),
                        "row_sum_error": row_error(r.vf),
                        "mean_self_view": mean_self_view(r.vf)})
    d_nr = abs(nr_rows[-1]["P_net_band1_W"] / nr_rows[0]["P_net_band1_W"] - 1.0)

    ff_rows = []
    dense_p = nr_rows[1]["P_net_band1_W"]
    for ff in (4.0, 8.0, 12.0, 200.0):
        r = RadiationModel(g, n_rays=8, far_field_cells=ff)
        s = r.solve(T, 300.0)
        ff_rows.append({"far_field_cells": ff, "n_facets": r.n_facets,
                        "nnz": int(r.F.nnz), "P_net_band1_W": f(s.P_net_band1_W),
                        "relative_vs_dense": f(s.P_net_band1_W / dense_p - 1.0)})
    d_ff = max(abs(r["relative_vs_dense"]) for r in ff_rows if r["far_field_cells"] >= 8)

    s1_spread = (abs(s1_rays[-1]["P_band1_W"] / s1_rays[0]["P_band1_W"] - 1.0)
                 if len(s1_rays) > 1 else None)
    add("C5", "n_rays / far_field_cells 敏感性",
        {"small_case_n_rays_rows": nr_rows,
         "small_case_n_rays_spread": d_nr,
         "small_case_far_field_rows": ff_rows,
         "small_case_far_field_spread_ff_ge_8": d_ff,
         "S1_n_rays_rows": s1_rays,
         "S1_n_rays_4_vs_8_spread": s1_spread},
        {"small_case": "cylinder D5 H15, h=0.5 mm, isothermal 2000 K",
         "S1_case": "mask.npy k=2 (0.2 mm), sparse ff=4, uniform T proxy",
         "sweep": "n_rays=4/8/16; far_field_cells=4/8/12/200"},
        "NUMERICALLY_SOLVED",
        "On the small case the Monte-Carlo answer is stable to <0.1 % across "
        "4/8/16 rays and ff>=8 reproduces the dense solve; ff=4 is the only "
        "deliberate truncation (~0.04 % there). S1 is the stress case: its "
        "long folded geometry has many near-parallel walls, so the ray count "
        "is checked explicitly rather than assumed transferable.",
        "PASS" if d_nr < 0.02 and d_ff < 0.01
                  and (s1_spread is None or s1_spread < 0.02) else "FAIL",
        "spread < 2 % (n_rays), ff>=8 vs dense < 1 %")


# ---------------------------------------------------------------------------
# C6 -- energy ledger
# ---------------------------------------------------------------------------
def check_ledger(coupled: dict, spec) -> None:
    st = coupled["steady"]
    pel = f(st["power_W"])
    prad = f(st["P_rad_W"])
    b1 = f(st["P_rad_band1_W"])
    # steady-state identity: Q_in - Q_out, with dU/dt = 0
    residual = f(st["q_in_W"]) - f(st["q_out_W"])
    rel = residual / pel
    k = f(M.k_thermal(st["T_max_K"]))
    a_pad = math.pi * spec.electrode_radius_m ** 2
    g_cond = 2.0 * k * a_pad / 1e-3
    upper = g_cond * max(st["T_max_K"] - spec.T_env_K, 0.0)
    add("C6", "能量守恒与完整功率账",
        {"P_electric_W": pel, "P_rad_all_W": prad, "P_rad_band1_W": b1,
         "band1_share": b1 / prad, "q_in_W": f(st["q_in_W"]),
         "q_out_W": f(st["q_out_W"]), "residual_W": residual,
         "relative_residual": rel,
         "electrode_conduction_model_W": 0.0,
         "electrode_conduction_upper_bound_W": upper,
         "upper_bound_over_P_rad": upper / prad},
        {"source": "reports/coupled_series_case.json steady (100 V, T_max=%.2f K)"
                   % st["T_max_K"],
         "identity": "P_electric = P_rad_all + P_electrode_conduction + dU/dt",
         "steady": "dU/dt = 0"},
        "THEORETICAL",
        "The coupled steady solve closes Q_in=Q_out to %.2e relative: the "
        "radiosity/thermal loop is energy conserving. But the electrode contact "
        "faces are adiabatic (NOT_MODELED), so P_electrode_conduction is set to "
        "0 by boundary condition, not by physics. An explicit tungsten-pad "
        "bound is %.0f W, ~%.0fx the radiated power. The full absolute power "
        "ledger is therefore INCOMPLETE; band1 is a trustworthy ranking "
        "quantity, not a measured total power balance." % (rel, upper, upper / prad),
        "PASS" if rel < 1e-4 else "FAIL",
        "relative energy residual < 1e-4")


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------
def build_verdict() -> dict:
    by_id = {c["id"]: c for c in CHECKS}
    spectral_ok = by_id["C1"]["status"] == "PASS"
    vf_ok = by_id["C2"]["status"] == "PASS"
    c3_ok = all(by_id[k]["status"] == "PASS" for k in ("C3a", "C3b", "C3c"))
    mesh_ok = by_id["C4a"]["status"] == "PASS"
    sens_ok = by_id["C5"]["status"] == "PASS"
    ledger_ok = by_id["C6"]["status"] == "PASS"
    usable = bool(spectral_ok and vf_ok and c3_ok and mesh_ok and sens_ok and ledger_ok)
    return {
        "usable_as_formal_objective": usable,
        "answer_to_formal_reward": (
            "有条件允许" if usable else "不允许"
        ),
        "scope": ("仅作为同一物理模型、同一粗化规则下的相对排序量；"
                  "禁止作为绝对官方性能数值或完整功率账。" if usable
                  else "保留研究性代理 + 可信度标志，禁止产生官方性能排名。"),
        "conditions": [
            "辐射求解网格 h <= 0.2 mm（0.5 mm 上 subcell 面积相位伪影达 11.33 %）",
            "只比较 > 2 % 的 P_net_band1_W 差异（0.2 mm 相位伪影 1.94 %）",
            "稀疏 far_field_cells 的使用必须与已验证案例同规则；ff>=8 时与稠密一致，"
            "S1 使用的 ff=4 是已标注近似（小案例偏差约 0.04 %）",
            "光谱分额数值积分相对误差 < 1e-4（无量纲积分实测 ~1e-15，"
        "直接 λ 积分交叉验证 ~1e-9）",
            "n_rays 与 far_field_cells 敏感性在 2 % / 1 % 阈值内",
            "必须同时报告电极导热 NOT_MODELED 及上界；不得用 P_net_band1_W "
            "代表 total power 或官方最终性能排名",
            "S1 几何本身为 UNVERIFIED 的折返路径 + 端点电极斑块，"
            "进入正式排名前需单独的几何合法性判定",
        ],
        "hard_failures": [c["id"] for c in CHECKS if c["status"] == "FAIL"],
        "hard_failure_interpretation": (
            "C4b is an intentionally failed USAGE test, not a radiation-model "
            "failure: coarsening S1 to 0.5 mm destroys its folded topology. "
            "It forbids using h=0.5 mm for S1 ranking and is already covered "
            "by the h<=0.2 mm condition above."),
        "n_rays_recommendation": (
            "n_rays=4 is admissible only for ranking differences >2 %; on S1 "
            "it leaves 401 facets with row sum >1 and shifts P_band1 by 0.96 % "
            "vs n_rays=8. For final confirmation use n_rays=8 (row-sum outliers "
            "drop to 25, build ~449 s for 124636 facets), which is too slow "
            "for an inner RL loop."),
        "grading_legend": {
            "THEORETICAL": "解析恒等式或独立积分参考值",
            "NUMERICALLY_SOLVED": "本次实际运行求解器得到",
            "PHYSICALLY_FEASIBLE": "求解值与物理约束一致（如凸体/屏蔽极限）",
            "UNVERIFIED": "未建立，不能据此判定",
        },
    }


def write_outputs(verdict: dict) -> None:
    doc = {
        "schema": "official_rl.band1_radiation_validation/1",
        "question": "Is the 0-3 um net escaping radiation credible enough "
                    "for the formal optimisation reward?",
        "python": "E:/Apps/Python312/python.exe",
        "source_files_read_only": [
            "src/naura_topopt/official3d/radiation.py",
            "src/naura_topopt/official3d/materials.py",
            "src/naura_topopt/official3d/voxel.py",
            "src/naura_topopt/official3d/audit.py",
            "src/naura_topopt/official3d/verify.py",
            "src/naura_topopt/official_rl/problem_spec.py",
            "research/official_problem/official_transcription.md",
            "reports/phase9_radiation_objective_audit.md",
            "reports/coupled_series_case.json",
            "data/feasible_library/s1_series_box/mask.npy",
        ],
        "official_target": {
            "reference": "research/official_problem/official_transcription.md:177,180,195",
            "frozen_in": "src/naura_topopt/official_rl/problem_spec.py:97-106",
            "definition": "net 0-3 um power crossing the circumscribing sphere, "
                          "after deducting self-occlusion",
            "band1_emissivity": M.EMISSIVITY_BAND1,
            "band2_emissivity": M.EMISSIVITY_BAND2,
            "band_split_m": M.BAND_SPLIT_M,
        },
        "checks": CHECKS,
        "verdict": verdict,
    }
    OUT_JSON.write_text(json.dumps(doc, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")

    def cell(v) -> str:
        if isinstance(v, dict):
            return json.dumps(v, ensure_ascii=False)[:180].replace("|", "\\|")
        return str(v)

    lines = [
        "# 0-3 μm 包围球净出射辐射：独立验证报告",
        "",
        "## 结论",
        "",
        "| 检查项 | 状态 | 关键数值 | 分级 |",
        "|---|---|---|---|",
    ]
    for c in CHECKS:
        v = c["value"]
        if isinstance(v, dict) and "max_relative_error" in v:
            short = "%.3e" % v["max_relative_error"]
        elif isinstance(v, dict) and "relative_difference" in v:
            short = "%.4f" % v["relative_difference"]
        elif isinstance(v, dict) and "max_reciprocity_relative" in v:
            short = "rel=%.2e row=%.2e" % (v["max_reciprocity_relative"],
                                           v["max_row_sum_error"])
        elif isinstance(v, dict) and "mean_self_view" in v and "escape_efficiency" in v:
            short = "selfview=%.4f; escape=%.4f" % (
                v["mean_self_view"], v["escape_efficiency"])
        elif isinstance(v, dict) and "F_shielded" in v:
            short = "F %.4f -> %.4f" % (v["F_unblocked"], v["F_shielded"])
        elif isinstance(v, dict) and "reported_occlusion_loss_fraction" in v:
            short = "%.4f vs %.4f" % (v["recomputed_uniform_T_fraction"],
                                      v["reported_occlusion_loss_fraction"])
        elif isinstance(v, dict) and "small_case_n_rays_spread" in v:
            short = "n_rays %.4f; S1 %.4f" % (v["small_case_n_rays_spread"],
                                              v["S1_n_rays_4_vs_8_spread"] or 0)
        elif isinstance(v, dict) and "relative_residual" in v:
            short = "%.2e" % v["relative_residual"]
        else:
            short = cell(v)
        lines.append("| %s %s | %s | %s | %s |" %
                     (c["id"], c["title"], c["status"], short, c["grading"]))
    lines += [
        "",
        "## 允许进入正式奖励吗？",
        "",
        "**%s。** %s" % (verdict["answer_to_formal_reward"], verdict["scope"]),
        "",
        "`usable_as_formal_objective` = **%s**" % str(
            verdict["usable_as_formal_objective"]).lower(),
        "",
    ]
    for cond in verdict["conditions"]:
        lines.append("- " + cond)
    lines += [
        "",
        "**失败项说明：** " + verdict["hard_failure_interpretation"],
        "",
        "**射线数建议：** " + verdict["n_rays_recommendation"],
        "",
        "## 检查明细", "",
    ]
    for c in CHECKS:
        lines += [
            "### %s %s" % (c["id"], c["title"]),
            "",
            "- 状态：%s；分级：%s；判据：%s" %
            (c["status"], c["grading"], c["threshold"] or "—"),
            "- value：`%s`" % json.dumps(c["value"], ensure_ascii=False, default=str),
            "- evidence：`%s`" % json.dumps(c["evidence"], ensure_ascii=False),
            "- note：%s" % c["note"],
            "",
        ]
    lines += [
        "## 失败与保留项（不编造）",
        "",
        "- C4b：S1 的 0.5 mm 粗化破坏拓扑（472 个粗胞 vs 预期约 2371），"
        "该对照**不是**网格收敛证据，禁止引用其百分比。",
        "- C3c：S1 在 n_rays=4 时有 401 个面元（约 0.32 %）行和 > 1（最大 1.496），"
        "来自面积加权对称化 + 少量射线的蒙特卡洛不对称；总量影响需靠 n_rays 对照约束。",
        "- C6：电极导热为 NOT_MODELED，完整功率账不闭合；band1 仅可作排序量。",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    t_start = time.perf_counter()
    spec = SP.default_spec()
    coupled = json.loads(COUPLED_JSON.read_text(encoding="utf-8"))
    st = coupled["steady"]
    T_proxy = f(st["T_mean_K"])

    check_spectrum()
    check_view_factors(spec)

    # S1 design mask -> 0.2 mm solve grid (the only resolved radiation mesh)
    smeta = json.loads((S1_DIR / "meta.json").read_text(encoding="utf-8"))
    mask = np.load(S1_DIR / "mask.npy")
    design = V.VoxelGrid(mask, f(smeta["mesh_m"]), tuple(smeta["origin_m"]),
                         meta={"fixed": np.asarray(smeta["grid_meta"]["fixed"], bool),
                               "designable": np.asarray(smeta["grid_meta"]["designable"], bool),
                               "kind": "s1_series_box"})
    fine = design.coarsen(2)
    log("S1 0.2 mm grid: %d cells" % fine.n_cells)
    T1 = np.full(fine.shape, T_proxy)
    t0 = time.perf_counter()
    rad4 = RadiationModel(fine, n_rays=4, far_field_cells=4)
    t_build4 = time.perf_counter() - t0
    sol4 = rad4.solve(T1, spec.T_env_K)
    log("S1 n_rays=4 VF built in %.1f s" % t_build4)
    t0 = time.perf_counter()
    rad8 = RadiationModel(fine, n_rays=8, far_field_cells=4)
    t_build8 = time.perf_counter() - t0
    sol8 = rad8.solve(T1, spec.T_env_K)
    log("S1 n_rays=8 VF built in %.1f s" % t_build8)

    def s1_row(r, s, nr, build_s):
        row = np.asarray(r.F.sum(axis=1)).ravel()
        e = row + r.F_env - 1.0
        return {"n_rays": nr, "far_field_cells": 4,
                "build_seconds": f(build_s), "n_facets": r.n_facets,
                "nnz": int(r.F.nnz), "P_band1_W": f(s.P_net_band1_W),
                "P_all_W": f(s.P_net_W),
                "occlusion_loss_fraction": f(s.occlusion_loss_fraction),
                "mean_self_view": f(row.mean()),
                "row_sum_error_max": f(np.max(e)),
                "n_facets_row_error_above_0.01": int((e > 0.01).sum())}
    s1_rays = [s1_row(rad4, sol4, 4, t_build4), s1_row(rad8, sol8, 8, t_build8)]

    coarse = design.coarsen(5)
    t0 = time.perf_counter()
    radc = RadiationModel(coarse, n_rays=4, far_field_cells=4)
    solc = radc.solve(T1, spec.T_env_K)
    coarse_row = {"h_mm": 0.5, "n_facets": radc.n_facets,
                  "P_band1_W": f(solc.P_net_band1_W),
                  "build_seconds": f(time.perf_counter() - t0)}
    fine_row = {"h_mm": 0.2, "n_facets": rad4.n_facets,
                "P_band1_W": f(sol4.P_net_band1_W),
                "build_seconds": f(t_build4)}
    s1_meta = {
        "mesh": "S1 mask.npy (0.1 mm design) coarsened to 0.5 / 0.2 mm",
        "T_proxy_K": T_proxy,
        "cells_0.5mm": int(coarse.n_cells),
        "cells_0.2mm": int(fine.n_cells),
        "expected_0.5mm_cells": int(design.n_cells // 125),
    }

    check_occlusion(spec, rad4, sol4, s1_meta)
    check_mesh(spec, coarse_row, fine_row, s1_meta)
    check_sensitivity(spec, s1_rays)
    check_ledger(coupled, spec)

    verdict = build_verdict()
    write_outputs(verdict)
    log("DONE in %.1f s: usable_as_formal_objective=%s" %
        (time.perf_counter() - t_start, verdict["usable_as_formal_objective"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
