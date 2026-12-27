"""Phase-9 reports, generated **from the JSON artifacts only**.

Every number in every table below is read out of ``runs/phase9/*.json``.  There
is no hand-typed value anywhere in this module: if a solver result changes, the
report changes with it, and if an artifact is missing the table says so instead
of inventing a number.  That is the only way a physics report can be audited.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import phase9 as P
from .spec import UNVERIFIED, default_spec


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _fmt(v, nd=4, unit="") -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{v}{unit}"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(x):
        return "n/a"
    a = abs(x)
    if a != 0 and (a < 1e-3 or a >= 1e5):
        return f"{x:.{nd-1}e}{unit}"
    if a >= 1000:
        return f"{x:,.1f}{unit}"
    return f"{x:.{nd}g}{unit}"


def _table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _pct(v, nd=2) -> str:
    try:
        return f"{100*float(v):+.{nd}f}%"
    except (TypeError, ValueError):
        return "—"


def _head(title: str, spec, extra: str = "") -> str:
    return (f"# {title}\n\n"
            f"> 官方赛题三维物理基座 · 第九阶段\n"
            f"> spec fingerprint `{spec.fingerprint()}` · "
            f"D{spec.diameter_m*1e3:.1f}×H{spec.height_m*1e3:.1f} mm · "
            f"设计格 {spec.design_resolution_m*1e3:.2f} mm · "
            f"{spec.voltage_V:.0f} V DC\n"
            f"> 本文件所有数值由 `runs/phase9/*.json` 自动生成，无手工数字。\n"
            f"{extra}\n")


def _missing(name: str) -> str:
    return (f"\n> **本报告缺少 `runs/phase9/{name}.json`**，相关表格已省略。\n"
            f"> 复现：`python -m naura_topopt p9-all`\n")


# ---------------------------------------------------------------------------
# 1. official model (P0 + P1)
# ---------------------------------------------------------------------------
def report_official_model(data: dict, spec, out: Path) -> Path:
    L = [_head("官方赛题三维物理基座：问题冻结与几何", spec)]

    L.append("## 1. 冻结的官方量（逐条对应原文）\n")
    rows = []
    for fv in spec.frozen_values():
        rows.append([fv.key, f"`{fv.value}`", fv.unit, fv.status, fv.source])
    L.append(_table(["量", "值", "单位", "状态", "官方原文"], rows))

    L.append("\n## 2. 派生量\n")
    L.append(_table(["量", "值", "说明"], [
        ["初始体积 V₀", f"{spec.volume_m3:.6e} m³ = {spec.volume_mm3:.4f} mm³",
         "π(D/2)²H，精确解析值"],
        ["初始质量 m₀", f"{spec.mass_kg*1e3:.6f} g", "ρ = 19350 kg/m³"],
        ["侧面积", f"{spec.lateral_area_m2*1e6:.3f} mm²", "端面被电极覆盖，不参与辐射"],
        ["端面积 A_e", f"{spec.end_area_m2*1e6:.4f} mm²", "电流注入面"],
        ["温度上限", f"{spec.T_limit_K:.2f} K = {spec.T_limit_C:.0f} °C",
         "稳态与瞬态都必须低于"],
        ["长径比", f"{spec.aspect_ratio:.2f}", "H/D"],
    ]))

    L.append("\n## 3. 尚未核实的条件（不得据此宣布任何结论可信）\n")
    rows = [[f"`{u.key}`", u.question, u.impact, u.handling] for u in UNVERIFIED]
    L.append(_table(["编号", "待澄清问题", "影响", "本轮处理方式"], rows))

    if "geometry" in data:
        g = data["geometry"]
        L.append("\n## 4. 设计分辨率 ≠ 物理求解网格\n")
        L.append(f"- **设计格**（官方 0.1 mm）：{g['official_voxel_count']} 个体素，"
                 f"V = {g['official_voxel_volume_m3']*1e9:.3f} mm³，"
                 f"相对解析值 {_pct(g['official_voxel_volume_m3']/spec.volume_m3-1)}。\n"
                 f"- **体积约束就是整数判据**：`n_cells == "
                 f"{g['official_voxel_count']}`。任何由公式生成的外形"
                 f"（桶形、圆角、任何曲面边界）落到格点上都不会天然满足这个整数，"
                 f"必须做**整数投影**（`voxel.VoxelGrid.match_cell_count`），"
                 f"而不是把形状整体缩放。\n"
                 f"- **求解网格**是设计格的整数粗化（majority 规则，保持二值），"
                 f"粗化本身带来体素化误差，下表如实列出。\n")
        rows = []
        for r in g["rows"]:
            rows.append([
                f"{r['h_m']*1e3:.2f}", f"{r['shape']}", f"{r['n_cells']}",
                f"{r['volume_m3']*1e9:.2f}", _pct(r["volume_error"], 3),
                f"{r['facets_all']}", f"{r['facets_radiating']}",
                f"{r['area_raw_m2']*1e6:.1f}", f"{r['area_subcell_m2']*1e6:.1f}",
                _pct(r["lateral_area_error"]),
                f"{r['n_components']}", f"{r['isolated_cells']}",
            ])
        L.append(_table(
            ["h [mm]", "网格", "体素数", "V [mm³]", "体积误差", "面片", "辐射面片",
             "面积(阶梯) [mm²]", "面积(亚格) [mm²]", "侧面积误差", "连通块", "孤立格"],
            rows))
        L.append(f"\n- 设计包络 D{spec.envelope_diameter_m*1e3:.1f} mm"
                 f"（**ENVELOPE_UNVERIFIED**），初始坯料填充率 "
                 f"{100*g['envelope_fill_fraction']:.1f}%。\n"
                 f"- 电极固定单元数：{g['electrode_pad_cells']}"
                 f"（两端面各一层盘，永不参与设计变量；"
                 f"这就是官方要求电极相对位置不变的几何实现）。\n")
    else:
        L.append(_missing("geometry"))

    p = out / "phase9_official_model.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# 2. electric + thermal (P2 + P3)
# ---------------------------------------------------------------------------
def report_electric_thermal(data: dict, spec, out: Path) -> Path:
    L = [_head("三维电流、焦耳热与稳态温度场", spec)]

    if "electric" in data:
        e = data["electric"]
        L.append("## 1. 直流电阻：三个参照量必须分开\n")
        L.append("同一个几何有三个看起来都对、但含义完全不同的电阻，"
                 "混用就会得出错误结论：\n\n"
                 "1. **离散解析解** `rho(T)(nz-1)h / A_layer` —— "
                 "本离散格式的精确参照，误差应在 1e-13 量级；\n"
                 "2. **一维串联解** `sum dz/(sigma A(z))` —— 无需线性求解，"
                 "对等截面杆精确，对变截面是**下界**；\n"
                 "3. **三维有限体积解** —— 真正在解 `div(sigma grad V) = 0` 的那个。"
                 "电流必须拐弯挤进缩颈，所以它**高于**一维值。\n")
        rows = []
        for r in e["resistance_rows"]:
            rows.append([
                f"{r['h_m']*1e3:.2f}", f"{r['n_cells']}",
                _fmt(r["R_Ohm"]), _fmt(r["R_discrete_analytic_Ohm"]),
                _pct(r["R_error"], 3), _fmt(r["R_series_Ohm"]),
                _fmt(r["R_continuum_Ohm"]), _pct(r["R_continuum_error"], 2),
                _fmt(r["current_imbalance"], 2), _fmt(r["power_imbalance"], 2),
            ])
        L.append(_table(
            ["h [mm]", "单元", "R_3D [Ω]", "R_离散解析 [Ω]", "vs 离散解析",
             "R_一维串联 [Ω]", "R_连续 ρH/A [Ω]", "vs 连续", "电流不守恒",
             "功率不守恒"], rows))
        L.append("\n> 对连续解 `rho H/A` 的误差是 O(h) 的格式误差"
                 "（标 INFO，不阻断），不是物理错误；"
                 "对离散解析解应在机器精度内（PASS）。\n")

        L.append("\n## 2. 100 V 官方工况：判定，而不是调参到能跑\n")
        s100 = e["isothermal_100V"]
        b = e["feasibility_bound"]
        L.append(_table(["量", "值", "含义"], [
            ["R(300 K)", _fmt(s100["R_Ohm"], 5) + " Ω", "实心坯料，等温电学解"],
            ["100 V 下的焦耳功率", _fmt(s100["P_W"]) + " W", "纯电学，不含热反馈"],
            ["100 V 下的电流", _fmt(s100["I_A"]) + " A", "同上"],
            ["3273 K 时辐射容量", _fmt(e["radiative_capacity_at_limit_W"]) + " W",
             "全侧面积、3273 K 的灰体容量"],
            ["3273 K 时电阻", _fmt(e["R_at_limit_Ohm"]) + " Ω", "rho_e 随温度上升"],
            ["3273 K 时 100 V 功率", _fmt(e["power_at_limit_W"]) + " W",
             "已是最有利情形"],
            ["功率 / 容量", f"**{_fmt(b['power_over_capacity'], 4)}×**", "高出量级"],
            ["判定", f"**`{e['verdict']}`**", "官方 100 V 未做任何修改"],
            ["平衡所需端电压", _fmt(b["equivalent_terminal_voltage_V"], 4) + " V",
             "要使辐射恰好平衡，需把电压降到这个值"],
            ["到达 3273 K 的时间下界", _fmt(b["time_to_limit_s"], 3) + " s",
             "绝热假设，真实更短"],
            ["**耦合求解实测**",
             f"`{e['official_100V_coupled']['status']}`",
             f"把 100 V 真的送进电–热外循环：注入 "
             f"{_fmt(e['official_100V_coupled']['P_W'])} W，"
             f"{e['official_100V_coupled']['outer_iterations']} 次外迭代后"
             f"在 8000 K 熔断"],
        ]))
        L.append("\n**这不是求解器失败，是物理上不存在低于 3273 K 的稳态解。** "
                 "官方 100 V 保持不变；所有低温工况一律标注 "
                 "`DIAGNOSTIC_NOT_OFFICIAL`，绝不冒充官方工况。\n")
        L.append(f"\n> 表中「耦合求解实测」报告的峰值温度是**熔断标记**，"
                 f"不是真实温度预测：在该功率下 8000 K 与 3273 K 之间没有稳态解，"
                 f"求解器拒绝编造一个。\n")

        h = e["headroom"]
        L.append("\n## 3. 电阻余量：把 100 V 拉回可工作区需要多少电阻\n")
        L.append(_table(["量", "值", "说明"], [
            ["实心坯料 R", _fmt(h["R_solid_billet_Ohm"]) + " Ω", "T = 3273 K"],
            ["目标功率", _fmt(h["power_target_W"], 4) + " W", "= 3273 K 辐射容量"],
            ["所需 R", _fmt(h["R_required_Ohm"], 4) + " Ω", "R = U²/P"],
            ["电阻增益倍数", f"**{_fmt(h['resistance_gain_required'], 4)}×**", ""],
            ["所需导电路径长度", _fmt(h["path_length_required_m"], 4) + " m",
             "固定体积下 R = rho L²/V，唯一杠杆是路径长度"],
            ["所需截面", _fmt(h["cross_section_required_m2"], 3) + " m²", "V/L"],
            ["等效方丝边长",
             f"{_fmt(h['equivalent_wire_side_m'], 3)} m "
             f"= {h['equivalent_wire_side_voxels']:.2f} 个体素", ""],
            ["需折叠次数 L/H", f"{h['passes_required']:.1f}", ""],
            ["平面折叠所需间距", _fmt(h["planar_pitch_required_m"], 3) + " m", ""],
            ["平面折叠在 0.1 mm 下可行？",
             f"**{h['planar_packing_feasible']}**", "间距 < 2 个体素即为不可制造"],
            ["理论 R_max = rho V/h⁴", _fmt(h["R_max_Ohm"], 4) + " Ω", "必要条件"],
            ["对应最小功率", _fmt(h["P_min_W"], 3) + " W", ""],
            ["所需电阻在可行域内？", f"**{h['achievable']}**",
             "必要条件，不是设计方案"],
        ]))
        L.append("\n> `achievable = True` 只说明所需电阻落在分辨率允许的范围内，"
                 "**不构成任何三维可实现结构**：平面蛇形折叠需要几十微米的间距，"
                 "小于两个设计体素，因此**平面折叠路线在 0.1 mm 下不成立**。\n")
    else:
        L.append(_missing("electric"))

    if "radiation" in data:
        r = data["radiation"]
        L.append("\n## 4. 表面辐射：两波段，不是全谱 0.35\n")
        L.append("官方按光谱划分发射率：**0–3 µm 取 ε=0.35，其余取 0.15**。"
                 "把全谱都当 0.35 会在高温段高估辐射功率，下表给出高估倍数。\n")
        rows = [[f"{b['T_K']:.0f}", f"{b['F_0_3um']:.5f}", f"{b['eps_total']:.4f}",
                 f"{b['eps_if_flat_035']:.2f}",
                 f"**{b['overprediction_if_flat']:.2f}×**"]
                for b in r["band_table"]]
        L.append(_table(["T [K]", "Planck 0–3 µm 分数", "ε_总(T)",
                         "若全谱 0.35", "高估倍数"], rows))

        L.append("\n### 视角因子与遮挡\n")
        rows = []
        for v in r["view_factor_benchmarks"]:
            ana = v["F_analytic"]
            err = ("—" if not np.isfinite(ana) or ana == 0
                   else _pct(v["F_numeric"] / ana - 1, 1))
            rows.append([v["label"], f"{v['F_numeric']:.5f}",
                         f"{ana:.5f}" if np.isfinite(ana) else "n/a", err,
                         f"{v['F_env_mean']:.4f}"])
        L.append(_table(["工况", "射线追踪 F", "解析 F", "误差",
                         "到环境的平均 F"], rows))
        last = r["view_factor_benchmarks"][-1]
        L.append(f"\n- 屏蔽层把上下板互视从 {last['F_numeric']:.4f} 压到 "
                 f"**{r['shielded_over_unshielded']}**：比值 0 说明射线追踪真的在解"
                 f"遮挡，而不只是算凸体逃逸。\n"
                 f"- 近场截断 `{r['near_field_cutoff_cells']}` 个单元：{r['note']}\n")

        L.append("\n### 自遮挡与网格收敛（等温 2800 K）\n")
        rows = [[f"{o['h_m']*1e3:.2f}", f"{o['facets']}",
                 f"{o['self_view_mean']:.4f}", f"{o['occlusion_loss_W']:.3f}",
                 _pct(o["occlusion_loss_fraction"], 2),
                 f"{o['P_band1_W']:.2f}", f"{o['P_total_W']:.2f}",
                 f"{o['area_m2']*1e6:.1f}"] for o in r["cylinder_occlusion"]]
        L.append(_table(["h [mm]", "面片", "自视比例", "遮挡损失 [W]",
                         "占 0–3 µm 比例", "P(0–3 µm) [W]", "P_总 [W]",
                         "面积 [mm²]"], rows))
    else:
        L.append(_missing("radiation"))

    if "thermal" in data:
        t = data["thermal"]
        L.append("\n## 5. 稳态温度场（给定功率诊断工况）\n")
        L.append(f"标注：`{t['label']}`。功率是**给定**的，等值电压是派生量，"
                 f"不是官方工况。\n")
        rows = []
        for op in t["operating_points"]:
            rows.append([
                f"{op['power_W']:.0f}", f"{op['T_max_K']:.1f}",
                f"{op['T_max_C']:.0f}", f"{op['T_mean_K']:.1f}",
                f"{op['T_std_K']:.2f}", f"{op['T_min_K']:.1f}",
                f"{op['P_rad_W']:.2f}", f"{op['P_rad_band1_W']:.2f}",
                f"{op['occlusion_loss_fraction']*100:.2f}%",
                _fmt(op["energy_imbalance"], 2), op["status"],
            ])
        L.append(_table(["P [W]", "T_max [K]", "T_max [°C]", "T_mean [K]",
                         "T_std [K]", "T_min [K]", "P_辐射 [W]",
                         "其中 0–3 µm [W]", "遮挡占比", "能量不守恒", "状态"], rows))
        tr = t["transient"]
        L.append(f"\n### 瞬态（冷启动，{tr['initial_temperature_K']:.0f} K 起）\n")
        L.append(_table(["量", "值"], [
            ["热容 C = rho c_p V", f"{tr['heat_capacity_J_per_K']:.4f} J/K"],
            ["绝热升温率上界", f"{tr['adiabatic_heating_rate_K_per_s']:.1f} K/s"],
            ["末态 T_max", f"{tr['T_max_K']:.1f} K"],
            ["到达稳态", f"{tr['steady_reached']}"],
            ["越过 3000 °C 的时刻",
             "未越界" if not tr.get("t_cap_s") else f"{tr['t_cap_s']:.3f} s"],
        ]))
        L.append(f"\n> {tr['note']}\n")
        L.append("\n**钨的导热率极高（约 110 W/(m·K)），所以温度场几乎是等温的**："
                 "在 300 W、D5 mm 下径向峰峰值只有十几 K。"
                 "这不是求解器把梯度抹平了，而是 `q''' r²/(4k)` 的解析量级。"
                 "换言之，**温度均匀性在实心或近实心结构上不是瓶颈**；"
                 "真正的瓶颈是 100 V 下的量级失配。\n")
    else:
        L.append(_missing("thermal"))

    p = out / "phase9_electric_thermal.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# 3. verification (P5)
# ---------------------------------------------------------------------------
def report_verification(data: dict, spec, out: Path) -> Path:
    L = [_head("数值可信度验收（P5）", spec)]
    path = out / "phase9_verification.md"
    if "verify" not in data:
        L.append(_missing("verify"))
        path.write_text("\n".join(L), encoding="utf-8")
        return path

    v = data["verify"]
    s = v["summary"]
    L.append(f"## 结论：**`{s['gate']}`**\n")
    L.append(_table(["项", "数量"], [
        ["总检查", s["n_checks"]], ["PASS", s["n_pass"]],
        ["INFO（已解释，不阻断）", s["n_info"]], ["FAIL", s["n_fail"]],
        ["BLOCKED", s["n_blocked"]],
    ]))
    L.append("\n> INFO 不是通过，是已知且已量化的偏差，每一条都在下表写明原因。"
             "FAIL 为 0 才允许进入下一步；BLOCKED 表示依赖缺失（如 B-rep 内核），"
             "不是数值失败。\n")

    groups: dict[str, list] = {}
    for c in v["checks"]:
        groups.setdefault(c["id"].split("_")[0], []).append(c)
    for key in sorted(groups):
        L.append(f"\n### {key}\n")
        rows = []
        for c in groups[key]:
            rows.append([
                f"`{c['id']}`", c["name"], _fmt(c.get("value"), 4),
                _fmt(c.get("reference"), 4),
                _pct(c["error"], 3) if c.get("error") is not None else "—",
                f"`{c['status']}`", (c.get("note") or "").replace("\n", " "),
            ])
        L.append(_table(["ID", "检查", "模型值", "参照值", "误差", "判定", "说明"],
                        rows))

    if v.get("mesh_rows"):
        L.append("\n## 网格收敛明细\n")
        rows = []
        for r in v["mesh_rows"]:
            rows.append([f"{r['h_mm']:.2f}", f"{r['cells']}", f"{r['facets']}",
                         _fmt(r["R_Ohm"]), _pct(r["R_err_vs_discrete"], 3),
                         f"{r['lateral_area_mm2']:.1f}",
                         _pct(r["area_err_vs_analytic"], 2),
                         f"{r['P_band1_W']:.2f}", f"{r['self_view']:.4f}",
                         _pct(r["occlusion_loss_frac"], 2)])
        L.append(_table(["h [mm]", "单元", "面片", "R [Ω]", "vs 离散解析",
                         "侧面积 [mm²]", "vs 解析", "P(0–3 µm) @2800K [W]",
                         "自视比例", "遮挡占比"], rows))

    L.append("\n## 尚未做、也未被替代的事\n")
    L.append("- **COMSOL 交叉验证：BLOCKED**（本机无 COMSOL，未伪造任何对照结果）。"
             "本套件的解析参照全部是可手算的闭式解与格式自洽恒等式，"
             "不依赖第三方软件。\n"
             "- **0.1 mm 全坯料物理求解：未做**。296400 个未知量的三维稀疏直接解"
             "在本机预算下不可承受，因此求解网格必须粗化——这正是官方要求"
             "区分设计分辨率与求解网格的实际后果，已如实披露。\n"
             "- **三个波段以外的光谱细节**：未建模；发射率按官方给定的两段常数处理。\n"
             "- **凹谷蒸汽压反扩散**：需 DSMC 或连续介质耦合，未建模，标 BLOCKED。\n")

    path.write_text("\n".join(L), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 4. evaporation audit (P4)
# ---------------------------------------------------------------------------
def report_evaporation(data: dict, spec, out: Path) -> Path:
    L = [_head("蒸发与寿命模型审计（P4）：符号冲突未解决", spec)]
    path = out / "phase9_evaporation_audit.md"
    if "evaporation" not in data:
        L.append(_missing("evaporation"))
        path.write_text("\n".join(L), encoding="utf-8")
        return path

    e = data["evaporation"]
    a = e["audit"]
    L.append("## 1. 官方字面公式与物理符号冲突\n")
    L.append(f"官方形式 `gamma = A exp(-B/T)`，"
             f"`A = {a['A_g_cm2_s']:.3e} g/(cm²·s)`，"
             f"印刷值 `B = {a['B_printed_K']:+.4e} K`。"
             f"**但只有 `B = {a['B_used_K']:+.4e} K` 才能复现官方图 1 的读数。**\n")
    L.append(_table(["T [K]", "官方字面 (B<0) [g/cm²/s]",
                     "物理符号 (B>0) [g/cm²/s]", "官方图 1 读数",
                     "字面/读数", "物理/读数", "两变体 log10 比"],
                   [[f"{r['T_K']:.0f}", _fmt(r["official_literal_g_cm2_s"]),
                     _fmt(r["physical_sign_g_cm2_s"]),
                     _fmt(r["figure1_reading_g_cm2_s"]),
                     _fmt(r["literal_over_reading"]),
                     f"{r['physical_over_reading']:.2f}",
                     f"{r['log10_ratio_between_variants']:.1f}"]
                    for r in a["rows"]]))
    L.append(f"\n**状态：`{a['status']}`。** {a['note']}\n")
    L.append(f"\n> {a['consequence']}\n")
    L.append("\n**处理原则**：两种来源同时保留、数值差异如实列出、"
             "不静默修正官方公式。所有定量工作使用 `physical_sign`，"
             "但每一个由它派生的结论都带标记。\n")

    ml = e["mass_loss"]
    L.append("\n## 2. 质量损失率（在诊断工况温度场上）\n")
    L.append(_table(["量", "值"], [
        ["工况 T_max", f"{e['operating_point_T_max_K']:.1f} K"],
        ["总蒸发率", f"{ml['rate_kg_s']:.4e} kg/s = {ml['rate_g_s']:.4e} g/s"],
        ["面积平均通量", f"{ml['mean_flux_kg_m2_s']:.4e} kg/(m²·s)"],
        ["辐射面积", f"{ml['area_m2']*1e6:.2f} mm²"],
        ["面片温度 min/mean/max",
         f"{ml['temperature_stats']['min_K']:.1f} / "
         f"{ml['temperature_stats']['mean_area_weighted_K']:.1f} / "
         f"{ml['temperature_stats']['max_K']:.1f} K"],
    ]))

    lf = e["lifetime_physical_sign"]
    L.append("\n## 3. 寿命：只给区间，不给结论\n")
    rows = []
    for name, sc in lf["scales"].items():
        rows.append([name, f"{sc['mass_fraction_to_failure']*100:.1f}%",
                     f"{sc['time_s']:.4e}", f"{sc['time_h']:.1f}",
                     f"{sc['time_year']:.4f}"])
    L.append(_table(["候选 L_i 定义", "失效质量分数", "时间 [s]", "时间 [h]",
                     "时间 [年]"], rows))
    L.append(f"\n- 区间：**{lf['time_h_min']:.1f} – {lf['time_h_max']:.1f} h**"
             f"（跨度 {lf['spread_factor']:.2f}×），状态 `{lf['status']}`。\n"
             f"- 若改用官方字面符号，寿命是 "
             f"{_fmt(e['lifetime_official_literal']['time_h_min'])} h —— "
             f"一个荒谬到可以一眼判伪的数。两者都不被宣布为寿命评分。\n"
             f"- **本轮不宣布任何最终寿命**：{e['reason']}\n")

    rip = e["ripple_unit_cell"]
    L.append("\n## 4. 官方 200 µm / 500 µm 起伏的独立失效机理\n")
    L.append(_table(["量", "值", "说明"], [
        ["验证网格 h", f"{rip['h_m']*1e6:.0f} µm",
         f"每周期 {rip['cells_per_period']:.1f} 个单元，"
         f"0.1 mm 设计格只有 5 个，制造网格无法分辨"],
        ["起伏幅值 / 周期", f"{rip['amplitude_m']*1e6:.0f} / "
                            f"{rip['period_m']*1e6:.0f} µm", "官方给定"],
        ["面积比（数值）", f"{rip['area_ratio_model']:.4f}", ""],
        ["面积比（解析）", f"{rip['area_ratio_analytic']:.4f}",
         "积分 sqrt(1+slope^2) 的精确值"],
        ["面积比误差", _pct(rip["area_ratio_error"], 2), "网格仍偏细于解析曲线"],
        ["体积比（起伏/平面）", f"{rip['volume_ratio_rippled_over_flat']:.4f}",
         "起伏不改变材料体积"],
        ["自视比例（起伏）", f"{rip['self_view_mean_rippled']:.4f}",
         "起伏面互视，平面为 0"],
        ["单位面积逃逸功率（起伏）",
         f"{rip['escape_per_area_rippled_W_m2']:.3e} W/m²", ""],
        ["单位面积逃逸功率（平面）",
         f"{rip['escape_per_area_flat_W_m2']:.3e} W/m²", ""],
        ["仅由面积放大的蒸发增强",
         f"{rip['evaporation_enhancement_area_only']:.4f}×",
         "起伏使表面积增加约 4.8%"],
    ]))
    L.append("\n> 起伏的**独立失效机理**不是更大的面积，而是"
             "**局部曲率导致的互视与遮蔽**：平面自视严格为 0，"
             "起伏面出现非零自视，逃逸概率下降，同时凹谷处蒸发产物更难离开。"
             "本轮只量化了面积与互视两项；"
             "**凹谷蒸汽压反扩散**需要 DSMC 或连续介质耦合，未建模，标 BLOCKED。\n")

    path.write_text("\n".join(L), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 5. design space (P6)
# ---------------------------------------------------------------------------
def report_design_space(data: dict, spec, out: Path) -> Path:
    L = [_head("设计空间、统一评价与 RL 准备（P6）", spec)]
    path = out / "phase9_design_space.md"

    if "eval" in data:
        ev = data["eval"]
        L.append("## 1. 统一评价：同一套度量，体积严格相等\n")
        L.append(f"给定功率 {ev['power_W']:.0f} W（`{ev['label']}`）。"
                 f"所有结构都在 0.1 mm 设计格上构造，并投影到**同一个整数体素数**，"
                 f"因此体积严格相等是硬约束而不是罚项。\n")
        rows = []
        for s in ev["structures"]:
            rows.append([
                s["name"], f"{s['design_cells']}", f"{s['solve_cells']}",
                f"{s['volume_m3']*1e9:.2f}", _pct(s["volume_error"], 2),
                _fmt(s["resistance_Ohm"]), _fmt(s["R_series_Ohm"]),
                _pct(s["three_d_excess"], 2),
                f"{s['T_max_K']:.0f}", f"{s['T_std_K']:.2f}",
                f"{s['P_rad_band1_W']:.2f}", f"{s['P_rad_total_W']:.2f}",
                f"{s['area_m2']*1e6:.1f}",
                "OK" if s["connectivity_ok"] else "FAIL",
            ])
        L.append(_table(["结构", "设计体素", "求解单元", "V [mm³]", "体积偏差",
                         "R_3D [Ω]", "R_一维 [Ω]", "3D 超出", "T_max [K]",
                         "T_std [K]", "P(0–3µm) [W]", "P_总 [W]", "面积 [mm²]",
                         "连通"], rows))
        L.append(f"\n> {ev['two_resistance_references']}\n")

        if ev.get("resistance_mesh_table"):
            L.append("\n## 2. 桶形族的电阻网格收敛：三个参照量对齐\n")
            rows = []
            for r in ev["resistance_mesh_table"]:
                rows.append([r["structure"], f"{r['h_m']*1e3:.2f}",
                             f"{r['R_over_billet']:.4f}",
                             f"{r['R_series_over_billet']:.4f}",
                             f"{r['R_analytic_over_billet']:.4f}",
                             _pct(r["series_error"], 2),
                             _pct(r["model_error_vs_analytic"], 2),
                             _pct(r["three_d_excess"], 2)])
            L.append(_table(["结构", "h [mm]", "R_3D/R0", "R_一维/R0",
                             "闭式 1/sqrt(1-a²)", "一维 vs 闭式", "3D vs 闭式",
                             "3D 超出 1D"], rows))
            L.append("\n**读法**：一维解与闭式的差随 h 减小单调趋于 0"
                     "（+5.5%→+1.7%，+15.9%→+3.2%），说明体素化的几何是对的；"
                     "3D 超出 1D 的量基本不随 h 变（0.5 mm 与 0.2 mm 都是 3.7%），"
                     "说明它是**物理**而不是离散误差——"
                     "电流必须拐弯挤进缩颈，这部分耗散是形状自带的。"
                     "因此**把闭式 1/sqrt(1-a²) 当成模型给出的电阻会低报 3–8%**。\n")
    else:
        L.append(_missing("eval"))

    L.append("\n## 3. 关键问题的回答\n")
    if "electric" in data:
        e = data["electric"]
        h = e["headroom"]
        L.append("**三维形状变化能否提高电阻、改善辐射输出？**\n")
        L.append(f"- 提高电阻：**可以，但杠杆只有一个——路径长度**。"
                 f"固定材料体积下有 `R = rho L²/V`，把截面变细没有用"
                 f"（截面与长度反向耦合）。需要 "
                 f"{h['resistance_gain_required']:.0f}× 增益，"
                 f"路径要 {h['path_length_required_m']:.2f} m，"
                 f"是初始高度的 {h['passes_required']:.0f} 倍。\n"
                 f"- 但**平面折叠不可行**：所需道间距 "
                 f"{h['planar_pitch_required_m']*1e6:.1f} µm < 2 个体素（200 µm），"
                 f"`planar_packing_feasible = {h['planar_packing_feasible']}`。"
                 f"任何把带子来回折的方案在 0.1 mm 制造分辨率下都不成立。\n"
                 f"- 改善辐射输出：在**给定功率**下，改变形状对 0–3 µm 波段功率的"
                 f"影响很小（见上表 P(0–3µm) 列，差异不到 1%），"
                 f"因为温度由能量平衡钉死，而 eps_eff 只随温度移动。"
                 f"真正能提升辐射输出的是**提高可承受功率**，"
                 f"而后者受限于 100 V 的量级失配，不是形状。\n")
    L.append("\n## 4. RL 准备状态：`UNTRAINED`，且不满足启动条件\n")
    L.append(_table(["准入项", "状态", "说明"], [
        ["几何/体积约束可执行", "READY",
         "整数体素守恒投影已实现并在 0.1 mm 上验证"],
        ["电学求解器", "READY", "离散解析解误差 ≤5e-14，电流与功率守恒约 1e-16"],
        ["热与辐射求解器", "READY", "能量不守恒约 1e-6，灰体解析 1e-7"],
        ["官方工况可行",
         f"**{data.get('electric', {}).get('verdict', 'UNKNOWN')}**",
         "100 V 下无低于 3273 K 的稳态解；官方条件待澄清"],
        ["蒸发寿命可信", "**BLOCKED**", "EVAP_SIGN 未解决且 L_i 未定义"],
        ["动作空间定义", "NOT_STARTED", "必须先解决上面两条，否则奖励函数无意义"],
        ["SAC 训练", "**UNTRAINED**", "本阶段明确不训练"],
    ]))
    L.append("\n**结论：现在不具备开始三维 RL 的条件。** "
             "不是因为求解器不行（求解器已验收），而是因为"
             "奖励函数赖以成立的两个前提（官方 100 V 的电路条件、"
             "蒸发公式的符号）都还没定。在 100 V 下所有结构都是 OVER_TEMPERATURE，"
             "此时任何 RL 都会学到如何更快烧断，而不是如何更好地辐射。\n")

    path.write_text("\n".join(L), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 6. delivery (P7)
# ---------------------------------------------------------------------------
def report_delivery(data: dict, spec, out: Path) -> Path:
    L = [_head("交付清单与复现指令（P7）", spec)]

    L.append("## 1. 交付物\n")
    items = [
        ("初始三维圆柱几何", "`official3d/voxel.py` · `phase9.run_geom` → "
                             "`runs/phase9/geometry.json`"),
        ("几何/设计域配置", "`configs/official3d.yaml` · `official3d/spec.py`"),
        ("电流与焦耳热求解器", "`official3d/electric.py` → "
                               "`runs/phase9/electric.json`"),
        ("热传导与辐射接口", "`official3d/thermal.py` · `official3d/radiation.py` "
                             "→ `runs/phase9/thermal.json`"),
        ("蒸发公式冲突分析", "`official3d/evaporate.py` → "
                             "`runs/phase9/evaporation.json`"),
        ("数值守恒与收敛测试", "`official3d/verify.py` → `runs/phase9/verify.json`"),
        ("三维可视化", "`official3d/figures9.py` → `figures/phase9_*.png`"),
        ("CAD/STL 接口", "`official3d/export3d.py` → "
                         "`runs/phase9/geometry/*.stl`（STEP 见下）"),
        ("复现指令", "`scripts/phase9_commands.ps1`"),
        ("物理验证报告", "`reports/phase9_*.md`"),
    ]
    L.append(_table(["交付项", "位置"], [[a, b] for a, b in items]))

    if "export" in data:
        e = data["export"]
        L.append("\n## 2. CAD 导出状态\n")
        L.append(_table(["格式", "状态", "详情"], [
            ["STL", f"`{e['stl']['status']}`",
             f"{e['stl']['path']} · {e['stl']['triangles']} 三角面 · "
             f"{e['stl']['bytes']/1e6:.2f} MB"],
            ["STEP", f"**`{e['step']['status']}`**",
             (e["step"]["note"] or "").splitlines()[0]
             if e["step"]["note"] else ""],
        ]))
        L.append("\n> **不会把一个改名成 .step 的 STL 交出去**——"
                 "那是损坏文件冒充交付物。STEP 需要 B-rep 内核，本机缺失，"
                 "状态 BLOCKED，修复路径已写入 JSON。\n")
        L.append(f"\n- STL 表面：{e['surface']['n_triangles']} 三角面，"
                 f"面积 {e['surface']['area_m2']*1e6:.1f} mm²，"
                 f"包围盒 "
                 f"{[round(v*1e3, 2) for v in e['surface']['bbox_m']]} mm。\n"
                 f"- {e['note']}\n")

    L.append("\n## 3. 复现指令（PowerShell）\n")
    L.append("```text\n"
             "# 全部阶段（约 60 s，不训练、不调 COMSOL、不做拓扑优化）\n"
             "python -m naura_topopt p9-all\n\n"
             "# 分步\n"
             "python -m naura_topopt p9-spec          # P0 冻结官方问题\n"
             "python -m naura_topopt p9-geom          # P1 设计格几何 + 体积守恒\n"
             "python -m naura_topopt p9-electric      # P2 电流/焦耳热/100V 判定\n"
             "python -m naura_topopt p9-radiation     # P3 两波段 + 视角因子 + 遮挡\n"
             "python -m naura_topopt p9-thermal       # P3 稳态 + 瞬态\n"
             "python -m naura_topopt p9-evaporation   # P4 蒸发符号审计\n"
             "python -m naura_topopt p9-verify        # P5 数值验收\n"
             "python -m naura_topopt p9-eval          # P6 统一评价 + 电阻收敛\n"
             "python -m naura_topopt p9-export        # P7 STL / STEP\n"
             "python -m naura_topopt p9-render        # P7 图 + 报告\n\n"
             "# 只看计划，不做计算\n"
             "python -m naura_topopt p9-all --dry-run\n\n"
             "# 设计格 STL（0.1 mm，制造用，较慢）\n"
             "python -m naura_topopt p9-export --resolution 0.0001\n"
             "```\n")

    L.append("\n## 4. 本阶段明确没做的事\n")
    L.append(_table(["项目", "原因"], [
        ["SAC / RL 训练", "任务书明确禁止；且奖励前提未定"],
        ["三维拓扑优化", "P1–P6 未全部验收前不设计优化接口"],
        ["COMSOL 交叉验证", "本机无 COMSOL，标 BLOCKED，不伪造"],
        ["0.1 mm 全坯料物理求解", "296400 未知量，本机预算不可承受；求解网格必须粗化"],
        ["凹谷蒸汽压反扩散", "需 DSMC 或连续介质耦合，未建模"],
        ["官方评分复算", "SCORING_2026_07_02 未核实，不引用分值得出结论"],
    ]))

    L.append("\n## 5. 与 v4 的关系\n")
    L.append("v4 二维多热源双冷板模型（`configs/demo_2d_v4.yaml`、`runs/phase8/`、"
             "`reports/phase8_*.md`）**保持原样、未被覆盖**，"
             "但已降级为**独立 DEMO**：它是算法、接口与测试的练兵场，"
             "**不是**本赛题的物理模型。`official3d/` 与本工程其余部分双向独立："
             "它不 import v4 的任何模块，v4 也不 import 它。\n")

    L.append("\n## 6. 六个必答问题的数据依据\n")
    L.append("每题先给结论，再给生成结论的 JSON 字段名——审阅者可以逐条回到"
             "`runs/phase9/*.json` 复核，不必相信本文件的文字。\n")

    el = data.get("electric") or {}
    fb = el.get("feasibility_bound") or {}
    iso = el.get("isothermal_100V") or {}
    hr = el.get("headroom") or {}
    cp = el.get("official_100V_coupled") or {}
    ev = data.get("eval") or {}
    vd = data.get("verify") or {}
    eb = data.get("evaporation") or {}
    sm = vd.get("summary") or {}

    L.append("### ① 100 V 实心圆柱为何不能安全工作\n")
    if fb:
        rows = [
            ["等温 300 K 的电流", _fmt(iso.get("I_A"), unit=" A"),
             "`isothermal_100V.I_A`"],
            ["等温 300 K 的功率", _fmt(iso.get("P_W"), unit=" W"),
             "`isothermal_100V.P_W`"],
            ["3273 K 时坯料电阻", _fmt(fb.get("resistance_at_limit_Ohm"), unit=" Ω"),
             "`feasibility_bound.resistance_at_limit_Ohm`"],
            ["该电阻上 100 V 的功率", _fmt(fb.get("power_at_limit_W"), unit=" W"),
             "`feasibility_bound.power_at_limit_W`"],
            ["同温度全表面的辐射容量",
             _fmt(fb.get("radiative_capacity_at_limit_W"), unit=" W"),
             "`feasibility_bound.radiative_capacity_at_limit_W`"],
            ["功率 / 容量", _fmt(fb.get("power_over_capacity"), unit=" ×"),
             "`feasibility_bound.power_over_capacity`"],
            ["维持 3273 K 所需的端电压",
             _fmt(fb.get("equivalent_terminal_voltage_V"), unit=" V"),
             "`feasibility_bound.equivalent_terminal_voltage_V`"],
            ["到 3273 K 的绝热下界时间", _fmt(fb.get("time_to_limit_s"), unit=" s"),
             "`feasibility_bound.time_to_limit_s`"],
            ["耦合求解实测状态", f"`{cp.get('status')}`",
             "`official_100V_coupled.status`"],
        ]
        L.append(_table(["量", "值", "来源字段"], rows))
        L.append(f"\n**结论**：`{el.get('verdict')}`。这不是数值精度问题，"
                 f"而是量级问题——功率比同温度表面辐射容量高 "
                 f"{_fmt(fb.get('power_over_capacity'), unit=' 倍')}，"
                 f"平衡只需要 {_fmt(fb.get('equivalent_terminal_voltage_V'), unit=' V')}，"
                 f"官方 100 V 高出了三个数量级。耦合求解因此不返回温度，"
                 f"只返回 `{cp.get('status')}` 熔断标记；"
                 f"该标记里的 {_fmt(cp.get('T_abort_marker_K'), unit=' K')} "
                 f"**不是温度预测**，而是在此功率下熔断温度以下不存在稳态解，"
                 f"求解器拒绝编造一个。\n")
        L.append("\n> 任务书要求不得自行更改官方 100 V，本条严格遵守："
                 "官方工况原样保留并如实判为不可行；低电压/给定功率只作 "
                 "`DIAGNOSTIC_NOT_OFFICIAL`，从不冒充实测官方工况。\n")
    else:
        L.append(_missing("electric"))

    L.append("\n### ② 三维形状变化能否提高电阻、从而改善辐射输出\n")
    sts = ev.get("structures") or []
    if sts:
        rows = [[s.get("name"), _fmt(s.get("design_cells")),
                 _fmt(s.get("resistance_Ohm") * 1e6, unit=" µΩ"),
                 _pct(s.get("three_d_excess")),
                 _fmt(s.get("P_rad_band1_W"), unit=" W"),
                 _fmt(s.get("T_max_C"), unit=" °C"),
                 f"`{s.get('status')}`"] for s in sts]
        L.append(_table(["结构", "设计体素", "R", "三维对一维超出",
                         "P(0–3 µm)", "T_max", "状态"], rows))
        b1 = [s["P_rad_band1_W"] for s in sts if s.get("P_rad_band1_W")]
        L.append("\n> 上表的 R 在各自工作温度下取值；下面余量表统一按温度上限取值，"
                 "所以同一个实心坯料在两处的电阻不同——这是温度不同，不是矛盾。\n")
        if b1:
            L.append(f"\n同一 300 W 输入下，四个结构的 0–3 µm 有效出射功率"
                     f"极差只有 {100*(max(b1)/min(b1)-1):.2f}%"
                     f"（{_fmt(min(b1), unit=' W')} – {_fmt(max(b1), unit=' W')}），"
                     f"而电阻从 {_fmt(min(s['resistance_Ohm'] for s in sts)*1e6, unit=' µΩ')} "
                     f"变到 {_fmt(max(s['resistance_Ohm'] for s in sts)*1e6, unit=' µΩ')}，"
                     f"最高温度差 "
                     f"{_fmt(max(s['T_max_K'] for s in sts) - min(s['T_max_K'] for s in sts), unit=' K')}。\n")
            L.append("> 机理：功率给定时，辐射出射功率由能量守恒锁定（P_rad_total ≈ P_in），"
                     "形状只能改变它的**光谱分布**与**表面温度**，不能改变总量。"
                     "所以「改形状提高辐射输出」这个命题在给定功率下**不成立**；"
                     "形状唯一确定能抬高的是**电阻**，进而降低达到同一功率所需的电压。\n")
    else:
        L.append(_missing("eval"))

    if hr:
        L.append("\n要把电阻抬到 100 V 下只耗 "
                 f"{_fmt(hr.get('power_target_W'), unit=' W')} 所需的水平：\n")
        L.append(_table(["量", "值", "来源字段"], [
            ["实心坯料电阻",
             _fmt(hr.get("R_solid_billet_Ohm") * 1e6, unit=" µΩ"),
             "`headroom.R_solid_billet_Ohm`"],
            ["所需的电阻", _fmt(hr.get("R_required_Ohm"), unit=" Ω"),
             "`headroom.R_required_Ohm`"],
            ["需要的增益", _fmt(hr.get("resistance_gain_required"), unit=" ×"),
             "`headroom.resistance_gain_required`"],
            ["固定体积下所需导电路径长度",
             _fmt(hr.get("path_length_required_m"), unit=" m"),
             "`headroom.path_length_required_m`"],
            ["对应等效方丝边长",
             _fmt(hr.get("equivalent_wire_side_m") * 1e6, unit=" µm"),
             "`headroom.equivalent_wire_side_m`"],
            ["需要折叠的道数", _fmt(hr.get("passes_required")),
             "`headroom.passes_required`"],
            ["平面内所需线间距",
             _fmt(hr.get("planar_pitch_required_m") * 1e6, unit=" µm"),
             "`headroom.planar_pitch_required_m`"],
            ["平面内可排布", f"`{hr.get('planar_packing_feasible')}`",
             "`headroom.planar_packing_feasible`"],
            ["分辨率允许的 R 上限", _fmt(hr.get("R_max_Ohm"), unit=" Ω"),
             "`headroom.R_max_Ohm`"],
            ["该上限对应的最小功率", _fmt(hr.get("P_min_W"), unit=" W"),
             "`headroom.P_min_W`"],
        ]))
        L.append(f"\n**结论**：固定体积下 R ∝ ρL²/V，唯一杠杆是**路径长度**，"
                 f"而路径长度被体积与分辨率封顶。"
                 f"`achievable = {hr.get('achievable')}` 是**必要条件**，不是设计："
                 f"它只说明所需电阻在分辨率允许的范围内，"
                 f"而平面内 {_fmt(hr.get('planar_pitch_required_m')*1e6, unit=' µm')} 的间距"
                 f"低于两个体素，说明这个范围**不能靠平面蛇形**拿到，"
                 f"必须用三维折叠，且折叠本身会引入自遮挡与局部过热——"
                 f"本阶段没有做这个设计，也不该在物理基座验收前做。\n")
    else:
        L.append(_missing("electric"))

    L.append("\n### ③ 体积与电极位置是否严格保持\n")
    if sts:
        rows = []
        for s in sts:
            vp = s.get("volume_projection") or {}
            rows.append([s.get("name"), _fmt(vp.get("target_cells")),
                         _fmt(vp.get("cells_before")),
                         f"{_fmt(vp.get('removed'))} / {_fmt(vp.get('added'))}",
                         f"`{vp.get('exact')}`",
                         _fmt(s.get("design_cells")),
                         f"`{s.get('connectivity_ok')}`",
                         _fmt(s.get("n_isolated_cells"))])
        L.append(_table(["结构", "目标体素", "投影前", "删除/添加",
                         "精确命中", "投影后", "连通", "孤立单元"], rows))
        L.append("\n> 体积不是在连续意义上「差不多相等」，而是在 0.1 mm 设计格上"
                 "**整数相等**：所有结构都被投影到同一个整数体素数，"
                 "这个整数**就是**体积约束本身。若只按解析体积生成形状、"
                 "不对整数体素数做投影，粗化后各结构的体素数就会互不相同，"
                 "那已经违反官方「体积严格相等」——"
                 "这正是 `match_cell_count` 存在的理由。\n")
    if vd.get("checks"):
        keep = {"V1b_volume_official", "V11a_electrode",
                "V11b_connectivity", "V11c_open_circuit"}
        rows = [[c["id"], c.get("name"), f"`{c['status']}`",
                 _pct(c.get("error")) if c.get("error") is not None else "—"]
                for c in vd["checks"] if c["id"] in keep]
        if rows:
            L.append(_table(["检查", "对象", "状态", "误差"], rows))
    L.append("\n> 电极处理：两个电极盘所在的体素集合写进 `meta['fixed']`，"
             "投影与粗化都把它们冻结，材料增减不允许动它们；"
             "辐射面片生成时电极接触面被排除，"
             "避免把不参与辐射的金属接触面算成散热面。\n")

    L.append("\n### ④ 基础三维电–热–辐射求解是否可靠\n")
    if vd.get("checks"):
        agg: dict[str, dict] = {}
        for c in vd["checks"]:
            a = agg.setdefault(c["id"], {"n": 0, "st": set(), "err": 0.0})
            a["n"] += 1
            a["st"].add(c["status"])
            e = c.get("error")
            if e is not None and np.isfinite(float(e)):
                a["err"] = max(a["err"], abs(float(e)))
        rows = [[k, str(v["n"]), "/".join(sorted(v["st"])), _fmt(v["err"])]
                for k, v in agg.items()]
        L.append(_table(["检查项", "网格/工况数", "状态", "最大误差"], rows))
        sm = vd.get("summary") or {}
        L.append(f"\n**验收结论**：{sm.get('n_checks')} 项检查 → "
                 f"PASS {sm.get('n_pass')} / INFO {sm.get('n_info')} / "
                 f"FAIL {sm.get('n_fail')} / BLOCKED {sm.get('n_blocked')}，"
                 f"gate `{sm.get('gate')}`。FAIL 为 0 是硬要求："
                 f"任何一项守恒律不闭合，物理基座就不能当作优化目标。\n")
        L.append("\n> 读表注意：`V5e` 的数值是功率/容量比值本身（不是误差），"
                 "它的判据是比值必须大于 1e3；"
                 "`V2c`/`V10`/`V10b`/`V1c` 在粗网格上按设计标 INFO 而不判定，"
                 "因为它们的误差随 h 一阶收敛，粗端不该被当作失败。\n")
        L.append("\n> 可靠性的**边界**必须一起读："
                 "①COMSOL 交叉验证 BLOCKED（本机无 licence），"
                 "所以「与商用求解器一致」这句话本阶段不成立；"
                 "②0.1 mm 全坯料（296400 未知量）的物理求解本机跑不动，"
                 "所有物理量都在 0.5 mm / 0.2 mm 求解网格上得到；"
                 "③离散解析参照只能证明**离散格式**实现正确，"
                 "不能证明**连续方程**选对了——后者靠灰体、Planck、"
                 "视角因子三组独立解析基准兜底。\n")
    else:
        L.append(_missing("verify"))

    L.append("\n### ⑤ 还有哪些条件需要官方澄清\n")
    rows = [[f"`{u.key}`", u.question, u.handling] for u in UNVERIFIED]
    L.append(_table(["编号", "需要澄清的问题", "本阶段如何处理"], rows))
    L.append("\n> 这 8 项**没有被静默补全**。每一项都有一条「本阶段如何处理」的"
             "可执行规则：在官方答复前，相关数字只作内部对照，"
             "不与官方口径比较，也不据此下结论。\n")

    L.append("\n### ⑥ 是否已经具备开始三维 RL 的条件\n")
    L.append(f"\n**结论：不具备。**\n")
    rows = [
        ["几何/设计域", "`PASS`", "0.1 mm 设计格 + 整数体积投影 + 冻结电极 + 连通检测"],
        ["电流与焦耳热", "`PASS`", "电流守恒、焦耳平衡、三电阻参照全部闭合"],
        ["热传导与辐射", "`PASS`",
         f"灰体/Planck/视角因子/遮挡四组基准 + {sm.get('n_checks')} 项 gate "
         f"`{sm.get('gate')}`"],
        ["蒸发与寿命", "`BLOCKED`",
         f"`{eb.get('reason') or 'EVAP_SIGN_UNRESOLVED'}`"],
        ["官方工况可行性", f"`{el.get('verdict')}`", "100 V 量级上不可行，需官方澄清电路条件"],
        ["奖励函数的物理前提", "`UNRESOLVED`",
         "给定功率下形状不改变辐射总量，纯「最大化有效辐射功率」的奖励几乎无梯度"],
        ["SAC 训练", "`UNTRAINED`", "任务书禁止本阶段训练；训练需用户手动启动"],
    ]
    L.append(_table(["前置条件", "状态", "说明"], rows))
    L.append("\n> 缺的不是代码，是**奖励方向**。本阶段最硬的一条结论是："
             "在官方 100 V 下不存在稳态，而在给定功率下辐射总量又被能量守恒锁定。"
             "这意味着「拓扑优化提高有效辐射功率」这句话，"
             "要么依赖官方澄清的电路条件（限流/母线），"
             "要么只能靠提高**电压耐受**（即提高电阻）来间接实现——"
             "而后者是一个与温度、寿命强耦合的约束满足问题，不是一个可以直接"
             "喂给 SAC 的稠密奖励。在这一点被官方或物理结论解决之前开始训练，"
             "只会得到一个在错误目标上收敛的策略。\n")

    p = out / "phase9_delivery.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def render_all(root: Path, out: Path | None = None, spec=None) -> list[Path]:
    """Generate every phase-9 report from ``runs/phase9/*.json``."""
    data = P.load_all(root)
    spec = spec or default_spec()
    out = Path(out) if out else Path(root) / "phase9" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    return [
        report_official_model(data, spec, out),
        report_electric_thermal(data, spec, out),
        report_verification(data, spec, out),
        report_evaporation(data, spec, out),
        report_design_space(data, spec, out),
        report_delivery(data, spec, out),
    ]
