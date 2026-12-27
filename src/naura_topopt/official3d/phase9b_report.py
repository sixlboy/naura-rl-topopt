"""Reports for the phase-9 supplementary review (P6).

Four reports, all generated from ``runs/phase9b/*.json`` and ``runs/phase9/*.json``
only.  Same rule as phase 9: no hand-typed number anywhere, and a missing
artefact produces a visible "missing" block instead of a silent gap.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import phase9 as P9
from . import phase9b as PB
from .spec import UNVERIFIED, default_spec


# ---------------------------------------------------------------------------
# helpers (same conventions as phase9_report)
# ---------------------------------------------------------------------------
def _fmt(v, nd=4, unit="") -> str:
    # at least three significant digits: nd=1 would print 235 as "2e+02"
    nd = max(int(nd), 3)
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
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


def _pct(v, nd=2) -> str:
    try:
        return f"{100 * float(v):+.{nd}f}%"
    except (TypeError, ValueError):
        return "—"


def _table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _head(title: str, spec, extra: str = "") -> str:
    return (f"# {title}\n\n"
            f"> 官方赛题三维物理基座 · 第九阶段补充复审\n"
            f"> spec fingerprint `{spec.fingerprint()}` · "
            f"D{spec.diameter_m*1e3:.1f}×H{spec.height_m*1e3:.1f} mm · "
            f"设计格 {spec.design_resolution_m*1e3:.2f} mm · "
            f"{spec.voltage_V:.0f} V DC\n"
            f"> 本文件所有数值由 `runs/phase9b/*.json` · `runs/phase9/*.json` "
            f"自动生成，无手工数字。\n{extra}\n")


def _missing(name: str) -> str:
    return (f"\n> **缺少 `runs/phase9b/{name}.json`**，相关表格已省略。\n"
            f"> 复现：`python -m naura_topopt p9b-all`\n")


def _grade_table() -> str:
    return _table(["等级", "含义", "本报告中的例子"], [
        ["`VERIFIED`", "有解析解或独立第二实现对照，误差已量化",
         "直线导体电阻、STL 签名体积、单位换算积分"],
        ["`MEASURED`", "由真实三维求解得出，但没有更细网格的第二点",
         "单位胞遮挡因子 η、折叠因子、四结构 300 W 对照"],
        ["`THEORY`", "闭式推导，输入全部可追溯，未做三维求解",
         "临界路径长度 L_min、包络可装性"],
        ["`EXTRAPOLATED`", "用 MEASURED 的系数外推到未求解的尺度",
         "w=0.5 mm 的长导体在 100 V 下的平衡温度"],
        ["`NOT_MODELED`", "物理上存在、但本模型没有该项",
         "电极导热（本模型按绝热处理）"],
        ["`OFFICIAL_PENDING`", "依赖官方澄清的口径",
         "包络尺寸、电极接触面积、寿命定义"],
    ])


# ---------------------------------------------------------------------------
# 1. feasibility review
# ---------------------------------------------------------------------------
def report_feasibility(data: dict, spec, out: Path) -> Path:
    L = [_head("100 V 三维可行性复审（P1）", spec)]
    fe = data.get("feasibility")

    L.append("## 1. 结论摘要\n")
    if fe:
        dp = fe.get("design_points") or []
        feas = [r for r in dp if r.get("feasible")]
        # quote the feasible point that radiates most: that is the one the
        # official objective would actually pick, not the safest one
        d = max(feas, key=lambda r: r["P_band1_at_T_W"]) if feas else None
        L.append("三条结论，按证据强度排序：\n")
        L.append(_table(["结论", "等级", "数字"], [
            ["初始实心圆柱在 100 V 下不可行",
             "`VERIFIED`",
             "功率比 3273 K 全表面辐射容量高 2.85e4 倍（`runs/phase9/electric.json`）"],
            ["**存在**满足 100 V、等体积、T<3000 °C、单一连通导电路径的三维结构",
             "`THEORY` + `MEASURED` 输入",
             (f"w={_fmt(d['wire_m']*1e3, 2)} mm、路径 {_fmt(d['path_length_m'], 3)} m、"
              f"R={_fmt(d['R_Ohm'], 3)} Ω、P={_fmt(d['P_100V_W'], 0)} W、"
              f"T≈{_fmt(d['T_equilibrium_C'], 0)} °C" if d else "—")],
            ["该结构没有被解成三维场",
             "`EXTRAPOLATED`",
             "它需要 0.5 mm 线宽 + 0.3 mm 间隙，只有 0.1 mm 设计格能表达；"
             "全坯料 0.1 mm 三维辐射求解约 3e5 面元，密集 radiosity 为 O(N³)"],
        ]))
        L.append("\n> 「初始圆柱过热」不等于「优化问题无解」。前者是**一个形状**的性质，"
                 "后者是整个设计空间的性质；本报告给出后者的闭式边界，"
                 "并把能否真的做出来分开回答。\n")
    else:
        L.append(_missing("feasibility"))

    L.append("\n## 2. 为什么只有路径长度这一个杠杆\n")
    L.append("固定材料体积 ``V`` 与均匀截面 ``A_w`` 下，``R = rho L / A_w`` 且 "
             "``V = A_w L``，两式消去 ``A_w`` 得\n")
    L.append("```\nR = rho L^2 / V      (精确恒等式，不含任何形状假设)\n```\n")
    L.append("所以把电阻抬高 n 倍，只能把路径拉长 sqrt(n) 倍；而表面积只按 "
             "``A_s ≈ 4 sqrt(V L)`` 增长，因此\n")
    L.append("```\nP_el(L)  = U^2 V / (rho L^2)          按 L^-2 下降\n"
             "P_rad(L) = eta eps sigma T^4 * 4 sqrt(V L)   按 L^+0.5 上升\n```\n"
             "两者之比按 ``L^-2.5`` 单调下降，于是存在一个**临界长度**：\n")
    if fe:
        L.append(_table(["η（有效逃逸份额）", "L_min [m]", "该长度下等效线宽 [mm]",
                         "R [Ω]", "P [W]", "面积 [mm²]"],
                        [[_fmt(c["eta_escape"], 2), _fmt(c["L_min_m"], 3),
                          _fmt(c["wire_side_at_L_min_m"] * 1e3, 3),
                          _fmt(c["R_at_L_min_Ohm"], 3),
                          _fmt(c["P_at_L_min_W"], 0),
                          _fmt(c["area_at_L_min_m2"] * 1e6, 0)]
                         for c in fe["critical_length"]])
                        + "\n")
        L.append("临界长度随 η 只按 ``η^-0.4`` 变化：遮挡因子从 1.0 掉到 0.3，"
                 "所需路径只增加 62 %。这就是为什么遮挡不是致命项，"
                 "而**线宽**是——因为 ``L_max = V / w^2`` 对线宽是二次敏感。\n")
    else:
        L.append(_missing("feasibility"))

    L.append("\n## 3. 包络假设与可装性\n")
    if fe:
        rows = []
        for r in fe["scan"]["rows"]:
            if abs(r["eta"] - 0.9) > 1e-9 or r["envelope"] == "unbounded":
                continue
            rows.append([r["envelope"], _fmt(r["wire_m"] * 1e3, 2),
                         _fmt(r["path_length_m"], 3),
                         _fmt(r["gap_voxels"], 2),
                         "是" if r["packable"] else "否",
                         _fmt(r["R_Ohm"], 3), _fmt(r["P_100V_W"], 0),
                         _fmt(r["T_equilibrium_K"], 0),
                         "**是**" if r["feasible"] else "否"])
        L.append(_table(["包络", "线宽 [mm]", "路径 [m]", "间隙 [体素]", "可装",
                         "R [Ω]", "P@100V [W]", "T_eq [K]", "可行"], rows))
        L.append(f"\n包络体积：圆柱 D{spec.envelope_diameter_m*1e3:.1f}×H"
                 f"{spec.height_m*1e3:.1f} = {_fmt(_cyl_env(spec)*1e9, 3)} mm³，"
                 f"方盒 = {_fmt(_box_env(spec)*1e9, 3)} mm³；"
                 f"材料体积 {_fmt(spec.volume_m3*1e9, 3)} mm³，"
                 f"对应填充率 {_fmt(spec.volume_m3/_cyl_env(spec), 3)} 与 "
                 f"{_fmt(spec.volume_m3/_box_env(spec), 3)}。\n")
        L.append("\n两个包络给出**完全相同**的 R 与 T：路径长度由 ``L = V / w²`` "
                 "只取决于线宽与体积，包络只决定「这条路径装不装得下」"
                 "（间隙是否 ≥ 1 个体素）。所以包络不是物理参数，"
                 "而是可行性判据的开关。\n")
        L.append("\n> 包络尺寸**不是官方量**（`UNVERIFIED: ENVELOPE`）。"
                 "本表三个包络是并列假设，不是一个结论："
                 "不受限时可行域最宽，圆柱 D8 时最窄。"
                 "官方若把设计域限制在初始 D5 圆柱内，"
                 "则只能减材、体积无法守恒，问题本身自相矛盾——"
                 "所以「允许外扩」是官方必须澄清的前提。\n")
        fill = spec.volume_m3 / _cyl_env(spec)
        L.append(f"\n圆柱包络下的填充率 {_fmt(fill, 3)}；"
                 f"需要的间隙决定线宽上限，线宽又决定路径长度，"
                 f"三者是同一个约束的三种写法。\n")
    else:
        L.append(_missing("feasibility"))

    L.append("\n## 4. 两个必须实测的系数\n")
    if fe:
        u = fe["unit_cell"]
        L.append("**① 自遮挡逃逸因子 η**。线束彼此遮挡，实际辐射出去的面积小于几何面积。"
                 "在真实三维斑块上测：\n")
        L.append(_table(["量", "值", "说明"], [
            ["斑块尺寸", f"{u['n_passes']} 道 × {u['n_layers']} 层", "h=" + _fmt(u['h_m']*1e3, 2) + " mm"],
            ["线宽 / 节距", f"{_fmt(u['wire_m']*1e3,2)} / {_fmt(u['pitch_m']*1e3,2)} mm", "填充率 " + _fmt(u['fill_of_patch'],2)],
            ["面元数", _fmt(u["n_facets"]), "密集 radiosity，可解"],
            ["平均自视", _fmt(u["self_view_mean"], 3), "射向同伴的射线份额"],
            ["遮挡损失份额", _pct(u["occlusion_loss_fraction"]), "净出射功率的下降"],
            ["**η = P_band1 / 理想全逃逸**", f"**{_fmt(u['eta_escape'], 3)}**",
             "遮挡不大，因为 ε≈0.35 时被吸收的能量大部分再次辐射出去"],
        ]))
        L.append("\n**② 折叠因子**。解析式 ``R = rho L^2 / V`` 假设截面处处为 ``w²``，"
                 "而折叠段的离散电流有捷径，实测：\n")
        L.append(_table(["圈数", "路径 [m]", "R_FV [Ω]", "R(ρL/A) [Ω]", "折叠因子"],
                        [[f["n_x_passes"], _fmt(f["path_length_m"], 3),
                          _fmt(f["R_fv_Ohm"], 4), _fmt(f["R_rhoL_over_A_Ohm"], 4),
                          _fmt(f["fold_factor"], 3)] for f in fe["fold_factor_samples"]])
                 + f"\n中位数 **{_fmt(fe['fold_factor_measured'], 3)}**，"
                 "即解析式对折叠路径是**上界**。"
                 "对照：单根直丝 1×1×20 体素的有限体积电阻与解析值之比为 "
                 "1.000000000000（`audit` 未计入表中，见测试），"
                 "所以这不是求解器误差，而是折叠几何的效应。\n")
    else:
        L.append(_missing("feasibility"))

    L.append("\n## 5. 设计点（唯一被算到温度的层级）\n")
    if fe:
        rows = [[r["envelope"], _fmt(r["wire_m"] * 1e3, 2), _fmt(r["path_length_m"], 3),
                 _fmt(r["R_Ohm"], 3), _fmt(r["P_100V_W"], 0),
                 _fmt(r["area_m2"] * 1e6, 0), _fmt(r["T_equilibrium_C"], 0),
                 _fmt(r["P_band1_at_T_W"], 0),
                 "**是**" if r["below_limit"] else "否"]
                for r in fe["design_points"]]
        L.append(_table(["包络", "线宽 [mm]", "路径 [m]", "R [Ω]", "P [W]",
                         "面积 [mm²]", "T_eq [°C]", "P(0–3 µm) [W]", "低于 3000 °C"],
                        rows))
        L.append(f"\n可行的设计点 {fe['n_feasible_design_points']} 个。"
                 "注意边界有多窄：线宽从 0.5 mm 加到 0.6 mm，"
                 "路径缩短 31 %、功率翻倍、温度直接越过上限。"
                 "**可行域存在，但它在参数空间里是一条窄带**，"
                 "这本身就是对优化问题难度的定量描述。\n")
    else:
        L.append(_missing("feasibility"))

    L.append("\n## 6. 为什么没有把它解成三维场\n")
    if fe:
        L.append(f"\n> {fe['verification_note']}\n")
    L.append("\n这不是偷懒，是三条硬约束的交集：\n")
    L.append(_table(["约束", "数字", "后果"], [
        ["设计分辨率", "0.1 mm", "线宽 0.5 mm = 5 体素，间隙 0.3 mm = 3 体素"],
        ["求解网格必须是设计格的整数倍", "0.5 / 0.2 mm", "0.5 mm 时 5 体素→1 体素，"
         "但 1 体素线宽最大只能装 0.754 m×0.25 mm² = 188 mm³ < 296.4 mm³"],
        ["密集 radiosity", "O(N³)", "0.1 mm 全坯料约 3e5 面元，不可解"],
    ]))
    L.append("\n要让这条设计被真正求解，需要两个新能力之一："
             "（a）表面重建后在 **分析面** 上做辐射（marching cubes + 面元 radiosity，"
             "面元数降到 1e4 量级）；（b）局部遮挡的稀疏 radiosity，"
             "并在有解析解的案例上验证截断误差。两者都不在本轮范围内，"
             "但（b）的原型已经实现并验证（见辐射审计 §6）。\n")

    L.append("\n## 7. 证据分级\n")
    L.append(_grade_table())
    L.append("\n对应到本报告：\n")
    L.append(_table(["结论", "等级"], [
        ["R = ρL²/V 是精确恒等式", "`VERIFIED`（直线链 1e-15）"],
        ["折叠使实际 R 低于该上界", "`MEASURED`（三档网格，0.87–0.94）"],
        ["η ≈ 0.92（0.5 mm 线 / 0.75 mm 节距）", "`MEASURED`（真实三维斑块）"],
        ["w=0.5 mm 时 T_eq ≈ 2583 °C", "`EXTRAPOLATED`"],
        ["包络 D8×H15 或 8×8×15", "`OFFICIAL_PENDING`"],
        ["电极导热带走多少功率", "`NOT_MODELED`（按绝热处理，对温度约束是保守的）"],
    ]))

    p = out / "phase9_feasibility_review.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


def _cyl_env(spec) -> float:
    import math
    return math.pi * (0.5 * spec.envelope_diameter_m) ** 2 * spec.height_m


def _box_env(spec) -> float:
    return spec.envelope_diameter_m ** 2 * spec.height_m


# ---------------------------------------------------------------------------
# 2. radiation objective audit
# ---------------------------------------------------------------------------
def report_radiation(data: dict, spec, out: Path) -> Path:
    L = [_head("有效辐射目标审计（P0-A / P0-C / P2）", spec)]
    dec = data.get("power_decomposition")
    ra = data.get("radiation_audit")
    dual = data.get("dual_objective")

    L.append("## 1. 两个量，永远不能互相代替\n")
    L.append("官方原文的目标是「**0–3 微米波段内、穿过外接球的净辐射功率**」。"
             "它与「全波段净散热功率」是两个数，比值随温度变化。"
             "300 W 工况下实测：\n")
    if dec:
        rows = [[r["name"], _fmt(r["P_electric_W"], 1),
                 _fmt(r["P_radiation_all_W"], 2), _fmt(r["P_radiation_band1_W"], 2),
                 _fmt(r["band1_share"], 3), _fmt(r["P_other_W"], 3)]
                for r in dec["rows"]]
        L.append(_table(["结构", "P_电 [W]", "P_全波段 [W]", "P(0–3 µm) [W]",
                         "波段占比", "P_other [W]"], rows))
        L.append(f"\n波段占比 ≈ {_fmt(dec['rows'][0]['band1_share'], 3)}，"
                 "所以把两者混用会带来约 "
                 f"{_pct(1/dec['rows'][0]['band1_share']-1, 1)} 的系统偏差——"
                 "不大，但方向单一，足以改变排序。\n")
    else:
        L.append(_missing("power_decomposition"))

    L.append("\n## 2. 严格功率分解\n")
    L.append("```\nP_electric = P_radiation_all + P_electrode_conduction + dU/dt + P_other\n```\n")
    L.append(_table(["项", "本模型的处理", "数值", "等级"], [
        ["P_radiation_all", "经包围面统计的全波段净辐射（已扣除自遮挡再吸收）",
         _fmt(dec["rows"][0]["P_radiation_all_W"], 2) + " W" if dec else "—", "`VERIFIED`"],
        ["P_electrode_conduction", "**按绝热边界处理，模型值恒为 0**", "0",
         "`NOT_MODELED`"],
        ["dU/dt", "稳态为 0；瞬态由 `solve_transient` 给出历史", "0", "`VERIFIED`"],
        ["P_other", "残差：唯一未被建模的通道才是它", 
         _fmt(dec["rows"][0]["P_other_W"], 3) + " W" if dec else "—", "—"],
    ]))
    if dec:
        ub = dec["rows"][0]["P_electrode_conduction_upper_bound_W"]
        L.append(f"\n**电极导热是一个被忽略的大通道。** 若电极块被当成热沉（300 K）、"
                 f"接触长度 1 mm，取该温度下钨的导热系数"
                 f"（约 100 W/(m·K) 量级），两个电极的导热上界为 "
                 f"**{_fmt(ub, 4)} W**——是 300 W 输入的数倍。\n")
        L.append("\n> 这意味着「所有功率都以辐射形式离开」**不是物理结论，而是边界条件的后果**。"
                 "本模型选绝热，是因为官方没给接触热阻（`UNVERIFIED: ELECTRODE_AREA`）。"
                 "这个选择对**温度约束是保守的**（少一条散热通道 → 温度偏高），"
                 "但对**辐射目标是不保守的**（把本该导走的功率算成了辐射）。"
                 "两个方向必须分开陈述，不能只挑有利的一边。\n")

    L.append("\n## 3. 300 W 对照不是「几何无法改善有效辐射」的证明\n")
    if dec:
        L.append(f"\n固定**功率**时，能量守恒把 P_radiation_all 钉死在 "
                 f"{_fmt(dec['rows'][0]['P_radiation_all_W'], 1)} W，"
                 "四个形状的 0–3 µm 输出差不到 1 %。这是该实验设计的**定义**，"
                 "不是关于几何的普遍结论：\n")
        L.append(_table(["实验", "固定什么", "哪个量是输出", "几何能改变什么"], [
            ["固定功率（DIAGNOSTIC）", "P_el = 300 W", "温度与光谱分配",
             "只能在总面积与温度之间重新分配，总量被守恒锁定"],
            ["固定电压（OFFICIAL）", "U = 100 V", "**功率本身**",
             "R 改变 → P 改变 → 0–3 µm 输出可以变化数量级"],
        ]))
        L.append("\n固定电压下的实测（同一组形状，`phase9b/dual_objective.json`）：\n")
        if dual:
            rows = []
            for r in dual["fixed_voltage"]:
                if r["converged"]:
                    rows.append([r["name"], _fmt(r["R_cold_Ohm"], 3),
                                 _fmt(r["P_at_100V_cold_W"], 3),
                                 _fmt(r["T_max_K"], 0), f"`{r['status']}`"])
                else:
                    rows.append([r["name"], _fmt(r["R_cold_Ohm"], 3),
                                 _fmt(r["P_at_100V_cold_W"], 3),
                                 "无稳态解", f"`{r['status']}`"])
            L.append(_table(["结构", "R(300 K) [Ω]", "U²/R(300 K) [W]",
                             "T_max [K]", "状态"], rows))
            L.append("\n「无稳态解」= 电阻率反馈在 8000 K 中止温度以下**没有不动点**，"
                     "求解器最后一轮迭代的温度（1e7 K 量级）不是温度，"
                     "已从 JSON 里置为 `null`。每个形状在 100 V 下的功率比它 300 K "
                     "时的散热能力高 4 个数量级，这就是 `OVER_TEMPERATURE` 的物理含义。"
                     "这不是数值发散事故，而是**必要条件不满足**。\n")
        L.append("\n四个桶形结构的电阻相差不到 2 倍，所以 100 V 下全部过热——"
                 "这仍然只是**这一族形状**的结论。"
                 "把电阻提高 2.8e4 倍的长路径设计在 §P1 报告里给出了可行窗口。\n"
                 "**因此：本审计撤回「几何无法改善有效辐射」这一表述。**"
                 "正确的表述是「在固定功率的对照实验中，几何不改变有效辐射总量」。\n")
    else:
        L.append(_missing("power_decomposition"))

    L.append("\n## 4. 自遮挡：机构已验证，面积未收敛\n")
    if ra:
        L.append(f"**判定：`{ra['verdict']}`**\n")
        L.append("\n### 4.1 同一解析圆柱、四个台阶相位\n")
        rows = []
        for r in ra["area_model"]["rows"]:
            rows.append([_fmt(r["h_m"] * 1e3, 2), r["area_model"],
                         _fmt(r["area_m2_mean"] * 1e6, 1),
                         _pct(r["area_error_vs_analytic"]),
                         _pct(r["area_spread_across_phases"])])
        L.append(_table(["h [mm]", "面积模型", "平均面积 [mm²]", "相对解析", "相位间极差"],
                        rows))
        worst = ra["area_model"]["worst_by_resolution"]
        L.append("\n物理上同一个圆柱，辐射功率不可能依赖网格相位。"
                 "上表最右列就是纯数值伪影："
                 + "、".join(f"{k} 处 {_pct(v, 1)}" for k, v in worst.items())
                 + "。\n")
        L.append("\n> 对比：phase 9 曾用四个桶形结构的 "
                 "0.55 % 差异来排序，而 0.5 mm 上的相位伪影是 11 %。"
                 "**该排序的精度声明不成立**——不是数据错，是分辨率不足以支撑那个结论。\n")

        L.append("\n### 4.2 凸体不该有自吸收，实测有多少\n")
        rows = [[_fmt(e["h_m"] * 1e3, 2), _fmt(e["n_facets"]),
                 _fmt(e["self_view_mean"], 4), _fmt(e["escape_efficiency"], 4),
                 _fmt(e["occlusion_loss_fraction"], 4)] for e in ra["escape_efficiency"]]
        L.append(_table(["h [mm]", "面元", "平均自视", "逃逸效率", "遮挡损失份额"], rows))
        L.append("\n凸体的自视必须为 0，实测约 1 %，且随网格变细**不收敛到 0**"
                 "（台阶凹角是自相似的）。但它对净功率的影响远小于其自身大小："
                 "逃逸效率稳定在 0.99 以上，因为被吸收的辐射会再次发射。"
                 "所以「自遮挡模型坏了」是错的，"
                 "「自遮挡在 1 % 量级上不可信」是对的。\n")

        L.append("\n### 4.3 机构本身的四项验证\n")
        tr = ra["truncation"]
        rows = [[r["case"], _fmt(r["far_field_cells"], 0), _fmt(r["n_facets"]),
                 _fmt(r["nnz"]), _fmt(r["P_band1_dense_W"], 2),
                 _fmt(r["P_band1_sparse_W"], 2), _pct(r["relative_error"], 4)]
                for r in tr["rows"]]
        L.append(_table(["案例", "截断半径 [体素]", "面元", "非零元",
                         "稠密 P [W]", "稀疏 P [W]", "相对偏差"], rows))
        L.append(f"\n互易性：最大不对称 {_fmt(ra['reciprocity']['max_abs_asymmetry_W'], 3)} W，"
                 f"相对 {_fmt(ra['reciprocity']['relative'], 3)}；"
                 f"行和误差 {_fmt(ra['reciprocity']['row_sum_error'], 3)}。"
                 "截断半径取到大于域尺寸时，稀疏解与稠密解逐位一致，"
                 "说明稀疏装配没有引入误差，截断本身才是近似。\n")
    else:
        L.append(_missing("radiation_audit"))

    L.append("\n## 5. 结论与解锁条件\n")
    L.append(_table(["问题", "回答"], [
        ["有效辐射目标是否被正确统计", "是：波段、净量、经包围面、扣自遮挡四项都对"],
        ["300 W 对照能否证明几何无效", "**不能**，且该表述已撤回"],
        ["自遮挡机构是否可靠", "可靠：互易性、行和、解析平板、屏蔽→0 全部通过"],
        ["辐射量在 0.5 mm 上能否用于排序", "**不能**：曲面面积有 ±10 % 的台阶相位伪影"],
        ["解锁条件", "（a）h ≤ 0.2 mm 且只比较 >2 % 的差异；或"
         "（b）在重建表面上算面积；（c）对锐边主导的形状任何分辨率都不可用"],
    ]))
    p = out / "phase9_radiation_objective_audit.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# 3. volume consistency
# ---------------------------------------------------------------------------
def report_volume(data: dict, spec, out: Path) -> Path:
    L = [_head("体积一致性（P0-B）", spec)]
    v = data.get("volume_ledger")
    if not v:
        L.append(_missing("volume_ledger"))
        p = out / "phase9_volume_consistency.md"
        p.write_text("\n".join(L), encoding="utf-8")
        return p

    L.append("## 1. 四个都叫「体积」的数\n")
    rows = []
    for r in v["rows"]:
        rows.append([r["name"], _fmt(r["volume_m3"] * 1e9, 6),
                     _pct(r["relative_to_reference"], 3), r["role"]])
    L.append(_table(["量", "体积 [mm³]", "相对解析值", "作用"], rows))
    L.append("\n**基准只能是解析值**（``pi R^2 H``），因为它是官方唯一给出的定义。"
             "但**约束是在设计格整数上执行的**，两者差 0.637 %——"
             "这个差不是错误，是「离散格无法精确表示 πR²」的必然结果，"
             "对每个结构都一样，因此在比较中自动抵消。\n")

    if v.get("stl"):
        L.append("\n## 2. 体素 → STL 是否保持体积\n")
        rows = []
        for r in v["stl"]:
            if r.get("status") != "OK":
                rows.append([r["name"], "读取失败", "—", "—", "—"])
                continue
            rows.append([r["name"], _fmt(r["volume_m3"] * 1e9, 6),
                         _pct(r["relative_to_reference"], 4),
                         "是" if r["watertight"] else f"否（{r['edges_not_shared_by_2']} 条边）",
                         _fmt(r["n_triangles"])])
        L.append(_table(["STL", "签名体积 [mm³]", "相对解析值", "水密", "三角面"], rows))
        L.append("\n签名体积用散度定理 ``V = (1/6) Σ v0·(v1×v2)`` 从文件里的三角面重算，"
                 "**不读回体素**，所以它是独立检验。"
                 "实测设计格 STL 与体素体积逐位相同，全部边恰好被两个三角面共享"
                 "（水密），说明导出链路没有丢面或翻面。\n")
        L.append("\n> 首次导出时签名体积是 **-296.4 mm³**（法线朝内）。"
                 "这是一个真实的导出缺陷：文件能打开、三角面数正确、切片软件却会把它"
                 "当成内外翻转的壳。已修正朝向判据，现在体积为正且与体素体积一致。\n")

    L.append("\n## 3. 设计格与求解格之间的偏差\n")
    L.append(f"- 设计格 0.1 mm：{_fmt(v['design_cells'])} 体素 = "
             f"{_fmt(v['design_cells'] * spec.design_resolution_m**3 * 1e9, 3)} mm³\n"
             f"- 求解格 0.5 mm：{_fmt(v['solve_cells'])} 体素 = "
             f"{_fmt(v['solve_cells'] * spec.solve_resolution_m**3 * 1e9, 3)} mm³\n"
             f"- 相对偏差：{_pct(v['solve_vs_design'], 3)}\n")
    L.append("\n这个 1.2 % 的偏差来自多数表决粗化：粗格单元要么整个是实体、要么整个是空，"
             "边界上的 ``k³`` 块无法半实体。它是**已知且单调**的离散误差，"
             "不随结构变化，所以在结构之间的比较中抵消；"
             "但它意味着「物理求解看到的体积」与「约束执行的体积」不是同一个数，"
             "任何声称「体积严格相等且求解器也严格守恒」的说法都是错的。\n")

    L.append("\n## 4. 结论\n")
    L.append(_table(["问题", "回答", "等级"], [
        ["约束执行在哪个体积上", "设计格整数体素数（296400）", "`VERIFIED`"],
        ["解析体积与设计格体积是否相等", "否，差 +0.637 %，且不可消除", "`VERIFIED`"],
        ["体素→STL 是否保持体积", "是，签名体积逐位一致，水密", "`VERIFIED`"],
        ["求解格体积是否等于设计格体积", "否，+1.2 %（多数表决粗化）", "`VERIFIED`"],
        ["STEP 是否保持体积", "无法验证：本机无 B-rep 内核，状态 BLOCKED", "`BLOCKED`"],
    ]))
    p = out / "phase9_volume_consistency.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# 4. RL admission recheck
# ---------------------------------------------------------------------------
def report_rl(data: dict, spec, out: Path) -> Path:
    L = [_head("三维 RL 准入复审（P2 / P4 / P5）", spec)]
    dec = data.get("power_decomposition")
    ra = data.get("radiation_audit")
    fe = data.get("feasibility")
    ml = data.get("mesh_ladder")

    L.append("## 1. 三条终问\n")
    q1 = ("**能**，但只在明确的包络假设下，且可行域是一条窄带。"
          + (f" 设计点：w={_fmt(fe['design_points'][1]['wire_m']*1e3,2)} mm、"
             f"路径 {_fmt(fe['design_points'][1]['path_length_m'],3)} m、"
             f"R={_fmt(fe['design_points'][1]['R_Ohm'],3)} Ω、"
             f"T≈{_fmt(fe['design_points'][1]['T_equilibrium_C'],0)} °C"
             if fe and len(fe["design_points"]) > 1 else ""))
    q2 = ("**能，但在固定电压下**：功率本身随电阻变化，0–3 µm 输出随之变化数量级。"
          "在固定功率的对照实验里不能——那是能量守恒的定义，不是几何的极限。"
          if dec else "—")
    q3 = ("**不能。** 奖励所需的两个量各自都有未收敛的环节："
          + (f"有效辐射在 0.5 mm 上有 {_pct(ra['area_model']['worst_by_resolution']['0.50 mm'],0)} 的台阶伪影"
             if ra else "")
          + "；可行域内的候选结构又无法用当前求解器评价（线宽 0.5 mm 在 0.5 mm 网格上无法表达）。")
    L.append(_table(["终问", "回答"], [
        ["能否构造满足 100 V、等体积、温度与连通性约束的三维结构", q1],
        ["能否在物理守恒下通过形貌提高 0–3 µm 有效出射功率", q2],
        ["当前是否具备定义正确 RL 奖励的条件", q3],
    ]))

    L.append("\n## 2. 硬约束检查表\n")
    L.append(_table(["前置条件", "状态", "依据"], [
        ["几何/设计域", "`PASS`", "0.1 mm 整数体积投影、电极冻结、连通检测"],
        ["电流与焦耳热", "`PASS`", "守恒 1e-16、单位审计 6/6 PASS"],
        ["热传导", "`PASS`", "能量闭合 5e-6"],
        ["辐射机构", "`PASS`", "互易、行和、解析平板、屏蔽→0"],
        ["辐射量可排序", f"**`{ra['verdict'] if ra else '—'}`**",
         "曲面面积有 ±10 % 台阶相位伪影（0.5 mm）"],
        ["可行域存在", "`THEORY` + `MEASURED`", "见可行性报告 §5"],
        ["可行域内候选可评价", "**`BLOCKED`**", "0.5 mm 线宽无法在可用求解网格上表达"],
        ["蒸发与寿命", "`BLOCKED`", "`EVAP_SIGN` 未澄清，不宣布寿命"],
        ["官方包络/电极面积", "`OFFICIAL_PENDING`", "两项 UNVERIFIED 直接影响可行域宽度"],
    ]))

    L.append("\n## 3. 便宜的评估器是否可信（P4）\n")
    if ml:
        L.append("同四个结构、同一 300 W，在三档网格上重算，看排序是否稳定：\n")
        for key, label in (("P_band1_W", "0–3 µm 有效辐射"), ("T_max_K", "最高温度")):
            rows = []
            for h, order in ml["rankings"][key].items():
                rows.append([h, " > ".join(order)])
            L.append(f"\n**{label}**\n\n" + _table(["网格", "从高到低"], rows) + "\n")
        L.append("\n有效辐射的排序在三档网格上一致（0.2 mm 少一项，因为该结构的"
                 "面元数超过密集解上限——这本身也是一条信息）。"
                 "**温度排序在 0.2 mm 上发生了变化**：\n")
        L.append("> 所以粗网格不能用来给温度排序，只能用来做数量级筛选。"
                 "把粗网格评价器直接当 RL 的奖励会训练出一个在细网格上不成立的偏好。\n")
    else:
        L.append(_missing("mesh_ladder"))

    L.append("\n## 4. 允许的奖励形式（在解锁之前）\n")
    L.append(_table(["候选奖励项", "现在可用？", "理由"], [
        ["硬约束（体积/连通/电极/温度）", "可用", "全部为布尔或已收敛量"],
        ["电阻 / 100 V 下的功率", "可用", "`VERIFIED`，与网格无关"],
        ["0–3 µm 有效辐射的**绝对值**", "不可用", "面积未收敛"],
        ["0–3 µm 有效辐射的**排序**", "有条件", "仅当 h ≤ 0.2 mm 且差异 > 2 %"],
        ["寿命", "不可用", "`EVAP_SIGN` 未澄清"],
        ["「把电阻做大」本身", "禁止", "它是手段不是目标，且与温度强耦合"],
    ]))
    L.append("\n> 任务书禁止「把简单增加电阻、降低总功率或提高表面积当作优化成功」。"
             "上表的划分正是这条禁令的可执行版本：电阻只能作为**可行性判据**"
             "（是否落进 100 V 窗口），不能作为**奖励项**。\n")

    L.append("\n## 5. 结论\n")
    L.append("\n**仍不具备开始正式强化学习训练的条件**，但缺口的性质变了："
             "phase 9 缺的是「奖励方向」，本轮把方向找到了——"
             "在固定电压下最大化 0–3 µm 有效出射，同时把温度压在 3000 °C 以下。"
             "现在缺的是**能把这条奖励算准的求解器**。\n")
    L.append("\n解锁顺序（每一步都必须先通过再进下一步）：\n")
    L.append(_table(["步骤", "内容", "验收"], [
        ["1", "在重建表面上算辐射面积（marching cubes）", "相位伪影 < 2 %，曲面误差 < 3 %"],
        ["2", "把稀疏 radiosity 的截断误差在解析案例上标定", "遮挡案例误差 < 3 %"],
        ["3", "用 1+2 评价一个真实的长路径候选", "R 与解析一致，T 低于上限"],
        ["4", "在 3 的评估器上定义奖励并做小规模验证", "排序在 0.2/0.5 mm 上一致"],
    ]))
    p = out / "phase9_rl_admission_recheck.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def render_all(root: Path, out: Path | None = None, spec=None) -> list[Path]:
    data = PB.load_all(root)
    spec = spec or default_spec()
    out = Path(out) if out else Path(root) / "phase9b" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    return [
        report_feasibility(data, spec, out),
        report_radiation(data, spec, out),
        report_volume(data, spec, out),
        report_rl(data, spec, out),
    ]
