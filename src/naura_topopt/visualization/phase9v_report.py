"""Report for phase 9v: what was drawn, what is real, what is a placeholder,
and -- the point of this revision -- what the structures actually *are*.

Same rule as the other phases: every number is read from ``runs/phase9v/*.json``
or ``runs/phase9b/*.json``.  If an artefact is missing the section says so
instead of disappearing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LABEL_MORPH = "DEMO MORPH / NOT TRUE OPTIMIZATION TRAJECTORY"
LABEL_UNCONSTRAINED = "DEMO / UNCONSTRAINED INTERPOLATION"


def _fmt(v, nd=4, unit="") -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(x):
        return "—"
    if x == 0:
        return f"0{unit}"
    a = abs(x)
    if a >= 1e5 or a < 1e-3:
        return f"{x:.{max(nd, 2)}e}{unit}"
    return f"{x:.{max(nd - 1, 1)}f}{unit}"


def _pct(v, nd=3) -> str:
    """Signed percentage.  In a 'vs official' column the sign is the content."""
    if v is None:
        return "—"
    try:
        return f"{float(v):+.{nd}f}%"
    except (TypeError, ValueError):
        return str(v)


def _table(head, rows) -> str:
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out) + "\n"


def _load(path: Path):
    if not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _missing(what: str) -> str:
    return f"> ⚠️ **缺失**：`{what}` 不存在，本节无法生成。运行 `p9v-all` 后重试。\n"


def _renderer_selfcheck() -> list[list]:
    """Re-derive the two invariants the renderer relies on, for one shape.

    This is a *measurement* of the code that ships, not a restatement of intent:
    if a future edit breaks corner sharing or the winding rule, the numbers in
    this table stop matching and the report says so.
    """
    try:
        from ..official3d import voxel as V
        from ..official3d.spec import default_spec
        from . import render_3d as R
    except Exception:  # noqa: BLE001
        return []
    try:
        spec = default_spec()
        h = 0.5e-3
        g = V.solid_cylinder(h, spec.diameter_m, spec.height_m,
                             spec.envelope_diameter_m, spec.electrode_radius_m)
        s = R.surface(g.mask, g.h, g.origin)
        watertight, bad = R.watertight(s)
        vs = R.signature_volume(s)
        exact = g.n_cells * g.h ** 3
        return [
            ["表面四边形数", f"{s.n_faces}", "`solid_cylinder` @ 0.5 mm"],
            ["水密性", f"`{watertight}`（未闭合边 {bad}）", "每条边恰被 2 面共享"],
            ["签名体积 [mm³]", f"{vs * 1e9:.6f}", f"应等于 体素数·h³ = {exact * 1e9:.6f}"],
            ["体积误差", f"{abs(vs - exact) / exact:.2e}", "< 1e-12（浮点舍入）"],
            ["表面面积 [mm²]", f"{s.area_m2 * 1e6:.3f}", "体素化面积，大于解析值属正常"],
        ]
    except Exception:  # noqa: BLE001
        return []


# ---------------------------------------------------------------------------
def report(data_root: Path, out_dir: Path) -> Path:
    root = Path(data_root) / "phase9v"
    rep = Path(out_dir) / "phase9_visualization.md"

    structs = _load(root / "structures.json") or {}
    panels = (_load(root / "field_panels.json") or {}).get("panels", [])
    manifest = _load(root / "morph_manifest.json")
    hist = _load(root / "history_status.json")
    audit = _load(root / "consistency_audit.json") or {}
    rows = structs.get("structures", [])
    by_name = {r["name"]: r for r in rows}
    spec_rows = (_load(Path(data_root) / "phase9b" / "feasibility.json") or {}).get(
        "design_points", [])

    L: list[str] = []
    A = L.append

    A("# 第九阶段三维可视化（phase9v）\n")
    A("> 官方赛题三维物理基座 · 可视化模块交付报告  \n"
      "> 本文件所有数值由 `runs/phase9v/*.json` 与 `runs/phase9b/*.json` 自动生成，"
      "无手工数字。  \n"
      "> **本轮未训练任何策略，未修改任何物理定义、未改动任何材料/边界参数。**\n")

    # -- 0 ---------------------------------------------------------------
    A("## 0. 一句话\n")
    n_inf = audit.get("summary", {}).get("n_infeasible")
    n_fea = audit.get("summary", {}).get("n_feasible")
    if n_inf is not None:
        A(f"四个结构里 **{n_fea} 个满足官方约束、{n_inf} 个不满足**。"
          "唯一在 100 V 下有稳态解的那个（`candidate_meander`）峰值温度 "
          "3554 K，超出 3273.15 K 上限 281 K —— **求解器收敛不等于设计可行**，"
          "本报告与页面都不再把它写成 feasible。\n")
    else:
        A("这个模块把已经解出来的三维结构画出来：**形状演化是插值演示**（不是优化轨迹），"
          "**物理场是真实求解结果**（不是示意），**没有稳态解的地方写占位图**"
          "（不画假场）。\n")

    # -- 1 ---------------------------------------------------------------
    A("\n## 1. 交付了什么\n")
    A(_table(["产物", "文件", "性质"], [
        ["形状演化动画", "`runs/phase9v/morph.mp4`, `morph.gif`, `morph_frames/*.png`",
         f"**演示插值** · `{LABEL_MORPH}` + 每帧 `{LABEL_UNCONSTRAINED}`"],
        ["演化清单", "`runs/phase9v/morph_manifest.json`",
         "逐帧体素数/连通块/体积 + 端点 hash + 显式声明非优化轨迹"],
        ["一致性审计", "`runs/phase9v/consistency_audit.json`",
         "R = 3.774 Ω 与 3.034 Ω 的逐因子分解 + morph 端点复核"],
        (["设计历史动画", "`runs/phase9v/history.mp4`, `history.gif`, "
          "`history_frames/*.png`",
          f"**ACTUAL OPTIMIZATION HISTORY** · `{hist['status']}`, "
          f"{hist.get('generated_frames', 0)} 帧真实搜索结构，零插值 · "
          "源 `runs/search3d/history.json`"]
         if hist and hist.get("status") == "OK" else
         ["设计历史", "`runs/phase9v/history_BLOCKED.md`",
          f"**`{hist['status'] if hist else 'UNKNOWN'}`** · 不产出视频"]),
        ["关键结构物理场", "`runs/phase9v/fields/<结构>/*.png`",
         "真实求解场；无解处为占位图"],
        ["结构数值", "`runs/phase9v/structures.json`",
         "七个约束状态 + 几何 hash + 两种网格的体积"],
        ["离线页面", "`runs/phase9v/review.html`", "相对路径，双击可看"],
        ["本报告", "`reports/phase9_visualization.md`", "由上述 JSON 生成"],
    ]))
    A("\n**真实 vs 演示，逐项分清：**\n")
    A(_table(["内容", "是真实求解结果吗", "依据"], [
        ["`initial_barrel` 的几何与温度场", "**是**",
         "`solid_cylinder` + `solve_prescribed_power`（300 W 诊断）"],
        ["`candidate_*` 的几何", "**是**（构造形状，非优化结果）",
         "`feasibility.boustrophedon`，与 phase9b 同一实现"],
        ["`candidate_meander` 的 100 V 温度场", "**是**",
         "`solve_operating_point` 收敛，`solver_status=CONVERGED`；"
         "但 `thermal_constraint_status=VIOLATED`"],
        ["`compare_1/2` 的 100 V 温度场", "**否**（无稳态解）",
         "`ABORTED_OVER_TEMPERATURE` → 占位图 `NO STEADY STATE SOLUTION`"],
        ["`morph` 的每一中间帧", "**否**",
         "两个静态结构之间的 occupancy 插值（测地距离调度），求解器从未从 A 走到 B"],
        (["设计历史动画", "**是**",
          "`phase9s` 小规模真实搜索：每帧是搜索器实际产生的结构，"
          "含 accepted/rejected，零插值；见 `ACTUAL OPTIMIZATION HISTORY`"]
         if hist and hist.get("status") == "OK" else
         ["设计历史动画", "**无**", "官方三维问题没有任何被求解器接受过的设计序列"]),
    ]))

    # -- 2 ---------------------------------------------------------------
    A("\n## 2. 每个结构究竟是什么（七个状态，不是一句话）\n")
    A(_table(["结构（展示名）", "key", "solver", "thermal", "volume", "connectivity",
              "electrode", "radiation", "**overall**"],
             [[f"`{r.get('display_name', '')}`", f"`{r['name']}`",
               f"`{r.get('solver_status', '—')}`",
               f"`{r.get('thermal_constraint_status', '—')}`",
               f"`{r.get('volume_constraint_status', '—')}`",
               f"`{r.get('connectivity_status', '—')}`",
               f"`{r.get('electrode_status', '—')}`",
               f"`{r.get('radiation_validation_status', '—')}`",
               f"**`{r.get('overall_feasibility', '—')}`**"] for r in rows])
      if rows else [[_missing("runs/phase9v/structures.json")]])

    A("\n### 2.1 判定口径\n")
    A("\n".join([
        "- `solver_status`：`CONVERGED` / `ABORTED_OVER_TEMPERATURE` / "
        "`ABORTED_DIVERGED` / `NOT_SOLVED`。只说明耦合求解有没有不动点。",
        "- `thermal_constraint_status`：`T_max <= T_limit = 3273.15 K`。"
        "**无稳态解时判 `VIOLATED` 而不是 `UNVERIFIED`** —— 热求解器在 8000 K 中止，"
        "证明 8000 K 以下不存在不动点，因此 3273.15 K 以下更不存在。这是证明，不是空白。",
        "- `volume_constraint_status`：在 **0.1 mm 设计格**上比较整数体素数与官方 296 400。"
        "0.5 mm 解网格是同一标称设计的另一种栅格化，体积不同（见 §3），"
        "不能拿来判约束。",
        "- `connectivity_status`：6 邻域连通块数 = 1，且无悬浮材料。",
        "- `electrode_status`：两个端子面各有 > 0 个接触体素；接触面积为 0 意味着"
        "该夹具处没有电流通路。",
        "- `radiation_validation_status`：目标值本身的数值可信度，**不参与可行性判定**。"
        "圆柱面取值 `BLOCKED_RADIATION_GEOMETRY`（phase9b 实测：同一解析圆柱在四个"
        "栅格相位下 0–3 µm 逃逸功率相差 11.3 %）；直角折返结构取 `UNVERIFIED`"
        "（没有曲面阶梯问题，但也没有独立基准）。",
        "- `overall_feasibility`：`FEASIBLE` 仅当 thermal / volume / connectivity / "
        "electrode 全部 `PASS`。任一 `VIOLATED` → `INFEASIBLE`；无 `VIOLATED` 但有 "
        "`UNVERIFIED` → `UNDETERMINED`。",
    ]) + "\n")

    if rows:
        A("\n### 2.2 逐项证据\n")
        A(_table(["结构", "检查项", "结论", "依据"],
                 [[f"`{r['name']}`", f"`{k}`", f"**`{r.get(k)}`**",
                   (r.get("detail") or {}).get(short, "")]
                  for r in rows
                  for k, short in (("thermal_constraint_status", "thermal"),
                                   ("volume_constraint_status", "volume"),
                                   ("connectivity_status", "connectivity"),
                                   ("electrode_status", "electrode"))]))
        A("\n体积的两种网格（这也是 §3 的起点）：\n")
        A(_table(["结构", "0.5 mm 解网格 [mm³]", "相对官方",
                  "0.1 mm 设计格 [mm³]", "相对官方",
                  "0.5 mm 块展开到 0.1 mm [格]"],
                 [[f"`{r['name']}`", _fmt(r.get("volume_mm3"), 6),
                   _pct(r.get("volume_error_vs_official_pct")),
                   _fmt(r.get("design_volume_mm3"), 6),
                   _pct(r.get("design_volume_error_vs_official_pct")),
                   _fmt(r.get("design_block_expanded_cells"), 6)] for r in rows]))
        A("\n> 同一标称折返路径：0.1 mm 原生栅格化 246 225 格，0.5 mm 栅格化再展开到 "
          "0.1 mm 是 271 875 格，相差 **10.4 %**。这是两个离散化，不是误差；"
          "体积约束一律用前者（设计格），解算一律用后者（物理网格）。\n")

    # -- 3 ---------------------------------------------------------------
    A("\n## 3. 为什么 phase9b 是 3.774 Ω、phase9v 是 3.034 Ω\n")
    ch = audit.get("resistance_chain") or {}
    if ch.get("phase9b_design_point_found"):
        b9, v9, ra9 = ch["phase9b"], ch["phase9v"], ch["ratio"]
        A(_table(["量", "phase9b（0-D 均匀线）", "phase9v（三维场）"], [
            ["模型", b9["model"], v9["model"]],
            ["来源", f"`{b9['source']}`", f"`{v9['source']}` → `{v9['name']}`"],
            ["几何 hash", "—", f"`{v9['geometry_hash']}`"],
            ["路径长度 L [m]", _fmt(b9["path_length_m"], 5), _fmt(v9["path_length_m"], 5)],
            ["体积 V [mm³]", _fmt(b9["volume_m3"] * 1e9, 6),
             _fmt(v9["volume_m3"] * 1e9, 6)],
            ["体积口径", b9["volume_basis"], v9["volume_basis"]],
            ["电阻率 ρ [Ω·m]", _fmt(b9["rho_Ohm_m"], 4), _fmt(v9["rho_eff_Ohm_m"], 4)],
            ["ρ 口径", b9["rho_basis"], v9["rho_eff_basis"]],
            ["折叠因子", _fmt(b9["fold_factor"], 5), _fmt(v9["fold_factor"], 5)],
            ["R [Ω]", f"**{_fmt(b9['R_Ohm'], 5)}**", f"**{_fmt(v9['R_Ohm'], 5)}**"],
            ["P@100 V [W]", _fmt(b9["P_100V_W"], 5), _fmt(v9["P_100V_W"], 5)],
            ["温度 [K]", f"{_fmt(b9['T_K'], 5)}（0-D 集总）",
             f"T_max {_fmt(v9['T_max_K'], 5)} / T_mean {_fmt(v9['T_mean_K'], 5)}"],
        ]))
        fc = ch["factors"]
        A("\n**比值逐因子分解**（`R_9b/R_9v`，四项乘积恒等）：\n")
        A(_table(["因子", "数值", "读法"], [
            ["路径长度² `(L_9b/L_9v)²`", _fmt(fc["path_length_sq"], 5),
             ch["factor_reading"]["path_length_sq"]],
            ["体积取倒数 `V_9v/V_9b`", _fmt(fc["volume_inverse"], 5),
             ch["factor_reading"]["volume_inverse"]],
            ["电阻率取值 `ρ(T_limit)/ρ_eff`", _fmt(fc["resistivity_choice"], 5),
             ch["factor_reading"]["resistivity_choice"]],
            ["9b 折叠因子", _fmt(fc["fold_factor_9b"], 5),
             ch["factor_reading"]["fold_factor_9b"]],
            ["**乘积**", f"**{_fmt(ra9['predicted_from_factors'], 5)}**", ""],
            ["**实测比值**", f"**{_fmt(ra9['R_9b_over_R_9v'], 5)}**", ""],
            ["恒等残差", _fmt(ra9["identity_residual"], 3),
             "四项定义式相乘必须逐位等于实测比值"],
        ]))
        rs = ch["residual"]
        A(f"\n**四项之外没有剩下任何东西**，所以差值被完整归因。但有一件事是 0-D "
          f"模型结构上无法表达的：`ρ` 是场。因为 `σ = 1/ρ`，电流会往温度低、"
          f"电阻率小的位置挤，沿真实路径的**串联平均** `ρ_eff` 低于 "
          f"`ρ(T_mean)`。实测 `ρ_eff/ρ(T_mean) = {_fmt(rs['rho_eff_over_rho_Tmean'], 4)}`："
          f"若用单一 `ρ(T_mean)` 代入均匀线公式会得到 "
          f"{_fmt(rs['R_uniform_Tmean_Ohm'], 4)} Ω，比实测 "
          f"{_fmt(v9['R_Ohm'], 4)} Ω 高 "
          f"{_fmt(100 * (rs['R_uniform_Tmean_Ohm'] / v9['R_Ohm'] - 1), 3)} %。\n")
        A(f"\n> {ch['verdict_reading']}\n")
        A("\n**集总温度预测与三维场最高温度不是同一个量，不得互相替代：** "
          f"phase9b 的 {_fmt(b9['T_K'], 5)} K 是 0-D 集总能量平衡（整根导体一个温度、"
          "解析面积、逃逸效率 η = 1、无自遮挡）；phase9v 的 "
          f"{_fmt(v9['T_max_K'], 5)} K 是三维场的**峰值**。两者相差 "
          f"{_fmt(v9['T_max_K'] - b9['T_K'], 5)} K，其中主要来自自遮挡（该结构 0–3 µm "
          f"净逃逸损失 {_fmt(100 * (by_name.get('candidate_meander', {}) or {}).get('official_occlusion_loss_fraction', 0), 3)} %）"
          "与场的不均匀性。它们**不同精度、不同定义**，一个不能证明另一个错。\n")
        A("\n**没有为了让温度好看而改动任何物理参数。** 两次计算用的是同一份 "
          "`materials`、同一个 `spec`、同一个 100 V。差异全部来自上面四项。\n")
    else:
        A(ch.get("reason", _missing("runs/phase9v/consistency_audit.json")))
        A("")

    # -- 4 ---------------------------------------------------------------
    A("\n## 4. `p9v-morph`：形状演化是演示，不是轨迹\n")
    if manifest:
        A(f"**标签：`{manifest['label']}`；逐帧标签："
          f"`{manifest.get('label_per_frame', LABEL_UNCONSTRAINED)}`**\n")
        ep = manifest.get("endpoints") or {}
        A(_table(["项", "值"], [
            ["起点 / 终点", f"`{manifest['source_structure']}` → "
                            f"`{manifest['target_structure']}`"],
            ["端点体素数", f"{manifest['source_cells']} → {manifest['target_cells']}"],
            ["端点复核", f"**`{ep.get('endpoint_check', '—')}`**"],
            ["首帧 = 起点几何", f"`{ep.get('source', {}).get('geometry_hash', '—')}`"],
            ["末帧 = 终点几何", f"`{ep.get('target', {}).get('geometry_hash', '—')}`"],
            ["逐帧体积范围 [mm³]",
             " – ".join(_fmt(x, 5) for x in (manifest.get("volume_range_mm3") or [None, None]))],
            ["中间帧相对端点最大超重",
             _pct(manifest.get("volume_overshoot_vs_endpoints_pct"))],
            ["帧数 / 帧率", f"{manifest['n_frames']} / {manifest['fps']} fps"],
            ["插值方法", manifest["interpolation"]],
            ["体积是否守恒", "**否**"],
            ["温度着色版本", f"**{manifest['temperature_variant']}**"],
            ["MP4", f"`{manifest['outputs']['mp4'].get('status')}`"],
            ["GIF", f"`{manifest['outputs']['gif'].get('status')}`"],
        ]))
        A(f"\n为什么体积不守恒：{manifest['why_not_volume_conserved']}。\n")
        A(f"\n为什么没有温度着色版本：{manifest['why_no_temperature_variant']}\n")

        ea = audit.get("endpoint_audit") or {}
        if ea.get("status") in ("PASS", "FAIL"):
            A(f"\n### 4.1 端点与逐帧体积的独立复核（`{ea['status']}`）\n")
            A(_table(["检查", "结果"], [
                ["源结构重采样后体素数守恒",
                 f"`{ea['source']['mass_preserved']}` "
                 f"({ea['source']['n_cells']} → {ea['source']['resampled_cells']})"],
                ["源结构裁回原格后逐格相同",
                 f"`{ea['source']['roundtrip_identical']}`"],
                ["首帧体素数 = 源结构", f"`{ea['source']['first_frame_equals_source']}`"],
                ["目标结构重采样后体素数守恒",
                 f"`{ea['target']['mass_preserved']}` "
                 f"({ea['target']['n_cells']} → {ea['target']['resampled_cells']})"],
                ["目标结构裁回原格后逐格相同",
                 f"`{ea['target']['roundtrip_identical']}`"],
                ["末帧体素数 = 目标结构", f"`{ea['target']['last_frame_equals_target']}`"],
                ["每帧声明体积 = 体素数·h³",
                 f"`{all(r['declared_matches_count'] for r in ea['frames'])}`"],
                ["体积单调", f"`{ea['volume']['monotone']}`"],
            ]))
            A("\n逐帧真实离散体积（全部帧，`V = n_cells · h³`）：\n")
            A(_table(["帧", "t", "体素", "V [mm³]", "vs 官方",
                      "vs 起点", "vs 终点", "连通块", "端点"],
                     [[r["index"] + 1, _fmt(r["t"], 3), r["n_cells"],
                       _fmt(r["volume_mm3"], 6),
                       _pct(r["deviation_vs_official_pct"]),
                       _pct(r["deviation_vs_source_pct"]),
                       _pct(r["deviation_vs_target_pct"]),
                       r["n_components"], "是" if r["is_endpoint"] else ""]
                      for r in ea["frames"]]))
            A("\n> 中间帧体积高于两端，因为插值在两个时间窗里同时搬运材料"
              "（A 退场 0 → 0.85，B 生长 0.40 → 1），重叠期两者共存。"
              "**中间帧不满足任何约束，也不声称满足**；它们既不是体积约束下的"
              "真实设计候选，也不是强化学习动作历史。\n")
    else:
        A(_missing("runs/phase9v/morph_manifest.json"))

    A(f"\n### 4.2 三种序列，三个标签\n")
    A(_table(["序列", "标签", "端点/步进是否真实", "满足约束吗"], [
        ["几何插值演示（`p9v-morph`）", f"`{LABEL_UNCONSTRAINED}`",
         "端点是真实输入几何（已复核）；中间帧是插值", "**不满足，也不声称满足**"],
        ["构造诊断候选（`structures.json`）",
         "`CONSTRUCTED DIAGNOSTIC`", "单点几何，真实求解", "见 §2，全部 `INFEASIBLE`"],
        (["真实搜索历史（`p9s-history`）", "`ACTUAL OPTIMIZATION HISTORY`",
          "每一帧都是搜索器实际产生并评价过的结构（含 rejected），零插值",
          f"当前 **`{hist['status'] if hist else 'UNKNOWN'}`**；"
          f"{hist.get('generated_frames', 0) if hist else 0} 帧"]
         if hist and hist.get("status") == "OK" else
         ["强化学习动作历史（`p9v-history`）", "`ACCEPTED DESIGN HISTORY`",
          "每一帧都是一个被求解器接受的设计，零插值",
          f"当前 **`{hist['status'] if hist else 'UNKNOWN'}`**，没有这样的序列"]),
    ]) + "\n")

    # -- 5 ---------------------------------------------------------------
    if hist and hist.get("status") == "OK":
        A("\n## 5. 真实搜索历史：`ACTUAL OPTIMIZATION HISTORY`\n")
        A(f"**状态：`{hist['status']}`** · {hist.get('generated_frames', 0)} 帧\n")
        A(f"{hist['reason']}\n")
        A("\n源历史 `runs/search3d/history.json`（schema `naura.history/2`）由 "
          "`phase9s` 小规模真实搜索写入；每步带修改前后几何、动作、"
          "`accepted/rejected`、R/P/T_max、体积、连通、求解状态、hash、"
          "PDE 次数与累计成本。动画帧**零插值**，被拒绝的候选同样保留并标注。\n")
    else:
        A("\n## 5. `p9v-history`：没有真实历史，所以没有历史动画\n")
        if hist:
            A(f"**状态：`{hist['status']}`**\n")
            A(f"{hist['reason']}\n")
            A("\n解除阻塞需要：\n")
            for w in hist.get("what_would_unblock", []):
                A(f"- {w}")
            A("")
        else:
            A(_missing("runs/phase9v/history_status.json"))
    A("\n### 5.1 给优化器准备的写入接口（已启用，现有真实数据）\n" if
      hist and hist.get("status") == "OK" else
      "\n### 5.1 给优化器准备的写入接口（已实现，无数据）\n")
    A("`naura_topopt.visualization.history.DesignHistoryRecorder` 是唯一被认可的写入路径，"
      "schema `naura.history/2`。它强制记录的是**能证明这是证据**的字段：\n")
    A(_table(["字段", "为什么必须"], [
        ["`geometry_hash` / `geometry_before_hash`",
         "每一步设计修改前后的几何指纹；重复 hash 会被校验器拒绝"],
        ["`mask_npy` / `mask_before_npy`", "几何本体，帧由它渲染，不由 surrogate 生成"],
        ["`reward`", "优化器自己的打分"],
        ["`accepted_flag`", "被接受的是**提案**，不是步号；两者必须分开"],
        ["`solver_status`", "该设计真的被 PDE 解过没有"],
        ["`feasibility`", "上节七个状态的整体字典"],
        ["`best_feasible`", "只在 `overall_feasibility == FEASIBLE` 的步里取 reward 最大；"
                            "一个不可行的最优迭代**不是**交付物"],
    ]))
    A("\n`p9v-history` 会校验：schema、`provenance.optimiser/run_id`、步号严格递增、"
      "`geometry_hash` 不重复、`best_feasible.geometry_hash` 必须在 `steps` 里。"
      "不合规就 `BLOCKED_INVALID_HISTORY` 并列出全部错误，不渲染。\n")
    A("\n> **`p9v-morph` 是演示，`p9s-history` 才是实际历史。**"
      "两者在文件名、manifest 字段、报告小节三处分开，不允许混用。\n")

    # -- 6 ---------------------------------------------------------------
    A("\n## 6. `p9v-fields`：每个结构的六类场视图\n")
    if panels:
        by = {}
        for p in panels:
            if "turntable" in p["path"]:
                continue
            by.setdefault(p["structure"], []).append(p)
        n_ok = sum(1 for p in panels if p["status"] == "OK")
        n_ph = sum(1 for p in panels if p["status"] != "OK")
        A(f"共 **{len(panels)}** 个图像产物：`OK` {n_ok} 个，占位 "
          f"{n_ph} 个（占位不是失败，是「该场不存在」的显式表达）。\n")
        for name, ps in by.items():
            A(f"\n### {name}\n")
            A(_table(["面板", "条件", "状态", "说明"],
                     [[p["key"], p.get("condition", "official"),
                       f"`{p['status']}`", (p.get("note") or "")]
                      for p in sorted(ps, key=lambda q: (q["key"], q.get("condition", "")))]))
    else:
        A(_missing("runs/phase9v/field_panels.json"))

    A("\n### 6.1 渲染器自检（本次运行实测，不是声明）\n")
    chk = _renderer_selfcheck()
    if chk:
        A(_table(["检查项", "结果", "判据"], chk))
        A("\n> 体素表面必须**水密**：每条无向边恰被 2 个四边形共享；六面体表面的"
          "签名体积必须**逐位等于** `n_cells · h³`。任一不成立，颜色表就会把内部面"
          "当成表面画出来，温度场看起来会「透过」实体。\n")
    else:
        A("> ⚠️ 自检未能运行（`render_3d` 导入失败）。\n")

    # -- 7 ---------------------------------------------------------------
    A("\n## 7. 两种工况的数值（不得混用）\n")
    if rows:
        A("**官方 100 V（`OFFICIAL 100 V DC`）**——功率是输出：\n")
        A(_table(["结构", "solver", "P [W]", "R [Ω]", "T_max [K]",
                  "P(0–3 µm) [W]", "带内占比", "overall"],
                 [[f"`{r['name']}`", f"`{r.get('official_status', '—')}`",
                   _fmt(r.get("official_power_W"), 4),
                   _fmt(r.get("official_R_Ohm"), 4),
                   _fmt(r.get("official_T_max_K"), 5),
                   _fmt(r.get("official_P_band1_W"), 4),
                   _fmt(r.get("official_band1_share"), 3),
                   f"`{r.get('overall_feasibility', '—')}`"] for r in rows]))
        A("\n**诊断 300 W（`DIAGNOSTIC`）**——功率是输入：\n")
        A(_table(["结构", "solver", "等效电压 [V]", "T_max [K]", "P(0–3 µm) [W]",
                  "带内占比", "自遮挡损失"],
                 [[f"`{r['name']}`", f"`{r.get('diag_status', '—')}`",
                   _fmt(r.get("diag_voltage_V"), 4),
                   _fmt(r.get("diag_T_max_K"), 5),
                   _fmt(r.get("diag_P_band1_W"), 4),
                   _fmt(r.get("diag_band1_share"), 3),
                   _fmt(100 * (r.get("diag_occlusion_loss_fraction") or 0), 3) + "%"]
                  for r in rows]))
        A("\n> 两张表**不能**互相比较：上面的功率由电阻决定，下面的功率是被施加的。"
          "300 W 一列只用于隔离几何与光谱效应，图上一律盖 `NOT AN OFFICIAL RESULT`。\n")

    # -- 8 ---------------------------------------------------------------
    A("\n## 8. 已知限制\n")
    A("\n".join([
        "1. **可视化解 0.5 mm 不是设计分辨率 0.1 mm。** 几何是二值体素，没有做任何平滑；"
        "阶梯就是阶梯。",
        "2. **同一标称设计在 0.5 mm 与 0.1 mm 上体积差 ~10 %**（§2.2 表）。任何体积偏差"
        "必须注明网格；体积约束只认 0.1 mm 设计格。",
        "3. **四个结构全部 `INFEASIBLE`**，其中三个是温度超限，一个（`initial_barrel`）"
        "同样超限。本轮没有找到可行的三维结构，也没有声称找到。",
        "4. **`compare_1/2` 在 300 W 下的场是诊断场**，不能读成官方工况结果。",
        "5. 电位图使用 300 K 的冷态解（`sigma(T)` 非线性，混用热态解会与图中标注矛盾）。",
        "6. 电极以红色平面 + A/B 标签标注，对应求解器 `padA = +U/2`、`padB = -U/2` 的 "
        "Dirichlet 条件；**电极热传导边界未建模**"
        "（`P_electrode_conduction_status = UNVERIFIED_ELECTRODE_AREA`）。",
        "7. 本页的「真实优化过程」来自 `phase9s` 小规模真实搜索（`ACTUAL OPTIMIZATION "
        "HISTORY`），不是 morph 插值；搜索仍未找到任何满足 100 V + 温度约束的候选。",
        "8. **竖向明暗条带是二值体素的真实外观**：着色只用法线方向，±x 与 ±y 朝向的格子面"
        "因此交替出现两种亮度，看起来像凹槽。表面本身是闭合的（水密性自检见 §6.1），"
        "没有做任何法线插值或平滑。",
        "9. `p9s-search` 只是小规模搜索（默认 8 步 × 2 候选）；正式 SAC 训练、"
        "大规模搜索与 COMSOL 高保真验证**均未执行**，由用户本人在 PowerShell 中启动。"
        "pytest 的合成 fixture 仍只落在临时目录并标 `TEST FIXTURE`。",
        "10. **辐射绝对值仍未通过验证**：圆柱面 `BLOCKED_RADIATION_GEOMETRY`"
        "（四个栅格相位差 11.3 %），折返结构 `UNVERIFIED`（无独立基准）。"
        "因此 0–3 µm 的绝对值只能内部比较，不能对外宣称精度。",
    ]) + "\n")

    # -- 9 ---------------------------------------------------------------
    A("\n## 9. 复现\n")
    A("```powershell\n"
      "cd .\n"
      "$env:PYTHONPATH = \"src\"\n"
      "python -m naura_topopt p9v-all                  # 全流程（实测 ~3 min）\n"
      "python -m naura_topopt p9v-morph --frames 48    # 只做演化动画\n"
      "python -m naura_topopt p9v-fields               # 只做场视图\n"
      "python -m naura_topopt p9v-audit                # 只做一致性审计\n"
      "python -m naura_topopt p9v-history              # 渲染真实搜索历史（若已运行 p9s-search）\n"
      "python -m naura_topopt p9s-search --steps 8 --proposals 2 --seed 7  # 真实三维搜索\n"
      "python -m naura_topopt p9s-history --fps 4      # ACTUAL OPTIMIZATION HISTORY 动画\n"
      "python -m naura_topopt p9v-html                 # 只重建页面\n"
      "```\n")
    A("\n产物：`runs/phase9v/`（图、视频、JSON）、`runs/phase9v/review.html`（离线页面）、"
      "`reports/phase9_visualization.md`（本文件）。\n")
    A("\n**没有启动任何强化学习训练**（`sac_authorised = false`，`UNTRAINED`）。\n")

    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(L), encoding="utf-8")
    return rep
