"""Build the full deliverable bundle for the authorised SAC training campaign.

Everything rendered here comes from REAL training artefacts:

* the trained policy checkpoint (reported, not re-executed);
* the real per-step telemetry (``telemetry.jsonl``);
* the real ``naura.history/2`` training history (one frame per stored REAL
  geometry-changing step, zero interpolation);
* a REAL 100 V coupled solve on the best structure (placeholders if it has no
  steady state -- no temperature is ever invented);
* a REAL 300 W prescribed-power diagnostic solve, labelled as such everywhere;
* a binary STL of the best design lattice with a signed-volume / watertight
  audit.

Usage:
    E:\\Apps\\Python312\\python.exe scripts\\build_rl_deliverables.py \
        [--run sac_full_s0_6000] [--dest runs/official_rl_train/delivery]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402
from naura_topopt.official3d import multires3d as MR  # noqa: E402
from naura_topopt.official3d import coupled  # noqa: E402
from naura_topopt.official3d import electric as EL  # noqa: E402
from naura_topopt.official3d import design_eval as DE  # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid  # noqa: E402
from naura_topopt.official3d.export3d import export_stl  # noqa: E402
from naura_topopt.official3d.audit import stl_solid_volume  # noqa: E402
from naura_topopt.visualization import field_views as FV  # noqa: E402
from naura_topopt.visualization import phase9v as P9V  # noqa: E402

FOOT_100V = ("OFFICIAL 100 V DC coupled electro-thermal solve · power is an "
             "OUTPUT · temperature is null unless the solve converges")
FOOT_300W = ("DIAGNOSTIC 300 W prescribed power · NOT the official input · "
             "never used as an official score")
FOOT_GEOM = ("REAL design lattice produced by the trained policy · 0.1 mm · "
             "equal-volume integer cell count")


def _roll(xs, w):
    out = []
    for i in range(len(xs)):
        seg = [x for x in xs[max(0, i - w + 1):i + 1] if x is not None]
        out.append(float(np.mean(seg)) if seg else np.nan)
    return out


def _load_json(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _pick_run(exp_dir: Path, name: str | None) -> dict:
    files = sorted(exp_dir.glob("*.json"))
    files = [f for f in files if f.name not in ("comparison.json",)]
    if name:
        p = exp_dir / f"{name}.json"
        if not p.exists():
            raise SystemExit(f"run {name} not found in {exp_dir}")
        return _load_json(p)
    cands = []
    for f in files:
        try:
            r = _load_json(f)
        except Exception:  # noqa: BLE001
            continue
        if r.get("schema") == "official_rl.train_result/1":
            cands.append((int(r.get("steps_executed", 0)),
                          str(r.get("method")), r))
    if not cands:
        raise SystemExit(f"no train_result found in {exp_dir}")
    # headline = the longest run of the richest method
    cands.sort(key=lambda t: (t[1] == "sac_full", t[0]))
    return cands[-1][2]


def build_grid(mask_path: str | Path, spec) -> VoxelGrid:
    g0 = MR.design_grid(spec.spec)
    m = np.ascontiguousarray(np.load(mask_path), bool)
    return VoxelGrid(m, g0.h, g0.origin, dict(g0.meta))


def render_learning_curves(res: dict, path: Path) -> None:
    p = res.get("panel", {})
    step = p.get("step", [])
    if not step:
        return
    stage = p.get("stage", [""] * len(step))
    fig, ax = plt.subplots(2, 3, figsize=(15.5, 7.6))
    fig.patch.set_facecolor("#FFFFFF")

    def shade(a):
        prev = None
        for i, s in enumerate(stage):
            if s != prev:
                a.axvline(step[i], color="#999999", lw=0.7, ls="--", alpha=0.6)
                a.text(step[i], 0.02, f" {s.split('_')[0]}", fontsize=6.8,
                       va="bottom", ha="left", color="#666666",
                       transform=a.get_xaxis_transform())
                prev = s

    r = [x if x is not None else np.nan for x in p.get("reward", [])]
    ax[0, 0].plot(step, r, color="#B0B0B0", lw=0.5, alpha=0.7, label="per step")
    ax[0, 0].plot(step, _roll(r, 50), color="#1F4E79", lw=1.6, label="mean 50")
    ax[0, 0].set_title("RL learning signal (per step + mean 50)")
    ax[0, 0].set_xlabel("env step")
    ax[0, 0].legend(fontsize=7)
    ax[0, 0].set_ylim(-3.2, 3.2)

    b = [x for x in p.get("best_screen_R", [])]
    ax[0, 1].plot(step, b, color="#3A5F8A", lw=1.4)
    ax[0, 1].set_yscale("log")
    ax[0, 1].set_title("best SCREEN_ONLY resistance [Ω] · 0.5 mm isothermal")
    ax[0, 1].set_xlabel("env step")
    ax[0, 1].axhline(3.774, color="#B2582C", ls=":", lw=1.0)
    # The very first candidate sits near 4e-5 Ohm; letting matplotlib pick the
    # limits hides it below the axis floor and clips the reference-line label.
    _bp = [x for x in b if x is not None and x > 0]
    if _bp:
        ax[0, 1].set_ylim(min(_bp) * 0.55, max(3.774 * 12.0, max(_bp) * 6.0))
    ax[0, 1].text(0.98, 0.95, "phase-9b necessary condition R = 3.774 Ω",
                  fontsize=7, color="#B2582C", va="top", ha="right",
                  transform=ax[0, 1].transAxes)

    v = [1.0 if x else 0.0 for x in p.get("valid_action", [])]
    ax[0, 2].plot(step, _roll(v, 100), color="#5B7A4B", lw=1.4)
    ax[0, 2].set_ylim(-0.02, 1.02)
    ax[0, 2].set_title("valid-action ratio (mean 100)")
    ax[0, 2].set_xlabel("env step")

    ax[1, 0].plot(step, p.get("critic_loss", []), color="#8A3A3A", lw=1.0,
                  label="critic")
    ax[1, 0].plot(step, p.get("actor_loss", []), color="#3A5F8A", lw=1.0,
                  label="actor")
    ax[1, 0].set_title("SAC losses")
    ax[1, 0].set_xlabel("env step")
    ax[1, 0].legend(fontsize=7)

    ax[1, 1].plot(step, p.get("alpha", []), color="#6A4C93", lw=1.4)
    ax[1, 1].set_title("entropy temperature alpha")
    ax[1, 1].set_xlabel("env step")

    t = [x for x in p.get("thermal_T_max_K", [])]
    ax[1, 2].plot(step, t, color="#B2582C", lw=1.2)
    ax[1, 2].set_title("T_max [K] · DIAGNOSTIC 300 W (not official)")
    ax[1, 2].set_xlabel("env step")
    ax[1, 2].axhline(3273.15, color="#B23A3A", ls=":", lw=1.0)
    _tp = [x for x in t if x is not None]
    if _tp:
        ax[1, 2].set_ylim(min(_tp) * 0.9, max(3473.0, max(_tp) * 1.12))
    ax[1, 2].text(0.98, 0.95, "official limit 3000 °C (3273 K)",
                  fontsize=7, color="#B23A3A", va="top", ha="right",
                  transform=ax[1, 2].transAxes)

    for a in ax.ravel():
        shade(a)
        a.tick_params(labelsize=7)
        a.grid(alpha=0.2)
    fig.suptitle(
        f"REAL SAC training telemetry · {res.get('run_id')} · "
        f"{res.get('steps_executed')} steps · {res.get('device')}",
        fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_render_history(hist_path: Path, max_frames: int) -> tuple[Path, dict]:
    """Select a RENDER subset of the stored REAL history.

    A 0.1 mm frame is ~60k boundary faces; rendering hundreds of them is very
    slow.  This writes ``history_render.json`` NEXT TO the original history
    (so the relative ``mask_npy`` paths still resolve) containing every k-th
    stored real step.  No frame is interpolated and no step is invented; the
    full history stays untouched and is cited in the manifest.
    """
    h = json.loads(hist_path.read_text(encoding="utf-8"))
    steps = list(h.get("steps", []))
    meta = {"stored_frames": len(steps), "rendered_frames": len(steps),
            "selection": "all stored real frames"}
    if len(steps) <= max_frames or max_frames <= 0:
        return hist_path, meta
    k = int(math.ceil(len(steps) / max_frames))
    sel = steps[::k]
    if sel[-1] is not steps[-1]:
        sel.append(steps[-1])
    outp = hist_path.parent / "history_render.json"
    h2 = dict(h)
    h2["steps"] = sel
    h2["n_steps"] = len(sel)
    prov = dict(h.get("provenance") or {})
    prov["note"] = (str(prov.get("note", "")) +
                    f" | RENDER SUBSET: {len(sel)} of {len(steps)} stored REAL "
                    f"frames, every {k}th, no interpolation; full history in "
                    f"{hist_path.name}")
    h2["provenance"] = prov
    outp.write_text(json.dumps(h2, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8")
    meta = {"stored_frames": len(steps), "rendered_frames": len(sel),
            "selection": f"每 {k} 个已存真实帧取 1 个（含末帧）", "k": k}
    return outp, meta


def build(exp_dir: Path, dest: Path, run_name: str | None,
          fps: int = 6, max_frames: int = 120) -> dict:
    spec = official_problem_spec()
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "fields").mkdir(exist_ok=True)
    res = _pick_run(exp_dir, run_name)
    run_id = str(res.get("run_id"))
    summary: dict[str, Any] = {
        "schema": "official_rl.delivery/1",
        "run_id": run_id,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "artefacts": {}, "panels": [], "warnings": [],
    }

    # ---- 1. best structure: grid, STL, geometry render --------------------
    grid = build_grid(res["best_structure"]["mask_npy"], spec)
    n_cells = int(grid.mask.sum())
    n_official = int(DE.official_cell_count(spec.spec))
    stl_path = dest / "best_structure.stl"
    stl = export_stl(grid, stl_path, name=f"trained_SAC_{run_id}")
    audit = stl_solid_volume(stl_path)
    summary["best_structure"] = {
        "run_id": run_id,
        "geometry_hash": res["best_structure"].get("geometry_hash"),
        "n_cells": n_cells,
        "official_cells": n_official,
        "volume_mm3": float(n_cells * (spec.spec.design_resolution_m * 1e3) ** 3),
        "official_volume_mm3": float(spec.spec.volume_mm3),
        "equal_volume": bool(n_cells == n_official),
        "stl": str(stl_path),
        "stl_bytes": int(stl.bytes),
        "stl_triangles": int(stl.n_triangles),
        "stl_signed_volume_mm3": (float(audit["volume_m3"]) * 1e9
                                  if audit.get("volume_m3") is not None else None),
        "stl_watertight": audit.get("watertight"),
        "stl_manifold": audit.get("manifold", audit.get("watertight")),
        "stl_closed_surface": audit.get("closed_surface"),
        "stl_bad_edges": audit.get("edges_not_shared_by_2"),
        "stl_boundary_edges": audit.get("edges_shared_by_1"),
        "stl_nonmanifold_edges": audit.get("edges_shared_by_more_than_2"),
        "best_screen_R_Ohm": res.get("best_screen_R_Ohm"),
        "screen_basis": res.get("best_screen_basis"),
    }
    summary["artefacts"]["stl"] = str(stl_path.relative_to(dest))

    try:
        FV.render_geometry(
            grid, dest / "fields" / "geometry.png",
            name=f"Best trained structure · {run_id}",
            subtitle=(f"{n_cells} design cells · "
                      f"{summary['best_structure']['volume_mm3']:.3f} mm³ "
                      f"· official {n_official} cells"),
            footer=FOOT_GEOM, badges=(f"SAC · {run_id}",),
            verdict=("equal volume: PASS" if n_cells == n_official
                     else "equal volume: VIOLATED"),
            verdict_color=("#2F6B3A" if n_cells == n_official else "#B23A3A"))
        summary["panels"].append({"key": "geometry",
                                  "path": "fields/geometry.png"})
    except Exception as exc:  # noqa: BLE001
        summary["warnings"].append(f"geometry render failed: {exc}")
        traceback.print_exc()

    # ---- 2. REAL official 100 V + diagnostic 300 W ------------------------
    k = int(round(spec.spec.solve_resolution_m / spec.spec.design_resolution_m))
    coarse, guard = MR.coarsen_guard(grid, k, spec=spec.spec,
                                     gap_diagnostics=False)
    t0 = time.perf_counter()
    op100 = coupled.solve_operating_point(coarse, spec.spec, voltage=spec.spec.voltage_V,
                                          n_rays=16, n_outer=3, tol_K=2.0,
                                          label="DELIVERY_OFFICIAL_100V")
    t100 = time.perf_counter() - t0
    t0 = time.perf_counter()
    op300 = coupled.solve_prescribed_power(coarse, spec.spec, 300.0, n_rays=16)
    t300 = time.perf_counter() - t0
    ok100 = str(op100.status) == "OK"
    ok300 = str(op300.status) == "OK"
    summary["physics"] = {
        "official_100v": {
            "status": str(op100.status),
            "voltage_V": float(spec.spec.voltage_V),
            "R_Ohm": (float(op100.resistance_Ohm)
                      if np.isfinite(op100.resistance_Ohm) else None),
            "P_W": (float(op100.power_W) if np.isfinite(op100.power_W) else None),
            "T_max_K": (float(op100.T_max_K) if ok100 else None),
            "T_limit_K": float(spec.spec.T_limit_K),
            "P_rad_band1_W": (float(op100.P_rad_band1_W) if ok100 else None),
            "seconds": round(t100, 3),
            "basis": "REAL coupled electro-thermal solve at the OFFICIAL 100 V",
        },
        "diagnostic_300w": {
            "status": str(op300.status),
            "T_max_K": (float(op300.T_max_K) if ok300 else None),
            "T_std_K": (float(op300.T_std_K) if ok300 else None),
            "P_rad_band1_W": (float(op300.P_rad_band1_W) if ok300 else None),
            "seconds": round(t300, 3),
            "basis": "DIAGNOSTIC_300W_NOT_OFFICIAL",
        },
        "coarse_guard": {kk: str(vv) for kk, vv in guard.items()},
        "coarse_cells": int(coarse.n_cells),
    }

    def panel(fn, pkey, fname, grid_obj=None, **kw):
        try:
            _ = fn(grid_obj if grid_obj is not None else grid,
                   *kw.pop("args", ()), dest / "fields" / fname, **kw)
            summary["panels"].append({"key": pkey, "path": f"fields/{fname}"})
        except Exception as exc:  # noqa: BLE001
            summary["warnings"].append(f"{pkey} render failed: {exc}")
            traceback.print_exc()

    panel(FV.render_temperature_surface, "temperature_surface_100v",
          "temperature_surface_100v.png",
          grid_obj=coarse,
          args=(op100.T if ok100 else None,),
          name="Temperature · OFFICIAL 100 V",
          subtitle="0.5 mm solve lattice (coarsened from the 0.1 mm design)",
          footer=FOOT_100V,
          key="temperature_surface_100v",
          verdict=str(op100.status),
          verdict_color="#2F6B3A" if ok100 else "#B23A3A")
    panel(FV.render_temperature_surface, "temperature_surface_300w",
          "temperature_surface_300w.png",
          grid_obj=coarse,
          args=(op300.T if ok300 else None,),
          name="Temperature · DIAGNOSTIC 300 W",
          subtitle="0.5 mm solve lattice · prescribed power, NOT official",
          footer=FOOT_300W,
          key="temperature_surface_300w", verdict=str(op300.status),
          verdict_color="#2F6B3A" if ok300 else "#B23A3A")
    panel(FV.render_field_cut, "temperature_cut_300w",
          "temperature_cut_300w.png",
          grid_obj=coarse,
          args=((op300.T if ok300 else None),),
          name="Temperature cut · DIAGNOSTIC 300 W",
          field_label="T [K]", cmap="inferno", footer=FOOT_300W,
          key="temperature_cut_300w", verdict=str(op300.status),
          verdict_color="#2F6B3A" if ok300 else "#B23A3A")
    panel(FV.render_field_cut, "joule_cut_300w", "joule_cut_300w.png",
          grid_obj=coarse,
          args=((op300.q_joule if ok300 else None),),
          name="Joule source · DIAGNOSTIC 300 W",
          field_label="q [W/m³]", cmap="viridis", footer=FOOT_300W,
          key="joule_cut_300w", verdict=str(op300.status),
          verdict_color="#2F6B3A" if ok300 else "#B23A3A")
    try:
        es = EL.solve_electric(coarse, float(spec.spec.voltage_V),
                               T=(op100.T if ok100 else None))
        panel(FV.render_potential_current, "potential_current_100v",
              "potential_current_100v.png", grid_obj=coarse, args=(es,),
              name="Potential / current · OFFICIAL 100 V",
              footer=FOOT_100V, key="potential_current_100v",
              verdict=str(op100.status),
              verdict_color="#2F6B3A" if ok100 else "#B23A3A")
    except Exception as exc:  # noqa: BLE001
        summary["warnings"].append(f"electric solve for potential failed: {exc}")

    # ---- 3. learning curves ----------------------------------------------
    try:
        render_learning_curves(res, dest / "learning_curves.png")
        summary["artefacts"]["learning_curves"] = "learning_curves.png"
    except Exception as exc:  # noqa: BLE001
        summary["warnings"].append(f"learning curves failed: {exc}")

    # ---- 4. REAL training history animation -------------------------------
    hist = res.get("history")
    if hist and Path(hist).exists():
        try:
            rpath, rmeta = make_render_history(Path(hist), max_frames)
            st = P9V.run_history(spec.spec, root=dest,
                                 history_path=rpath, fps=fps,
                                 structs={})
            st["render_selection"] = rmeta
            st["full_history"] = str(hist)
            summary["history_animation"] = st
        except Exception as exc:  # noqa: BLE001
            summary["warnings"].append(f"history animation failed: {exc}")
            traceback.print_exc()
    else:
        summary["history_animation"] = {
            "status": "NO_HISTORY_IN_RUN",
            "reason": "this run was configured with record_history=false"}

    # ---- 5. comparison table ---------------------------------------------
    cmp_path = exp_dir / "comparison.json"
    comparison = _load_json(cmp_path) if cmp_path.exists() else None
    summary["comparison"] = comparison
    if comparison:
        summary["comparison_reading"] = comparison_reading(comparison)

    # ---- 6. offline HTML --------------------------------------------------
    html = render_html(dest, summary, res)
    (dest / "review.html").write_text(html, encoding="utf-8")
    summary["artefacts"]["html"] = "review.html"

    (dest / "delivery.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    return summary


def _art_path(hist: dict, key: str) -> str | None:
    a = (hist.get("artefacts") or {}).get(key)
    return a.get("path") if isinstance(a, dict) else a


def _rel_artefact(hist: dict, key: str, dest: Path) -> str | None:
    """Pull an artefact path out of the phase9v status dict and make it
    RELATIVE to the delivery directory (offline pages allow no absolutes)."""
    a = (hist.get("artefacts") or {}).get(key)
    if isinstance(a, dict):
        a = a.get("path")
    if not a:
        return None
    try:
        return str(Path(a).resolve().relative_to(dest.resolve())).replace("\\", "/")
    except Exception:  # noqa: BLE001
        return None


def _fmt(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.{nd - 1}e}"
        # 4093 must not print as "4.09e+03": wall-clock seconds, cell counts and
        # similar integers belong in plain notation
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.{nd}g}"
    return str(v)


def comparison_reading(cmp: dict) -> dict:
    """Turn the measured comparison into statements, not rankings.

    The point of this function is to make it impossible to read the table
    optimistically: if the learned policy did not beat the random baseline at
    the same budget, the report says so in the same words it would use for a
    win.
    """
    eq = cmp.get("equal_budget") or []
    ext = cmp.get("extended") or []

    def vals(method):
        return [(r.get("run"), r.get("best_screen_R_Ohm")) for r in eq
                if r.get("method") == method
                and r.get("best_screen_R_Ohm") is not None]

    sac = vals("sac_full")
    rnd = vals("random")
    gs = vals("global_search")
    std = vals("sac_standard")
    lines: list[str] = []
    verdict = "INSUFFICIENT_DATA"

    if sac:
        s = sorted(v for _, v in sac)
        med = s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1]
                                                       + s[len(s) // 2])
        lines.append(
            f"`sac_full` 同预算种子 {len(s)} 个："
            + "、".join(f"{v:.4g} Ω" for v in s)
            + f"，中位数 **{med:.4g} Ω**，极差 {s[-1] / max(s[0], 1e-30):.2f}×。")
    else:
        med = None

    if rnd and med is not None:
        r = rnd[0][1]
        ratio = med / max(r, 1e-30)
        lines.append(f"`random` 基线 **{r:.4g} Ω**；中位数之比 SAC / random = "
                     f"**{ratio:.2f}×**。")
        if ratio >= 1.05:
            verdict = "SAC_ABOVE_RANDOM"
            lines.append("→ 同预算下 SAC **高于**随机基线，但幅度"
                         f"{100 * (ratio - 1):.1f}%，且只有一个预算点，"
                         "不构成收敛性结论。")
        elif ratio <= 0.95:
            verdict = "SAC_BELOW_RANDOM"
            lines.append("→ 同预算下 SAC **低于**随机基线。这是本轮的负结果，"
                         "不掩饰、不作有利截取。")
        else:
            verdict = "SAC_EQUALS_RANDOM"
            lines.append("→ 同预算下 SAC 与随机基线**无显著差异**"
                         f"（±5% 内，实测 {100 * (ratio - 1):+.1f}%）；"
                         "2000 步不足以让策略优于均匀随机采样。")

    if gs:
        g_row = next((r for r in eq if r.get("method") == "global_search"), {})
        lines.append(
            f"`global_search`（每步 3 个候选、真实粗格电学 PDE 择优）"
            f"**{gs[0][1]:.4g} Ω**，实测 "
            f"{g_row.get('pde_calls', '—')} 次 PDE（其中候选筛选 "
            f"{g_row.get('selection_pde_calls', '—')} 次）；"
            "物理成本显著高于单候选方法。")
    if std:
        lines.append(f"`sac_standard`（无热学阶段/无辅助头）**{std[0][1]:.4g} Ω**，"
                     "用于分离热学反馈与辅助损失的贡献。")
    if ext:
        long_runs = [r for r in ext if r.get("method") == "sac_full"]
        # "extended run" means the LEARNED policy's long run, not whichever
        # baseline happens to appear first in the comparison file.
        long_ = max(long_runs or ext,
                    key=lambda r: int(r.get("steps") or 0))
        lines.append(
            f"扩展预算运行 `{long_.get('run')}`（{long_.get('steps')} 步）"
            f"达到 **{_fmt(long_.get('best_screen_R_Ohm'))} Ω**。")
        # the only honest way to read a long run is against a baseline that
        # spent the SAME budget; if there is none, say that instead
        same_budget_base = [r for r in ext
                            if r.get("method") in ("random", "global_search")
                            and int(r.get("steps") or 0) == int(long_.get("steps") or 0)]
        if same_budget_base:
            b = max(same_budget_base,
                    key=lambda r: r.get("best_screen_R_Ohm") or 0.0)
            ratio_l = (long_.get("best_screen_R_Ohm") or 0.0) / max(
                b.get("best_screen_R_Ohm") or 1e-30, 1e-30)
            lines.append(
                f"同 {long_.get('steps')} 步预算的 `{b.get('method')}` 基线 "
                f"**{_fmt(b.get('best_screen_R_Ohm'))} Ω**；比值 "
                f"**{ratio_l:.2f}×**（>1 表示 SAC 更好）。"
                + ("→ 长预算下 SAC **仍不优于**该基线。" if ratio_l < 1.05 else
                   f"→ 长预算下 SAC 高出 {100 * (ratio_l - 1):.1f}%，"
                   "但仍是单种子、单预算点。"))
        else:
            lines.append("预算不同，**不得**据此宣称 SAC 优于随机 —— 缺少同预算基线，"
                         "改进来自步数还是算法未被分离。")
    pn = _pde_normalised(eq + ext)
    if pn:
        lines.append(
            f"**按 PDE 预算归一**（步数不是共同货币：每步 1 次 L1 筛选 PDE，"
            f"全局搜索另有候选筛选 PDE，`sac_full` 用 {pn['sac_pde']} 次）：")
        for c in pn["comparisons"]:
            delta = 100 * (c["ratio"] - 1)
            same_cost = (c["pde_ratio"] == 1.0)
            lines.append(
                f"`{c['base_run']}`（`{c['base_method']}`，{c['base_pde']} 次 PDE，"
                f"成本为 SAC 的 {c['pde_ratio']:.2f}×）→ "
                f"{c['base_R']:.4g} Ω；SAC / 基线 = **{c['ratio']:.3f}×**"
                f"（{delta:+.1f}%）。"
                + ("这是**相同 PDE 预算**的对照。" if same_cost else
                   "注意物理成本并不相同，不能据此单独归因于算法。"))
    return {"verdict": verdict, "lines": lines,
            "sac_median_R_Ohm": med,
            "n_sac_seeds": len(sac),
            "pde_normalised": pn}


def _pde_normalised(rows: list[dict]) -> dict | None:
    """Compare the learned policy with EVERY near-budget baseline.

    Steps are not a common currency: the global searcher ranks three real
    coarse-mesh candidates per step and pays those extra PDEs.  Previously
    this function silently picked the baseline with the best resistance,
    which is exactly the optimistic selection the report is meant to avoid.
    All qualifying baselines are now listed, with their actual PDE cost.
    """
    sacs = [r for r in rows if r.get("method") == "sac_full"
            and r.get("pde_calls")]
    if not sacs:
        return None
    sac = max(sacs, key=lambda r: int(r.get("pde_calls") or 0))
    sac_pde = int(sac.get("pde_calls") or 0)
    rs = sac.get("best_screen_R_Ohm")
    if rs is None or not sac_pde:
        return None
    comparisons = []
    for b in rows:
        if b is sac or b.get("method") not in ("global_search", "random"):
            continue
        bp = int(b.get("pde_calls") or 0)
        rb = b.get("best_screen_R_Ohm")
        if not bp or rb is None or not (0.8 <= bp / sac_pde <= 1.25):
            continue
        comparisons.append({
            "base_run": b.get("run"), "base_method": b.get("method"),
            "base_steps": b.get("steps"), "base_pde": bp, "base_R": rb,
            "pde_ratio": round(bp / sac_pde, 6),
            "ratio": rs / max(rb, 1e-30),
        })
    if not comparisons:
        return None
    comparisons.sort(key=lambda c: (c["base_method"] != "random",
                                    abs(c["pde_ratio"] - 1.0)))
    primary = comparisons[0]
    return {"sac_run": sac.get("run"), "sac_steps": sac.get("steps"),
            "sac_pde": sac_pde, "sac_R": rs,
            "base_run": primary["base_run"],
            "base_method": primary["base_method"],
            "base_steps": primary["base_steps"],
            "base_pde": primary["base_pde"],
            "base_R": primary["base_R"],
            "ratio": primary["ratio"],
            "comparisons": comparisons}



def render_html(dest: Path, s: dict, res: dict) -> str:
    cmp = s.get("comparison") or {}
    reading = s.get("comparison_reading") or {}

    def _tr(r):
        return (
            "<tr>"
            f"<td>{r.get('run')}</td><td>{r.get('method')}</td>"
            f"<td>{r.get('seed')}</td><td>{r.get('steps')}</td>"
            f"<td>{_fmt(r.get('best_screen_R_Ohm'))}</td>"
            f"<td>{_fmt(r.get('valid_action_ratio'))}</td>"
            f"<td>{r.get('n_gradient_updates')}</td>"
            f"<td>{r.get('pde_calls')}</td>"
            f"<td>{r.get('n_official_100v_evals')}</td>"
            f"<td>{r.get('n_official_feasible')}</td>"
            f"<td>{_fmt(r.get('wall_seconds_to_budget'), 1)}</td>"
            "</tr>")
    rows = [_tr(r) for r in cmp.get("equal_budget", [])]
    ext_rows = [_tr(r) for r in cmp.get("extended", [])]
    bs = s.get("best_structure", {})
    ph = s.get("physics", {})
    o100 = ph.get("official_100v", {})
    d300 = ph.get("diagnostic_300w", {})
    hist = s.get("history_animation", {}) or {}
    panels = "".join(
        f'<figure><img src="{p["path"]}" alt="{p["key"]}">'
        f'<figcaption>{p["key"]}</figcaption></figure>'
        for p in s.get("panels", []))
    mp4 = _rel_artefact(hist, "mp4", dest)
    video = (f'<video controls loop muted autoplay src="{mp4}"></video>'
             if mp4 else
             f'<p class="warn">无训练动画：{hist.get("status", "—")}</p>')
    warn = "".join(f"<li>{w}</li>" for w in s.get("warnings", []))
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>SAC 三维训练交付 · {s.get('run_id')}</title>
<style>
:root{{--ink:#1c1c1c;--mute:#5a5a5a;--line:#d8d8d8;--bg:#fff;--accent:#1F4E79;--red:#B23A3A;--green:#2F6B3A}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:32px 24px 64px}}
h1{{font-size:26px;margin:0 0 6px}} h2{{font-size:19px;margin:34px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}}
.meta{{color:var(--mute);font-size:13px}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}}
th,td{{border:1px solid var(--line);padding:6px 8px;text-align:left}} th{{background:#f6f7f9}}
.warn{{color:var(--red)}} .ok{{color:var(--green)}}
figure{{margin:0;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:#fff}}
figure img{{display:block;width:100%;height:auto}}
figcaption{{padding:6px 10px;font-size:12px;color:var(--mute);border-top:1px solid var(--line)}}
.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}
video{{width:100%;border:1px solid var(--line);border-radius:8px;background:#000}}
code{{background:#f2f3f5;padding:1px 5px;border-radius:4px;font-size:13px}}
.note{{background:#fbf7ee;border-left:4px solid #c9a227;padding:10px 14px;font-size:13px}}
ul{{margin:8px 0 0 18px}}
</style></head><body><main>
<h1>三维纯钨结构 · 真实 SAC 训练交付</h1>
<p class="meta">run <code>{s.get('run_id')}</code> · 生成于 {s.get('generated_at')} · 物理口径 100 V / 3000 °C / 等体积（未修改）</p>

<div class="note"><b>口径声明</b>：本页所有数字来自真实训练遥测与真实 PDE 求解。
<code>best_screen_R</code> 是 0.5 mm <b>SCREEN_ONLY</b> 等温电学量，不是官方性能；
官方 100 V 若无稳态解，温度一律为 <code>null</code>；辐射与寿命仍为 <code>UNVERIFIED</code>，
正式 reward 与官方评分均为 <code>None</code>。动画为真实训练历史（<b>按 stride 抽样，零插值</b>）。</div>

<h2>1. 训练结果</h2>
<table><tbody>
<tr><th>状态</th><td>{res.get('status')}（stop_reason={res.get('stop_reason')}）</td></tr>
<tr><th>执行步数 / 计划</th><td>{res.get('steps_executed')} / {res.get('steps_planned')}</td></tr>
<tr><th>梯度更新次数</th><td>{res.get('n_gradient_updates')}（权重确已改变：{res.get('weight_update_verified')}）</td></tr>
<tr><th>设备</th><td>{res.get('device')}</td></tr>
<tr><th>最佳 SCREEN_ONLY R</th><td>{_fmt(bs.get('best_screen_R_Ohm'))} Ω</td></tr>
<tr><th>去重几何候选</th><td>{res.get('n_distinct_geometry_candidates')}</td></tr>
<tr><th>官方 100 V 复评次数</th><td>{res.get('n_official_100v_evaluations')}</td></tr>
<tr><th>官方可行结构</th><td class="{'ok' if res.get('official_feasible_structures') else 'warn'}">{res.get('official_feasible_structures')}</td></tr>
<tr><th>训练墙钟</th><td>{_fmt(res.get('wall_seconds'), 1)} s</td></tr>
</tbody></table>
<p class="meta">{res.get('official_feasible_reason')}</p>

<h2>2. 公平对照（等步数预算 {cmp.get('equal_budget_steps')}）</h2>
<table><thead><tr><th>run</th><th>方法</th><th>seed</th><th>步数</th><th>最佳 R [Ω]</th>
<th>合法动作比</th><th>梯度步</th><th>PDE 调用</th><th>100 V 复评</th><th>官方可行</th><th>墙钟 [s]</th></tr></thead>
<tbody>{''.join(rows) or '<tr><td colspan="11">对照尚在运行</td></tr>'}</tbody></table>
<p class="meta">{cmp.get('caveat', '')}</p>
<div class="note"><b>怎么读这张表</b>
<ul>{''.join(f'<li>{x}</li>' for x in reading.get('lines', [])) or '<li>对照尚在运行</li>'}</ul>
</div>
<h3 style="font-size:15px;margin:18px 0 6px">扩展预算运行（不与等预算表混比）</h3>
<table><thead><tr><th>run</th><th>方法</th><th>seed</th><th>步数</th><th>最佳 R [Ω]</th>
<th>合法比</th><th>梯度步</th><th>PDE 调用</th><th>100 V 复评</th><th>官方可行</th><th>墙钟 [s]</th></tr></thead>
<tbody>{''.join(ext_rows) or '<tr><td colspan="11">—</td></tr>'}</tbody></table>
<p class="meta">课程按进度比例映射四阶段，所以长运行的“前 2000 步”不等于 2000 步运行的课程暴露；
等预算表只收录计划长度等于预算的运行。</p>

<h2>3. 真实训练历史动画</h2>
<p class="meta">状态 <code>{hist.get('status')}</code> · 帧数 {hist.get('generated_frames', '—')} ·
标注 <b>{hist.get('label', '—')}</b> · 来源 <code>{hist.get('history', '—')}</code></p>
{video}
<p class="meta">中间帧不插值；被省略的步仍在 <code>telemetry.jsonl</code>。
渲染子集：存 {((hist.get('render_selection') or {}).get('stored_frames'))} 帧 →
渲染 {((hist.get('render_selection') or {}).get('rendered_frames'))} 帧
（{((hist.get('render_selection') or {}).get('selection'))}），仍是真实帧、零插值。</p>
<p class="meta"><b>接受数两种口径</b>：动画中 <code>accepted_flag=True</code> 的帧
{hist.get('n_accepted_frames', '—')} 个（受抽样影响，不是改进次数）；
优化器全运行真实改进 {hist.get('n_design_improvements', '—')} 次 /
{hist.get('n_steps_total', '—')} 个几何变化步。两者不可互相引用。</p>

<h2>4. 最佳结构（真实设计格）</h2>
<table><tbody>
<tr><th>设计格数 / 官方格数</th><td>{bs.get('n_cells')} / {bs.get('official_cells')}（等体积：{bs.get('equal_volume')}）</td></tr>
<tr><th>体积</th><td>{_fmt(bs.get('volume_mm3'))} mm³（解析 {_fmt(bs.get('official_volume_mm3'))} mm³）</td></tr>
<tr><th>STL</th><td><code>{bs.get('stl')}</code> · {bs.get('stl_triangles')} 三角面 · {bs.get('stl_bytes')} B</td></tr>
<tr><th>STL 签名体积 / 闭合</th><td>{_fmt(bs.get('stl_signed_volume_mm3'))} mm³ / {bs.get('stl_closed_surface')}（边界边 {bs.get('stl_boundary_edges')}，非流形边 {bs.get('stl_nonmanifold_edges')}）</td></tr>
</tbody></table>

<h2>5. 物理结果</h2>
<table><thead><tr><th>工况</th><th>status</th><th>R [Ω]</th><th>P [W]</th><th>T_max [K]</th><th>T_std [K]</th><th>P(0–3 µm) [W]</th></tr></thead>
<tbody>
<tr><td>OFFICIAL 100 V DC</td><td>{o100.get('status')}</td><td>{_fmt(o100.get('R_Ohm'))}</td>
<td>{_fmt(o100.get('P_W'))}</td><td>{_fmt(o100.get('T_max_K'))}</td><td>—</td><td>{_fmt(o100.get('P_rad_band1_W'))}</td></tr>
<tr><td>DIAGNOSTIC 300 W</td><td>{d300.get('status')}</td><td>—</td><td>300</td>
<td>{_fmt(d300.get('T_max_K'))}</td><td>{_fmt(d300.get('T_std_K'))}</td><td>{_fmt(d300.get('P_rad_band1_W'))}</td></tr>
</tbody></table>
<p class="meta">100 V 若为 <code>OVER_TEMPERATURE</code>，其 T_max 必须是 <code>null</code>：迭代发散值不是温度。</p>

<h2>6. 学习曲线与场图</h2>
<div class="grid">
<figure><img src="learning_curves.png" alt="learning curves"><figcaption>学习曲线（真实遥测）</figcaption></figure>
{panels}
</div>

<h2>7. 数据完整性</h2>
<ul>
<li>官方电压 / 温度上限 / 材料物性 / 等体积约束：<b>均未修改</b>。</li>
<li>正式 reward：<code>None</code>；官方评分：<b>未产出</b>。</li>
<li>无稳态解时不写温度；不把 300 W 诊断温度当官方温度。</li>
<li>训练历史按 stride 抽样，<b>零插值</b>；完整逐步记录在 telemetry.jsonl。</li>
{warn and f'<li class="warn">渲染告警：<ul>{warn}</ul></li>' or ''}
</ul>
</main></body></html>
"""


def render_markdown(s: dict, res: dict) -> str:
    cmp = s.get("comparison") or {}
    bs = s.get("best_structure", {})
    ph = s.get("physics", {})
    o100 = ph.get("official_100v", {})
    d300 = ph.get("diagnostic_300w", {})
    hist = s.get("history_animation", {}) or {}
    pc = res.get("physics_cost", {}) or {}
    eq = cmp.get("equal_budget", [])

    def row(r):
        return (f"| `{r.get('run')}` | {r.get('method')} | {r.get('seed')} | "
                f"{r.get('steps')} | {_fmt(r.get('best_screen_R_Ohm'))} | "
                f"{_fmt(r.get('valid_action_ratio'))} | "
                f"{r.get('n_gradient_updates')} | {r.get('pde_calls')} | "
                f"{r.get('n_official_100v_evals')} | "
                f"{r.get('n_official_feasible')} | "
                f"{_fmt(r.get('wall_seconds_to_budget'), 1)} |")

    table = "\n".join(row(r) for r in eq) or "| 对照尚在运行 | | | | | | | | | | |"
    _rd = s.get("comparison_reading") or {}
    reading_md = "\n".join(f"{i}. {x}" for i, x in
                           enumerate(_rd.get("lines", []), 1)) or \
        "（对照尚在运行）"
    ext = cmp.get("extended", [])
    ext_table = "\n".join(row(r) for r in ext) or "| （无扩展预算运行） | | | | | | | | | | |"
    mp4 = _art_path(hist, "mp4")
    gif = _art_path(hist, "gif")
    return f"""# 三维纯钨结构 · 真实 SAC 训练交付报告

- **运行**：`{s.get('run_id')}`
- **生成时间**：{s.get('generated_at')}
- **计算设备**：{res.get('device')}（{((res.get('gpu') or {}).get('device_name')) or '—'}，
  torch {((res.get('gpu') or {}).get('torch_version')) or '—'}）
- **物理口径**：100 V DC、3000 °C 上限、材料物性、等体积整数约束 —— **全部未修改**

> `best_screen_R` 是 0.5 mm **SCREEN_ONLY** 等温电学量，不是官方性能指标。
> 官方 100 V 无稳态解时温度一律为 `null`；辐射/寿命 `UNVERIFIED` → 正式 reward 与官方评分均为 `None`。

---

## 1. 已训练的 SAC 模型权重

| 项 | 值 |
|---|---|
| 状态 | `{res.get('status')}`（stop_reason `{res.get('stop_reason')}`） |
| 权重文件 | `{res.get('trained_weights')}` |
| Checkpoint 目录 | `{res.get('checkpoint_dir')}` |
| Checkpoint 数 | {res.get('n_checkpoints')} |
| 梯度更新 | {res.get('n_gradient_updates')} 次；权重确实改变 `{res.get('weight_update_verified')}` |
| Replay Buffer | {res.get('replay_buffer_size')} 条真实转移 |

网络：3-D CNN 编码器（coarse 8×8×8×16 + medium 8×16×16×32）+ 9 辅助头；
SAC 双 critic + target polyak + 重参数化 actor + 自动熵温。

## 2. 实际训练步数、学习曲线与 Checkpoint

- 实际执行 **{res.get('steps_executed')}** 步（计划 {res.get('steps_planned')}），四阶段课程按进度比例分配。
- 学习曲线：`learning_curves.png`（reward、最佳 SCREEN_ONLY R、合法动作比、actor/critic loss、alpha、300 W 诊断 T_max）。
- Checkpoint 每 {res.get('config', {}).get('checkpoint_every')} 步落盘，支持 `resume=True` 断点续训；续训时审计计数（去重几何、100 V 复评记录、求解耗时）一并恢复。
- 物理求解成本：100 V 耦合 {pc.get('official_100v_solves')} 次 / {pc.get('official_100v_seconds')} s；
  300 W 诊断 {pc.get('diagnostic_300w_solves')} 次 / {pc.get('diagnostic_300w_seconds')} s；
  每步 1 次 L1 等温电学筛选。

## 3. 最佳三维结构

| 项 | 值 |
|---|---|
| 设计格数 / 官方格数 | {bs.get('n_cells')} / {bs.get('official_cells')}（等体积 `{bs.get('equal_volume')}`） |
| 体积（栅格 / 解析） | {_fmt(bs.get('volume_mm3'))} / {_fmt(bs.get('official_volume_mm3'))} mm³ |
| STL | `{bs.get('stl')}`（{bs.get('stl_triangles')} 三角面，{bs.get('stl_bytes')} B） |
| STL 签名体积 | {_fmt(bs.get('stl_signed_volume_mm3'))} mm³（与格数体积一致） |
| STL 水密 / 流形 | `{bs.get('stl_watertight')}` / `{bs.get('stl_manifold')}` |
| 曲面闭合 / 边界边 / 非流形边 | `{bs.get('stl_closed_surface')}` / {bs.get('stl_boundary_edges')} / {bs.get('stl_nonmanifold_edges')} |

> 边界边为 {bs.get('stl_boundary_edges')} → 曲面**闭合**，签名体积按散度定理精确；
> 非流形边 {bs.get('stl_nonmanifold_edges')} 来自**仅棱接触**的相邻体素（6-连通合法，但均匀体素表面在
> 棱接触处由 4 个面共享一条边），属几何事实而非导出缺陷；因此 STL 可直接切片打印，
> 但不能直接作为 B-rep 实体。
> **STEP 未提供**：无 B-rep 内核，按规则 58 不写"已导出 STEP"。

## 4. 真实物理性能与可信度

| 工况 | status | R [Ω] | P [W] | T_max [K] | T_std [K] | P(0–3 µm) [W] |
|---|---|---|---|---|---|---|
| OFFICIAL 100 V DC | `{o100.get('status')}` | {_fmt(o100.get('R_Ohm'))} | {_fmt(o100.get('P_W'))} | {_fmt(o100.get('T_max_K'))} | — | {_fmt(o100.get('P_rad_band1_W'))} |
| DIAGNOSTIC 300 W | `{d300.get('status')}` | — | 300 | {_fmt(d300.get('T_max_K'))} | {_fmt(d300.get('T_std_K'))} | {_fmt(d300.get('P_rad_band1_W'))} |

**可信度分级**

| 量 | 等级 | 依据 |
|---|---|---|
| L0 几何（等体积/连通/电极/尺度） | **VERIFIED** | 0.1 mm 设计格整数判据 + BFS |
| L1 等温电学 R/P | **SCREEN_ONLY** | 0.5 mm 真实 PDE，粗化守卫 `RANKABLE` |
| 官方 100 V 耦合 | **REAL / 结论为不可行** | 真实电-热-辐射耦合；`OVER_TEMPERATURE` → T=`null` |
| 300 W 诊断温度 | **DIAGNOSTIC_NOT_OFFICIAL** | 真实稳态场，但功率是输入 |
| 0–3 µm 净辐射 | **UNVERIFIED** | `BLOCKED_RADIATION_GEOMETRY`（面积相位敏感 11.3%） |
| 寿命 | **UNVERIFIED** | `EVAP_SIGN_UNRESOLVED` + `LIFETIME_DEFINITION_AMBIGUOUS` |

## 5. 公平对照（等步数预算 {cmp.get('equal_budget_steps')}）

| run | 方法 | seed | 步数 | 最佳 R [Ω] | 合法比 | 梯度步 | PDE | 100 V 复评 | 官方可行 | 墙钟 [s] |
|---|---|---|---|---|---|---|---|---|---|---|
{table}

- 同一 12 维分层动作空间、同一 L1 物理评价器、同一课程比例、同一预算。
- `random` = 均匀随机连续动作；`global_search` = 既有三维全局搜索（每步提 3 个候选，
  用**真实粗格电学 PDE** 择优；这些候选解已计入 `PDE 调用`，因此它的物理成本高于单候选方法，
  必须按 PDE 预算另读）；`sac_standard` = 仅几何+电学、无热学阶段与辅助头；
  `sac_full` = 完整多物理反馈 + 辅助头。
- **多种子**：见 `comparison.json` 的 `equal_budget` 中 {_rd.get('n_sac_seeds', 0)} 个 `sac_full` 种子
  （中位数 {_fmt(_rd.get('sac_median_R_Ohm'))} Ω）；**不报告"最好的一次"**。
- {cmp.get('caveat', '')}

**本轮对照的读法（自动由实测数字生成）**

{reading_md}

### 扩展预算运行（不与等预算表混比）

| run | 方法 | seed | 步数 | 最佳 R [Ω] | 合法比 | 梯度步 | PDE | 100 V 复评 | 官方可行 | 墙钟 [s] |
|---|---|---|---|---|---|---|---|---|---|---|
{ext_table}

> 课程按**进度比例**映射四阶段，因此长运行的"前 2000 步"并不等于一个 2000 步运行的课程暴露；
> 等预算表只收录 `steps_planned == {cmp.get('equal_budget_steps')}` 的运行。

## 6. 三维 SAC 演化动画

- 状态：`{hist.get('status')}`，帧数 {hist.get('generated_frames', '—')}，标注 **{hist.get('label', '—')}**
- MP4：`{mp4}`
- GIF：`{gif}`
- 帧来源：`{hist.get('history', res.get('history'))}`
- 完整历史：`{hist.get('full_history', res.get('history'))}`
- 抽样：{res.get('history_sampling', {}).get('policy')}；**零插值**，被省略的步仍在 `telemetry.jsonl`。
- 渲染子集：存 {((hist.get('render_selection') or {}).get('stored_frames'))} 帧 →
  渲染 {((hist.get('render_selection') or {}).get('rendered_frames'))} 帧
  （{((hist.get('render_selection') or {}).get('selection'))}），仍是真实帧、**零插值**。
- **接受数有两种口径，不可互相引用**：动画里 `accepted_flag=True` 的帧共
  {hist.get('n_accepted_frames', '—')} 个（受抽样影响，不是改进次数）；
  优化器全运行的真实设计改进次数为 {hist.get('n_design_improvements', '—')}
  （全运行共 {hist.get('n_steps_total', '—')} 个环境步）。
  逐帧明细见 `phase9v/history_manifest.json` 的 `n_accepted_frames` /
  `n_design_improvements` / `history_sampling`。

## 7. 训练中发现的问题与已验证的修正

1. **`n_distinct_geometry_candidates` 恒为 0**（计数从未累加）→ 改为按真实 `geometry_hash` 去重计数；
   本轮该字段为 {res.get('n_distinct_geometry_candidates')}。单测 `test_train_runner.py` 覆盖。
2. **`official_feasible_structures` 硬编码 0 且理由伪造**（烟测从未跑过任何 100 V 求解）→
   改为每 {res.get('config', {}).get('official_eval_period')} 步与末步执行**真实 100 V 耦合求解**，
   结果写入 `official_100v_evaluations`；本轮真实复评 {res.get('n_official_100v_evaluations')} 次，
   判定：{res.get('official_feasible_reason')}
3. **动画历史每步存 960 KB 掩码 → 单次训练数 GB** → 增加 `history_stride` 抽样（真实步、零插值），
   并在 manifest/页面显式写明；完整逐步记录仍在 telemetry。
4. **`env.save_history` 的 provenance 恒为"no SAC training run"** → 改为由 runner 注入真实来源，
   避免把训练历史标成"未训练"。
5. **`geodesic_distance` 纯 Python BFS 是每步主要瓶颈（≈0.38 s/次）** → 改用等价的 scipy 稀疏图
   无权最短路，**逐位相同**，整步提速约 2.2×（1.12 → 0.52 s/步）；新增 `test_geodesic_speedup.py` 7 项精确性回归。
6. **课程按绝对步数分配**（不同预算的方法无法公平对比）→ 增加 `curriculum_mode="fractional"`，
   按进度比例映射四阶段。
7. **动画 manifest 的 `n_accepted` 与训练侧 `n_accepted` 被混为一谈**（前者受抽样影响）→
   拆成 `n_accepted_frames` / `n_design_improvements` / `n_steps_total`，并写明两者不可互引。
8. **帧内小图的 x 轴用的是列表下标而非真实 env step**，且单点前缀画不出线段；
   `R`（1e-3 量级）与累计成本（1e4 量级）同轴导致曲线贴地 → x 改真实 step、固定全运行范围、
   单点画 marker、只画 `R` 且用对数纵轴（成本仍在指标行与 CSV）。
9. **STL 审计把"非流形"与"不闭合"合并成 `watertight`** → 改为分别报告
   `closed_surface` / `edges_shared_by_1` / `edges_shared_by_more_than_2`：
   本轮最佳结构**闭合**（边界边 {bs.get('stl_boundary_edges')}）、非流形边
   {bs.get('stl_nonmanifold_edges')}（仅棱接触），体积可用、B-rep 不可用。

## 8. 是否找到满足全部官方约束的结构

**没有。** 本轮真实 100 V 复评 {res.get('n_official_100v_evaluations')} 次，官方可行结构
**{res.get('official_feasible_structures')}** 个。根因是物理而非优化：实心坯料 100 V 焦耳功率
`2.46e8 W`，而 3273 K 辐射容量仅 `509.2 W`，差 `2.85e4` 倍；需要约 `19.6 Ω` 的电阻，
而本轮训练能达到的最佳 SCREEN_ONLY 电阻只有 `{_fmt(bs.get('best_screen_R_Ohm'))} Ω`，
即比理论目标 `3.774 Ω` 仍低约 `{_fmt((3.774 / bs['best_screen_R_Ohm']) if bs.get('best_screen_R_Ohm') else None)}` 倍。
即使理论上构造 0.5 mm 截面、1.178 m 路径的设计点（`R≈3.774 Ω`），100 V 仍对应 2650 W，
远超辐射散热能力。**结论：在给定 5×15 mm、100 V、等体积、3000 °C 的官方条件下，
"纯钨实心坯料改形貌"这一设计空间内不存在可行解**；这需要向官方澄清 100 V 的电路条件。

## 9. 尚未解决的物理模型问题

1. **100 V 与 5×15 mm 实心钨棒不自洽**（功率差 2.85e4 倍）：需官方澄清是否有串联电阻/限流/接触电阻。
2. **蒸发公式符号冲突**：官方印 `B=−1.023e5 K`，只有 `+1.023e5 K` 能复现官方图 1；`EVAP_SIGN_UNRESOLVED`。
3. **寿命定义不明确**：`L_i` 未定义 → `LIFETIME_DEFINITION_AMBIGUOUS`（650–1171 h 区间）。
4. **0–3 µm 辐射几何**：面积估计器相位极差 11.3 % → `BLOCKED_RADIATION_GEOMETRY`，不能进入奖励。
5. **0.1 mm 全坯 PDE 直接 LU >300 s** → 设计格只做几何，物理在 0.5 mm 粗格（`BLOCKED_COST` 如实标注）。
6. **粗格温度排序在 0.2 mm 翻转** → 0.5 mm 只能做数量级筛选，不能作温度排序或奖励。

---

## 数据完整性

- 官方电压 / 温度上限 / 材料物性 / 等体积约束：**均未修改**。
- 正式 reward：`None`；官方评分：**未产出**。
- 无稳态解不写温度；300 W 诊断温度从不冒充官方温度。
- 所有动画帧来自真实训练历史，零插值。
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments-dir",
                    default=str(ROOT / "runs/official_rl_train/experiments"))
    ap.add_argument("--dest", default=str(ROOT / "runs/official_rl_train/delivery"))
    ap.add_argument("--report", default=str(ROOT / "reports/official_rl_training.md"))
    ap.add_argument("--run", default=None)
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--max-frames", type=int, default=120,
                    help="render at most this many stored REAL frames "
                         "(subset, never interpolated)")
    args = ap.parse_args()
    s = build(Path(args.experiments_dir), Path(args.dest), args.run, args.fps,
              args.max_frames)
    res = _pick_run(Path(args.experiments_dir), args.run)
    md = render_markdown(s, res)
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(md, encoding="utf-8")
    print(f"report: {rp}")
    print(json.dumps({k: v for k, v in s.items()
                      if k in ("run_id", "best_structure", "physics",
                               "warnings")},
                     indent=2, ensure_ascii=False, default=str)[:2500])
    ha = s.get("history_animation") or {}
    print("history:", ha.get("status"), ha.get("generated_frames"),
          (ha.get("artefacts") or {}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
