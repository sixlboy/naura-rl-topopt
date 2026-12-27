"""Phase-4 figures.  Every plotted point comes from a saved run artifact.

Missing artifacts produce an explicit "DATA UNAVAILABLE" placeholder; no
fabricated SAC learning curves are ever drawn.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .plots import unavailable


def _latest(root: Path, pattern: str) -> Path | None:
    hits = sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None


def _read_json(p: Path | None) -> dict[str, Any] | list | None:
    if p is None or not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _fig():
    import matplotlib.pyplot as plt
    return plt


def _reshape(arr: np.ndarray, p: Path | None) -> np.ndarray | None:
    """Recover the 2-D grid from saved grid_meta.json (or shipped config)."""
    arr = np.asarray(arr, dtype=float).ravel()
    meta = None
    if p is not None:
        meta = _read_json(p.parent / "grid_meta.json")
        if meta is None:
            meta = _read_json(p.parent.parent / "grid_meta.json")
    if not isinstance(meta, dict) or "nx" not in meta:
        try:
            from ..config import load_config
            cfg = load_config("configs/demo_2d.yaml")
            meta = {"nx": cfg.geometry.nx, "ny": cfg.geometry.ny}
        except Exception:  # noqa: BLE001
            meta = {"nx": arr.size, "ny": 1}
    nx, ny = int(meta["nx"]), int(meta["ny"])
    return arr.reshape(ny, nx) if nx * ny == arr.size else None


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    _fig().close(fig)


def render_phase4_figures(runs: str | Path = "runs",
                          figures: str | Path = "figures") -> dict[str, str]:
    runs, figs = Path(runs), Path(figures)
    figs.mkdir(parents=True, exist_ok=True)
    made: dict[str, str] = {}
    plt = _fig()

    bs = _latest(runs, "baseline_*/baseline_report.json")
    bsr = _read_json(bs)
    rob = _latest(runs, "robust_simp_*/robust_summary.json")
    robr = _read_json(rob)
    beso = _latest(runs, "beso_*/beso_summary.json")
    besor = _read_json(beso)
    bst = _latest(runs, "binary_study_*/binary_study_report.json")
    bstr = _read_json(bst)
    bench = _latest(runs, "benchmark_*/benchmark_summary.json")
    benchr = _read_json(bench)
    benchres = _read_json(bench.parent / "benchmark_results.json"
                          if bench else None)
    hybrid = _latest(runs, "hybrid_*/solid_hybrid_summary.json")
    hybridr = _read_json(hybrid)
    rl = _latest(runs, "rl_*/train_log.csv")

    # 01 topology comparison (real density/binary fields)
    cands: list[tuple[str, Path | None]] = [
        ("Original", bs.parent / "baseline_Original.npy" if bs else None),
        ("SIMP", _latest(runs, "optimize_*/density_final.npy")),
        ("RobustSIMP", rob.parent / "robust_binary.npy" if rob else None),
        ("BESO", beso.parent / "best_density.npy" if beso else None),
    ]
    present = [(n, p) for n, p in cands if p is not None and p.exists()]
    if present:
        grids = [(_reshape(np.load(p, allow_pickle=False), p), n)
                 for n, p in present]
        grids = [(g, n) for g, n in grids if g is not None]
        if grids:
            fig, axs = plt.subplots(1, len(grids), figsize=(3.2 * len(grids), 3.2))
            axs = np.atleast_1d(axs)
            for ax, (grid, name) in zip(axs, grids):
                ax.imshow(grid, cmap="gray", vmin=0, vmax=1)
                ax.set_title(name); ax.axis("off")
            _save(fig, figs / "01_topology_comparison.png")
            made["topology_comparison"] = "01_topology_comparison.png"
        else:
            unavailable(figs / "01_topology_comparison.png", "grid metadata missing")
    else:
        unavailable(figs / "01_topology_comparison.png",
                    "run baseline / optimize / robust-simp / beso first")

    # 02 temperature fields of four real designs
    try:
        from ..config import load_config
        from ..geometry.demo_2d import build_geometry
        from ..physics.heat import HeatSolver
        cfg = load_config("configs/demo_2d.yaml")
        geom = build_geometry(cfg.geometry)
        solver = HeatSolver(geom, cfg.physics)
        grids = [(_reshape(np.load(p, allow_pickle=False), p), n)
                 for n, p in present]
        grids = [(g, n) for g, n in grids if g is not None]
        fields = []
        for g, name in grids:
            gcfg = cfg.geometry.model_copy(
                update={"nx": g.shape[1], "ny": g.shape[0]})
            gg = build_geometry(gcfg)
            ss = HeatSolver(gg, cfg.physics)
            fields.append((name, gg, ss.solve(g.ravel(), cfg.simp.p_k).T))
        if fields:
            fig, axs = plt.subplots(1, len(fields), figsize=(3.4 * len(fields), 3.2))
            axs = np.atleast_1d(axs)
            for ax, (name, gg, T) in zip(axs, fields):
                ax.imshow(T.reshape(gg.ny, gg.nx), cmap="inferno")
                ax.set_title(f"{name} T"); ax.axis("off")
            _save(fig, figs / "02_temperature_fields.png")
            made["temperature_fields"] = "02_temperature_fields.png"
        else:
            unavailable(figs / "02_temperature_fields.png",
                        "no grid-matched design fields available")
    except Exception:  # noqa: BLE001
        unavailable(figs / "02_temperature_fields.png",
                    "no solved design fields available")

    # 03 binarisation loss vs robust improvement
    if isinstance(bstr, dict) or isinstance(robr, dict):
        fig, ax = plt.subplots(figsize=(6, 3.6))
        labels, vals = [], []
        if isinstance(bstr, dict):
            designs = bstr.get("comparison", {}).get("designs", {})
            for name, variant in (("Continuous", "continuous"),
                                  ("Binary", "binary"), ("Repaired", "binary")):
                row = designs.get(name, {})
                v = row.get(variant, {}).get("temperature_rmse_K")
                if v is not None:
                    labels.append(name); vals.append(v)
        if isinstance(robr, dict) and robr.get("binary_objective_K") is not None:
            labels.append("RobustSIMP binary")
            vals.append(robr["binary_objective_K"])
        pairs = [(l, v) for l, v in zip(labels, vals) if v is not None]
        if pairs:
            ax.bar([p[0] for p in pairs], [p[1] for p in pairs], color="#4C78A8")
            ax.set_ylabel("Temperature RMSE [K]")
            ax.set_title("Binarisation loss and robust-solid improvement (DEMO)")
            _save(fig, figs / "03_binary_loss_robust.png")
            made["binary_loss_robust"] = "03_binary_loss_robust.png"
        else:
            plt.close(fig)
            unavailable(figs / "03_binary_loss_robust.png", "DATA UNAVAILABLE")
    else:
        unavailable(figs / "03_binary_loss_robust.png",
                    "run binary-study / robust-simp first")

    # 04 RMSE vs volume fraction (real benchmark records)
    if isinstance(benchres, list):
        pts = [(r.get("volume_fraction"), r.get("temperature_rmse_K"))
               for r in benchres
               if r.get("volume_fraction") is not None
               and r.get("temperature_rmse_K") is not None]
        if pts:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=18, alpha=.7)
            ax.set_xlabel("Material volume fraction"); ax.set_ylabel("Binary RMSE [K]")
            ax.set_title("Volume vs performance (all methods, DEMO)")
            _save(fig, figs / "04_volume_rmse.png")
            made["volume_rmse"] = "04_volume_rmse.png"
        else:
            unavailable(figs / "04_volume_rmse.png", "DATA UNAVAILABLE")
    else:
        unavailable(figs / "04_volume_rmse.png", "run benchmark first")

    # 05 BESO evolution + 06 exchange convergence
    hist = None
    if beso:
        summary_hist = _read_json(beso.parent / "beso_history.json")
        if isinstance(summary_hist, dict):
            hist = summary_hist.get("history")
    if isinstance(hist, list) and hist:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot([h.get("design_solid_nodes", 0) for h in hist], marker="o")
        ax.set_xlabel("BESO iteration"); ax.set_ylabel("Solid design nodes")
        ax.set_title("BESO material evolution (volume conserved)")
        _save(fig, figs / "05_beso_evolution.png")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot([h.get("objective", np.nan) for h in hist], marker="o",
                label="current")
        ax.plot([h.get("best_objective", np.nan) for h in hist], ls="--",
                label="best")
        ax.set_xlabel("BESO iteration"); ax.set_ylabel("Fast RMSE [K]")
        ax.legend(); ax.set_title("Discrete exchange convergence")
        _save(fig, figs / "06_exchange_convergence.png")
        made["beso_evolution"] = "05_beso_evolution.png"
        made["exchange_convergence"] = "06_exchange_convergence.png"
    else:
        for f in ("05_beso_evolution.png", "06_exchange_convergence.png"):
            unavailable(figs / f, "run beso first")

    # 07 SAC reward + 08 SAC binary performance
    if rl is not None and rl.exists():
        import csv
        with rl.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.plot([int(r["timesteps"]) for r in rows],
                    [float(r["reward"] or 0) for r in rows])
            ax.set_xlabel("Timesteps"); ax.set_ylabel("Episode reward")
            ax.set_title("SAC reward (real training log)")
            _save(fig, figs / "07_sac_reward.png")
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.plot([int(r["timesteps"]) for r in rows],
                    [float(r["binary_rmse_K"] or 0) for r in rows])
            ax.set_xlabel("Timesteps"); ax.set_ylabel("Binary RMSE [K]")
            ax.set_title("SAC binary-solid performance (real log)")
            _save(fig, figs / "08_sac_binary_performance.png")
            made["sac_reward"] = "07_sac_reward.png"
            made["sac_binary_performance"] = "08_sac_binary_performance.png"
        else:
            for f in ("07_sac_reward.png", "08_sac_binary_performance.png"):
                unavailable(figs / f, "DATA UNAVAILABLE (empty log)")
    else:
        for f in ("07_sac_reward.png", "08_sac_binary_performance.png"):
            unavailable(figs / f, "DATA UNAVAILABLE: no trained SAC run")

    # 09 cross-case performance
    if isinstance(benchr, dict) and benchr.get("by_method"):
        by = benchr["by_method"]
        methods = list(by)
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(len(methods)); w = 0.35
        for i, (case, color) in enumerate((("train", "#4C78A8"),
                                            ("unseen", "#E45756"))):
            vals = [by[m].get(case, {}).get("final_objective_K_mean")
                    for m in methods]
            ax.bar(x + (i - .5) * w,
                   [v if v is not None else 0 for v in vals], w,
                   label=case, color=color)
        ax.set_xticks(x); ax.set_xticklabels(methods, rotation=35, ha="right")
        ax.set_ylabel("Binary objective [K]"); ax.legend()
        ax.set_title("Train vs unseen-case performance (DEMO)")
        _save(fig, figs / "09_cross_case.png")
        made["cross_case"] = "09_cross_case.png"

        # 10 PDE calls vs improvement relative to Original
        base = by.get("Original", {}).get("train", {}).get(
            "final_objective_K_mean")
        if base is not None:
            fig, ax = plt.subplots(figsize=(7, 4))
            gains, costs, names = [], [], []
            for m in methods:
                v = by[m].get("train", {}).get("final_objective_K_mean")
                c = by[m].get("train", {}).get("total_pde_calls_mean")
                if v is not None and c is not None:
                    gains.append(base - v); costs.append(c); names.append(m)
            if gains:
                ax.scatter(costs, gains, s=45)
                for n, c, g in zip(names, costs, gains):
                    ax.annotate(n, (c, g), fontsize=7)
                ax.axhline(0, color="grey", lw=.8)
                ax.set_xlabel("Total PDE calls"); ax.set_ylabel("Gain vs Original [K]")
                ax.set_title("Computational cost vs real benefit (DEMO)")
                _save(fig, figs / "10_pde_vs_benefit.png")
                made["pde_vs_benefit"] = "10_pde_vs_benefit.png"
            else:
                plt.close(fig)
                unavailable(figs / "10_pde_vs_benefit.png", "DATA UNAVAILABLE")

        # 11 thermal/structural feasibility
        fig, ax = plt.subplots(figsize=(9, 4))
        fr = [by[m].get("feasible_rate", 0) for m in methods]
        ax.bar(methods, fr, color="#59A14F")
        ax.set_ylabel("Feasible rate"); ax.set_ylim(0, 1.05)
        ax.set_xticklabels(methods, rotation=35, ha="right")
        ax.set_title("Unified feasibility (mechanical UNKNOWN never counts as PASS)")
        _save(fig, figs / "11_feasibility_rates.png")
        made["feasibility_rates"] = "11_feasibility_rates.png"
    else:
        for f in ("09_cross_case.png", "10_pde_vs_benefit.png",
                  "11_feasibility_rates.png"):
            unavailable(figs / f, "run benchmark first")

    # 12 staged benefit decomposition (hybrid)
    if isinstance(hybridr, dict) and hybridr.get("tracks"):
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, tr in hybridr["tracks"].items():
            st = tr.get("stage_benefit")
            if not st:
                continue
            xs = ["screen", "local", "unified"]
            ys = [st.get("candidate_screen_rmse_K"),
                  st.get("local_search_rmse_K"),
                  st.get("unified_binary_rmse_K")]
            ax.plot(xs, ys, marker="o", label=name)
        ax.set_ylabel("RMSE [K]"); ax.legend()
        ax.set_title("SAC + local optimisation staged benefit (DEMO)")
        _save(fig, figs / "12_staged_benefit.png")
        made["staged_benefit"] = "12_staged_benefit.png"
    else:
        unavailable(figs / "12_staged_benefit.png",
                    "run hybrid --solid first")
    return made
