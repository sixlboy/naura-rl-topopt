"""Publication-style Matplotlib plots.  All data passed in must be real.

Figures never interpolate or fabricate benefit curves.  If a data source is
missing, the render command writes a clear 'data unavailable' figure instead.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

# academic palette
PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
COLORS = ["#2E5A88", "#B23A3A", "#3C8C5A", "#8A6BB0", "#C88A2A", "#555555"]

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(PLOT_STYLE)
    _MPL = True
except Exception:  # pragma: no cover
    _MPL = False


def _save(fig, path: str | Path, formats: Sequence[str] = ("png",)) -> list[str]:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for f in formats:
        fp = p.with_suffix(f".{f}")
        fig.savefig(fp, bbox_inches="tight"); out.append(str(fp))
    plt.close(fig)
    return out


def unavailable(path: str | Path, message: str) -> list[str]:
    if not _MPL:
        return []
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.text(0.5, 0.5, f"DATA UNAVAILABLE\n{message}", ha="center", va="center",
            transform=ax.transAxes, color="#888888", fontsize=12)
    ax.set_axis_off()
    return _save(fig, path)


def plot_temperature_field(T: np.ndarray, nx: int, ny: int,
                           path: str | Path, title: str = "Temperature field",
                           formats: Sequence[str] = ("png", "pdf")) -> list[str]:
    if not _MPL:
        return []
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(T.reshape(ny, nx), origin="lower", cmap="viridis", aspect="auto")
    ax.set_title(f"{title} (DEMO / NOT OFFICIAL)")
    ax.set_xlabel("x [grid node]"); ax.set_ylabel("y [grid node]")
    fig.colorbar(im, ax=ax, label="Temperature [K]")
    return _save(fig, path, formats)


def plot_density(rho: np.ndarray, nx: int, ny: int, path: str | Path,
                 title: str = "Density", formats: Sequence[str] = ("png",)) -> list[str]:
    if not _MPL:
        return []
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(rho.reshape(ny, nx), origin="lower", cmap="gray",
                   vmin=0, vmax=1, aspect="auto")
    ax.set_title(f"{title} (DEMO)"); ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, label="relative density")
    return _save(fig, path, formats)


def plot_convergence(history: list[dict], path: str | Path,
                     formats: Sequence[str] = ("png",)) -> list[str]:
    if not _MPL or not history:
        return unavailable(path, "no optimisation history")
    it = [h["iter"] for h in history]
    J = [h["objective"] for h in history]
    V = [h["volume_fraction"] for h in history]
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(it, J, color=COLORS[0], label="objective J")
    ax1.set_xlabel("iteration"); ax1.set_ylabel("objective (K)", color=COLORS[0])
    ax2 = ax1.twinx()
    ax2.plot(it, V, color=COLORS[1], linestyle="--", label="volume fraction")
    ax2.set_ylabel("volume fraction", color=COLORS[1])
    ax1.set_title("SIMP+MMA convergence (DEMO)")
    fig.tight_layout()
    return _save(fig, path, formats)


def plot_reward(rewards: Sequence[float], path: str | Path,
                formats: Sequence[str] = ("png",)) -> list[str]:
    if not _MPL or not len(rewards):
        return unavailable(path, "no RL reward data (train-rl not run)")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rewards, color=COLORS[0], lw=0.9)
    w = max(1, len(rewards)//50)
    ax.plot(np.convolve(rewards, np.ones(w)/w, mode="valid"),
            color=COLORS[1], label=f"moving avg (w={w})")
    ax.set_xlabel("episode / step"); ax.set_ylabel("reward")
    ax.set_title("SAC reward (DEMO / NOT trained by Codex)")
    ax.legend()
    return _save(fig, path, formats)


def plot_constraint_rate(violations: Sequence[float], path: str | Path,
                         formats: Sequence[str] = ("png",)) -> list[str]:
    if not _MPL or not len(violations):
        return unavailable(path, "no constraint data")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(violations, color=COLORS[1])
    ax.set_xlabel("step"); ax.set_ylabel("constraint violation")
    ax.set_title("Constraint violation rate (DEMO)")
    return _save(fig, path, formats)


def plot_comparison_bars(records: list[dict], metric: str, ylabel: str,
                         path: str | Path,
                         formats: Sequence[str] = ("png",)) -> list[str]:
    if not _MPL or not records:
        return unavailable(path, "no benchmark results")
    methods = sorted({r["method"] for r in records})
    vals = [np.mean([r[metric] for r in records if r["method"] == m
                     and r.get(metric) is not None]) for m in methods]
    errs = [np.std([r[metric] for r in records if r["method"] == m
                    and r.get(metric) is not None]) for m in methods]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(methods, vals, yerr=errs, capsize=4, color=COLORS[:len(methods)])
    ax.set_ylabel(ylabel); ax.set_title(f"{metric} comparison (FAST-DEMO)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return _save(fig, path, formats)


def plot_surrogate_scatter(y_true: np.ndarray, y_pred: np.ndarray,
                           path: str | Path,
                           formats: Sequence[str] = ("png",)) -> list[str]:
    if not _MPL or not len(y_true):
        return unavailable(path, "no surrogate predictions")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=18, alpha=0.7, color=COLORS[0])
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("COMSOL/true"); ax.set_ylabel("surrogate prediction")
    ax.set_title("Surrogate vs truth (DEMO)")
    return _save(fig, path, formats)


def plot_scatter_prediction(*args, **kwargs):
    return plot_surrogate_scatter(*args, **kwargs)


def plot_volume_performance(records: list[dict], path: str | Path,
                            formats: Sequence[str] = ("png",)) -> list[str]:
    if not _MPL or not records:
        return unavailable(path, "no benchmark results")
    usable = [r for r in records
              if r.get("volume_fraction") is not None
              and r.get("temperature_rmse_K") is not None]
    if not usable:
        return unavailable(path, "no evaluated benchmark records")
    v = [r["volume_fraction"] for r in usable]
    j = [r["temperature_rmse_K"] for r in usable]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(v, j, s=28, color=COLORS[2])
    ax.set_xlabel("volume fraction"); ax.set_ylabel("temperature RMSE [K]")
    ax.set_title("Volume vs performance (FAST-DEMO)")
    return _save(fig, path, formats)
