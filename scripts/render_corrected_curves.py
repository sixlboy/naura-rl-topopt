"""Render REAL learning curves for the corrected SAC models (task §11).

Reads the per-step `panel` arrays from genuine result JSON.  Nothing is
interpolated or fabricated: a disabled algorithm's series is simply empty and
is shown as such.  Six panels cover the base learning signal, PBRS potential,
constraint dual lambda/cost, real 100 V transient risk, multitask supervision
and per-fidelity physics.

Usage:
    E:\\Apps\\Python312\\python.exe scripts\\render_corrected_curves.py \
        --experiments-dir runs/official_rl_train/corrected_experiments \
        --out runs/official_rl_train/corrected_delivery/curves
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_rl_experiments as X  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _series(panel: dict, key: str):
    xs, ys = [], []
    for i, v in enumerate(panel.get(key, [])):
        if v is None:
            continue
        try:
            ys.append(float(v))
            xs.append(i)
        except (TypeError, ValueError):
            continue
    return xs, ys


def _roll(xs, ys, w=50):
    if len(ys) < w:
        return xs, ys
    out = []
    for i in range(len(ys)):
        lo = max(0, i - w + 1)
        out.append(sum(ys[lo:i + 1]) / (i - lo + 1))
    return xs, out


def render_one(res: dict, out_dir: Path) -> Path | None:
    p = res.get("panel") or {}
    steps = p.get("step", [])
    if not steps:
        return None
    name = str(res.get("run_id") or "run")
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle(f"{name} — REAL corrected-SAC telemetry "
                 f"(method={res.get('method')}, seed={res.get('seed')})")

    def line(ax, key, title, color, roll=False):
        xs, ys = _series(p, key)
        if not ys:
            ax.set_title(title + "\n(NO DATA — algorithm disabled)")
            ax.text(0.5, 0.5, "no real samples", ha="center", va="center",
                    transform=ax.transAxes, color="0.5")
            return
        if roll:
            xs, ys = _roll(xs, ys)
        ax.plot(xs, ys, color=color, lw=1.2)
        ax.set_title(title)

    line(axes[0, 0], "best_screen_R", "Best SCREEN_ONLY R (Ohm)", "tab:blue")
    line(axes[0, 1], "reward", "Base reward (raw, rolling)", "tab:orange",
         roll=True)
    line(axes[1, 0], "pbrs_shaping", "PBRS shaping term r'-r", "tab:green")
    line(axes[1, 1], "pbrs_phi_s", "Potential Phi(s) — calibrated", "tab:purple")
    # dual lambda: both on one axis
    ax = axes[2, 0]
    for key, color, label in (("lambda_hard", "tab:red", "lambda_hard"),
                              ("lambda_thermal", "tab:cyan", "lambda_thermal")):
        xs, ys = _series(p, key)
        if ys:
            ax.plot(xs, ys, lw=1.2, color=color, label=label)
    ax.set_title("Constraint dual lambda (can rise AND fall)")
    if ax.has_data():
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "constraint critic disabled", ha="center",
                va="center", transform=ax.transAxes, color="0.5")
    # transient risk level
    line(axes[2, 1], "transient_risk_level",
         "100 V transient risk proxy (1=confirmed over-temp)", "tab:brown")
    for ax in axes.ravel():
        ax.set_xlabel("environment step")
        ax.grid(alpha=0.25)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"curves_{name}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def render_comparison(analysis: dict, out_dir: Path) -> Path | None:
    import numpy as np
    by = analysis.get("by_method", {})
    preferred = ("sac_full", "sac_pbrs_v2", "sac_physics_v2",
                 "sac_c1_v3", "sac_c2_v3", "sac_b2_v3",
                 "sac_pbrs", "sac_physics", "random",
                 "global_search", "sac_standard")
    order = [m for m in preferred if m in by]
    order += [m for m in by if m not in order]
    if not order:
        return None
    means, stds, labels = [], [], []
    for m in order:
        st = by[m]["stats"]["best_screen_R_Ohm"]
        means.append(st.get("mean") or 0.0)
        stds.append(st.get("std") or 0.0)
        labels.append(f"{m}\n(n={st.get('n', 0)})")
    palette = ["0.6", "tab:blue", "tab:green", "tab:red", "tab:orange",
               "tab:purple", "tab:cyan", "tab:brown", "0.8"]
    colors = [palette[i % len(palette)] for i in range(len(order))]
    fig, ax = plt.subplots(figsize=(max(10, 1.3 * len(order)), 6))
    xs = np.arange(len(order))
    ax.bar(xs, means, yerr=stds, capsize=5, color=colors)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Best SCREEN_ONLY R (Ohm), mean ± seed std")
    ax.set_title("Equal-budget Model A/B/C comparison — screen quantity only")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model_abc_comparison.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments-dir", default=str(
        ROOT / "runs/official_rl_train/corrected_experiments") + "," +
        str(ROOT / "runs/official_rl_train/corrected_experiments_v2"),
        help="comma-separated list of experiment result directories")
    ap.add_argument("--analysis", default=str(
        ROOT / "reports/corrected_sac_analysis.json"))
    ap.add_argument("--out", default=str(
        ROOT / "runs/official_rl_train/corrected_delivery/curves"))
    args = ap.parse_args()
    out_dir = Path(args.out)

    def rel(p: Path) -> str:
        try:
            return str(p.relative_to(ROOT))
        except ValueError:
            return str(p)

    paths = []
    # --experiments-dir accepts a comma-separated list so the v1 (pre-fix)
    # and v2 (post-fix) generations can be rendered from one command.
    dirs = [Path(x.strip()) for x in str(args.experiments_dir).split(",")
            if x.strip()]
    for d in dirs:
        for f in sorted(d.glob("*.json")):
            if f.name in ("comparison.json", "experiments.log"):
                continue
            try:
                res = json.loads(f.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if res.get("schema") != "official_rl.train_result/1":
                continue
            p = render_one(res, out_dir)
            if p:
                paths.append(rel(p))
    comp = None
    apath = Path(args.analysis)
    if apath.exists():
        comp = render_comparison(json.loads(apath.read_text(encoding="utf-8")),
                                 out_dir)
    print(json.dumps({"curves": paths,
                      "comparison": rel(comp) if comp else None},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
