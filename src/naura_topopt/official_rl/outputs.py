"""Output policy for training runs (v6 §7).

Three levels, chosen per run with ``output_level``:

``minimal`` (default)
    ``result.json`` + ``config.yaml`` + ``metrics.csv`` + ``final_shape.png`` +
    ``best_shape.npy`` + the best/last checkpoint.  No per-step telemetry, no
    history animation, no per-evaluation images.  Curves are still
    reconstructable from ``metrics.csv``.
``standard``
    minimal + ``telemetry.jsonl`` + every ``checkpoint_every`` checkpoint.
``debug``
    standard + the full panel/events/geometry dumps used by the analysis
    scripts of v1-v6.

``publish_current`` maintains a single ``runs/current`` folder that always
points at the best verified design of the whole project, so the deliverable
tree is ``runs/current/{best_model.pt,best_model.zip,best_shape.npy,
final_shape.png,metrics.csv,result.json,config.yaml}`` regardless of how many
experiments exist underneath.

Nothing here deletes evidence: pruning only removes checkpoints that the
policy says are redundant (older than the last N and not the best), and only
when the run finished normally.
"""
from __future__ import annotations

import csv
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

LEVELS = ("minimal", "standard", "debug")

#: key curves that survive even in minimal level
METRIC_COLUMNS = (
    "step", "stage", "reward", "actor_loss", "critic_loss", "alpha",
    "aux_loss", "screen_R", "best_screen_R", "valid_action", "pde_calls",
    "wall_seconds", "thermal_T_max_K",
)


def write_metrics_csv(out: Path, panel: dict[str, list]) -> Path | None:
    """One row per step, only the curves needed to rebuild the run."""
    steps = panel.get("step") or []
    if not steps:
        return None
    p = Path(out) / "metrics.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(METRIC_COLUMNS)
        for i in range(len(steps)):
            row = []
            for c in METRIC_COLUMNS:
                v = (panel.get(c) or [None] * len(steps))[i]
                row.append("" if v is None else v)
            w.writerow(row)
    return p


def _step_of(p: Path) -> int:
    try:
        return int(p.stem.split("_")[-1])
    except ValueError:
        return -1


def _ckpt_for_step(files: list[Path], step: int | None) -> Path | None:
    """Newest checkpoint at or before ``step`` (the one that saw the best)."""
    if step is None or not files:
        return None
    ok = [f for f in files if _step_of(f) <= int(step)]
    return max(ok, key=_step_of) if ok else files[0]


def prune_checkpoints(ckpt_dir: Path, *, keep_last: int = 2,
                      keep_best_step: int | None = None) -> dict[str, Any]:
    """Keep the last N and the checkpoint behind the best design, drop the rest."""
    files = sorted(Path(ckpt_dir).glob("step_*.pt"), key=_step_of)
    if len(files) <= keep_last + 1:
        return {"removed": [], "kept": [f.name for f in files]}
    best = _ckpt_for_step(files, keep_best_step)
    keep = set(files[-keep_last:])
    if best is not None:
        keep.add(best)
    removed = []
    for f in files:
        if f in keep:
            continue
        # the mask next to a checkpoint is only useful with the checkpoint
        side = f.with_name(f"{f.stem}_design.npy")
        try:
            f.unlink()
            removed.append(f.name)
            if side.exists():
                side.unlink()
                removed.append(side.name)
        except OSError:
            pass
    return {"removed": removed, "kept": [f.name for f in sorted(keep)]}


def archive_best_model(out: Path, mask_path: Path,
                       config_path: str | Path | None = None,
                       best_step: int | None = None) -> dict[str, Any]:
    """Copy the native checkpoint + mask + config into ``runs/current``.

    ``best_model.pt`` stays in the framework's native format; ``best_model.zip``
    is a plain archive of that file plus the executed config, which is what the
    deliverable tree names.  Neither is a rewritten weight file.
    """
    out = Path(out)
    # checkpoints live in <run>/checkpoints; a short run may only have final.pt
    ckpts = sorted([*out.glob("step_*.pt"),
                    *out.glob("checkpoints/step_*.pt")], key=_step_of)
    finals = [*out.glob("checkpoints/final.pt"), *out.glob("final.pt")]
    if not ckpts and not finals:
        return {"error": "no checkpoint"}
    best_pt = _ckpt_for_step(ckpts, best_step) or (finals[0] if finals else ckpts[-1])
    dst = out / "best_model.pt"
    shutil.copy2(best_pt, dst)
    zpath = out / "best_model.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(dst, "best_model.pt")
        if config_path and Path(config_path).exists():
            z.write(config_path, "config.yaml")
    shp = out / "best_shape.npy"
    if Path(mask_path).exists():
        np.save(shp, np.load(mask_path))
    return {"best_model_pt": str(dst.resolve()),
            "best_model_zip": str(zpath.resolve()),
            "best_shape_npy": str(shp.resolve()) if shp.exists() else None,
            "source_checkpoint": best_pt.name}


def publish_current(out: Path, *, keep: tuple[str, ...] = (
        "best_model.pt", "best_model.zip", "best_shape.npy", "final_shape.png",
        "metrics.csv", "result.json", "config.yaml")) -> Path:
    """Make ``runs/current`` mirror one run's deliverable files."""
    out = Path(out)
    cur = out.parent.parent / "current" if out.parent.name.startswith(
        "official_rl_train") else out.parent / "current"
    cur.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"source_run": str(out)}
    # Two hash conventions coexist: mesh_hash() on a canonical design-grid
    # digest (used by result.json) and the first 20 hex of sha256(mask bytes)
    # used by the shape renderer.  Record BOTH so a displayed figure, the
    # published mask and the training result can be cross-checked.
    rp = out / "result.json"
    if rp.exists():
        try:
            rr = json.loads(rp.read_text(encoding="utf-8"))
            meta["design_geometry_hash"] = (
                (rr.get("best_feasible") or {}).get("design_geometry_hash")
                or (rr.get("v6") or {}).get("band1_best_geometry_hash"))
            meta["source_step"] = (rr.get("best_feasible") or {}).get("step")
        except Exception:
            pass
    fp = out / "final_shape.json"
    if fp.exists():
        try:
            meta["rendered_mask_sha256_20"] = json.loads(
                fp.read_text(encoding="utf-8")).get("geometry_hash_sha256")
        except Exception:
            pass
    for name in keep:
        src = out / name
        if not src.exists():
            continue
        dst = cur / name
        if name.endswith((".png", ".npy", ".zip", ".pt", ".csv", ".json",
                          ".yaml")):
            shutil.copy2(src, dst)
        meta[name] = str(dst.resolve())
    (cur / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return cur


def strip_for_minimal(result: dict[str, Any]) -> dict[str, Any]:
    """Drop per-step dumps that ``metrics.csv`` already summarises."""
    for k in ("panel", "history_sampling"):
        result.pop(k, None)
    ev = result.get("events") or []
    result["events"] = [e for e in ev if str(e.get("kind", "")).startswith(
        ("STOP", "AUTO_STOP", "FINAL", "ERROR"))]
    return result


__all__ = ["LEVELS", "METRIC_COLUMNS", "write_metrics_csv",
           "prune_checkpoints", "archive_best_model", "publish_current",
           "strip_for_minimal"]
