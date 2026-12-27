"""v6 §7.1: inventory and clean the accumulated v1-v5 artefacts.

Two phases, always in this order:

``--plan`` (default)
    walk ``runs/`` (and the stray caches), classify every file into
    KEEP / SUGGEST / DELETE with a reason, and write a manifest.  Nothing is
    removed.

``--apply``
    execute ONLY the DELETE class, after re-checking that the file is not
    referenced by any source, config or report outside ``runs/``.  A second
    manifest records exactly what was removed.

Classification rules (documented in the manifest so the reasoning survives):

KEEP
    ``result.json``, ``telemetry.jsonl``, ``final_shape.*``, ``best_*mask.npy``,
    ``best_feasible*.json``, ``monitor_metrics.csv``, ``train.log``,
    ``evaluations.jsonl``, ``config*.json|yaml``: the unique evidence for a run.
    The last two checkpoints of every run and the checkpoint behind the best
    design ("training must stay resumable").
DELETE
    ``history_masks/*.npy`` animation frames (2 500+ files, ~2.4 GB) -- the
    curves live in ``result.json``/``telemetry.jsonl`` and the final geometry in
    ``final_shape.png``; ``phase9v/*.mp4|*.gif`` derived animations; checkpoint
    files beyond the last two; ``*_design.npy`` without a kept checkpoint;
    ``.pytest_*`` / ``__pycache__`` / ``*.pyc`` build caches.
SUGGEST
    duplicated masks in ``best_solutions/``, superseded report variants
    (``*_smoke``, ``*_fixed`` duplicates) -- listed for a human decision.

Nothing is deleted just for being old: a file is only a DELETE candidate when
its content is reproducible from a KEPT file or it is a build cache.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
OUT = REPORTS / "cleanup_manifest.json"
OUT_MD = REPORTS / "cleanup_manifest.md"

KEEP_NAMES = {
    "result.json", "telemetry.jsonl", "final_shape.png", "final_shape.json",
    "best_feasible.json", "best_feasible_mask.npy", "best_screen_mask.npy",
    "best_design.npy", "monitor_metrics.csv", "train.log",
    "evaluations.jsonl", "best_solutions.jsonl", "monitor_config.json",
    "config.yaml", "config.json", "metrics.csv", "best_shape.npy",
    "best_model.pt", "best_model.zip",
}


def _corpus() -> str:
    """Everything outside runs/ that could reference a run artefact."""
    parts: list[str] = []
    for pat in ("*.py", "*.md", "*.yaml", "*.yml", "*.json"):
        for p in list(ROOT.glob(pat)) + list(ROOT.glob(f"scripts/{pat}")) \
                + list(ROOT.glob(f"configs/{pat}")) \
                + list(ROOT.glob(f"reports/{pat}")) \
                + list(ROOT.glob(f"docs/{pat}")) \
                + list(ROOT.glob(f"src/**/{pat}")):
            try:
                if p.stat().st_size < 2_000_000:
                    parts.append(p.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                pass
    return "\n".join(parts)


def _is_referenced(path: Path, corpus: str) -> bool:
    rel = path.relative_to(ROOT).as_posix()
    if rel in corpus:
        return True
    # a run directory referenced by id counts as referenced for its core files
    try:
        run_id = path.relative_to(RUNS).parts[1]
    except Exception:
        return False
    return run_id in corpus and path.name in KEEP_NAMES


def classify(corpus: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []

    def add(p: Path, cls: str, reason: str) -> None:
        try:
            size = p.stat().st_size
        except OSError:
            return
        rows.append({"path": p.relative_to(ROOT).as_posix(), "class": cls,
                     "bytes": int(size), "reason": reason,
                     "referenced": _is_referenced(p, corpus)})

    # --- build caches ---------------------------------------------------
    for p in RUNS.rglob("__pycache__"):
        for f in p.rglob("*"):
            if f.is_file():
                add(f, "DELETE", "python build cache")
    for p in ROOT.glob(".pytest_*"):
        for f in p.rglob("*"):
            if f.is_file():
                add(f, "DELETE", "pytest temporary directory from an old run")
    for p in RUNS.glob(".pytest_*"):
        for f in p.rglob("*"):
            if f.is_file():
                add(f, "DELETE", "pytest temporary directory from an old run")

    # --- animation frames, derived animations ---------------------------
    for p in RUNS.rglob("history_masks/*"):
        if p.is_file():
            add(p, "DELETE", "history animation frame; curves kept in "
                             "telemetry.jsonl and geometry in final_shape.png")
    for p in RUNS.rglob("*.mp4"):
        add(p, "DELETE", "derived animation (frames/masks reproducible)")
    for p in RUNS.rglob("*.gif"):
        add(p, "DELETE", "derived animation (frames/masks reproducible)")

    # --- checkpoints: keep the last two per directory -------------------
    ck_dirs = {p.parent for p in RUNS.rglob("step_*.pt")}
    for d in ck_dirs:
        files = sorted(d.glob("step_*.pt"),
                       key=lambda q: int(q.stem.split("_")[-1]))
        for f in files[:-2]:
            add(f, "DELETE", "checkpoint older than the last two; the newest "
                             "two keep the run resumable")
        keep_stems = {f.stem for f in files[-2:]}
        for m in d.glob("*_design.npy"):
            if m.stem.replace("_design", "") not in keep_stems:
                add(m, "DELETE", "design mask of a pruned checkpoint")

    # --- everything else under runs/ ------------------------------------
    for p in RUNS.rglob("*"):
        if not p.is_file():
            continue
        name = p.name
        if ".pytest_" in p.as_posix() or "__pycache__" in p.parts:
            continue
        if p.suffix in (".mp4", ".gif"):
            continue
        if p.parent.name == "history_masks":
            continue
        if name in KEEP_NAMES:
            add(p, "KEEP", "core result / evidence file")
        elif name.endswith(".pt"):
            continue
        elif p.parent.name == "best_solutions":
            add(p, "SUGGEST",
                "extra snapshot of a best design; the authoritative mask is "
                "best_feasible_mask.npy / best_design.npy")
        elif p.suffix in (".jsonl",):
            add(p, "KEEP", "append-only measurement log")
        elif p.suffix in (".png",):
            add(p, "SUGGEST", "figure not on the deliverable path")
        elif p.suffix == ".stl":
            add(p, "SUGGEST", "exported mesh; regenerable from the mask")
        elif p.suffix in (".html",):
            add(p, "SUGGEST", "generated page")
        elif p.suffix in (".npy", ".npz"):
            add(p, "SUGGEST", "intermediate array from an older run")
        else:
            add(p, "KEEP", "supporting file (small or unclear); kept by default")

    # --- reports --------------------------------------------------------
    for p in REPORTS.glob("*"):
        if not p.is_file():
            continue
        if p.suffix not in (".md", ".json"):
            continue
        if any(k in p.name for k in ("_smoke", "_probe", "_fixed")):
            add(p, "SUGGEST", "superseded / probe variant; the final report "
                              "carries the same conclusion")

    total = sum(r["bytes"] for r in rows)
    by_class: dict[str, dict[str, Any]] = {}
    for r in rows:
        b = by_class.setdefault(r["class"], {"n": 0, "bytes": 0})
        b["n"] += 1
        b["bytes"] += r["bytes"]
    return {"schema": "official_rl.v6_cleanup_plan/1",
            "root": str(ROOT),
            "n_files_scanned": len(rows),
            "bytes_scanned": total,
            "by_class": by_class,
            "rows": rows}


def apply_plan(plan: dict[str, Any]) -> dict[str, Any]:
    removed, failed, skipped = [], [], []
    for r in plan["rows"]:
        if r["class"] != "DELETE":
            continue
        if r["referenced"]:
            skipped.append({"path": r["path"], "why": "referenced outside runs/"})
            continue
        p = ROOT / r["path"]
        try:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            removed.append({"path": r["path"], "bytes": r["bytes"]})
        except OSError as exc:
            failed.append({"path": r["path"], "error": str(exc)})
    return {"schema": "official_rl.v6_cleanup_applied/1",
            "n_removed": len(removed),
            "bytes_removed": sum(x["bytes"] for x in removed),
            "n_skipped_referenced": len(skipped),
            "skipped": skipped[:200],
            "failed": failed,
            "removed": removed}


def write_md(plan: dict[str, Any]) -> None:
    b = plan["by_class"]
    L = ["# v6 文件清理清单（dry-run）", "",
         f"扫描 `{plan['root']}`，共 {plan['n_files_scanned']} 个文件，"
         f"{plan['bytes_scanned']/1e9:.2f} GB。", "",
         "| 分类 | 文件数 | 占用 |", "|---|---:|---:|"]
    for k in ("KEEP", "SUGGEST", "DELETE"):
        v = b.get(k) or {"n": 0, "bytes": 0}
        L.append(f"| {k} | {v['n']} | {v['bytes']/1e9:.2f} GB |")
    L += ["", "## 删除规则", "",
          "- `history_masks/*.npy`：动画帧，曲线在 `telemetry.jsonl`、"
          "最终几何在 `final_shape.png`，均可重建。",
          "- `*.mp4` / `*.gif`：由上述帧派生的动画。",
          "- 每个 checkpoint 目录只保留最后两个 `.pt`，以及与之对应的 "
          "`*_design.npy`；训练仍可从最近 checkpoint 恢复。",
          "- `.pytest_*` / `__pycache__` / `*.pyc`：构建缓存与旧测试临时目录。",
          "- 任何被 `src/`、`scripts/`、`configs/`、`reports/`、`docs/` "
          "文本引用到的文件都不会被删除（`referenced=true` 直接跳过）。",
          "", "## 占用最大的 20 个待删文件", "",
          "| 文件 | 大小 | 原因 |", "|---|---:|---|"]
    dele = sorted((r for r in plan["rows"] if r["class"] == "DELETE"),
                  key=lambda r: -r["bytes"])[:20]
    for r in dele:
        L.append(f"| `{r['path']}` | {r['bytes']/1e6:.1f} MB | {r['reason']} |")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    plan = classify(_corpus())
    OUT.write_text(json.dumps(plan, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    write_md(plan)
    print(json.dumps(plan["by_class"], indent=2))
    print(f"plan -> {OUT}")
    if a.apply:
        res = apply_plan(plan)
        (REPORTS / "cleanup_applied.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"removed {res['n_removed']} files, "
              f"{res['bytes_removed']/1e9:.2f} GB; "
              f"skipped {res['n_skipped_referenced']} referenced; "
              f"{len(res['failed'])} failures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
