"""Phase-7 task 1: freeze model v2 and re-audit it against 8 physical checks.

Model v2 must survive phase 7 without being overwritten, so everything that
defines it is snapshotted into an immutable directory together with a content
hash per file:

    config (YAML) | geometry masks + geometry hash | material | load |
    boundary conditions | evaluation area | solver settings | grid family |
    per-method best structures | run logs | code/model version strings

The same pass re-runs eight *automated physical diagnostics* on v2 so that a
future change cannot silently break it:

    P1 convection location          P5 fixed-solid / void mapping
    P2 heat-source area allocation  P6 working-surface position
    P3 power conservation on grids  P7 thermal-resistance reference
    P4 conduction-path continuity   P8 material-interface discretisation

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d_v2 import build_geometry_v2
from ..physics.heat import HeatSolver
from ..runtime import get_logger, write_json

FREEZE_VERSION = "phase7_v2_freeze_v1"


# ---------------------------------------------------------------------------
def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _readonly(p: Path) -> None:
    try:
        os.chmod(p, os.stat(p).st_mode & ~stat.S_IWRITE)
    except OSError:
        pass


# ---------------------------------------------------------------------------
def v2_geometry(cfg: RunConfig):
    return build_geometry_v2(cfg.geometry, cfg.phase6.source_rect,
                             cfg.phase6.design_x, cfg.phase6.cold_band)


def eight_checks(cfg: RunConfig) -> list[dict[str, Any]]:
    """Run the shared P1..P8 suite on model v2."""
    from ..physics.physical_checks import run_physical_checks
    g = v2_geometry(cfg)
    solv = HeatSolver(g, cfg.physics)
    full = np.where(g.fixed_solid | g.design, 1.0, 0.0)
    grid_power: dict[str, float] = {}
    for n in cfg.phase6.mesh_nx:
        ny_n = 14 * (n - 1) // 20 + 1
        gg = build_geometry_v2(cfg.geometry.model_copy(update={"nx": n, "ny": ny_n}),
                               cfg.phase6.source_rect, cfg.phase6.design_x,
                               cfg.phase6.cold_band)
        grid_power[f"{n}x{ny_n}"] = float(HeatSolver(gg, cfg.physics).source_q.sum())
    checks = run_physical_checks(cfg, g, solv, full, grid_power,
                                 model="v2 demo_2d_v2")
    get_logger().info("[freeze-v2] P1..P8: "
                      + " ".join(f"{c['id']}={c['status']}" for c in checks))
    return checks


# ---------------------------------------------------------------------------
def run_freeze_v2(cfg: RunConfig, outdir: str | Path,
                  bench_dir: str | Path | None = None,
                  force: bool = False) -> dict[str, Any]:
    """Write an immutable snapshot + diagnostics.  Refuses to overwrite."""
    log = get_logger()
    root = Path(outdir) / "frozen" / "v2"
    g = v2_geometry(cfg)
    ghash = _sha256_array(np.r_[g.source.astype(np.int8), g.cold.astype(np.int8),
                                g.design.astype(np.int8),
                                g.fixed_solid.astype(np.int8),
                                g.fixed_void.astype(np.int8),
                                g.eval_surface.astype(np.int8)])
    tag = f"{FREEZE_VERSION}-{ghash}"
    fdir = root / tag
    complete = (fdir / "MANIFEST.json").exists()
    if fdir.exists() and not force and complete:
        log.warning(f"[freeze-v2] {fdir} already exists; freezing is idempotent and "
                    f"the snapshot is read-only. Use --force to re-create.")
        man = json.loads((fdir / "MANIFEST.json").read_text(encoding="utf-8"))
        return {"frozen_dir": str(fdir), "manifest": man, "reused": True}
    if fdir.exists() and (force or not complete):
        for f in fdir.iterdir():
            try:
                os.chmod(f, os.stat(f).st_mode | stat.S_IWRITE)
            except OSError:
                pass
        shutil.rmtree(fdir)
    fdir.mkdir(parents=True, exist_ok=True)

    # ---- 1. config + geometry + materials + loads + BCs + solver + grid ---
    (fdir / "config_v2.yaml").write_text(
        json.dumps(cfg.model_dump(mode="json"), indent=2, sort_keys=True,
                   ensure_ascii=False, default=str), encoding="utf-8")
    write_json(fdir / "geometry.json", {
        "nx": g.nx, "ny": g.ny, "n_nodes": int(g.n_nodes),
        "length_m": cfg.geometry.length, "width_m": cfg.geometry.width,
        "source_nodes": int(g.source.sum()), "cold_nodes": int(g.cold.sum()),
        "design_nodes": int(g.design.sum()),
        "fixed_solid_nodes": int(g.fixed_solid.sum()),
        "fixed_void_nodes": int(g.fixed_void.sum()),
        "eval_surface_nodes": int(g.eval_surface.sum()),
        "meta": {k: (v if isinstance(v, (int, float, str, bool, list, dict, type(None)))
                     else str(v)) for k, v in g.meta.items()},
        "mask_hash": ghash,
    })
    solv = HeatSolver(g, cfg.physics)
    write_json(fdir / "physics.json", {
        "k_solid_W_mK": cfg.physics.k_solid, "k_void_W_mK": cfg.physics.k_void,
        "k_ratio": cfg.physics.k_solid / cfg.physics.k_void,
        "volumetric_heat_W_m3": cfg.physics.volumetric_heat,
        "dirichlet_T_K": cfg.physics.dirichlet_T,
        "ambient_T_K": cfg.physics.ambient_T,
        "convection_enabled": cfg.physics.convection_enabled,
        "convection_h": cfg.physics.convection_h,
        "E_solid_Pa": cfg.physics.E_solid,
        "poisson": cfg.physics.poisson,
        "alpha_per_K": cfg.physics.alpha,
        "rho_solid_kg_m3": getattr(cfg.physics, "rho_solid", None),
        "T_min_K": cfg.physics.dirichlet_T,
        "T_max_operating_K": cfg.physics.dirichlet_T + 60.0,
        "heat_in_W": float(np.sum(solv.source_q)),
        "cell_area_m2": solv.cell_area,
        "p_k": cfg.simp.p_k,
        "note": "material + load + BC snapshot; DEMO / NOT OFFICIAL",
    })
    write_json(fdir / "solver.json", {
        "backend": "native node-centred finite volume (scipy sparse direct)",
        "unknown": "temperature", "interface": "harmonic mean",
        "grid_family": list(cfg.phase6.mesh_nx),
        "objective": cfg.phase6.eval_objective,
        "simp_objective": cfg.simp.objective,
    })
    np.savez_compressed(fdir / "masks.npz", source=g.source, cold=g.cold,
                        design=g.design, fixed_solid=g.fixed_solid,
                        fixed_void=g.fixed_void, eval_surface=g.eval_surface)

    # ---- 2. per-method best structures from a v2 benchmark ----------------
    structures: dict[str, str] = {}
    if bench_dir is not None and Path(bench_dir).exists():
        for f in sorted(Path(bench_dir).glob("design_*.npy")):
            shutil.copy2(f, fdir / f.name)
            structures[f.stem.replace("design_", "")] = _sha256_file(fdir / f.name)
        jf = Path(bench_dir) / "v2_benchmark.json"
        if jf.exists():
            shutil.copy2(jf, fdir / "v2_benchmark.json")
    else:
        log.warning("[freeze-v2] no --bench-dir given: structures/logs not frozen")

    # ---- 3. eight physical diagnostics -----------------------------------
    checks = eight_checks(cfg)
    write_json(fdir / "diagnostics.json", {"checks": checks,
                                           "n_pass": sum(c["status"] == "PASS" for c in checks),
                                           "n_fail": sum(c["status"] == "FAIL" for c in checks)})
    (fdir / "diagnostics.log").write_text(
        "\n".join(f"{c['id']} {c['status']:4s} {c['name']}" for c in checks),
        encoding="utf-8")

    # ---- 4. manifest with per-file hashes --------------------------------
    files = {}
    for f in sorted(fdir.iterdir()):
        if f.is_file() and f.name != "MANIFEST.json":
            files[f.name] = {"sha256_16": _sha256_file(f), "bytes": f.stat().st_size}
    manifest = {
        "provenance": DEMO,
        "freeze_version": FREEZE_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "geometry_hash": ghash,
        "model_versions": {"v2_geometry": g.meta.get("geometry_version"),
                           "v2_physics": "heat_fv_v2",
                           "phase6_eval_objective": cfg.phase6.eval_objective},
        "structures": structures,
        "files": files,
        "immutable": True,
        "policy": ("v3 must never overwrite this directory. Files are set "
                   "read-only; re-freeze with --force only on purpose."),
    }
    write_json(fdir / "MANIFEST.json", manifest)
    for f in fdir.iterdir():
        if f.is_file():
            _readonly(f)
    log.info(f"[freeze-v2] frozen -> {fdir} ({len(files)} files, "
             f"{len(structures)} structures, "
             f"{sum(c['status'] == 'PASS' for c in checks)}/8 checks PASS)")
    return {"frozen_dir": str(fdir), "manifest": manifest, "reused": False,
            "checks": checks}
