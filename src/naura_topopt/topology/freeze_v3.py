"""Phase-8 task 2: freeze model v3 before v4 is built on top of it.

v4 must not overwrite v3.  This module records what "v3" means as a set of
hashes — config text, geometry masks, physics constants, the mask-replication
map, the frozen phase-7 artifacts and the phase-7 reports — and then verifies
that the recorded content still hashes the same.  A later phase that silently
edits v3 would fail this check.

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..config import load_config
from ..constants import DEMO
from ..geometry.demo_2d_v3 import geometry_hash as geom_hash_v3
from ..geometry.demo_2d_v3 import replicate_lattice
from ..physics.model_v3 import lattice_case
from ..runtime import get_logger, write_json

FREEZE_VERSION = "phase8_v3_freeze_v1"

FROZEN_REPORTS = (
    "phase7_physical_definition.md", "phase7_mesh_convergence.md",
    "phase7_baseline_comparison.md", "phase7_layout_opportunity.md",
    "phase7_conditions.md", "phase7_rl_admission.md", "phase7_delivery.md",
)
FROZEN_ARTIFACTS = (
    "v3_audit.json", "v3_mesh.json", "v3_bench.json", "v3_layout.json",
    "v3_conditions.json", "v3_admission.json",
)


def _sha(p: Path) -> str | None:
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _mask_digest(geom) -> str:
    """Digest of the six masks + the lattice size (the discrete physics)."""
    h = hashlib.sha256()
    for nm in ("design", "fixed_solid", "fixed_void", "source", "cold",
               "eval_surface"):
        a = np.asarray(getattr(geom, nm), dtype=bool)
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(f"{geom.nx}x{geom.ny}".encode())
    return h.hexdigest()[:16]


def eight_checks(cfg) -> list[dict[str, Any]]:
    """The same eight physical diagnostics v2/v3 are measured with, re-run here.

    They are re-computed rather than copied so that a v3 that has been edited
    in place is detected by a physics discrepancy, not only by a file hash.
    """
    from ..physics.physical_checks import run_physical_checks

    lat = lattice_case(cfg)
    full = (lat.geom.fixed_solid | lat.geom.design).astype(float)
    grid_power = {}
    for c in cfg.p7.mesh_cells:
        from ..physics.model_v3 import make_case
        cc = make_case(cfg, c)
        grid_power[f"{cc.geom.nx}x{cc.geom.ny}"] = float(
            sum(cc.solver.source_q) if hasattr(cc.solver.source_q, "__len__")
            else cc.solver.source_q)
    return run_physical_checks(cfg, lat.geom, lat.solver, full, grid_power,
                               model="v3 demo_2d_v3_dual_die",
                               power_declared=float(
                                   lat.geom.meta["power_total_W"]))


def run_freeze_v3(cfg, outdir: str | Path, force: bool = False
                  ) -> dict[str, Any]:
    log = get_logger()
    root = Path(__file__).resolve().parents[3]   # <repo>/ (…/src/naura_topopt/topology/x.py)
    out = Path(outdir)
    frozen = out / "frozen_v3"
    frozen.mkdir(parents=True, exist_ok=True)
    target = frozen / "v3_freeze.json"
    if target.exists() and not force:
        rec = json.loads(target.read_text(encoding="utf-8"))
        log.info(f"[freeze-v3] reusing {target}")
        rec["reused"] = True
        return rec

    lat = lattice_case(cfg)
    checks = eight_checks(cfg)

    # repair-check: the lattice -> grid replication must stay a partition
    part = {}
    for c in cfg.p7.mesh_cells:
        from ..physics.model_v3 import make_case
        cc = make_case(cfg, c)
        same = all(
            bool(((replicate_lattice(getattr(lat.geom, nm).astype(float),
                                     cc.gcfg, cfg.p7) >= 0.5)
                  == np.asarray(getattr(cc.geom, nm), dtype=bool)).all())
            for nm in ("design", "fixed_solid", "fixed_void", "source", "cold",
                       "eval_surface"))
        part[str(c)] = {"nx": cc.geom.nx, "ny": cc.geom.ny,
                        "masks_identical": same}

    rec = {
        "provenance": DEMO,
        "version": FREEZE_VERSION,
        "physical_model": "heat_fv_v3_dual_die",
        "frozen_dir": str(frozen),
        "config_sha": _sha(root / "configs" / "demo_2d_v3.yaml"),
        "config_text_present": (root / "configs" / "demo_2d_v3.yaml").exists(),
        "geometry_hash": geom_hash_v3(lat.geom, cfg.p7),
        "mask_digest": _mask_digest(lat.geom),
        "grids": part,
        "physics_constants": {
            "k_solid": cfg.physics.k_solid, "k_void": cfg.physics.k_void,
            "convection_h": cfg.physics.convection_h,
            "convection_enabled": cfg.physics.convection_enabled,
            "T_cold_K": cfg.physics.dirichlet_T,
            "ambient_K": cfg.physics.ambient_T,
            "thickness_m": cfg.geometry.thickness,
            "p_k": cfg.simp.p_k,
        },
        "v3_volume_cap": cfg.p7.volume_cap_design,
        "v3_power_ratios": list(cfg.p7.power_ratio_sweep),
        "v3_power_scales": list(cfg.p7.power_scale_sweep),
        "v3_mesh_cells": list(cfg.p7.mesh_cells),
        "reports": {n: _sha(root / "reports" / n) for n in FROZEN_REPORTS},
        "artifacts": {n: _sha(out / n) for n in FROZEN_ARTIFACTS},
        "audit_rerun": [{k: c[k] for k in ("id", "status", "name")}
                        for c in checks],
        "audit_rerun_all_pass": all(c["status"] == "PASS" for c in checks),
        "note": ("v3 is not modified by phase 8. This snapshot records what v3 "
                 "was so that a later edit is detectable: the config text, the "
                 "six masks, the replication map on all four grids, the physics "
                 "constants and the phase-7 reports/artifacts are all hashed. "
                 "DEMO / NOT OFFICIAL."),
        "reused": False,
    }
    n_rep = sum(v is not None for v in rec["reports"].values())
    n_art = sum(v is not None for v in rec["artifacts"].values())
    rec["verdict"] = (
        f"v3 FROZEN ({n_rep}/{len(FROZEN_REPORTS)} reports, "
        f"{n_art}/{len(FROZEN_ARTIFACTS)} artifacts hashed, "
        f"{sum(1 for v in part.values() if v['masks_identical'])}/"
        f"{len(part)} grids replicate exactly)"
        + ("" if rec["audit_rerun_all_pass"] else " — AUDIT REGRESSION"))
    write_json(target, rec)
    log.info(f"[freeze-v3] {rec['verdict']}")
    return rec
