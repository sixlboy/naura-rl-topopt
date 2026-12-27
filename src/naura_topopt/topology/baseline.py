"""Phase 4 P0: strict final-solid evaluation baselines (DEMO / NOT OFFICIAL).

Establishes four DIFFERENT reference designs under one identical physics
protocol so that material-layout gains are never confused with "used more
material":

* ``FullSolid``            — every allowed region filled with material.
* ``VolumeMatchedBaseline``— a reproducible random 0/1 layout with the SAME
                             full-field volume fraction as the optimised
                             binary design (no optimisation, seed-fixed).
* ``Original``             — the historical uniform-density starting design.
* ``UniformVolume``        — uniform density at the configured volume fraction
                             (kept for continuity with phase 3's "Original").

All designs are evaluated with :class:`UnifiedEvaluator` (real PDE re-solve,
fixed p_eval / beta_eval).  Every record carries pde_calls, wall_time_seconds,
physics_backend and both continuous / binary objectives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry
from ..physics.evaluation import DesignEvaluation, UnifiedEvaluator
from ..physics.heat import HeatSolver
from ..physics.mechanics import ThermoElasticSolver
from ..runtime import write_json


def full_solid_field(geom: DemoGeometry) -> np.ndarray:
    """Full Solid: solid everywhere allowed, fixed voids preserved."""
    f = np.ones(geom.n_nodes, dtype=float)
    f[geom.fixed_void] = 0.0
    return f


def original_field(cfg: RunConfig, geom: DemoGeometry) -> np.ndarray:
    """Historical 'Original' uniform-density starting design."""
    return geom.design_to_field(
        np.full(geom.n_design, float(cfg.simp.volume_fraction)),
        fill_solid=1.0, fill_void=0.0)


def volume_matched_field(geom: DemoGeometry, target_full_vf: float,
                         seed: int = 0) -> np.ndarray:
    """Reproducible 0/1 layout with a target FULL-FIELD solid fraction.

    The number of solid free-design nodes is solved from
    ``target_full_vf * N == n_fixed_solid + n_solid_free`` and clipped to the
    available free nodes.  Fixed solid/void regions are never touched.
    """
    n = geom.n_nodes
    n_fixed = int(np.sum(geom.fixed_solid))
    n_free = int(geom.n_design)
    want = int(round(float(target_full_vf) * n - n_fixed))
    want = int(np.clip(want, 0, n_free))
    f = np.zeros(n, dtype=float)
    f[geom.fixed_solid] = 1.0
    f[geom.fixed_void] = 0.0
    rng = np.random.default_rng(int(seed))
    free = geom.free_design_idx
    if want > 0:
        pick = rng.choice(free, size=want, replace=False)
        f[pick] = 1.0
    return f


def full_field_volume_fraction(geom: DemoGeometry, binary: np.ndarray) -> float:
    return float(np.mean(np.asarray(binary, dtype=float).ravel()))


@dataclass
class BaselineResult:
    report: dict[str, Any]
    designs: dict[str, DesignEvaluation] = field(default_factory=dict)

    def to_summary_rows(self) -> list[dict[str, Any]]:
        rows = []
        for name, de in self.designs.items():
            b = de.binary
            rows.append({
                "design": name,
                "binary_rmse_K": b.temperature_rmse,
                "temperature_std_K": b.temperature_std,
                "temperature_range_K": b.temperature_range,
                "max_von_mises_stress_Pa": b.max_von_mises_stress,
                "max_displacement_m": b.max_displacement,
                "volume_fraction": b.volume_fraction,
                "feasibility_status": b.final_feasible,
                "pde_calls": de.pde_calls,
                "wall_time_seconds": de.wall_time_seconds,
                "physics_backend": de.physics_backend,
            })
        return rows


def compute_baselines(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                      outdir: str | Path, reference_binary: np.ndarray | None = None,
                      mech: ThermoElasticSolver | None = None,
                      seed: int = 0) -> BaselineResult:
    """Compute the strict reference designs under the unified protocol."""
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    if mech is None:
        mech = ThermoElasticSolver(geom, cfg.physics)
    evaluator = UnifiedEvaluator(cfg, geom, solver, mech=mech,
                                 backend_name="fast_fv_python")

    ref_vf = (full_field_volume_fraction(geom, reference_binary)
              if reference_binary is not None
              else float(np.mean(original_field(cfg, geom))))

    fields: dict[str, np.ndarray] = {
        "FullSolid": full_solid_field(geom),
        "VolumeMatchedBaseline": volume_matched_field(geom, ref_vf, seed=seed),
        "Original": original_field(cfg, geom),
    }
    designs: dict[str, DesignEvaluation] = {}
    for name, rho in fields.items():
        designs[name] = evaluator.evaluate_design(rho, design_id=name)

    report: dict[str, Any] = {
        "provenance": DEMO,
        "physical_model_version": evaluator.model_version,
        "fixed_parameters": {
            "p_eval": evaluator.p_eval, "beta_eval": evaluator.beta_eval,
            "objective": evaluator.objective_kind,
            "reference_full_volume_fraction": ref_vf,
            "reference_source": ("optimised_binary_design" if reference_binary is not None
                                 else "original_field_fallback"),
            "seed": int(seed),
        },
        "rows": BaselineResult({}, designs).to_summary_rows(),
        "note": ("FullSolid / VolumeMatchedBaseline / Original evaluated with the "
                 "SAME unified protocol (real binary PDE re-solve, fixed "
                 "p_eval/beta_eval). VolumeMatched uses the optimised binary "
                 "design's full-field volume so layout gains are not material "
                 "gains. All metrics DEMO / NOT OFFICIAL."),
    }
    write_json(out / "baselines.json", report)
    for name in fields:
        np.save(out / f"baseline_{name}.npy", np.asarray(fields[name]))
    return BaselineResult(report=report, designs=designs)
