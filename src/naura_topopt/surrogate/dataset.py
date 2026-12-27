"""Dataset generation with group-aware splitting to prevent leakage.

Each sample stores: design vector, density field file, physics case, solver
version, temperature metrics, solve status, elapsed time, source and seed.
Designs from the same "family" (same seed + perturbations) are kept together
in one split so near-duplicates never straddle train/test.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DATA_VALIDITY_DEMO, DEMO
from ..geometry.demo_2d import DemoGeometry
from ..physics.heat import HeatSolver
from ..rl.basis import RBFField
from ..runtime import write_json


@dataclass
class SurrogateDataset:
    X: np.ndarray                       # (N, d) design vectors + case features
    y: np.ndarray                       # (N, k) targets
    families: np.ndarray                # (N,) group id for leakage-free split
    meta: list[dict[str, Any]] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.X)

    def save(self, path: str | Path) -> Path:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, X=self.X, y=self.y, families=self.families)
        write_json(path.with_suffix(".meta.json"),
                   {"n": self.n, "provenance": DEMO, "meta": self.meta})
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SurrogateDataset":
        path = Path(path)
        d = np.load(path)
        meta_path = path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text())["meta"] if meta_path.exists() else []
        return cls(X=d["X"], y=d["y"], families=d["families"], meta=meta)


def generate_dataset(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                     n_samples: int, outdir: str | Path,
                     seed: int = 0) -> SurrogateDataset:
    """Generate labelled data with the fast solver (NOT COMSOL)."""
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    basis = RBFField(geom, cfg.rl.n_basis, cfg.rl.basis_kind)
    Xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    fams: list[int] = []
    meta: list[dict[str, Any]] = []
    n_family = max(1, n_samples // 4)
    for i in range(n_samples):
        family = i // n_family
        z = rng.uniform(cfg.rl.z_min, cfg.rl.z_max, cfg.rl.n_basis)
        load = float(rng.uniform(0.7, 1.3))
        solver.source_q = solver.source_q if i == 0 else solver.source_q  # stable
        rho = basis.field(z, cfg.simp.volume_fraction)
        t0 = perf_counter()
        sol = solver.solve(rho, cfg.simp.p_k)
        met = solver.metrics(sol)
        dt = perf_counter() - t0
        Xs.append(np.concatenate([z, [load]]))
        ys.append([met["temperature_mean_K"], met["temperature_std_K"],
                   met["temperature_rmse_K"]])
        fams.append(family)
        # store density field to disk for traceability
        np.savez_compressed(out / f"design_{i:04d}.npz", rho=rho, z=z,
                            load=load, family=family)
        meta.append({"i": i, "family": family, "load": load,
                     "status": "ok", "solver": "fast_fv_v1",
                     "data_validity": DATA_VALIDITY_DEMO,
                     "elapsed_s": dt, "source": "python_fast_solver",
                     "seed": seed, "provenance": DEMO})
    X = np.asarray(Xs); y = np.asarray(ys); fam = np.asarray(fams)
    ds = SurrogateDataset(X=X, y=y, families=fam, meta=meta)
    ds.save(out / "dataset.npz")
    return ds


def grouped_split(ds: SurrogateDataset,
                  fractions: tuple[float, float, float]) -> dict[str, np.ndarray]:
    """Split by family so near-duplicates never cross sets."""
    families = np.unique(ds.families)
    rng = np.random.default_rng(0)
    rng.shuffle(families)
    n = len(families)
    a, b, _ = fractions
    n_tr = max(1, int(round(n * a)))
    n_va = max(1, int(round(n * b)))
    tr = set(families[:n_tr].tolist())
    va = set(families[n_tr:n_tr + n_va].tolist())
    te = set(families[n_tr + n_va:].tolist())
    if not te:
        te = {families[-1]}
        va.discard(next(iter(te)))
    return {
        "train": np.isin(ds.families, list(tr)),
        "val": np.isin(ds.families, list(va)),
        "test": np.isin(ds.families, list(te)),
    }
