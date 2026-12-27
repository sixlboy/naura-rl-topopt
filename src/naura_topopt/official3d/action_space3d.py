"""Low-dimensional continuous action spaces for a future SAC policy.

No training happens here.  This module only proves that a small continuous
vector can create *different* legal 3-D topologies from the initial billet:

``rbf``      multi-scale radial-basis material field; ``n`` coefficients in
             [-1, 1] placed on a coarse 3-D lattice (two spatial scales);
``local``    compact-support local basis functions on coarse blocks;
``neural``   a small implicit material network: a latent vector modulates a
             fixed random feature layer, producing a 3-D field.  No weights
             are learned here -- the interface is ready for SAC to supply a
             policy output as the latent vector.

Every action is *materialised* through
:func:`global_moves3d.implicit_field_update`, which thresholds the field to an
exact integer cell count and repairs electrode/connectivity constraints.  The
result records the action vector, the concrete voxel change, the repair work,
and both geometry hashes, so "different action -> same structure" is measured
and reported rather than silently tolerated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import global_moves3d as GM
from . import voxel as VX
from .spec import OfficialSpec, default_spec
from ..visualization.constraint_status import geometry_hash


# ---------------------------------------------------------------------------
class ContinuousActionSpace:
    """Base class: ``z -> scalar field on the voxel grid``."""

    name = "base"
    bounds = (-1.0, 1.0)

    def __init__(self, shape: tuple[int, int, int], *, spec: OfficialSpec | None = None):
        self.shape = tuple(int(v) for v in shape)
        self.spec = spec or default_spec()
        self.dim = 0
        self._coords: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    @property
    def coords(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._coords is None:
            self._coords = tuple(np.asarray(a, float)
                                 for a in np.indices(self.shape))
        return self._coords

    @property
    def action_dim(self) -> int:
        return self.dim

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        lo, hi = self.bounds
        return rng.uniform(lo, hi, size=self.dim)

    def field(self, action: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def describe(self, action: np.ndarray) -> dict:
        z = np.asarray(action, float)
        return {"space": self.name, "dim": self.dim,
                "norm": float(np.linalg.norm(z)),
                "min": float(z.min()) if z.size else None,
                "max": float(z.max()) if z.size else None}


class MultiScaleRBF(ContinuousActionSpace):
    """Multi-scale RBF material field: one coefficient per coarse centre."""

    name = "multiscale_rbf"

    def __init__(self, shape: tuple[int, int, int], *, spec=None,
                 levels: int = 2, coarse: int = 3, sigma_cells: float = 2.2):
        super().__init__(shape, spec=spec)
        nx, ny, nz = shape
        centres: list[tuple[int, int, int, float]] = []
        for level in range(int(levels)):
            scale = coarse * (2 ** level)
            sigma = sigma_cells * (0.6 ** level)
            for i in np.linspace(2, nx - 3, max(2, coarse)).astype(int):
                for j in np.linspace(2, ny - 3, max(2, coarse)).astype(int):
                    for k in np.linspace(2, nz - 3, max(2, coarse * 2)).astype(int):
                        centres.append((int(i), int(j), int(k), float(sigma)))
        self.centres = centres
        self.dim = len(centres)

    def field(self, action: np.ndarray) -> np.ndarray:
        z = np.asarray(action, float)
        if z.shape != (self.dim,):
            raise ValueError(f"action must have shape ({self.dim},), got {z.shape}")
        X, Y, Z = self.coords
        out = np.zeros(self.shape, float)
        for (cx, cy, cz, sigma), a in zip(self.centres, z):
            r2 = (X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2
            out += float(a) * np.exp(-r2 / (2.0 * sigma ** 2))
        # a mild axial bias keeps the pads reachable; it is geometry, not a
        # preferred final shape, and is identical for all actions
        out += 0.15 * np.exp(-((X - (self.shape[0] - 1) / 2) ** 2 +
                               (Y - (self.shape[1] - 1) / 2) ** 2) /
                              (2.0 * (min(self.shape[:2]) / 3.0) ** 2))
        return out


class LocalBasisField(ContinuousActionSpace):
    """Compact-support cosine windows on coarse blocks."""

    name = "local_basis"

    def __init__(self, shape: tuple[int, int, int], *, spec=None,
                 blocks: tuple[int, int, int] = (3, 3, 4)):
        super().__init__(shape, spec=spec)
        self.blocks = tuple(int(v) for v in blocks)
        self.dim = int(np.prod(self.blocks))

    def field(self, action: np.ndarray) -> np.ndarray:
        z = np.asarray(action, float)
        if z.shape != (self.dim,):
            raise ValueError(f"action must have shape ({self.dim},), got {z.shape}")
        X, Y, Z = self.coords
        out = np.zeros(self.shape, float)
        idx = 0
        for bi in range(self.blocks[0]):
            ci = (bi + 0.5) * self.shape[0] / self.blocks[0]
            wi = np.cos(np.clip((X - ci) / (self.shape[0] / self.blocks[0]), -1, 1)
                        * np.pi / 2) ** 2
            for bj in range(self.blocks[1]):
                cj = (bj + 0.5) * self.shape[1] / self.blocks[1]
                wj = np.cos(np.clip((Y - cj) / (self.shape[1] / self.blocks[1]),
                                    -1, 1) * np.pi / 2) ** 2
                for bk in range(self.blocks[2]):
                    ck = (bk + 0.5) * self.shape[2] / self.blocks[2]
                    wk = np.cos(np.clip((Z - ck) / (self.shape[2] / self.blocks[2]),
                                        -1, 1) * np.pi / 2) ** 2
                    out += float(z[idx]) * wi * wj * wk
                    idx += 1
        return out


class ImplicitNeuralField(ContinuousActionSpace):
    """Latent-to-field interface for an implicit material network.

    ``forward`` maps ``(coords, latent) -> field``.  The default implementation
    is a fixed random-feature network: it is intentionally *untrained* and is
    only an interface test.  SAC may replace it with a learned network and pass
    its latent vector through :meth:`field` unchanged.
    """

    name = "implicit_neural"

    def __init__(self, shape: tuple[int, int, int], *, spec=None,
                 latent_dim: int = 8, hidden: int = 48, seed: int = 0):
        super().__init__(shape, spec=spec)
        self.latent_dim = int(latent_dim)
        self.dim = self.latent_dim
        rng = np.random.default_rng(seed)
        X, Y, Z = self.coords
        nx, ny, nz = shape
        pts = np.stack([X.ravel() / nx, Y.ravel() / ny, Z.ravel() / nz], axis=1)
        self.W1 = rng.normal(size=(3, hidden)) / np.sqrt(3)
        self.b1 = rng.normal(size=hidden) * 0.1
        self.W2 = rng.normal(size=(self.latent_dim, hidden)) / np.sqrt(
            max(self.latent_dim, 1))
        self._pts = pts

    @property
    def forward(self) -> Callable[[np.ndarray], np.ndarray]:
        """Return the untrained network as a callable of the latent vector."""
        def _net(latent: np.ndarray) -> np.ndarray:
            z = np.asarray(latent, float)
            if z.shape != (self.latent_dim,):
                raise ValueError(f"latent must have shape ({self.latent_dim},)")
            h = np.tanh(self._pts @ self.W1 + self.b1)
            f = (h @ (z @ self.W2)) / np.sqrt(max(self.W2.shape[1], 1))
            return f.reshape(self.shape)
        return _net

    def field(self, action: np.ndarray) -> np.ndarray:
        return self.forward(action)


# ---------------------------------------------------------------------------
@dataclass
class Realisation:
    """An action, its material field, and the concrete topology it produced."""

    space: str
    action: list[float]
    action_info: dict
    status: str                       # OK / NO_LEGAL_MATERIALISATION
    hash_before: str
    hash_after: str
    n_cells_before: int
    n_cells_after: int
    n_cells_changed: int
    move: dict | None
    field_min: float | None = None
    field_max: float | None = None
    seconds: float = 0.0

    @property
    def changes_topology(self) -> bool:
        return self.hash_before != self.hash_after

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in (
            "space", "action", "action_info", "status", "hash_before",
            "hash_after", "n_cells_before", "n_cells_after",
            "n_cells_changed", "move", "field_min", "field_max", "seconds")}
        d["changes_topology"] = self.changes_topology
        return d


def initial_grid(spec: OfficialSpec | None = None) -> VX.VoxelGrid:
    """Same initial billet / full envelope as Phase 9s -- one shared definition."""
    spec = spec or default_spec()
    h = spec.solve_resolution_m
    g = VX.solid_cylinder(h, spec.diameter_m, spec.height_m,
                          spec.envelope_diameter_m, spec.electrode_radius_m)
    env = VX.cylinder_envelope(h, spec.diameter_m, spec.height_m,
                               spec.envelope_diameter_m, spec.electrode_radius_m)
    g.meta["designable"] = np.asarray(env, bool) & ~np.asarray(g.meta["fixed"], bool)
    g.meta["kind"] = "official_initial_billet"
    return g


def _make_space(name: str, shape, spec) -> ContinuousActionSpace:
    if name == "rbf":
        return MultiScaleRBF(shape, spec=spec)
    if name == "local":
        return LocalBasisField(shape, spec=spec)
    if name == "neural":
        return ImplicitNeuralField(shape, spec=spec)
    raise ValueError(f"unknown continuous action space {name!r}")


def realise_action(grid: VX.VoxelGrid, space: ContinuousActionSpace,
                   action: np.ndarray, *, spec: OfficialSpec | None = None,
                   voltage: float = 100.0) -> Realisation:
    import time as _t
    t0 = _t.perf_counter()
    spec = spec or default_spec()
    f = np.asarray(space.field(action), float)
    h0 = geometry_hash(grid)
    rng = np.random.default_rng(abs(hash(bytes(np.asarray(action, float)))) % (2 ** 32))
    mv = GM.implicit_field_update(
        grid, f, rng, voltage=voltage,
        target_cells=int(grid.n_cells))
    dt = _t.perf_counter() - t0
    if mv is None:
        return Realisation(
            space=space.name, action=[float(v) for v in np.asarray(action, float)],
            action_info=space.describe(action), status="NO_LEGAL_MATERIALISATION",
            hash_before=h0, hash_after=h0, n_cells_before=int(grid.n_cells),
            n_cells_after=int(grid.n_cells), n_cells_changed=0, move=None,
            field_min=float(f.min()), field_max=float(f.max()), seconds=dt)
    g1 = GM.apply_global(grid, mv)
    return Realisation(
        space=space.name, action=[float(v) for v in np.asarray(action, float)],
        action_info=space.describe(action), status="OK",
        hash_before=h0, hash_after=geometry_hash(g1),
        n_cells_before=int(grid.n_cells), n_cells_after=int(g1.n_cells),
        n_cells_changed=len(mv.removed), move=mv.as_dict(),
        field_min=float(f.min()), field_max=float(f.max()), seconds=dt)


def diversity_probe(grid: VX.VoxelGrid, *, space: str = "rbf", n: int = 12,
                    seed: int = 0, spec: OfficialSpec | None = None) -> dict:
    """Measure whether different action vectors yield different structures."""
    spec = spec or default_spec()
    sp = _make_space(space, grid.shape, spec)
    rng = np.random.default_rng(seed)
    rows: list[Realisation] = []
    for _ in range(int(n)):
        action = sp.sample(rng)
        rows.append(realise_action(grid, sp, action, spec=spec))
    hashes = [r.hash_after for r in rows]
    changes = [r for r in rows if r.changes_topology]
    sizes = [r.n_cells_changed for r in changes]
    return {
        "space": space, "action_dim": sp.dim, "n_actions": len(rows),
        "n_legal": sum(r.status == "OK" for r in rows),
        "n_changed_topology": len(changes),
        "n_unique_hashes": len(set(hashes)),
        "unique_hash_fraction": len(set(hashes)) / max(len(rows), 1),
        "cells_changed_min": min(sizes) if sizes else None,
        "cells_changed_max": max(sizes) if sizes else None,
        "mean_cells_changed": float(np.mean(sizes)) if sizes else 0.0,
        "note": ("a legal action is not required to change the voxels: the "
                 "same threshold set is a real outcome.  The probe reports "
                 "the rate instead of hiding it."),
        "rows": [r.as_dict() for r in rows],
    }
