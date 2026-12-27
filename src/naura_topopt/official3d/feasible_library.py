"""Physics-verified feasible-structure experience library (v4).

This module stores REAL three-dimensional structures together with the REAL
physics that was solved for them.  It is deliberately independent of the RL
agent: nothing here is a reward, a learned model, or a synthetic geometry.

Trust is never implied by storage.  Every record carries an explicit grading
from :data:`GRADINGS` and a per-channel trust map.  A candidate only becomes
``PHYSICALLY_FEASIBLE`` when every channel required by the caller has been
solved and labelled; the S1 seed stays
``PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS`` because its envelope and
endpoint electrode area are not official quantities.

Artifacts (all under ``root``, default ``data/feasible_library``)::

    index.json              one JSON object per candidate
    <candidate_id>/mask.npy boolean design-lattice mask
    <candidate_id>/meta.json geometry + assumption provenance

The design-lattice mask is always the 0.1 mm integer-volume lattice; coarse
solve lattices are recorded as metadata, never substituted for the design.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import feasibility as FE
from . import multires3d as MR
from . import spec as SP
from .voxel import VoxelGrid

GRADINGS = (
    "THEORETICAL",
    "NUMERICALLY_SOLVED",
    "PHYSICALLY_FEASIBLE",
    "UNVERIFIED",
)

DEFAULT_ROOT = Path("data/feasible_library")


def geometry_hash(mask: np.ndarray, h: float,
                  origin: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> str:
    """Content hash of the actual boolean geometry (not of a description)."""
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    payload = m.tobytes() + f"|h={h:.12g}|origin={origin!r}".encode("ascii")
    return hashlib.sha256(payload).hexdigest()[:20]


def config_hash(payload: dict[str, Any]) -> str:
    """Canonical JSON hash of a physics configuration."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:20]


@dataclass
class CandidateRecord:
    candidate_id: str
    source: str
    geometry_hash: str
    mask_path: str
    mesh_m: float
    shape: list[int]
    n_cells: int
    volume_m3: float
    analytic_volume_m3: float
    design_cells: int
    exact_volume: bool
    n_components: int
    electrode_blobs: dict[str, Any] = field(default_factory=dict)
    electrode_basis: str = "UNVERIFIED"
    envelope_basis: str = "UNVERIFIED"
    physics_config_hash: str = "UNVERIFIED"
    steady: dict[str, Any] = field(default_factory=dict)
    transient: dict[str, Any] = field(default_factory=dict)
    radiation: dict[str, Any] = field(default_factory=dict)
    lifetime: dict[str, Any] = field(default_factory=dict)
    geometry_checks: dict[str, Any] = field(default_factory=dict)
    grading: str = "UNVERIFIED"
    trust: dict[str, Any] = field(default_factory=dict)
    pde_cost: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    created_at: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class FeasibleLibrary:
    """Append-only-on-write library keyed by ``candidate_id``."""

    def __init__(self, root: str | Path = DEFAULT_ROOT):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.records: dict[str, CandidateRecord] = {}
        if self.index_path.exists():
            for row in json.loads(self.index_path.read_text(encoding="utf-8")):
                rec = CandidateRecord(**row)
                self.records[rec.candidate_id] = rec

    # -- geometry ----------------------------------------------------------
    def add_grid(self, grid: VoxelGrid, *, candidate_id: str, source: str,
                 spec: SP.OfficialSpec | None = None,
                 electrode_basis: str = "UNVERIFIED",
                 envelope_basis: str = "UNVERIFIED",
                 notes: list[str] | None = None) -> CandidateRecord:
        spec = spec or SP.default_spec()
        cid = str(candidate_id)
        folder = self.root / cid
        folder.mkdir(parents=True, exist_ok=True)
        mask_path = folder / "mask.npy"
        np.save(mask_path, np.ascontiguousarray(grid.mask, dtype=bool))
        ghash = geometry_hash(grid.mask, grid.h, grid.origin)
        design_cells = int(MR.design_grid(spec).n_cells)
        n = int(grid.mask.sum())
        meta = {
            "candidate_id": cid,
            "source": source,
            "geometry_hash": ghash,
            "mesh_m": grid.h,
            "origin_m": list(grid.origin),
            "shape": list(grid.shape),
            "n_cells": n,
            "electrode_basis": electrode_basis,
            "envelope_basis": envelope_basis,
            "grid_meta": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                          for k, v in grid.meta.items()},
        }
        (folder / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        rec = CandidateRecord(
            candidate_id=cid,
            source=source,
            geometry_hash=ghash,
            mask_path=f"{cid}/mask.npy",
            mesh_m=float(grid.h),
            shape=list(grid.shape),
            n_cells=n,
            volume_m3=float(grid.volume),
            analytic_volume_m3=float(math.pi * (0.5 * spec.diameter_m) ** 2
                                     * spec.height_m),
            design_cells=design_cells,
            exact_volume=bool(n == design_cells),
            n_components=int(grid.meta.get("volume_projection", {}).get(
                "n_components", -1)),
            electrode_basis=electrode_basis,
            envelope_basis=envelope_basis,
            created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            notes=list(notes or []),
        )
        self.records[cid] = rec
        self.save()
        return rec

    def load_grid(self, candidate_id: str) -> VoxelGrid:
        rec = self.records[candidate_id]
        meta = json.loads((self.root / candidate_id / "meta.json").read_text(
            encoding="utf-8"))
        mask = np.load(self.root / rec.mask_path)
        return VoxelGrid(mask, rec.mesh_m, tuple(meta.get("origin_m", (0, 0, 0))),
                         meta.get("grid_meta"))

    # -- physics channels --------------------------------------------------
    def update(self, candidate_id: str, **sections: Any) -> CandidateRecord:
        rec = self.records[candidate_id]
        known = {"steady", "transient", "radiation", "lifetime",
                 "geometry_checks", "trust", "pde_cost", "notes", "grading",
                 "electrode_blobs", "physics_config_hash"}
        for key, value in sections.items():
            if key not in known:
                raise KeyError(f"unknown library section: {key}")
            if key == "notes" and isinstance(value, list):
                rec.notes.extend(str(v) for v in value)
            else:
                setattr(rec, key, value)
        self.save()
        return rec

    def save(self) -> None:
        rows = [self.records[k].to_json() for k in sorted(self.records)]
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(self.index_path)

    def summary(self) -> list[dict[str, Any]]:
        out = []
        for cid in sorted(self.records):
            r = self.records[cid]
            steady = r.steady or {}
            out.append({
                "candidate_id": cid,
                "source": r.source,
                "geometry_hash": r.geometry_hash,
                "n_cells": r.n_cells,
                "exact_volume": r.exact_volume,
                "grading": r.grading,
                "R_Ohm": steady.get("resistance_Ohm"),
                "T_max_K": steady.get("T_max_K"),
                "P_net_band1_W": ((r.radiation or {}).get("P_net_band1_W")
                                  or steady.get("P_rad_band1_W")),
                "P_electric_W": steady.get("power_W"),
                "safety_margin_K": steady.get("safety_margin_K"),
                "steady_status": steady.get("status"),
                "physical_flags": list(steady.get("physical_flags") or []),
                "trust": r.trust,
            })
        return out


def build_s1_design_grid(spec: SP.OfficialSpec | None = None) -> tuple[VoxelGrid, dict]:
    """The canonical S1: 8x8x15 mm box serpentine on the 0.1 mm design lattice.

    This is exactly the geometry used by ``scripts/coupled_series_case.py``.
    The integer-volume projection is part of the structure definition; a
    caller may not skip it and still call the result S1.
    """
    spec = spec or SP.default_spec()
    g = FE.boustrophedon(
        spec.design_resolution_m, 8e-3, 8e-3, spec.height_m,
        0.2e-3, 0.4e-3, envelope="box", envelope_diameter=8e-3)
    target = int(MR.design_grid(spec).n_cells)
    gp, proj = g.match_cell_count(target, freeze=g.meta["fixed"])
    return gp, {
        "parameters": {
            "wire_m": 0.2e-3, "pitch_m": 0.4e-3,
            "envelope": "box", "envelope_diameter_m": 8e-3,
            "design_resolution_m": spec.design_resolution_m,
        },
        "volume_projection": proj,
        "original_meta": {
            "kind": g.meta.get("kind"),
            "electrode_basis": g.meta.get("electrode_basis"),
            "electrode_endpoints_xy_cells": g.meta.get(
                "electrode_endpoints_xy_cells"),
            "path_length_m": g.meta.get("path_length_m"),
        },
        "assumptions": [
            "D8_BOX_ENVELOPE_UNVERIFIED",
            "ENDPOINT_ELECTRODE_AREA_UNVERIFIED",
            "ELECTRODE_CONDUCTION_NOT_MODELLED",
        ],
    }


def seed_s1(root: str | Path = DEFAULT_ROOT,
            spec: SP.OfficialSpec | None = None) -> CandidateRecord:
    """Create or refresh the S1 seed.  Existing physics channels are kept."""
    lib = FeasibleLibrary(root)
    grid, provenance = build_s1_design_grid(spec)
    if "s1_series_box" in lib.records:
        old = lib.records["s1_series_box"]
        rec = lib.add_grid(
            grid, candidate_id="s1_series_box",
            source="FE.boustrophedon + exact integer volume projection",
            spec=spec,
            electrode_basis=str(provenance["original_meta"].get(
                "electrode_basis", "UNVERIFIED")),
            envelope_basis="D8_BOX_ENVELOPE_UNVERIFIED",
            notes=old.notes or ["v3 coupled_series_case seed"],
        )
        rec.steady = old.steady
        rec.transient = old.transient
        rec.radiation = old.radiation
        rec.lifetime = old.lifetime
        rec.trust = old.trust
        rec.pde_cost = old.pde_cost
        rec.grading = old.grading
        rec.electrode_blobs = old.electrode_blobs
        rec.physics_config_hash = old.physics_config_hash
        lib.save()
    else:
        rec = lib.add_grid(
            grid, candidate_id="s1_series_box",
            source="FE.boustrophedon + exact integer volume projection",
            spec=spec,
            electrode_basis=str(provenance["original_meta"].get(
                "electrode_basis", "UNVERIFIED")),
            envelope_basis="D8_BOX_ENVELOPE_UNVERIFIED",
            notes=["v3 coupled_series_case seed",
                   "PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS only"],
        )
    lib.update("s1_series_box", geometry_checks=provenance)
    return lib.records["s1_series_box"]
