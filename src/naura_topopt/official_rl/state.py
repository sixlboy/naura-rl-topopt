"""Three-dimensional state encoding (task 6.1 of the brief).

The observation fed to any policy network is a *downsampled multi-channel
3-D field*, never a flattened full-resolution voxel vector:

channels
  0  material occupancy            (always valid)
  1  electrode pad mask            (always valid)
  2  local conductor thickness     (EDT of the solid, always valid)
  3  local void gap                (EDT of the void, always valid)
  4  current density magnitude     (L2, SCREEN_ONLY, masked when absent)
  5  Joule heat density            (L2, SCREEN_ONLY, masked when absent)
  6  temperature                   (L3 official, masked when absent)
  7  validity mask                 (1 where the channel stack is physical)

A coarse and a medium pyramid level are provided so a light 3-D CNN can
consume multi-scale features.  A compact scalar physics vector carries the
global quantities (resistance, tortuosity, volume error, ...) with a
companion validity mask: missing physics stays masked, never zero-filled.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

# channel layout (fixed contract)
N_CHANNELS = 8
CH_OCC, CH_ELEC, CH_THICK, CH_GAP = 0, 1, 2, 3
CH_CURRENT, CH_JOULE, CH_TEMP, CH_VALID = 4, 5, 6, 7
CHANNEL_NAMES = ("occupancy", "electrode", "conductor_thickness",
                 "void_gap", "current_density", "joule_heat", "temperature",
                 "field_validity")

# pyramid levels: (name, target shape along (x, y, z))
PYRAMID_LEVELS = {"coarse": (8, 8, 16), "medium": (16, 16, 32)}

SCALARS = (
    "R_cold_screen_Ohm", "tortuosity", "volume_error_cells",
    "min_conductor_width_cells", "min_gap_cells", "n_components",
    "min_xy_branches",
)
N_SCALARS = len(SCALARS) + 4      # + T_max_K, safety_margin_K, n_pde, steps


@dataclass
class StateEncoding:
    fields: dict[str, np.ndarray]         # level -> (C, x, y, z) float32
    scalars: np.ndarray                   # (N_SCALARS,) float32
    scalar_mask: np.ndarray               # (N_SCALARS,) bool, True = valid
    scalar_keys: tuple[str, ...]
    n_cells: int
    geometry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {"shapes": {k: list(v.shape) for k, v in self.fields.items()},
                "scalars": self.scalars.tolist(),
                "scalar_mask": self.scalar_mask.tolist(),
                "scalar_keys": list(self.scalar_keys),
                "n_cells": self.n_cells,
                "geometry_hash": self.geometry_hash,
                "n_valid_scalars": int(self.scalar_mask.sum())}


def _edt(mask: np.ndarray) -> np.ndarray:
    """Distance transform of a binary field, in cells."""
    if not mask.any():
        return np.zeros(mask.shape, np.float32)
    d = ndimage.distance_transform_edt(mask)
    return d.astype(np.float32)


def _block_pool(volume: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Separable mean-pool a (C, ...) field to a target spatial shape."""
    cur = volume.astype(np.float32)
    for ax in range(1, volume.ndim):
        src, dst = int(cur.shape[ax]), int(shape[ax - 1])
        if src < dst:
            # upsampling is not expected; keep nearest replication
            idx = np.linspace(0, src, dst + 1).round().astype(int)
            blocks = [cur[(slice(None),) * ax + (slice(a, max(a + 1, b)),)]
                      for a, b in zip(idx[:-1], idx[1:])]
            cur = np.concatenate(blocks, axis=ax)
            continue
        edges = np.linspace(0, src, dst + 1).round().astype(int)
        edges = np.maximum.accumulate(edges)          # monotone, no empty bins
        blocks = []
        for a, b in zip(edges[:-1], edges[1:]):
            take = max(b - a, 1)
            sl = [slice(None)] * cur.ndim
            sl[ax] = slice(a, a + take)
            blocks.append(cur[tuple(sl)].mean(axis=ax))
        cur = np.stack(blocks, axis=ax).astype(np.float32)
    return cur


def encode_state(grid, *, evaluation=None,
                 current_density: np.ndarray | None = None,
                 joule_heat: np.ndarray | None = None,
                 temperature: np.ndarray | None = None,
                 fields: tuple[str, ...] = ("coarse", "medium")) -> StateEncoding:
    """Build the multi-channel, multi-scale observation.

    Any absent physical field leaves its channel zero AND the validity
    channel off at those positions -- masked, never fabricated.
    """
    mask = np.asarray(grid.mask, bool)
    fixed = np.asarray(grid.meta.get("fixed", np.zeros(mask.shape, bool)), bool)

    thick = _edt(mask) / max(mask.shape[0], 1)      # normalised thickness
    void = ~mask
    gap = _edt(void) / max(mask.shape[0], 1) if void.any() else np.zeros(
        mask.shape, np.float32)

    cur = (current_density if current_density is not None
           else np.zeros(mask.shape, np.float32))
    jou = (joule_heat if joule_heat is not None
           else np.zeros(mask.shape, np.float32))
    tmp = (temperature if temperature is not None
           else np.zeros(mask.shape, np.float32))
    have_cur = current_density is not None
    have_jou = joule_heat is not None
    have_tmp = temperature is not None
    # validity channel: 1 where the physics channels are trustworthy;
    # geometry-only state -> physics channels are masked
    phys_valid = np.zeros(mask.shape, np.float32)
    if (have_cur and have_jou) or have_tmp:
        phys_valid = np.ones(mask.shape, np.float32)

    stack = np.stack([mask.astype(np.float32),
                      fixed.astype(np.float32),
                      np.clip(thick, 0.0, 1.0),
                      np.clip(gap, 0.0, 1.0),
                      np.tanh(cur * 1e-8) if have_cur else np.zeros(
                          mask.shape, np.float32),
                      np.tanh(jou * 1e-6) if have_jou else np.zeros(
                          mask.shape, np.float32),
                      np.clip((tmp - 300.0) / 3000.0, 0.0, 2.0) if have_tmp
                      else np.zeros(mask.shape, np.float32),
                      phys_valid]).astype(np.float32)

    pooled: dict[str, np.ndarray] = {}
    for lvl in fields:
        tgt = PYRAMID_LEVELS[lvl]
        pooled[lvl] = _block_pool(stack, tgt)

    # scalars with mask
    keys: list[str] = list(SCALARS) + ["T_max_K", "safety_margin_K",
                                       "n_pde", "steps"]
    vals = np.zeros(len(keys), np.float32)
    msk = np.zeros(len(keys), bool)

    def _fill(key: str, value: float | None) -> None:
        if value is None:
            return
        i = keys.index(key)
        v = float(value)
        if np.isfinite(v):
            vals[i] = v
            msk[i] = True

    if evaluation is not None:
        ss = evaluation.signals
        for k in SCALARS:
            s = ss.get(k)
            if s is not None and s.usable:
                _fill(k, s.value)
        t = ss.get("T_steady_max_K")
        if t is not None and t.usable:
            _fill("T_max_K", t.value)
            _fill("safety_margin_K", t.value - 3273.15)
    _fill("n_pde", float(evaluation.n_pde) if evaluation is not None else 0.0)

    gh = ""
    if evaluation is not None:
        gh = evaluation.geometry_hash
    else:
        from .contracts import mesh_hash
        gh = mesh_hash(grid)

    return StateEncoding(fields=pooled, scalars=vals, scalar_mask=msk,
                         scalar_keys=tuple(keys), n_cells=int(mask.sum()),
                         geometry_hash=gh)


def observation_dict(enc: StateEncoding) -> dict[str, np.ndarray]:
    """Gymnasium-style dict observation: coarse field, medium field,
    scalars, scalar validity mask."""
    return {"field_coarse": enc.fields.get("coarse"),
            "field_medium": enc.fields.get("medium"),
            "scalars": enc.scalars,
            "scalar_valid": enc.scalar_mask.astype(np.float32)}
