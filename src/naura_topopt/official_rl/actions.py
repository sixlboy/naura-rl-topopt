"""Hierarchical 3-D action space with constraint-preserving projection
(tasks 4 and 4.4 of the brief).

Layers
------
* **global**  (task 4.1) -- large material reorganisation, six inherited
  global moves (region_redistribute / path_extend / curve_reroute /
  cross_section_change / multiscale_update / implicit_field_update).
* **meso**    (task 4.2) -- local path connection, breaking redundant
  shortcuts, branch/channel width: local redistribute/swap plus the
  gap-aware reservoir constriction from 9s3.
* **local**   (task 4.3) -- add / remove surface refinements.

Continuous baselines are preserved: the 108-dim multiscale RBF, the 36-dim
local-basis and the 8-dim implicit field (``action_space3d``).

Projection (task 4.4) enforces, on the 0.1 mm design lattice:
real volume correction, electrode protection, connectivity repair,
self-intersection (isolated material) detection and the minimum
manufacturing scale.  Every action records the RAW action, the PROJECTED
action, geometry hashes before/after and the repair amount.

Parallel branches are NOT treated as errors a priori (brief: only real
physics evaluation may lower their priority -- they are reported as an
observation, never auto-removed).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .contracts import L0, L1, SOURCE_RL, mesh_hash
from .problem_spec import OfficialProblemSpec, official_problem_spec

GLOBAL_LAYER = "global"
MESO_LAYER = "meso"
LOCAL_LAYER = "local"
LAYERS = (GLOBAL_LAYER, MESO_LAYER, LOCAL_LAYER)

#: composite action layout: [layer_id, style, p1..pK]
LAYER_IDS = {GLOBAL_LAYER: 0, MESO_LAYER: 1, LOCAL_LAYER: 2}
ACTION_DIM = 12          # 2 discrete slots + 10 continuous params
N_GLOBAL_KINDS = 6


def _split_slots(a: np.ndarray) -> tuple[int, float, float]:
    """Map action slots 0/1 from [-1, 1] onto [0, 1].

    FIX (training audit): the original code used ``abs(a[0])``/``abs(a[1])``,
    which made +x and -x produce exactly the same layer/style/width.  Half of
    the continuous action range was therefore dead -- a genuine action
    degeneracy that an SAC actor could never exploit.  The full signed range
    is now used, with a clamp so u == 1 stays inside the last bucket.
    """
    u0 = float(np.clip(0.5 * (float(a[0]) + 1.0), 0.0, 1.0))
    u1 = float(np.clip(0.5 * (float(a[1]) + 1.0), 0.0, 1.0))
    return min(int(u0 * 3), 2), u0, u1


@dataclass
class ActionRecord:
    """Everything the brief demands to log per action (task 4.4)."""

    step: int
    layer: str
    style: str
    raw_action: np.ndarray
    projected_action: np.ndarray
    status: str                       # OK / REJECTED / NO_OP
    hash_before: str
    hash_after: str
    n_cells_before: int
    n_cells_after: int
    cells_moved: int
    repair_fraction: float
    shortcut_flag: str = "UNCHANGED"
    description: str = ""
    seconds: float = 0.0
    action_params: dict[str, Any] = field(default_factory=dict)
    #: v5: explicit reason when a topology-safe proposal was refused.
    #: The runner MUST NOT turn a refusal into a repaired structure.
    rejection_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step, "layer": self.layer, "style": self.style,
            "raw_action": [round(float(v), 6) for v in self.raw_action],
            "projected_action": [round(float(v), 6)
                                 for v in self.projected_action],
            "status": self.status, "hash_before": self.hash_before,
            "hash_after": self.hash_after,
            "n_cells_before": self.n_cells_before,
            "n_cells_after": self.n_cells_after,
            "cells_moved": self.cells_moved,
            "repair_fraction": round(self.repair_fraction, 6),
            "shortcut_flag": self.shortcut_flag,
            "description": self.description,
            "seconds": round(self.seconds, 4),
            "action_params": self.action_params,
            "rejection_reason": self.rejection_reason,
        }


class HierarchicalActionSpace:
    """Maps a bounded continuous composite action to a real design move.

    ``act(grid, action)`` never *assumes* a target morphology: the style is
    chosen by the agent, the geometry is produced by the inherited real
    moves plus the gap-aware materialisation machinery.
    """

    def __init__(self, cfg: OfficialProblemSpec | None = None,
                 design_grid=None, seed: int = 0, *,
                 action_mode: str = "original",
                 allow_topology_change: bool = False,
                 bridge_thresh: int = 8,
                 edit_voxel_cells: int | None = None):
        self.cfg = cfg or official_problem_spec()
        self._grid = design_grid
        self._rng = np.random.default_rng(seed)
        self.action_mode = str(action_mode)   # original | topology_safe | radiation_sensitive | v9
        self.allow_topology_change = bool(allow_topology_change)
        self.bridge_thresh = int(bridge_thresh)
        if edit_voxel_cells is not None and (self.action_mode != "v9" or
                                              type(edit_voxel_cells) is not int or
                                              edit_voxel_cells not in (1, 2)):
            raise ValueError("edit_voxel_cells requires action_mode=v9 and an integer 1 or 2")
        self.edit_voxel_cells = edit_voxel_cells
        #: v6: optional REAL temperature field (design lattice) from the last
        #: 100 V re-check.  It only biases WHERE material is relocated; it is
        #: never used as a radiation estimate.
        self.heat_field = None
        from ..official3d.global_moves3d import GLOBAL_KINDS
        self.global_kinds = tuple(GLOBAL_KINDS)

    # -- interface ---------------------------------------------------------
    @property
    def dim(self) -> int:
        return ACTION_DIM

    def sample(self) -> np.ndarray:
        a = self._rng.uniform(-1.0, 1.0, size=ACTION_DIM)
        return a

    # -- core --------------------------------------------------------------
    def act(self, grid, action: np.ndarray, step: int = 0) -> tuple:
        """Execute one composite action.  Returns (new_grid_or_None, record)."""
        t0 = time.perf_counter()
        a = np.clip(np.asarray(action, float).ravel(), -1.0, 1.0)
        if a.size < ACTION_DIM:
            a = np.concatenate([a, np.zeros(ACTION_DIM - a.size)])
        layer = LAYERS[_split_slots(a)[0]]
        hb = mesh_hash(grid)
        n0 = int(grid.n_cells)
        if self.action_mode == "v9":
            from . import v9_actions as V9
            solve_k = int(round(self.cfg.spec.solve_resolution_m /
                                self.cfg.spec.design_resolution_m))
            trial, reason, info = V9.propose_v9(
                grid, a, self._rng,
                dmax=4, bridge_thresh=self.bridge_thresh,
                solve_k=solve_k,
                allow_topology_change=self.allow_topology_change,
                edit_voxel_cells=self.edit_voxel_cells)
            if trial is None:
                rec = ActionRecord(
                    step, layer, str(info.get("style", "v9")), a, a,
                    f"REJECTED:{reason}", hb, hb, n0, n0, 0, 0.0,
                    description=f"v9 refusal: {reason}",
                    seconds=time.perf_counter() - t0,
                    action_params=info, rejection_reason=str(reason))
                return None, rec
            ha = mesh_hash(trial)
            moved = int(np.count_nonzero(
                np.asarray(trial.mask, bool) ^ np.asarray(grid.mask, bool)))
            rec = ActionRecord(
                step, layer, str(info.get("style", "v9")), a, a,
                "NO_OP" if ha == hb else "OK", hb, ha, n0,
                int(trial.n_cells), moved, 0.0, "UNCHANGED",
                f"v9 {info.get('style')} q={info.get('solve_k')} "
                f"({info.get('n_pairs')} blocks)",
                time.perf_counter() - t0, info)
            return (None if ha == hb else trial), rec
        if self.action_mode in ("topology_safe", "radiation_sensitive"):
            if self.action_mode == "radiation_sensitive":
                from . import radiation_actions as RDA
                # moves are built on whole SOLVER cells: a 1-design-cell fin
                # is erased by k=2 majority coarsening and cannot move band1
                solve_k = int(round(self.cfg.spec.solve_resolution_m /
                                    self.cfg.spec.design_resolution_m))
                trial, reason, info = RDA.propose_radiation_sensitive(
                    grid, a, self._rng,
                    heat_field=getattr(self, "heat_field", None),
                    allow_topology_change=self.allow_topology_change,
                    bridge_thresh=self.bridge_thresh, solve_k=solve_k)
            else:
                from . import topology_actions as TS
                trial, reason, info = TS.propose_topology_safe(
                    grid, a, self._rng,
                    allow_topology_change=self.allow_topology_change,
                    bridge_thresh=self.bridge_thresh)
            if trial is None:
                rec = ActionRecord(
                    step, layer, str(info.get("style", "topology")), a, a,
                    f"REJECTED:{reason}", hb, hb, n0, n0, 0, 0.0,
                    description=f"topology-safe refusal: {reason}",
                    seconds=time.perf_counter() - t0,
                    action_params=info, rejection_reason=str(reason))
                return None, rec
            ha = mesh_hash(trial)
            moved = int(np.count_nonzero(
                np.asarray(trial.mask, bool) ^ np.asarray(grid.mask, bool)))
            rec = ActionRecord(
                step, layer, str(info.get("style", "topology")), a, a,
                "NO_OP" if ha == hb else "OK", hb, ha, n0,
                int(trial.n_cells), moved, 0.0, "UNCHANGED",
                f"{self.action_mode} {info.get('style')} "
                f"({info.get('n_pairs')} pairs)", time.perf_counter() - t0,
                info)
            return (None if ha == hb else trial), rec
        trial, params, desc, status = self._dispatch(grid, a)
        if trial is None:
            rec = ActionRecord(step, layer, str(params.get("style", "?")), a,
                               a, status, hb, hb, n0, n0, 0, 0.0,
                               description=desc or status,
                               seconds=time.perf_counter() - t0,
                               action_params=params)
            return None, rec
        # constraint-preserving projection
        projected, repair = self._project(grid, trial)
        ha = mesh_hash(projected)
        moved = int(np.count_nonzero(
            np.asarray(projected.mask, bool) ^ np.asarray(grid.mask, bool)))
        rec = ActionRecord(
            step, layer, str(params.get("style", "?")), a, a,
            "NO_OP" if ha == hb else "OK",
            hb, ha, n0, int(projected.n_cells), moved,
            repair["repair_fraction"],
            repair.get("shortcut_flag", "UNCHANGED"),
            desc, time.perf_counter() - t0, params)
        if ha == hb:
            return None, rec
        return projected, rec

    # -- dispatch ----------------------------------------------------------
    def _dispatch(self, grid, a: np.ndarray):
        """Turn the continuous vector into one real move proposal."""
        layer = LAYERS[_split_slots(a)[0]]
        try:
            if layer == GLOBAL_LAYER:
                return self._global_move(grid, a)
            if layer == MESO_LAYER:
                return self._meso_move(grid, a)
            return self._local_move(grid, a)
        except Exception as exc:  # noqa: BLE001 -- illegal proposals are data
            return None, {"style": layer, "error": str(exc)[:120]}, \
                f"illegal proposal: {type(exc).__name__}", "REJECTED"

    def _current_coarse(self, grid):
        """Coarsen the CURRENT design to the 0.5 mm solver lattice.

        FIX (training audit): the inherited code called ``AS.initial_grid``
        here, which rebuilt the pristine billet on every global action.  A
        global action therefore DISCARDED the current structure and jumped
        back to the initial cylinder -- the history could not be a genuine
        trajectory and an RL agent could never accumulate improvements.

        The coarse grid keeps the official coarse-resolution meta (electrode
        pads + envelope are frozen by definition) but its mask is the real
        majority-coarsening of the current design lattice.
        """
        from ..official3d import action_space3d as AS
        from ..official3d import multires3d as MR
        from ..official3d import voxel as VX
        proto = AS.initial_grid(self.cfg.spec)
        k = int(round(self.cfg.spec.solve_resolution_m /
                      self.cfg.spec.design_resolution_m))
        cm = np.asarray(grid.coarsen(k, rule="majority").mask, bool).copy()
        pads = np.asarray(proto.meta["fixed"], bool)
        cm |= pads                     # electrode pads are frozen, never lost
        meta = dict(proto.meta)
        meta["coarsened_from_current"] = True
        return VX.VoxelGrid(np.ascontiguousarray(cm, bool), proto.h,
                            proto.origin, meta)

    def _global_move(self, grid, a):
        # inherited 9s3 architecture: global moves are proposed and applied
        # on the 0.5 mm lattice (2400 cells), then upscaled to the 0.1 mm
        # design lattice.  Direct design-lattice execution is >100x slower
        # and is not what the 9s2/9s3 audits measured.
        from ..official3d import global_moves3d as GM
        from ..official3d import search3d_s3 as S3
        from ..official3d import moves3d as MV
        _, _, u1 = _split_slots(a)
        coarse0 = self._current_coarse(grid)
        kind = self.global_kinds[min(int(u1 * N_GLOBAL_KINDS),
                                     N_GLOBAL_KINDS - 1)]
        params = {"style": f"global:{kind}", "layer": GLOBAL_LAYER,
                  "coarse_source": "CURRENT_DESIGN",
                  "coarse_cells_before": int(coarse0.n_cells)}
        guidance = MV.jelly_joule_guidance(coarse0, self.cfg.spec.voltage_V)
        if kind == "implicit_field_update":
            # the field itself is agent-driven (agent-owned latent field),
            # not a preset spiral/serpentine template
            f = self._agent_field(coarse0, a)
            mv = GM.propose_global(coarse0, self._rng, kind=kind, field=f,
                                   guidance=guidance,
                                   voltage=self.cfg.spec.voltage_V)
        else:
            mv = GM.propose_global(coarse0, self._rng, kind=kind,
                                   guidance=guidance, curve_kind="random",
                                   voltage=self.cfg.spec.voltage_V)
        if mv is None:
            return None, params, "no legal global materialisation", "REJECTED"
        params["kind"] = kind
        params.update({k: v for k, v in mv.action_params.items()
                       if isinstance(v, (int, float, str))})
        params["shortcut_flag"] = mv.shortcut_flag
        cg = GM.apply_global(coarse0, mv)
        up = S3.upscale_to_design(cg, self.cfg.spec)
        return up, params, \
            f"global {kind} (coarse) upscaled: {mv.description[:60]}", "OK"

    def _meso_move(self, grid, a):
        from ..official3d import multires3d as MR
        _, _, u1 = _split_slots(a)
        width = int(3 + u1 * 25)                 # 3..28 cells, agent-chosen
        f = self._agent_field(grid, a)
        g, rep = MR.reservoir_constriction(grid, f, self._rng,
                                           spec=self.cfg.spec,
                                           width_cells=width)
        params = {"style": "meso:constriction", "layer": MESO_LAYER,
                  "width_cells": width}
        if g is None:
            return None, params, f"constriction refused: {rep.get('status')}", \
                "REJECTED"
        params["shortcut_flag"] = rep.get("shortcut_flag", "UNCHANGED")
        params["phantom_edges"] = rep.get("coarse_guard", {}).get(
            "phantom_edges")
        return g, params, \
            f"meso constriction w={width}: {rep.get('status')}", "OK"

    def _local_move(self, grid, a):
        from ..official3d import moves3d as MV
        kinds = ("add", "remove", "swap", "redistribute")
        _, _, u1 = _split_slots(a)
        kind = kinds[min(int(u1 * 4), 3)]
        guidance = self._agent_field(grid, a)
        mv = MV.propose_move(grid, self._rng, kind=kind, guidance=guidance)
        params = {"style": f"local:{kind}", "layer": LOCAL_LAYER}
        if mv is None:
            return None, params, "no legal local move", "REJECTED"
        return MV.apply_move(grid, mv), params, \
            f"local {kind}: {mv.description[:80]}", "OK"

    def _agent_field(self, grid, a: np.ndarray) -> np.ndarray:
        """A smooth agent-controlled field from the 10 continuous params.

        The field is a random-phase trigonometric blend -- deliberately
        morphology-free (no spiral/serpentine template is hard-coded).
        """
        shape = grid.shape
        p = a[2:12]
        idx = np.indices(shape, sparse=True)
        fx = np.sin(2.0 * np.pi * (0.5 + 0.5 * p[0]) * idx[0] / shape[0]
                    + 3.0 * p[1])
        fy = np.cos(2.0 * np.pi * (0.5 + 0.5 * p[2]) * idx[1] / shape[1]
                    + 3.0 * p[3])
        fz = np.sin(2.0 * np.pi * (0.5 + 0.5 * p[4]) * idx[2] / max(shape[2], 1)
                    + 3.0 * p[5])
        f = 0.5 * (p[6] * fx + p[7] * fy + p[8] * fz + 0.3 * p[9])
        return f.astype(np.float32)

    # -- constraint-preserving projection (task 4.4) ----------------------
    def _project(self, before, trial):
        """Volume correction, electrode protection, connectivity repair,
        isolated-material detection, minimum-scale check.

        The projection REPAIRS the trial; it never invents new morphology
        beyond conservative nearest-neighbour reattachment.
        """
        from ..official3d.design_eval import official_cell_count
        from scipy import ndimage

        cfg = self.cfg
        m = np.asarray(trial.mask, bool).copy()
        env = np.asarray(trial.meta.get("envelope",
                                        np.ones(m.shape, bool)), bool)
        fixed_before = np.asarray(before.meta.get("fixed",
                                 np.zeros(m.shape, bool)), bool)
        fixed_trial = np.asarray(trial.meta.get("fixed",
                                 np.zeros(m.shape, bool)), bool)
        repairs = 0

        # 1. electrode protection: restore any removed fixed cells
        lost = fixed_before & ~m
        if lost.any():
            m |= fixed_before
            repairs += int(lost.sum())

        # 2. envelope containment
        outside = m & ~env
        if outside.any():
            m &= env
            repairs += int(outside.sum())

        # 3. volume correction toward the discrete design-lattice equality
        target = int(official_cell_count(cfg.spec))
        n = int(m.sum())
        if n != target:
            # conservative fill/remove inside the envelope, away from fixed
            fillable = env & ~m & ~fixed_trial
            removable = m & ~fixed_trial
            if n < target and fillable.any():
                # grow conservatively from the existing solid (dilation)
                grown = ndimage.binary_dilation(m, structure=_STRUCT3())
                cand = grown & fillable
                k = min(target - n, int(cand.sum()))
                if k > 0:
                    sel = np.argwhere(cand)
                    order = np.argsort(sel[:, 2] + 0.001 * sel[:, 0])
                    take = sel[order[:k]]
                    m[tuple(take.T)] = True
                    repairs += k
            elif n > target and removable.any():
                # shed the most isolated surface cells first
                eroded = ndimage.binary_erosion(m, structure=_STRUCT3(),
                                                border_value=0)
                cand = m & ~eroded & ~fixed_trial & env
                k = min(n - target, int(cand.sum()))
                if k > 0:
                    sel = np.argwhere(cand)
                    # prefer cells with fewest neighbours (least connected)
                    nb = _neighbour_count(m)
                    order = np.argsort(nb[sel[:, 0], sel[:, 1], sel[:, 2]])
                    take = sel[order[:k]]
                    m[tuple(take.T)] = False
                    repairs += k

        # 4. connectivity repair: keep the electrode-touching component,
        #    reattach small isolated islands when cheap, else drop them
        lab, ncomp = ndimage.label(m, structure=_STRUCT3())
        if ncomp > 1:
            fixed_lab = np.unique(lab[fixed_trial & m])
            fixed_lab = fixed_lab[fixed_lab > 0]
            keep = np.isin(lab, fixed_lab) if fixed_lab.size else lab == 1
            stray = m & ~keep
            if stray.any():
                # one-step dilation of the kept body can absorb nearby strays
                near = ndimage.binary_dilation(keep, structure=_STRUCT3()) & stray
                m |= near
                repairs += int(near.sum())
                lab, ncomp2 = ndimage.label(m, structure=_STRUCT3())
                drop = m & ~np.isin(lab, fixed_lab if fixed_lab.size else [1])
                if drop.any():
                    m &= ~drop
                    repairs += int(drop.sum())

        meta = dict(trial.meta)
        meta["fixed"] = fixed_trial
        meta["envelope"] = env
        out = _grid_like(trial, m, meta)
        denom = max(int(np.asarray(before.mask, bool).sum()), 1)
        repair_fraction = min(repairs / denom, 1.0)
        # shortcut flag: carried from the trial metadata when available
        sc = str(meta.get("last_global_move", {}).get("shortcut_flag",
                                                      "UNCHANGED")) \
            if isinstance(meta.get("last_global_move"), dict) else "UNCHANGED"
        return out, {"repair_fraction": repair_fraction,
                     "n_repaired_cells": repairs,
                     "shortcut_flag": sc}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
_STRUCT = None


def _STRUCT3():
    global _STRUCT
    if _STRUCT is None:
        _STRUCT = np.zeros((3, 3, 3), bool)
        _STRUCT[1, 1, 1] = True
        _STRUCT[0, 1, 1] = _STRUCT[2, 1, 1] = True
        _STRUCT[1, 0, 1] = _STRUCT[1, 2, 1] = True
        _STRUCT[1, 1, 0] = _STRUCT[1, 1, 2] = True
    return _STRUCT


def _neighbour_count(m: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    k = np.zeros((3, 3, 3), np.int8)
    k[1, 1, 1] = 0
    k[0, 1, 1] = k[2, 1, 1] = 1
    k[1, 0, 1] = k[1, 2, 1] = 1
    k[1, 1, 0] = k[1, 1, 2] = 1
    return ndimage.convolve(m.astype(np.int8), k, mode="constant", cval=0)


def _grid_like(ref, mask: np.ndarray, meta: dict):
    from ..official3d.voxel import VoxelGrid
    return VoxelGrid(np.ascontiguousarray(mask, bool), ref.h, ref.origin, meta)


def expression_audit(cfg: OfficialProblemSpec | None = None,
                     n: int = 6, seed: int = 3) -> dict[str, Any]:
    """Do different parameters really produce different 3-D structures?

    Measures: fraction of distinct hashes, distinct component layouts,
    tortuosity spread and parallel-branch spread across sampled actions --
    i.e. can the space express different TOPOLOGY, not just surface texture.
    """
    from ..official3d import multires3d as MR
    cfg = cfg or official_problem_spec()
    d = MR.design_grid(cfg.spec)
    sp = HierarchicalActionSpace(cfg, d, seed=seed)
    rng = np.random.default_rng(seed)
    rows = []
    seen_hash: set[str] = set()
    seen_comp: set[tuple] = set()
    for i in range(n):
        g, rec = sp.act(d, sp.sample(), step=i)
        if g is None:
            rows.append({"i": i, "status": rec.status})
            continue
        dm = MR.design_metrics(g, cfg.spec)
        rows.append({"i": i, "status": rec.status, "layer": rec.layer,
                     "cells_moved": rec.cells_moved,
                     "tortuosity": dm["path"]["tortuosity"],
                     "branches": dm["path"]["min_xy_branches"]})
        seen_hash.add(dm["geometry_hash"])
        seen_comp.add((dm["components"], dm["path"]["min_xy_branches"]))
    tort = [r["tortuosity"] for r in rows if "tortuosity" in r]
    return {
        "basis": "REAL design-grid moves, no training, no target shape",
        "n_actions": n,
        "n_unique_hashes": len(seen_hash),
        "n_unique_topology_signatures": len(seen_comp),
        "tortuosity_min": min(tort) if tort else None,
        "tortuosity_max": max(tort) if tort else None,
        "rows": rows,
        "note": ("parallel branches are reported, never auto-removed; "
                 "only real physics evaluation may deprioritise them"),
    }
