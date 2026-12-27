"""The 3-D Gymnasium environment wiring the whole system together
(task 11 of the brief).

``OfficialRLEnv`` composes, per step:
  hierarchical action (real move + projection)  ->  L0 geometry evaluation
  ->  L1 real isothermal electric PDE (fast, supplies the numeric R/P the
  history schema demands, labelled SCREEN_ONLY)  ->  feasibility-first
  constrained reward  ->  multi-scale masked observation.
Every step is recorded through the real ``DesignHistoryRecorder``
(naura.history/2) so all animations are REAL optimization history.

This environment is *runnable*: gymnasium is installed and the physics it
calls is real.  Since the user's formal authorisation (training task book) it
is also driven by the real SAC loop in :mod:`train_runner`; standalone use
without a runner still produces only an untrained interface episode.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYM = True
except Exception:  # noqa: BLE001
    gym = None
    spaces = None
    _GYM = False

from .actions import (
    HierarchicalActionSpace, ActionRecord, ACTION_DIM, LAYERS,
)
from .budget import BudgetLedger
from .contracts import (L0, L1, L2, SOURCE_SCREEN, SOURCE_PDE, Signal,
                        mesh_hash, MASKED_UNVERIFIED, BLOCKED)
from .evaluation import evaluate, OfficialEvaluation
from .problem_spec import OfficialProblemSpec, official_problem_spec
from .reward import ConstrainedReward, RewardPacket
from .state import encode_state, N_SCALARS, PYRAMID_LEVELS

_Base = gym.Env if _GYM else object


class OfficialRLEnv(_Base):
    """Gymnasium environment (falls back to a plain class without gym)."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: OfficialProblemSpec | None = None,
                 *, episode_length: int = 16, seed: int = 0,
                 root: str | Path = Path("runs"),
                 run_id: str = "official_rl_env",
                 record_history: bool = True,
                 allow_l2: bool = False,
                 history_path: str | Path | None = None,
                 action_mode: str = "original",
                 allow_topology_change: bool = False,
                 bridge_thresh: int = 8,
                 edit_voxel_cells: int | None = None,
                 lifetime_risk_enabled: bool = False):
        self.cfg = cfg or official_problem_spec()
        self.episode_length = int(episode_length)
        self.seed = int(seed)
        self._rng = np.random.default_rng(seed)
        self._allow_l2 = bool(allow_l2)
        self.lifetime_risk_enabled = lifetime_risk_enabled
        self.n_calls = 0
        self.ledger = BudgetLedger(label=f"env:{run_id}")
        self.action_space_obj = HierarchicalActionSpace(
            self.cfg, None, seed=seed, action_mode=action_mode,
            allow_topology_change=allow_topology_change,
            bridge_thresh=bridge_thresh, edit_voxel_cells=edit_voxel_cells)
        self.reward_fn = ConstrainedReward(self.cfg)
        self._history_recorder = None
        self._record_history = bool(record_history)
        self._root = Path(root)
        self._run_id = run_id
        self._history_path = Path(history_path) if history_path else None
        # set by the training runner each step; recorded in the real history
        self.training_stage: str = "A_geometry_capability"
        self.training_reward: float | None = None
        # training throughput: skip the DUPLICATE advisory path_metrics BFS in
        # coarsen_guard (L0 evaluate already computed it on the same grid).
        # Default False keeps standalone env behaviour bit-identical.
        self.fast_gap_diagnostics: bool = False
        # TRAINING HISTORY: every geometry-changing step is kept in
        # telemetry.jsonl; the 0.1 mm mask is 960 KB, so the animation history
        # stores only one REAL frame per `history_stride` geometry-changing
        # step.  No interpolation: omitted steps are omitted, and the manifest
        # says so.  Stride 1 (default) keeps the original all-steps behaviour.
        self.history_stride: int = 1
        self.history_provenance: str = (
            "REAL optimization history (no SAC training run)")
        self.training_provenance_note: str | None = None
        self._grid = None
        self._evaluation: OfficialEvaluation | None = None
        # engineering constraint costs / validity from the last step (fed to
        # the constraint critic via the trainer); None until the first step.
        self._engineering_costs: dict[str, float] | None = None
        self._engineering_valid: dict[str, bool] | None = None
        self._step_i = 0
        self._accepted = 0
        self._best_screen_R: float | None = None
        self._best_screen_step: int | None = None
        self.best_screen_mask: np.ndarray | None = None
        self._seen_hashes: set[str] = set()
        self.history_path: Path | None = None
        if _GYM:
            self.action_space = spaces.Box(-1.0, 1.0,
                                           shape=(ACTION_DIM,),
                                           dtype=np.float32)
            self.observation_space = spaces.Dict({
                "field_coarse": spaces.Box(-1.0, 2.0,
                                           shape=(8, *PYRAMID_LEVELS["coarse"]),
                                           dtype=np.float32),
                "field_medium": spaces.Box(-1.0, 2.0,
                                           shape=(8, *PYRAMID_LEVELS["medium"]),
                                           dtype=np.float32),
                "scalars": spaces.Box(-1e6, 1e6, shape=(N_SCALARS,),
                                      dtype=np.float32),
                "scalar_valid": spaces.Box(0.0, 1.0, shape=(N_SCALARS,),
                                           dtype=np.float32),
            })

    # -- gym API -----------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            if _GYM:
                self.action_space.seed(seed)
        from ..official3d import multires3d as MR
        self._grid = MR.design_grid(self.cfg.spec)
        # ---- v4: optional REAL feasible starting geometry -----------------
        # The mask must be a genuine 0.1 mm design-lattice structure with the
        # exact official integer cell count.  Nothing is synthesised here and
        # the source is recorded in the history provenance.  Default behaviour
        # (no option) is byte-identical to the original solid-cylinder reset.
        opts = options or {}
        init_mask = opts.get("initial_mask")
        if init_mask is not None:
            m = np.asarray(init_mask, dtype=bool)
            if m.shape != self._grid.shape:
                raise ValueError(
                    f"initial_mask shape {m.shape} != design grid "
                    f"{self._grid.shape}")
            if int(m.sum()) != int(self._grid.n_cells):
                raise ValueError(
                    f"initial_mask has {int(m.sum())} cells, official design "
                    f"lattice requires exactly {int(self._grid.n_cells)}")
            from ..official3d.voxel import VoxelGrid as _VG
            meta = dict(self._grid.meta)
            fixed_opt = opts.get("initial_fixed")
            if fixed_opt is not None:
                # The REAL electrode contact of the starting design.  Using
                # the default full-end-face disks instead would mark ~271
                # coarse cells per face as blocking/adiabatic and change the
                # radiation geometry of a thin serpentine.
                meta["fixed"] = (np.asarray(fixed_opt, dtype=bool)
                                 & m)
            meta["init_basis"] = str(opts.get("initial_mask_source",
                                              "FEASIBLE_LIBRARY_UNSPECIFIED"))
            meta["initial_mask_hash"] = str(opts.get("initial_mask_hash",
                                                     "UNVERIFIED"))
            # A verified-library start (S1 / branch_stubs) was built inside the
            # UNVERIFIED 8x8x15 mm BOX, not the official D5 cylinder.  Keeping
            # the default D5 envelope marks the start itself geometry_valid=
            # VIOLATED and silently blocks every action.  Use the same box the
            # structure was physically verified in, and label the assumption.
            meta["envelope"] = np.ones_like(m, dtype=bool)
            meta["envelope_basis"] = "D8_BOX_ENVELOPE_UNVERIFIED"
            self._grid = _VG(np.ascontiguousarray(m, dtype=bool),
                             self._grid.h, self._grid.origin, meta)
        self._step_i = 0
        self._accepted = 0
        self._best_screen_R = None
        self._best_screen_step = None
        self.best_screen_mask = None
        self._seen_hashes = set()
        self.reward_fn.reset()
        self._evaluation = evaluate(self._grid, name="reset", cfg=self.cfg)
        self._attach_l1(self._grid, self._evaluation)
        self.ledger = BudgetLedger(label=self.ledger.label)
        self._open_history(options or {})
        obs = self._observation()
        info = self._info(None, None)
        return obs, info

    def step(self, action, *, training_signal=None,
             acceptance_mode: str = "screen_r"):
        """One real environment step.

        ``training_signal`` (optional ``TrainingSignal``): when supplied, its
        dense, real-measurement-based learning reward replaces the degenerate
        formal feasibility reward as the SAC training reward.  The FORMAL
        reward is still ``ConstrainedReward`` (None while UNVERIFIED) and is
        never confused with it.  Without it the env behaves exactly as before
        (backwards compatible with all existing tests).
        """
        if self._grid is None:
            raise RuntimeError("call reset() before step()")
        t0 = time.perf_counter()
        action = np.clip(np.asarray(action, float).ravel(), -1.0, 1.0)
        if action.size != ACTION_DIM:
            raise ValueError(f"action must have {ACTION_DIM} dims")
        grid_before = self._grid
        grid_next, rec = self.action_space_obj.act(self._grid, action,
                                                   step=self._step_i)
        # a candidate that reproduces an ALREADY-VISITED geometry is a
        # repeat, not a new design: excluded from history and acceptance
        # (the 9s3 convention -- the evolution sequence stays unique)
        if grid_next is not None and rec.hash_after in self._seen_hashes:
            grid_next = None
            rec.status = "REPEAT"
        self.ledger.count_env_step()
        if grid_next is not None:
            self.ledger.count_candidate(rec.hash_after)
        is_new = bool(grid_next is not None and
                      rec.hash_after not in self._seen_hashes)
        if grid_next is not None:
            self._seen_hashes.add(rec.hash_after)

        ev = (evaluate(grid_next, name=f"step_{self._step_i:04d}",
                       cfg=self.cfg) if grid_next is not None
              else self._evaluation)
        if grid_next is not None:
            self._attach_l1(grid_next, ev)
        # --- engineering constraint costs (geometry tier always; thermal tier
        #     only when a real temperature field is attached) ---
        eng_costs = None
        eng_valid = None
        if grid_next is not None:
            from ..official3d import multires3d as MR
            from .engineering_constraints import engineering_costs as eng_costs_fn
            dm = MR.design_metrics(grid_next, self.cfg.spec)
            T_field = None
            # use a REAL temperature field if one was attached by L3 (the
            # diagnostic 300 W steady solve lives on the integer-coarsened
            # solve lattice, so its own grid must accompany it).
            t_sig = ev.signals.get("T_field")
            if t_sig is not None and getattr(t_sig, "value", None) is not None:
                T_field = np.asarray(t_sig.value)
            thermal_grid = getattr(self, "diagnostic_thermal_grid", None)
            if T_field is None:
                th = getattr(self, "diagnostic_thermal", None) or {}
                if str(th.get("status", "")) == "OK" and \
                        th.get("T_field") is not None:
                    T_field = np.asarray(th["T_field"], float)
            ec = eng_costs_fn(dm, T=T_field, grid=grid_next,
                              thermal_grid=thermal_grid)
            eng_costs = ec.values
            eng_valid = ec.valid
            if self.lifetime_risk_enabled:
                # The trainer fills this slot after a candidate-specific 100 V
                # recheck. A prescribed-power diagnostic cannot label it.
                eng_costs["evaporation"] = 0.0
                eng_valid["evaporation"] = False
        # stash for the trainer's constraint-cost vector
        self._engineering_costs = eng_costs
        self._engineering_valid = eng_valid
        pkt = self.reward_fn.compute(
            ev, step=self._step_i, action_record=rec,
            n_pde=1, is_new_structure=is_new,
            engineering_costs=eng_costs, engineering_valid=eng_valid)
        self.ledger.count_pde(L1, 1)

        # ---- real dense learning signal (SAC training reward) -------------
        sm = dict(getattr(ev, "screen_meta", {}) or {})
        geom_sig = {}
        for _k in ("tortuosity", "min_gap_cells", "min_conductor_width_cells",
                   "n_components", "volume_error_cells"):
            _s = ev.signals.get(_k)
            if _s is not None and _s.usable:
                geom_sig[_k] = float(_s.value)
        learn_reward = float(pkt.training_reward)
        learn_packet = None
        if training_signal is not None:
            learn_packet = training_signal.compute(
                step=self._step_i,
                info={"action_status": rec.status,
                      "cells_moved": rec.cells_moved},
                hard_constraints=dict(ev.hard_constraints),
                geometry_signals=geom_sig,
                screen_meta=sm,
                diagnostic_thermal=getattr(self, "diagnostic_thermal", None),
                geometry_hash=(rec.hash_after if rec.status == "OK" else None),
                engineering_costs=eng_costs,
                engineering_valid=eng_valid)
            learn_reward = float(learn_packet.reward)
            self.training_stage = learn_packet.stage
            self.training_reward = learn_reward

        # acceptance: real improvement of a SCREEN_ONLY RANKABLE resistance.
        # A VETOed / open-circuit candidate can never be accepted (its R is a
        # masked Signal, not a number).  We read the candidate's own screen
        # label so geometry and physics always describe the same structure.
        accepted = False
        r_num = sm.get("R_Ohm")
        if grid_next is not None and sm.get("rankable") and r_num is not None:
            if self._best_screen_R is None or float(r_num) > self._best_screen_R:
                self._best_screen_R = float(r_num)
                self._best_screen_step = self._step_i
                accepted = True
        if acceptance_mode == "v5":
            # v5: cold resistance remains a SCREENING STATE only.  A legal
            # equal-volume topology-safe move may enter the design trajectory
            # without beating the cold-R incumbent; the real 100 V re-check is
            # what decides feasibility and band1.  Hard geometry violations
            # are still a hard gate.
            violated = any(
                str(getattr(v, "status", v)).upper().endswith("VIOLATED")
                for v in ev.hard_constraints.values())
            accepted = bool(grid_next is not None and not violated
                            and rec.status == "OK")
        if accepted and grid_next is not None:
            self._grid = grid_next
            self._evaluation = ev
            self._accepted += 1
            # keep the REAL mask of the best screened design for final_shape
            self.best_screen_mask = np.array(grid_next.mask, dtype=bool)

        # history only records steps whose geometry actually CHANGED
        # (accepted-design sequence convention; rejected / no-op actions stay
        # in the training telemetry, not in the evolution history).
        # With history_stride > 1 only one REAL frame per stride is stored;
        # all steps remain in telemetry.jsonl.  Never interpolated.
        if (grid_next is not None and rec.status == "OK" and
                (self.history_stride <= 1 or
                 self._step_i % self.history_stride == 0)):
            self._record(rec, ev, pkt, accepted, grid_before, grid_next)
        self._step_i += 1
        terminated = False
        truncated = self._step_i >= self.episode_length
        obs = self._observation()
        info = self._info(rec, pkt)
        info["seconds"] = round(time.perf_counter() - t0, 3)
        info["training_reward"] = learn_reward
        info["acceptance_mode"] = acceptance_mode
        if learn_packet is not None:
            info["learning_signal"] = learn_packet.to_dict()
        return obs, learn_reward, terminated, truncated, info

    # -- internals ---------------------------------------------------------
    def _attach_l1(self, grid, ev: OfficialEvaluation) -> None:
        """Real 0.5 mm isothermal electric PDE (fast): supplies numeric
        R/P for the history schema and the screen objective.  SCREEN_ONLY,
        never an official verdict.  The 0.1 mm design lattice is coarsened
        first (direct 0.1 mm LU exceeds 300 s -> BLOCKED_COST).

        LABEL-CONSISTENCY FIX (training audit):
        * ``coarsen_guard`` decides whether the coarse resistance may be used
          at all.  A VETO (phantom/nonphysical contacts introduced by the
          coarsening) previously produced a *valid* R signal anyway -- the
          geometry said "0.1 mm design" while the number came from a coarse
          solve that had short-circuited it.  VETOed / open-circuit R is now a
          MASKED Signal (no numeric value) and cannot enter acceptance,
          reward or ranking (AGENTS #69 / 9s3 hard result).
        * The R signal's ``mesh_hash`` is now the hash of the SOLVE lattice it
          was actually computed on, not the design-lattice hash.  The design
          hash is kept in the note, so coarse and design versions can never
          silently mix (contracts.py contract).
        * The raw numeric R/P plus the guard verdict are exposed on
          ``ev.screen_meta`` so the recorded geometry and its physics labels
          always describe the SAME candidate.
        """
        from ..official3d import design_eval as DE
        from ..official3d import multires3d as MR
        k = int(round(self.cfg.spec.solve_resolution_m /
                      self.cfg.spec.design_resolution_m))
        meta: dict[str, Any] = {
            "design_geometry_hash": ev.geometry_hash,
            "solve_mesh_hash": None, "rankable": False,
            "coarse_guard_verdict": "", "phantom_edges": None,
            "R_Ohm": None, "P_W": None, "status": "",
            "R_basis": "NO_SOLVE",
        }
        try:
            # L0 already ran path_metrics on THIS SAME grid in evaluate(); the
            # gap here is advisory only, so training skips the duplicate BFS.
            # rankable / phantom / components / pads are computed identically.
            coarse, guard = MR.coarsen_guard(
                grid, k, spec=self.cfg.spec,
                gap_diagnostics=not self.fast_gap_diagnostics)
            cs = DE.cold_screen(coarse, self.cfg.spec)
            r = cs.get("R_cold_Ohm")
            p = cs.get("P_isothermal_W")
            rankable = bool(guard.get("rankable_by_coarse_resistance", False))
            solve_hash = mesh_hash(coarse)
            meta.update({
                "solve_mesh_hash": solve_hash,
                "rankable": rankable,
                "coarse_guard_verdict": str(guard.get("verdict", "")),
                "phantom_edges": guard.get("phantom_edges"),
                "R_Ohm": (float(r) if r is not None and np.isfinite(float(r))
                          else None),
                "P_W": (float(p) if p is not None and np.isfinite(float(p))
                        else None),
                "status": ("OK_SCREEN_ONLY" if rankable
                           else "VETO_COARSE_RESISTANCE"),
                "R_basis": ("0p5mm_isothermal_PDE_RANKABLE" if rankable
                            else "0p5mm_isothermal_PDE_VETOED_NOT_RANKABLE"),
            })
            note = (f"SCREEN_ONLY isothermal 0.5 mm PDE on solve mesh "
                    f"{solve_hash}; design mesh {ev.geometry_hash}; "
                    f"guard={guard.get('verdict', '')}; "
                    f"phantom_edges={guard.get('phantom_edges')}")
        except Exception as exc:  # noqa: BLE001  -- open circuit is data
            cs = {"status": f"OPEN_CIRCUIT_{type(exc).__name__}"}
            r = p = None
            meta.update({"status": "OPEN_CIRCUIT_SCREEN",
                         "coarse_guard_verdict": "OPEN_CIRCUIT",
                         "R_basis": "OPEN_CIRCUIT_NO_STEADY_SOLUTION"})
            note = f"coarse screen failed: {type(exc).__name__}"
        ev.screen_meta = meta
        ev.notes.append(f"L1 cold screen: {meta['status']} "
                        f"({meta['R_basis']})")
        ev.solver_status = meta["status"]

        ok = bool(meta["rankable"] and meta["R_Ohm"] is not None)
        if ok:
            ev.signals.add(Signal.real(
                "R_cold_screen_Ohm", meta["R_Ohm"], "Ohm",
                source=SOURCE_SCREEN, fidelity=L1, converged=True, note=note,
                mesh_hash=meta["solve_mesh_hash"],
                physics_hash=ev.physics_hash, fidelity_detail="0.5 mm"))
            ev.signals.add(Signal.real(
                "P_isothermal_screen_W", meta["P_W"] or 0.0, "W",
                source=SOURCE_SCREEN, fidelity=L1, converged=True,
                note="SCREEN_ONLY isothermal power at the official voltage",
                mesh_hash=meta["solve_mesh_hash"],
                physics_hash=ev.physics_hash, fidelity_detail="0.5 mm"))
            ev.engineering_objective = Signal.real(
                "engineering_objective_R", meta["R_Ohm"], "Ohm",
                source=SOURCE_SCREEN, fidelity=L1, converged=True,
                note="SCREEN_ONLY search objective, coarse guard RANKABLE",
                mesh_hash=meta["solve_mesh_hash"],
                physics_hash=ev.physics_hash)
        else:
            reason = (f"{meta['status']}: {meta['R_basis']}. "
                      "A coarse-screened resistance with phantom contacts or "
                      "no steady solution is NOT a physical label and may not "
                      "be ranked, accepted or rewarded.")
            ev.signals.add(Signal.masked(
                "R_cold_screen_Ohm", "Ohm", source=SOURCE_SCREEN,
                fidelity=L1, status=(BLOCKED if meta["status"] ==
                                     "OPEN_CIRCUIT_SCREEN"
                                     else MASKED_UNVERIFIED),
                reason=reason, converged=False,
                mesh_hash=meta["solve_mesh_hash"],
                physics_hash=ev.physics_hash))
            ev.signals.add(Signal.masked(
                "P_isothermal_screen_W", "W", source=SOURCE_SCREEN,
                fidelity=L1, status=MASKED_UNVERIFIED, reason=reason,
                converged=False, mesh_hash=meta["solve_mesh_hash"],
                physics_hash=ev.physics_hash))

    def _observation(self):
        enc = encode_state(self._grid, evaluation=self._evaluation)
        return {"field_coarse": enc.fields["coarse"],
                "field_medium": enc.fields["medium"],
                "scalars": enc.scalars,
                "scalar_valid": enc.scalar_mask.astype(np.float32)}

    def _info(self, rec, pkt) -> dict[str, Any]:
        ev = self._evaluation
        sm = getattr(ev, "screen_meta", {}) if ev is not None else {}
        geom: dict[str, float] = {}
        if ev is not None:
            for key in ("tortuosity", "min_gap_cells",
                        "min_conductor_width_cells", "n_components",
                        "volume_error_cells", "geodesic_path_cells"):
                s = ev.signals.get(key)
                if s is not None and s.usable:
                    geom[key] = float(s.value)
        info: dict[str, Any] = {
            "step": self._step_i,
            "accepted": self._accepted,
            "best_screen_R_Ohm": self._best_screen_R,
            "ledger": self.ledger.snapshot(),
            "masked_signals": (ev.masked_keys() if ev else []),
            "overall_feasibility": (ev.overall_feasibility if ev else None),
            "provenance": ("REAL moves + REAL L0/L1 physics; SCREEN_ONLY "
                           "electric; no official feasibility claimed"),
            # ---- REAL per-step telemetry for the training runner ----------
            "action_status": (rec.status if rec is not None else "RESET"),
            "layer": (rec.layer if rec is not None else None),
            "cells_moved": (rec.cells_moved if rec is not None else 0),
            "geometry_hash": (rec.hash_after if rec is not None else
                              (ev.geometry_hash if ev else None)),
            "screen_meta": dict(sm),
            "hard_constraints": (dict(ev.hard_constraints) if ev else {}),
            "geometry_signals": geom,
            "physics_hash": (ev.physics_hash if ev else None),
            "design_cells": (int(ev.volume.target_design_cells)
                             if ev is not None and ev.volume else None),
        }
        if rec is not None:
            info["action"] = rec.to_dict()
        if pkt is not None:
            info["reward_packet"] = pkt.to_dict()
        return info

    # -- history -----------------------------------------------------------
    def _open_history(self, options: dict) -> None:
        self._history_recorder = None
        if not self._record_history:
            return
        from ..visualization.history import DesignHistoryRecorder
        if self._history_path is not None:
            self.history_path = self._history_path
        else:
            out = self._root / "official_rl"
            out.mkdir(parents=True, exist_ok=True)
            self.history_path = out / "history.json"
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self._history_recorder = DesignHistoryRecorder(
            path=self.history_path,
            optimiser="Trained-SAC(hierarchical, real training)",
            run_id=self._run_id, h_mm=self.cfg.spec.design_resolution_m * 1e3,
            voltage_V=self.cfg.spec.voltage_V,
            note=(self.training_provenance_note or
                  ("REAL SAC TRAINING HISTORY: hierarchical continuous action "
                   "from a trained policy + L0 geometry + L1 SCREEN_ONLY "
                   "isothermal PDE. R/P labels are the candidate's own coarse "
                   "solve; VETOed/open circuits are explicitly flagged. "
                   "formal reward stays None while radiation/lifetime UNVERIFIED")))

    def _record(self, rec, ev, pkt, accepted, grid_before,
                grid_next) -> None:
        if self._history_recorder is None:
            return
        # LABEL-CONSISTENCY FIX (training audit): every recorded number must
        # belong to the geometry stored in this very frame (grid_next).  The
        # old code fell back to the CURRENT accepted design's R/P whenever a
        # candidate was rejected/open, so the mask said "candidate" while the
        # R/P said "previous design".  Now we use this candidate's own
        # screen_meta.  A coarse-PDE number measured on a VETOed candidate is
        # still recorded (it IS that geometry's real coarse solve) but is
        # explicitly flagged NOT_RANKABLE; an open circuit has NO number at all
        # and that frame is skipped rather than filled with a fabricated value.
        sm = dict(getattr(ev, "screen_meta", {}) or {})
        r_num, p_num = sm.get("R_Ohm"), sm.get("P_W")
        if r_num is None or p_num is None:
            return   # no steady electric solution -> no numeric label, no frame
        mm = {
            "R_Ohm": float(r_num),
            "P_W": float(p_num),
            "R_basis": sm.get("R_basis"),
            "rankable_by_coarse_resistance": bool(sm.get("rankable")),
            "coarse_guard_verdict": sm.get("coarse_guard_verdict"),
            "phantom_edges": sm.get("phantom_edges"),
            "solve_mesh_hash": sm.get("solve_mesh_hash"),
            "n_pde": 1,
            "cumulative_cost_s": round(self.ledger.snapshot()["wall_seconds"], 2),
            "action": (rec.to_dict() if rec else None),
            "move_kind": (rec.layer if rec else None),
            "cells_moved": (rec.cells_moved if rec else 0),
            "design_geometry_hash": (rec.hash_after if rec else None),
            "design_lattice": "0.1 mm",
            "rank_grid": "0.5 mm SCREEN_ONLY",
            "medium_R_Ohm": None,
            "shortcut_flag": (rec.shortcut_flag if rec else None),
            "overall_feasibility": ev.overall_feasibility,
            "official_status": None,
            "official_T_max_K": None,
            "screen_reward": float(pkt.training_reward),
            "reward_basis": "feasibility-first constrained (SCREEN physics)",
            "stage": self.training_stage,
            "training_reward": (float(self.training_reward)
                                if self.training_reward is not None else None),
        }
        # feasibility is evaluated on the SAME candidate geometry, not on the
        # current accepted design (another old geometry/label mismatch).
        feas = None
        try:
            from ..visualization import constraint_status as CS
            st = CS.evaluate(grid_next, self.cfg.spec,
                             design_cells=int(ev.volume.target_design_cells)
                             if ev.volume else None)
            feas = {"solver": st.solver_status,
                    "thermal": st.thermal_constraint_status,
                    "volume": st.volume_constraint_status,
                    "connectivity": st.connectivity_status,
                    "electrode": st.electrode_status,
                    "radiation": st.radiation_validation_status,
                    "overall": st.overall_feasibility}
        except Exception:  # noqa: BLE001 -- feasibility summary is best-effort
            feas = None
        self._history_recorder.record(
            step=self._step_i,
            mask=np.asarray(grid_next.mask, bool),
            reward=None,            # formal reward: None while UNVERIFIED
            accepted=accepted,
            solver_status=(ev.solver_status or "OK_SCREEN_ONLY"),
            feasibility=feas,
            metrics=mm,
            mask_before=(np.asarray(grid_before.mask, bool)
                         if grid_before is not None else None),
        )

    def save_history(self) -> Path | None:
        if self._history_recorder is None:
            return None
        self._history_recorder.summaries = {
            "best_screen_R_Ohm": self._best_screen_R,
            "n_accepted": self._accepted,
            "n_steps": self._step_i,
            # the best *screened* candidate is real and is labelled SCREEN_ONLY
            # wherever it is printed; it is NOT an official-feasible design
            "best_screen_candidate": (
                None if self._best_screen_R is None else {
                    "step": self._best_screen_step,
                    "R_Ohm": self._best_screen_R,
                }),
            "best_feasible": None,   # no official feasibility exists yet
            "ledger": self.ledger.snapshot(),
            "provenance": self.history_provenance,
            "history_sampling": {
                "stride": int(self.history_stride),
                "policy": ("every geometry-changing REAL step" if
                           self.history_stride <= 1 else
                           f"1 in {self.history_stride} geometry-changing "
                           "REAL steps; omitted steps are NOT interpolated "
                           "and remain in telemetry.jsonl"),
            },
        }
        try:
            return self._history_recorder.save()
        except ValueError:
            # empty history: an episode with no geometry-changing step is
            # BLOCKED_NO_REAL_HISTORY and must not be written
            return None

    # -- reporting ---------------------------------------------------------
    def env_report(self) -> dict[str, Any]:
        return {
            "gymnasium_available": _GYM,
            "action_dim": ACTION_DIM,
            "layers": list(LAYERS),
            "episode_length": self.episode_length,
            "observation_channels": 8,
            "physics_per_step": ["L0 geometry (real)",
                                 "L1 isothermal electric PDE (real, "
                                 "SCREEN_ONLY)"],
            "history_schema": "naura.history/2",
            "training_status": (
                "driven by train_runner (real SAC) when a runner is attached; "
                "this env object alone performs an untrained interface episode"),
            "n_calls": self.n_calls,
        }
