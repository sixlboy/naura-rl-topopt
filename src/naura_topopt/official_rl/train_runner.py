"""The REAL SAC training loop (and the fair-comparison experiment driver).

This is the module the project was missing: ``trainer.Trainer.launch`` only
returned a status string and ``policy.ConstraintSAC`` only did one critic probe
step.  Here a genuine off-policy SAC agent interacts with the real 3-D
Gymnasium environment, accumulates transitions in a replay buffer, performs
full actor/critic/entropy/target gradient updates, checkpoints, resumes,
monitors and auto-stops on anomalies.

Four stages share one policy (curriculum):
  A geometry capability  : legal action rate, topology modification, diversity
  B electric topology    : + REAL SCREEN_ONLY isothermal PDE resistance, shaped
                           toward the theoretical 100 V feasibility window
  C thermal constraint   : + REAL 300 W diagnostic steady thermal PDE
                           (hot spot + uniformity); official 100 V has NO
                           steady state and its temperature is NEVER invented
  D multi-physics        : radiation/lifetime remain UNVERIFIED -> the formal
                           objective stays DISABLED; only verified signals
                           are used, no official score is produced

INTEGRITY: formal reward is None throughout; the RL reward is an explicitly
labelled learning signal (training_signal.SOURCE_RL).  No official voltage,
temperature limit, material property or volume constraint is modified.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .env import OfficialRLEnv
from .engineering_constraints import ENGINEERING_CONSTRAINT_NAMES
from .lifetime_risk import BASIS as LIFETIME_RISK_BASIS, measure_lifetime_risk
from .problem_spec import official_problem_spec
from .sac_core import (SACAgent, SACConfig, ReplayBuffer, AUX_SLICES,
                       AUX_DIM, agent_status)
from .training_signal import (TrainingSignal, STAGES, stage_manifest,
                              STAGE_WEIGHTS)
from .budget import BudgetLedger
from .contracts import L1, L2, L3
from .monitoring import MonitorConfig, TrainingMonitor

TRAIN_STATUS_OK = "TRAINED"
TRAIN_STATUS_STOPPED = "AUTO_STOPPED"
TRAIN_STATUS_FAILED = "FAILED"


@dataclass
class TrainConfig:
    method: str = "sac_full"          # sac_full / sac_standard / sac_pbrs /
                                      # sac_physics / sac_engineering /
                                      # random / global_search / cmaes
    # CMA-ES baseline population (same 12-D action authority as SAC).  The
    # population is evaluated in successive env steps and `tell`ed once the
    # whole generation has consumed its fair step budget.
    cmaes_popsize: int = 12
    # ---- corrected-SAC options (task book §3-§6) -------------------------
    use_pbrs: bool = False            # bounded potential-based shaping (uses gamma above)
    pbrs_config: str | None = None    # path to a frozen calibration JSON
    use_constraint_critic: bool = False   # independent constraint critic
    constraint_eta: float = 0.02      # dual learning rate eta_lambda
    constraint_d: float = 0.0         # constraint budget d_i
    use_physics_aux: bool = False     # 9 masked real-label heads enabled
    transient_period: int = 0         # 0 = disabled; else real 100 V t_hit every N steps
    transient_t_end_s: float = 2.0e-4
    transient_dt_s: float = 2.0e-6
    transient_n_rays: int = 8
    stages: tuple[str, ...] = STAGES
    steps_per_stage: dict[str, int] = field(default_factory=lambda: {
        "A_geometry_capability": 300, "B_electric_topology": 400,
        "C_thermal_constraint": 400, "D_multi_physics": 300})
    seed: int = 0
    device: str = "auto"
    lr: float = 3e-4
    batch_size: int = 64
    updates_per_step: int = 1
    warmup_steps: int = 48
    tau: float = 0.005
    gamma: float = 0.99
    checkpoint_every: int = 100
    thermal_period: int = 20
    aux_weight: float = 0.05
    # REAL official 100 V coupled re-checks.  These are genuine electro-thermal
    # solves on the coarsened CURRENT accepted design; their status decides
    # "official_feasible_structures" instead of a hard-coded zero.  A step that
    # never ran one cannot claim anything about official feasibility.
    official_eval_period: int = 100
    official_eval_n_rays: int = 16
    # Coarsening factor for the REAL 100 V re-check.  0 keeps the legacy
    # 0.5 mm solve lattice (k=5).  Thin designs (2-cell wires) cannot survive
    # k=5: the serpentine vanishes and the solver reports OPEN_CIRCUIT, which
    # is a property of the grid, not of the design.  v4 uses k=2 (0.2 mm),
    # the resolution at which the S1 topology was actually verified.
    official_eval_coarsen: int = 0
    # Outer electro-thermal coupling convergence for the re-check.  The legacy
    # 3 iterations / 2 K tolerance leaves the operating point ~40 K away from
    # the converged value on a thin structure; v4 uses 10 / 0.5 K.
    official_eval_n_outer: int = 3
    official_eval_tol_K: float = 2.0
    # full telemetry keeps EVERY step; the animation history stores one REAL
    # geometry-changing frame per `history_stride` (no interpolation).
    history_stride: int = 1
    record_history: bool = True
    # ---- real-time monitoring (integrated into this same training loop) --
    monitor_enabled: bool = True
    terminal_monitor: bool = True
    terminal_refresh_s: float = 1.0
    tensorboard: bool = True
    monitor_log_every: int = 50          # aggregate rows, not per-step writes
    monitor_window: int = 100
    eval_period: int = 5000              # INDEPENDENT evaluation, no updates
    eval_steps: int = 16
    eval_stage: str = "B_electric_topology"
    eval_seed_offset: int = 10000
    eval_deterministic: bool = True
    record_best_solution: bool = True
    # "fractional" maps the four curriculum stages onto progress fractions, so
    # a 2 000-step and a 6 000-step run traverse A->B->C->D proportionally and
    # can be compared at equal budget.  "absolute" is the literal step-count
    # schedule used by the first smoke run (kept for reproducibility).
    curriculum_mode: str = "fractional"
    # anomaly / stagnation guards (deliberately generous: do not kill a live
    # experiment early -- the brief forbids stopping effective runs to save CPU)
    stagnation_window: int = 400
    stagnation_min_new_structures: int = 4
    repeat_window: int = 120
    max_pde_error_rate: float = 0.90
    resume: bool = True
    root: str | Path = "runs"
    run_id: str | None = None
    # ---- v4: feasible-candidate driven optimization ----------------------
    # No new algorithm module: B2's SAC is reused.  What changes is WHERE the
    # episode starts and HOW the best structure is ranked.
    init_strategy: str = "cylinder"       # cylinder | feasible | mixed | local
    feasible_library: str | None = None   # library root (None -> default)
    init_candidate_ids: tuple[str, ...] = ()   # explicit candidates for feasible/mixed
    # ---- v8: one GLOBAL fixed electrode shared by every candidate ---------
    # When true, the canonical 1 mm end-face disc is installed on every start
    # and every proposal; no per-structure / per-centroid pad is ever used.
    fixed_electrode: bool = False
    # "screen_r" keeps the v1-v3 ranking (best cold SCREEN_ONLY resistance).
    # "constraint_first" ranks the REAL 100 V feasible set by verified 0-3 um
    # net power when `band1_objective_verified`, otherwise by temperature
    # margin with an explicit research-only label.
    objective_mode: str = "screen_r"
    band1_objective_verified: bool = False
    final_shape_name: str = "final_shape.png"
    # v4 resolution override.  The legacy 0.5 mm solve lattice cannot represent
    # a 2-cell (0.2 mm) wire: the serpentine disappears and every re-check is a
    # false OPEN_CIRCUIT.  Setting 0.2 mm makes the action space, the L1 screen
    # and the 100 V re-check all operate at the resolution where S1's topology
    # was verified.  The override is recorded in the result and never applied
    # silently.
    solve_resolution_m: float | None = None
    # ---- v5: topology-preserving action mechanism -----------------------
    # "original" reproduces v4 exactly (dilation-based volume repair).
    # "topology_safe" uses equal-volume one-for-one swaps, refuses to fill
    # identified insulating gaps and REJECTS illegal moves with a reason
    # instead of repairing them into a different structure.
    action_mode: str = "original"
    edit_voxel_cells: int | None = None   # fixed edit block edge on the 0.1 mm design grid
    allow_topology_change: bool = False
    bridge_thresh: int = 8
    # v5 objective: verified band1 first, temperature uniformity second,
    # structural validity/material conservation as hard gates.  Cold screen
    # resistance is no longer the primary reward for feasible starts.
    v5_objective: bool = False
    w_band1: float = 1.0
    w_uniformity: float = 0.25
    lifetime_reward_enabled: bool = False
    lifetime_ref_temperature_K: float = 2000.0
    lifetime_ref_width_m: float = 0.2e-3
    lifetime_cost_budget: float = 0.5
    lifetime_reward_weight: float = 1.0
    lifetime_dense_feedback: bool = True
    lifetime_critic_feedback: bool = True
    # ---- v6: radiation-feedback objective --------------------------------
    # The reward is built from the REAL 100 V band1 of feasible designs, with
    # an explicit guard that refuses to pay for band1 bought by approaching the
    # temperature limit.  The direction model is a bounded surrogate shaping
    # term; it never ranks or scores a structure on its own.
    v6_objective: bool = False
    w_v6_band1: float = 2.0
    w_v6_direction: float = 0.15
    v6_direction_model: str | None = None
    v6_margin_guard_K: float = 150.0
    v6_use_heat_prior: bool = True
    v6_band1_scale_pct: float = 3.0
    # ---- v6: output policy (see official_rl/outputs.py) -------------------
    # minimal: result.json + config.yaml + metrics.csv + final_shape.png +
    #          best_shape.npy + best/last checkpoint only
    # standard: + telemetry.jsonl + all checkpoints
    # debug: full panel / events / geometry dumps (analysis runs)
    output_level: str = "minimal"
    publish_current: bool = False
    # ---- v7: frozen-policy generalisation -------------------------------
    # When true, the SAC actor is loaded from ``frozen_checkpoint`` and NO
    # gradient update is performed.  This tests whether the SAME learned
    # policy finds good shapes from different initial structures / seeds,
    # rather than re-training.  The real 100 V re-evaluation and ranking
    # pipeline is unchanged.
    freeze_policy: bool = False
    frozen_checkpoint: str | None = None
    freeze_stochastic_actor: bool = False  # deterministic=True by default

    @property
    def total_steps(self) -> int:
        return int(sum(self.steps_per_stage[s] for s in self.stages))

    def to_dict(self) -> dict[str, Any]:
        d = dict(vars(self))
        d["stages"] = list(self.stages)
        d["steps_per_stage"] = dict(self.steps_per_stage)
        d["root"] = str(self.root)
        d["total_steps"] = self.total_steps
        return d


# ---- FROZEN auxiliary temperature label scale -------------------------------
# Affine, invertible, physically documented normalisation of the internal
# diagnostic-temperature auxiliary head target.  See _aux_labels docstring.
AUX_TEMPERATURE_REF_K = 300.0
AUX_TEMPERATURE_SCALE_K = 1000.0
AUX_LABEL_SCALE_VERSION = "aux-temp-scale-v1"


def _norm_T(t_kelvin: float) -> float:
    """Absolute Kelvin -> dimensionless auxiliary label (ambient-referenced).

    ``(T_K - T_ref) / T_scale`` with T_ref = 300 K (ambient) and
    T_scale = 1000 K.
    """
    return (float(t_kelvin) - AUX_TEMPERATURE_REF_K) / AUX_TEMPERATURE_SCALE_K


def _norm_Tstd(t_std_kelvin: float) -> float:
    """Temperature SPREAD -> dimensionless auxiliary label.

    A standard deviation is already a zero-referenced magnitude, so it is
    only divided by the scale -- subtracting the ambient reference from it
    would be meaningless (and would flip its sign).
    """
    return float(t_std_kelvin) / AUX_TEMPERATURE_SCALE_K


def _num_or_none(v: Any) -> float | None:
    """Coerce to a finite float, else None.  Never fabricates a 0."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _aux_labels(info: dict[str, Any], prev_best_R: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Real per-step labels for the 9 auxiliary heads, with masks.

    Only heads with a genuinely measured label get mask=1.  Radiation,
    lifetime, over-temperature, current-density-field, occlusion and fidelity
    heads stay masked (UNVERIFIED / no label) -- never trained on invented
    numbers (AGENTS #87, networks.py contract).

    Label scaling (FROZEN, task §7 "提高真实PDE样本的监督信息利用率"):
    raw-kelvin temperature targets make the MSE ~5e6 while the
    geometry-dependent part (the variance across designs) is only ~1.9e2 --
    an offset-to-signal ratio of ~2.6e4.  The gradient is then ~99.99%
    "predict the mean temperature" and ~0.01% "learn the design-dependent
    deviation", i.e. the supervision is wasted.  Temperatures are therefore
    regressed on an affine, invertible, physically documented scale
    ``T_norm = (T_K - T_ref) / T_scale`` with T_ref = 300 K (ambient) and
    T_scale = 1000 K.  This changes ONLY the regression conditioning of an
    internal auxiliary head: no physics, no official voltage, no temperature
    limit, no material property, no volume constraint and no formal reward
    is touched, and the label information content is unchanged.
    """
    lab = np.zeros(AUX_DIM, np.float32)
    msk = np.zeros(AUX_DIM, np.float32)
    sm = dict(info.get("screen_meta", {}) or {})
    rankable = bool(sm.get("rankable"))
    R = sm.get("R_Ohm")
    P = sm.get("P_W")

    def put(name, vals, on):
        lo, hi = AUX_SLICES[name]
        if on and lo + len(vals) <= hi:
            lab[lo:lo + len(vals)] = np.asarray(vals, np.float32)
            msk[lo:lo + len(vals)] = 1.0

    have_R = rankable and R is not None and np.isfinite(float(R)) and R > 0
    put("resistance_power",
        [math.log10(float(R)) if have_R else 0.0,
         math.log10(float(P)) if have_R and P and P > 0 else 0.0],
        have_R)
    put("action_validity", [1.0 if info.get("action_status") == "OK" else 0.0], True)
    improved = bool(have_R and (prev_best_R is None or float(R) > prev_best_R))
    put("improvement_probability", [1.0 if improved else 0.0], True)
    secs = float(info.get("seconds", 0.0) or 0.0)
    npde = float(info.get("ledger", {}).get("n_pde_total", 1) or 1)
    put("compute_cost", [math.log10(max(secs, 1e-3)), math.log10(max(npde, 1.0))], True)

    # ---- REAL physics labels, only when the runner measured them ----------
    # These are additional masked tasks for the 9-head auxiliary network.
    # Each uses the candidate's OWN real solve; a missing measurement stays
    # masked (never a real 0).  Labels never alter the formal physics score.
    th = dict(info.get("diagnostic_thermal") or {})
    if th.get("status") == "OK" and all(
            th.get(k) is not None for k in ("T_max_K", "T_mean_K", "T_std_K")):
        put("diagnostic_temperature",
            [_norm_T(float(th["T_max_K"])),
             _norm_T(float(th["T_mean_K"])),
             _norm_Tstd(float(th["T_std_K"]))],
            True)
    tr = dict(info.get("transient") or {})
    if bool(tr.get("physics_valid")):
        from .transient_risk import (CONFIRMED_OVER_TEMPERATURE,
                                     STADY_FEASIBLE)
        state = str(tr.get("state", ""))
        # 1 = confirmed 100 V over-temperature (the observed case);
        # 0 only for a genuine steady state below the limit.  Right-censored
        # stays MASKED -- it is not a negative label (task §4).
        if state == CONFIRMED_OVER_TEMPERATURE:
            put("overtemp_risk", [1.0], True)
        elif state == STADY_FEASIBLE:
            put("overtemp_risk", [0.0], True)
    # current_density_field / occlusion / fidelity remain masked: no trusted
    # per-candidate label is produced by the L1 screen (AGENTS #87).
    return lab, msk


class TrainingRunner:
    def __init__(self, config: TrainConfig):
        if config.lifetime_reward_enabled:
            is_sac = config.method.startswith("sac_")
            if not ((is_sac or config.method in ("random", "cmaes", "active_search", "hierarchical_rl"))
                    and config.official_eval_period > 0):
                raise ValueError("Lifetime evaluation requires 100 V rechecks and a supported search method")
            if config.lifetime_critic_feedback and not (is_sac and config.use_constraint_critic):
                raise ValueError("Lifetime critic feedback requires constrained SAC")
            positive = (config.lifetime_ref_temperature_K, config.lifetime_ref_width_m,
                        config.lifetime_reward_weight)
            if (not all(math.isfinite(v) and v > 0 for v in positive)
                    or not 0 < config.lifetime_cost_budget < 1):
                raise ValueError("Invalid lifetime reference, reward weight or cost budget")
        self.cfg = config
        self.cfg.root = Path(config.root)
        rid = config.run_id or f"{config.method}_seed{config.seed}"
        self.run_id = rid
        self.out = self.cfg.root / "official_rl_train" / rid
        self.out.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.out / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        #: v6 §7: the EXECUTED configuration is always on disk next to the
        #: result, at every output level, so a run can be reproduced without
        #: consulting the YAML that launched it.
        try:
            import yaml as _yaml
            (self.out / "config.yaml").write_text(
                _yaml.safe_dump(config.to_dict(), sort_keys=False,
                                allow_unicode=True), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        self.jsonl = self.out / "telemetry.jsonl"
        # A fresh run must not append to an older run with the same run_id.
        # The v5 fair-budget reruns reused IDs and exposed this: the result
        # JSON panel was correct, but telemetry.jsonl contained two runs.
        if self.jsonl.exists() and not config.resume:
            self.jsonl.write_text("", encoding="utf-8")
        self.history_path = self.out / "history.json"
        self.log = self.out / "train.log"
        self.monitor = TrainingMonitor(MonitorConfig(
            enabled=bool(config.monitor_enabled),
            terminal=bool(config.terminal_monitor),
            terminal_refresh_s=float(config.terminal_refresh_s),
            tensorboard=bool(config.tensorboard),
            log_every_env_steps=max(1, int(config.monitor_log_every)),
            window=max(2, int(config.monitor_window)),
            eval_period=max(0, int(config.eval_period)),
            eval_steps=max(1, int(config.eval_steps)),
            eval_stage=str(config.eval_stage),
            eval_seed_offset=int(config.eval_seed_offset),
            eval_deterministic=bool(config.eval_deterministic),
            record_best_solution=bool(config.record_best_solution),
        ), self.out, method=config.method, seed=config.seed, run_id=rid)
        # Start each run from the same physics defaults before setting its
        # solver resolution on the shared specification.
        self.spec = official_problem_spec(refresh=True)
        self._resolution_override = None
        if config.solve_resolution_m:
            target = float(config.solve_resolution_m)
            ratio = target / float(self.spec.spec.design_resolution_m)
            if abs(ratio - round(ratio)) > 1e-9 or round(ratio) < 1:
                raise ValueError(
                    f"solve_resolution_m={target} is not an integer multiple "
                    f"of the design resolution {self.spec.spec.design_resolution_m}")
            old = float(self.spec.spec.solve_resolution_m)
            self.spec.spec.solve_resolution_m = target
            self._resolution_override = {
                "solve_resolution_m_from": old,
                "solve_resolution_m_to": target,
                "coarsen_k": int(round(ratio)),
                "reason": ("legacy 0.5 mm lattice cannot represent 2-cell "
                           "wires; v4 verifies at the resolution S1 was "
                           "topology-checked on"),
                "disclosure": ("v4 arms are compared to each other at this "
                               "resolution; v1-v3 used 0.5 mm and are not "
                               "directly comparable"),
            }
        self.ledger = BudgetLedger(label=f"train:{rid}")
        self.panel: dict[str, list] = {
            "step": [], "stage": [], "reward": [], "actor_loss": [],
            "critic_loss": [], "alpha": [], "aux_loss": [], "best_screen_R": [],
            "screen_R": [], "valid_action": [], "new_structure": [],
            "pde_calls": [], "wall_seconds": [], "update_seconds": [],
            "actor_weight_delta": [], "critic_weight_delta": [],
            "n_updates": [], "thermal_T_max_K": [], "thermal_T_std_K": [],
            # corrected-SAC series (task §3-§7).  Legacy runs keep these lists
            # empty; no value is fabricated for a disabled algorithm.
            "pbrs_shaping": [], "pbrs_phi_s": [], "pbrs_phi_s2": [],
            "pbrs_noop_suppressed": [], "lambda_hard": [], "lambda_thermal": [],
            "j_cost_hard": [], "j_cost_thermal": [], "constraint_loss": [],
            "transient_risk_level": [], "transient_t_hit_s": [],
            "transient_state": [], "aux_n_trained": [],
        }
        self.events: list[dict] = []
        self.stop_reason: str | None = None
        self.started_step = 0
        self._resume_wall = 0.0
        self._ledger_restored = False
        self._t0 = time.perf_counter()
        # REAL audit bookkeeping (the smoke run left these as hard-coded zeros)
        self._geom_hashes: set[str] = set()
        self.official_evals: list[dict] = []
        # v5 verified-physics feedback.  Values are set ONLY by a real 100 V
        # re-check; they are never populated from the cold L1 screen.
        self._v5_last_band1_W: float | None = None
        self._v5_last_margin_K: float | None = None
        self._v5_last_uniformity: float | None = None
        self._v5_rejection_counts: dict[str, int] = {}
        # v6 radiation feedback: the start's real band1 is the reference for a
        # RELATIVE gain, and the guard counts how often a hot design was refused
        # band1 credit.
        self._v6_band1_ref: float | None = None
        self._v6_guard_hits = 0
        self._v6_direction_used = 0
        self._v6_direction = None
        self._v6_heat_prior_updates = 0
        self._n_official_solves = 0
        self._official_solve_seconds = 0.0
        self._n_thermal_solves = 0
        self._thermal_solve_seconds = 0.0
        # candidate-selection solves (global search only): real PDE calls that
        # must appear in the budget ledger of the comparison table
        self._n_selection_solves = 0
        # corrected-SAC runtime state
        self.shaper = None
        self.prev_features: dict[str, Any] | None = None
        self._last_transient: dict[str, Any] | None = None
        self._transient_solves = 0
        self._transient_seconds = 0.0
        self._n_noop_shaping_suppressed = 0
        self._constraint_log: list[dict] = []

    # -- helpers: v4 feasible initialization -------------------------------
    def _library(self):
        from ..official3d.feasible_library import FeasibleLibrary
        root = (self.cfg.feasible_library
                or str(Path(self.cfg.root).parent / "data" / "feasible_library"))
        return FeasibleLibrary(root)

    def _resolve_init_options(self) -> dict[str, Any]:
        """Return RESET options selecting a REAL saved starting geometry.

        The default ``cylinder`` returns ``{}`` so the original reset path is
        byte-identical.  ``feasible`` / ``mixed`` load actual boolean masks from
        the feasible library; nothing is synthesised and every mask is checked
        for the exact official integer cell count before it is accepted.
        """
        cfg = self.cfg
        strategy = str(cfg.init_strategy or "cylinder").lower()
        info: dict[str, Any] = {"strategy": strategy, "applied": False,
                                "candidate_id": None, "source": None}
        if strategy == "cylinder":
            return {"options": {}, "info": info}
        try:
            lib = self._library()
        except Exception as exc:  # noqa: BLE001
            info["error"] = f"library_unavailable: {exc}"[:200]
            return {"options": {}, "info": info}
        ids = [c for c in (cfg.init_candidate_ids or ()) if c in lib.records]
        if not ids:
            ids = [c for c in ("s1_series_box", "branch_stubs",
                               "pitch_0p6", "pitch_0p8")
                   if c in lib.records]
        if not ids:
            info["error"] = "library has no usable candidate"
            return {"options": {}, "info": info}
        if strategy == "feasible":
            cid = ids[0]
        elif strategy == "local":
            cid = ids[min(len(ids) - 1, int(cfg.seed) % len(ids))]
        elif strategy == "mixed":
            # seed 0 starts from the solid cylinder (prior-free reference);
            # other seeds rotate through REAL library candidates.  This makes
            # the mixture explicit and reproducible, not a hidden advantage.
            if int(cfg.seed) == 0:
                info.update(applied=False, candidate_id="cylinder",
                            source="official solid cylinder")
                return {"options": {}, "info": info}
            cid = ids[(int(cfg.seed) - 1) % len(ids)]
        else:
            info["error"] = f"unknown init strategy {strategy!r}"
            return {"options": {}, "info": info}
        try:
            grid = lib.load_grid(cid)
            rec = lib.records[cid]
        except Exception as exc:  # noqa: BLE001
            info["error"] = f"load_failed: {exc}"[:200]
            return {"options": {}, "info": info}
        info.update(applied=True, candidate_id=cid,
                    source=rec.source,
                    geometry_hash=rec.geometry_hash,
                    grading=rec.grading,
                    n_cells=rec.n_cells,
                    exact_volume=rec.exact_volume)
        if cfg.fixed_electrode:
            # v8: install the ONE global electrode pad on this candidate.
            # The mask bytes are already in canonical array space; the env
            # design lattice uses CANONICAL_ORIGIN_M, so cell (40,40) is the
            # global axis.  No per-structure pad is ever substituted.
            from ..official3d import fixed_electrodes as FE
            init_mask = FE.canonical_mask(grid)
            pad = np.ascontiguousarray(FE.ELECTRODE_PAD_1MM & init_mask)
            info["fixed_electrode"] = {
                "source": "GLOBAL_ELECTRODE_PAD_1MM",
                "pad_hash": FE.pad_hash(),
                "dirichlet_cells": int(pad[:, :, 0].sum()),
                "radius_m": FE.ELECTRODE_RADIUS_M,
                "axis": "GLOBAL_CANONICAL_(0,0)",
            }
            return {"options": {"initial_mask": init_mask,
                                "initial_fixed": pad,
                                "initial_mask_source": f"FEASIBLE_LIBRARY:{cid}",
                                "initial_mask_hash": rec.geometry_hash},
                    "info": info}
        return {"options": {"initial_mask": grid.mask,
                            "initial_fixed": np.asarray(
                                grid.meta.get("fixed"), dtype=bool),
                            "initial_mask_source": f"FEASIBLE_LIBRARY:{cid}",
                            "initial_mask_hash": rec.geometry_hash},
                "info": info}

    def _best_feasible_record(self) -> dict[str, Any] | None:
        """Rank the REAL 100 V feasible re-checks, never the screen R.

        With ``band1_objective_verified`` the ranking is the verified 0-3 um
        net power; otherwise the best available physical objective is the
        temperature margin and the ranking is explicitly research-only.
        """
        cands = [r for r in self.official_evals if r.get("feasible")]
        if self.cfg.lifetime_reward_enabled:
            cands = [r for r in cands if (r.get("lifetime_risk") or {}).get("screen_pass") is True]
        if not cands:
            return None
        cfg = self.cfg
        if cfg.objective_mode == "constraint_first" and \
                cfg.band1_objective_verified:
            def key(r):
                v = r.get("P_rad_band1_W")
                return (v is None, -(v or 0.0))
            basis = "VERIFIED_BAND1_NET_POWER"
        else:
            def key(r):
                t = r.get("T_max_K")
                return (t is None, (t if t is not None else 1e9))
            basis = "LOWEST_T_MAX_RESEARCH_ONLY"
        best = sorted(cands, key=key)[0]
        out = dict(best)
        if cfg.lifetime_reward_enabled:
            basis = f"RESEARCH_LIFETIME_SCREEN_THEN_{basis}"
        out["ranking_basis"] = basis
        out["formal_objective"] = None
        out["n_feasible_rechecks"] = len(cands)
        return out

    def _v6_reward_adjustment(self, step: int, info: dict[str, Any]) -> float:
        """Radiation-feedback shaping from REAL 100 V results.

        Three terms, all bounded:

        * band1 progress relative to the best band1 seen so far (``tanh`` of a
          percent change, so a 3 % move is one unit and nothing can run away);
        * a temperature-margin guard: a design inside ``v6_margin_guard_K`` of
          the official limit gets NO band1 credit and an explicit penalty, so
          "buy radiation by overheating" cannot pay;
        * a bounded surrogate term from the direction model, applied only when
          the model's own held-out verdict says it is better than chance.

        Cold screen resistance is not used here at all.
        """
        cfg = self.cfg
        if not cfg.v6_objective:
            return 0.0
        adj = 0.0
        status = str(info.get("action_status") or "")
        if status.startswith("REJECTED"):
            adj -= 0.05
        row = next((e for e in reversed(self.official_evals)
                    if e.get("feasible") and
                    int(e.get("step") or -1) == int(step)), None)
        life_allows_performance = (not (cfg.lifetime_reward_enabled and cfg.lifetime_dense_feedback) or
                                   ((row or {}).get("lifetime_risk") or {}).get("screen_pass") is True)
        if row is not None:
            b1 = row.get("P_rad_band1_W")
            margin = row.get("safety_margin_K")
            guard_blocked = bool(margin is not None and
                                 float(margin) < float(cfg.v6_margin_guard_K))
            if b1 is not None:
                ref = self._v6_band1_ref
                if ref is None:
                    self._v6_band1_ref = float(b1)
                    ref = float(b1)
                if guard_blocked:
                    adj -= 0.30
                    self._v6_guard_hits += 1
                elif life_allows_performance:
                    rel_pct = 100.0 * (float(b1) - float(ref)) / max(ref, 1e-30)
                    adj += cfg.w_v6_band1 * math.tanh(
                        rel_pct / max(cfg.v6_band1_scale_pct, 1e-6))
            if margin is not None:
                adj += 0.05 * math.tanh(float(margin) / 1000.0)
            uni = row.get("temperature_uniformity")
            if uni is not None:
                adj -= 0.25 * float(uni)
        # bounded direction-model shaping on the action that was just taken
        model = getattr(self, "_v6_direction", None)
        if model is not None and life_allows_performance and info.get("action"):
            try:
                from .direction_model import features as _feat
                x = _feat(info["action"],
                          parent_R=(info.get("screen_meta") or {}).get("R_Ohm"))
                v, state = model.predict_bounded(x)
                if state != "NO_SIGNAL":
                    adj += cfg.w_v6_direction * math.tanh(v / 3.0)
                    self._v6_direction_used += 1
            except Exception:  # noqa: BLE001 -- shaping must never break a run
                pass
        return float(adj)

    def _v5_reward_adjustment(self, step: int, info: dict[str, Any]) -> float:
        """Verified-physics shaping on top of the real learning signal.

        Only values from a REAL 100 V feasible re-check enter this term.  When
        a feasible structure already exists the cold screen resistance is NOT
        the primary reward.  A refusal is penalised, and its reason is kept in
        telemetry so "no new feasible design" cannot be blamed on step count.
        """
        cfg = self.cfg
        if not cfg.v5_objective:
            return 0.0
        adj = 0.0
        status = str(info.get("action_status") or "")
        if status.startswith("REJECTED"):
            adj -= 0.05
        feas_row = next((e for e in reversed(self.official_evals)
                         if e.get("feasible") and
                         int(e.get("step") or -1) == int(step)), None)
        if feas_row is not None:
            b1 = feas_row.get("P_rad_band1_W")
            if b1 is not None and (not (cfg.lifetime_reward_enabled and cfg.lifetime_dense_feedback) or
                                  (feas_row.get("lifetime_risk") or {}).get("screen_pass") is True):
                # bounded relative term; a fixed 200 W anchor keeps early
                # small gains visible without requiring a baseline at runtime
                adj += cfg.w_band1 * math.tanh(
                    (float(b1) - 200.0) / 200.0)
            mar = feas_row.get("safety_margin_K")
            if mar is not None:
                adj += 0.05 * math.tanh(float(mar) / 1000.0)
            uni = feas_row.get("temperature_uniformity")
            if uni is not None:
                adj -= cfg.w_uniformity * float(uni)
        return float(adj)

    def _save_best_feasible_mask(self, rec: dict[str, Any],
                                 mask: np.ndarray) -> None:
        """Persist the REAL mask of the best verified design (for final_shape)."""
        np.save(self.out / "best_feasible_mask.npy",
                np.ascontiguousarray(mask, dtype=bool))
        (self.out / "best_feasible.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

    def _render_final_shape(self, result: dict[str, Any]) -> dict[str, Any] | None:
        """AGENTS #115: always emit final_shape.png from REAL geometry."""
        cfg = self.cfg
        mask_file = self.out / "best_feasible_mask.npy"
        selection = "BEST_100V_STEADY_SCREEN"
        if cfg.lifetime_reward_enabled:
            selection = "BEST_100V_LIFETIME_RISK_SCREEN"
        if not mask_file.exists():
            # fall back to the best screened REAL design saved by the recorder
            mask_file = self.out / "best_screen_mask.npy"
            selection = "BEST_ISOTHERMAL_SCREEN"
            if not mask_file.exists():
                mask_file = self.out / "best_design.npy"
                selection = "RETAINED_DESIGN_NO_RANKABLE_SCREEN"
                if (cfg.edit_voxel_cells is None and not cfg.lifetime_reward_enabled) or not mask_file.exists():
                    return None
        status = "SCREEN_ONLY"
        detail = "no 100 V feasible design; screened only"
        best = result.get("best_feasible")
        if best:
            status = "PHYSICALLY_FEASIBLE_UNDER_UNVERIFIED_ASSUMPTIONS"
            detail = (f"T_max={best.get('T_max_K')} K, "
                      f"R={best.get('R_Ohm')} ohm, "
                      f"band1={best.get('P_rad_band1_W')} W, "
                      f"rank={best.get('ranking_basis')}")
        render_kwargs = {}
        source = f"{cfg.method} seed {cfg.seed}"
        if cfg.edit_voxel_cells is not None or cfg.lifetime_reward_enabled:
            from ..official3d import fixed_electrodes as electrodes
            status = "SCREEN_ONLY"
            if cfg.edit_voxel_cells is not None:
                edit_mm = cfg.edit_voxel_cells * self.spec.spec.design_resolution_m * 1e3
                source += f" | {edit_mm:g} mm edit voxel"
            if selection == "RETAINED_DESIGN_NO_RANKABLE_SCREEN":
                status = "UNVERIFIED"
                detail = "Retained geometry; no rankable evaluation"
            elif cfg.lifetime_reward_enabled and best:
                detail = "100 V steady recession screen; device life and cold-start unverified"
            else:
                detail = ("100 V steady screen; cold-start unverified" if best
                          else "Isothermal screen; 100 V steady and cold-start unverified")
            if cfg.fixed_electrode:
                render_kwargs = {"origin": electrodes.CANONICAL_ORIGIN_M,
                                 "electrode_mask": electrodes.ELECTRODE_PAD_1MM & np.load(mask_file)}
        try:
            from ..visualization.final_shape import render_final_shape
            out = self.out / cfg.final_shape_name
            meta = render_final_shape(
                mask_file, out, source=source, feasibility=status, detail=detail,
                **render_kwargs)
            if cfg.edit_voxel_cells is not None or cfg.lifetime_reward_enabled:
                meta["selection"] = selection
            (self.out / "final_shape.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8")
            return meta
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"[:300],
                    "image": None}

    # -- helpers: corrected SAC (task §3-§6) -------------------------------
    def _setup_corrected_sac(self) -> dict[str, Any]:
        """Build the frozen PBRS shaper + constraint config for corrected runs."""
        out: dict[str, Any] = {}
        cfg = self.cfg
        if cfg.use_pbrs:
            from .pbrs import (PotentialConfig, PotentialShaper,
                               load_calibration, calibrate_from_telemetry)
            if cfg.pbrs_config and Path(cfg.pbrs_config).exists():
                pc = load_calibration(cfg.pbrs_config)
            else:
                # calibrate from this project's REAL 20k telemetry when present;
                # otherwise use documented defaults (still frozen + versioned)
                tele = [Path(cfg.root) / "official_rl_train" /
                        "sac_full_s0_20000_resume" / "telemetry.jsonl"]
                pc = calibrate_from_telemetry(
                    [str(t) for t in tele if t.exists()], gamma=cfg.gamma)
            pc.assert_gamma(cfg.gamma)
            self.shaper = PotentialShaper(pc)
            out["pbrs"] = self.shaper.cfg.to_dict()
            self._emit(f"PBRS version={pc.reward_version} "
                       f"logR=[{pc.logR_low},{pc.logR_high}]")
        return out

    def _maybe_transient(self, env: OfficialRLEnv, step: int) -> dict | None:
        """REAL 100 V transient risk at a fixed cadence (expensive PDE).

        The result is cached between solves and fed to BOTH the constraint
        cost and the heat potential, so the same physics label cannot be
        reused under two different interpretations.  A failed/right-censored
        solve is a data state, never a fabricated temperature.
        """
        cfg = self.cfg
        if int(cfg.transient_period) <= 0:
            return None
        if step % max(1, int(cfg.transient_period)) != 0 and \
                self._last_transient is not None:
            return self._last_transient
        try:
            from .transient_risk import assess_transient_risk
            from ..official3d import multires3d as MR
            k = int(round(self.spec.spec.solve_resolution_m /
                          self.spec.spec.design_resolution_m))
            coarse, _ = MR.coarsen_guard(
                env._grid, k, spec=self.spec.spec, gap_diagnostics=False)
            t0 = time.perf_counter()
            rec = assess_transient_risk(
                coarse, self.spec.spec, t_end_s=cfg.transient_t_end_s,
                dt_s=cfg.transient_dt_s, n_rays=int(cfg.transient_n_rays),
                label=f"PBRS_step_{step:05d}")
            self._transient_solves += 1
            self._transient_seconds += time.perf_counter() - t0
            d = rec.to_dict()
            d["risk_level"] = rec.risk_level
            d["transient_solve_step"] = int(step)
            self._last_transient = d
            return d
        except Exception as exc:  # noqa: BLE001
            self._last_transient = {
                "state": "SOLVE_FAILED", "t_hit_s": None,
                "right_censored": False, "physics_valid": False,
                "risk_level": None, "error": f"{type(exc).__name__}",
                "transient_solve_step": int(step)}
            return self._last_transient

    def _state_features(self, env: OfficialRLEnv, transient: dict | None):
        from .pbrs import features_from_evaluation
        return features_from_evaluation(
            env._evaluation,
            diagnostic_thermal=getattr(env, "diagnostic_thermal", None),
            transient=transient)

    def _constraint_config(self):
        from .constraint_sac import ConstraintConfig
        cfg = self.cfg
        kwargs = {"d_evaporation": 0.0} if cfg.lifetime_reward_enabled else {}
        return ConstraintConfig(eta_lambda=cfg.constraint_eta, d_hard=cfg.constraint_d,
                                d_thermal=cfg.constraint_d, gamma_C=cfg.gamma, **kwargs)

    def _apply_lifetime_feedback(self, env: OfficialRLEnv, info: dict) -> float:
        if not self.cfg.lifetime_reward_enabled or env._evaluation is None:
            return 0.0
        design_hash = env._evaluation.geometry_hash
        row = next((r for r in reversed(self.official_evals)
                    if r.get("design_geometry_hash") == design_hash), {})
        risk = row.get("lifetime_risk") or {}
        signal = risk.get("cost") or {}
        if not signal.get("valid") or signal.get("value") is None:
            return 0.0
        cost = float(signal["value"])
        cap = self.cfg.lifetime_cost_budget
        # Zero discounted violation budget in the existing evaporation slot.
        violation = max(0.0, (cost - cap) / (1.0 - cap))
        if self.cfg.lifetime_critic_feedback:
            env._engineering_costs = {**(env._engineering_costs or {}), "evaporation": violation}
            env._engineering_valid = {**(env._engineering_valid or {}), "evaporation": True}
        adj = -self.cfg.lifetime_reward_weight * cost if self.cfg.lifetime_dense_feedback else 0.0
        info["lifetime_risk"] = {"cost": signal, "source_step": row["step"],
                                 "design_geometry_hash": design_hash,
                                 "violation": violation, "reward_adjustment": adj}
        learn = info.get("learning_signal")
        if learn is not None:
            learn["components"]["lifetime_risk"] = adj
            learn["basis"]["lifetime_risk"] = LIFETIME_RISK_BASIS
        return adj

    def _constraint_cost(self, env: OfficialRLEnv, transient: dict | None
                         ) -> tuple[np.ndarray, np.ndarray, dict]:
        from .constraint_sac import constraint_costs
        ccfg = self._constraint_config()
        hard = dict(env._evaluation.hard_constraints) if env._evaluation else {}
        # engineering constraint costs from the last env step (geometry tier
        # always, thermal tier only when a real temperature field existed).
        eng = getattr(env, "_engineering_costs", None)
        eng_valid = getattr(env, "_engineering_valid", None)
        cost, valid = constraint_costs(hard, transient, ccfg,
                                       engineering=eng, engineering_valid=eng_valid)
        return cost, valid, ccfg.to_dict()

    def _emit(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with self.log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _record_event(self, kind: str, **data) -> None:
        # an explicit `step=` is the authoritative step; otherwise fall back
        # to the last recorded telemetry step (used for stage/checkpoint events)
        ev_step = data.pop("step", None)
        step = (int(ev_step) if ev_step is not None else
                (int(self.panel["step"][-1]) if self.panel["step"] else -1))
        e = {"kind": kind, "step": step, "wall": round(
                 time.perf_counter() - self._t0, 2), **data}
        self.events.append(e)
        self._emit(f"EVENT {kind}: {json.dumps(data, default=str)[:220]}")

    def _official_coarsen_factor(self) -> int:
        k = int(self.cfg.official_eval_coarsen or 0)
        if k <= 0:
            k = int(round(self.spec.spec.solve_resolution_m /
                          self.spec.spec.design_resolution_m))
        return k

    def _coarse(self, env):
        from ..official3d import multires3d as MR
        return MR.coarsen_guard(env._grid, self._official_coarsen_factor(),
                                spec=self.spec.spec, gap_diagnostics=False)

    def _radiation_for(self, grid, n_rays: int):
        """Build a radiation model that the lattice can actually support.

        The dense radiosity matrix is O(N^2) and refuses >9000 facets.  A thin
        0.2 mm structure has ~1.2e5 facets, so the verified sparse view-factor
        path (far_field_cells=4, the configuration validated in
        `reports/band1_radiation_validation.md`) is used instead.  The choice
        is recorded on the model so no caller can mistake it for dense.
        """
        from ..official3d import radiation as RA
        try:
            return RA.RadiationModel(grid, n_rays=n_rays)
        except ValueError as exc:
            if "dense radiosity limit" not in str(exc):
                raise
            # n_rays=8 on a 1.2e5-facet thin structure costs ~435 s to build;
            # n_rays=4 is 45 s and was validated at +0.96% vs n_rays=8, i.e.
            # inside the 2% relative-ranking threshold.  Absolute values are
            # never claimed from this path.
            rad = RA.RadiationModel(grid, n_rays=4, far_field_cells=4)
            return rad

    def _maybe_thermal(self, env: OfficialRLEnv, stage: str,
                       step: int) -> dict | None:
        """REAL 300 W prescribed-power steady thermal PDE.  DIAGNOSTIC ONLY.

        The official 100 V operating point has no steady state for every real
        candidate (OVER_TEMPERATURE); its temperature is never computed or
        invented here (AGENTS #68, task book section III stage 3).

        Each returned dict carries `thermal_solve_step` and the hash of the
        coarse lattice it was actually solved on, so a cached value can never
        masquerade as a fresh measurement.
        """
        if stage not in ("C_thermal_constraint", "D_multi_physics"):
            # Never let a cached field from an earlier design be charged to a
            # later step: the temperature label would no longer describe the
            # candidate being evaluated.
            env.diagnostic_thermal = None
            env.diagnostic_thermal_grid = None
            return None
        if step % max(1, self.cfg.thermal_period) != 0:
            return getattr(env, "diagnostic_thermal", None)
        try:
            from ..official3d import coupled
            from .contracts import mesh_hash
            t0 = time.perf_counter()
            coarse, _ = self._coarse(env)
            rad = self._radiation_for(coarse, self.cfg.official_eval_n_rays)
            op = coupled.solve_prescribed_power(
                coarse, self.spec.spec, 300.0,
                rad=rad, n_rays=self.cfg.official_eval_n_rays)
            self._n_thermal_solves += 1
            self._thermal_solve_seconds += time.perf_counter() - t0
            base = {
                "basis": "DIAGNOSTIC_300W_NOT_OFFICIAL",
                "thermal_solve_step": int(step),
                "coarse_mesh_hash": mesh_hash(coarse),
            }
            if str(op.status) != "OK":
                env.diagnostic_thermal_grid = None
                return {**base, "status": "NO_STEADY_STATE"}
            # The real field is attached so the engineering thermal tier
            # (CV_T / evaporation / creep) is MEASURED, not silently masked.
            # It is explicitly a DIAGNOSTIC 300 W field on the coarse solve
            # lattice, never the official 100 V temperature.
            env.diagnostic_thermal_grid = coarse
            return {**base, "status": "OK",
                    "T_max_K": float(op.T_max_K),
                    "T_mean_K": float(op.T_mean_K),
                    "T_std_K": float(op.T_std_K),
                    "energy_imbalance": float(op.energy_imbalance),
                    "T_field": np.asarray(op.T, float),
                    "note": ("real verified electro-thermal steady solve at a "
                             "prescribed 300 W; NOT the official 100 V point; "
                             "official_T_max_K stays None")}
        except Exception as exc:  # noqa: BLE001
            env.diagnostic_thermal_grid = None
            return {"status": "NO_STEADY_STATE",
                    "basis": "DIAGNOSTIC_300W_NOT_OFFICIAL",
                    "thermal_solve_step": int(step),
                    "error": f"{type(exc).__name__}"}

    def _official_eval(self, env: OfficialRLEnv, step: int,
                       tag: str) -> dict:
        """A GENUINE official 100 V coupled electro-thermal solve.

        No surrogate, no prescribed 300 W, no invented temperature.  When the
        solver returns OVER_TEMPERATURE the temperature is recorded as `None`
        (AGENTS #68); a divergence iterate is never called a temperature.
        Feasibility additionally requires a rankable coarse guard, the exact
        integer design-lattice volume, single connectivity, electrodes and a
        converged steady T below the OFFICIAL 3000 C limit.
        """
        from ..official3d import coupled, design_eval as DE
        from .contracts import mesh_hash
        rec: dict = {"step": int(step), "tag": tag,
                     "voltage_V": float(self.spec.spec.voltage_V),
                     "basis": "REAL_100V_COUPLED_ELECTRO_THERMAL_PDE"}
        if self.cfg.lifetime_reward_enabled and env._evaluation is not None:
            rec["design_geometry_hash"] = env._evaluation.geometry_hash
        try:
            t0 = time.perf_counter()
            coarse, guard = self._coarse(env)
            rad = self._radiation_for(coarse, self.cfg.official_eval_n_rays)
            op = coupled.solve_operating_point(
                coarse, self.spec.spec, voltage=self.spec.spec.voltage_V,
                rad=rad, n_rays=self.cfg.official_eval_n_rays,
                n_outer=int(self.cfg.official_eval_n_outer),
                tol_K=float(self.cfg.official_eval_tol_K),
                label=f"TRAIN_OFFICIAL_100V_{tag}")
            self._n_official_solves += 1
            self._official_solve_seconds += time.perf_counter() - t0
            status = str(op.status)
            T = (float(op.T_max_K) if status == "OK"
                 and np.isfinite(op.T_max_K) else None)
            R = (float(op.resistance_Ohm)
                 if np.isfinite(op.resistance_Ohm) else None)
            P = (float(op.power_W) if np.isfinite(op.power_W) else None)
            vol_ok = bool(int(np.asarray(env._grid.mask, bool).sum()) ==
                          int(DE.official_cell_count(self.spec.spec)))
            conn_ok = bool(int(coarse.component_sizes().size) == 1)
            guard_ok = bool(guard.get("rankable_by_coarse_resistance", False))
            T_ok = bool(T is not None and T < self.spec.spec.T_limit_K)
            band1 = (float(op.P_rad_band1_W)
                     if status == "OK" and np.isfinite(op.P_rad_band1_W)
                     else None)
            rec.update({
                "status": status,
                "T_max_K": T,
                "T_limit_K": float(self.spec.spec.T_limit_K),
                "R_Ohm": R,
                "P_W": P,
                "P_rad_all_W": (float(op.P_rad_W) if status == "OK" else None),
                "P_rad_band1_W": band1,
                "radiation_grading": (
                    "NUMERICALLY_SOLVED_APPROXIMATE_RADIATION h<=0.2mm"
                    if self.cfg.band1_objective_verified
                    else "RESEARCH_PROXY_UNVALIDATED"),
                "energy_imbalance": (float(op.energy_imbalance)
                                     if status == "OK" else None),
                "safety_margin_K": (float(self.spec.spec.T_limit_K - T)
                                    if T is not None else None),
                "temperature_uniformity": (
                    float(op.T_std_K / op.T_max_K)
                    if (status == "OK" and op.T_max_K) else None),
                "coarse_mesh_hash": mesh_hash(coarse),
                "design_geometry_hash": (env._evaluation.geometry_hash
                                         if env._evaluation else None),
                "checks": {"steady_converged": status == "OK",
                           "T_below_official_limit": T_ok,
                           "equal_volume_design_lattice": vol_ok,
                           "single_connectivity": conn_ok,
                           "coarse_guard_rankable": guard_ok},
                "feasible": bool(status == "OK" and T_ok and vol_ok
                                 and conn_ok and guard_ok),
                "seconds": round(time.perf_counter() - t0, 4),
            })
            if rec["feasible"]:
                rec["_mask"] = np.array(env._grid.mask, dtype=bool)
                # v5 verified feedback: real band1 of THIS feasible design,
                # temperature margin and uniformity.  All masked when absent.
                if band1 is not None:
                    self._v5_last_band1_W = band1
                if rec.get("safety_margin_K") is not None:
                    self._v5_last_margin_K = float(rec["safety_margin_K"])
                if rec.get("temperature_uniformity") is not None:
                    self._v5_last_uniformity = float(
                        rec["temperature_uniformity"])
                # ---- v6: REAL temperature field becomes the move prior -----
                # The action space may prefer relocating material into hot
                # regions; that prior is the measured field of the last
                # feasible design, never an estimate.  The field is upsampled
                # from the solve lattice and its age is implicit (it is only
                # replaced by another real solve).
                if (self.cfg.v6_objective and self.cfg.v6_use_heat_prior
                        and op.T is not None):
                    try:
                        k = int(round(self.spec.spec.solve_resolution_m /
                                      self.spec.spec.design_resolution_m))
                        T_up = np.repeat(np.repeat(np.repeat(op.T, k, 0), k, 1),
                                         k, 2)
                        shape = env._grid.shape
                        out = np.zeros(shape, float)
                        sl = tuple(slice(0, min(a, b))
                                   for a, b in zip(T_up.shape, shape))
                        out[sl] = T_up[sl]
                        env.action_space_obj.heat_field = out
                        self._v6_heat_prior_updates += 1
                    except Exception:  # noqa: BLE001
                        pass
                if self._v6_band1_ref is None and band1 is not None:
                    self._v6_band1_ref = float(band1)

        except Exception as exc:  # noqa: BLE001
            rec.update({"status": f"SOLVE_FAILED_{type(exc).__name__}",
                        "T_max_K": None, "feasible": False,
                        "error": str(exc)[:200]})
        if self.cfg.lifetime_reward_enabled:
            cfg = self.cfg
            args = {"ref_temperature_K": cfg.lifetime_ref_temperature_K,
                    "ref_width_m": cfg.lifetime_ref_width_m, "cost_budget": cfg.lifetime_cost_budget,
                    "mesh_hash": rec.get("coarse_mesh_hash"), "physics_hash": self.spec.physics_hash()}
            reason = "100 V steady screen failed or was vetoed"
            if rec["feasible"]:
                rec["coupling_converged"] = op.coupling_converged
                rec["coupling_delta_K"] = op.coupling_delta_K
                reason = None if op.coupling_converged else "Electro-thermal outer iteration not converged"
            if reason is None:
                rec["lifetime_risk"] = measure_lifetime_risk(coarse, op.T, rad.facets, **args)
            else:
                rec["lifetime_risk"] = measure_lifetime_risk(
                    None, None, None, unmeasured_reason=reason, **args)
        mask = rec.pop("_mask", None)
        self.official_evals.append(rec)
        if mask is not None:
            prev = self._best_feasible_record()
            # Save the mask only when THIS record is the current best under
            # the run's honest ranking basis (never merely because it is new).
            if prev is not None and prev.get("step") == rec.get("step") \
                    and prev.get("design_geometry_hash") == rec.get(
                        "design_geometry_hash"):
                self._save_best_feasible_mask(prev, mask)
        self._record_event("OFFICIAL_100V_RECHECK", step=step,
                           status=rec["status"],
                           feasible=rec.get("feasible"),
                           T_max_K=rec.get("T_max_K"),
                           P_rad_band1_W=rec.get("P_rad_band1_W"))
        return rec

    def _stage_for_step(self, step: int) -> str:
        cfg = self.cfg
        if cfg.curriculum_mode == "fractional":
            total_w = sum(int(cfg.steps_per_stage.get(s, 0))
                          for s in cfg.stages) or 1
            frac = float(step) / max(1, cfg.total_steps)
            acc = 0
            for s in cfg.stages:
                acc += int(cfg.steps_per_stage.get(s, 0))
                if frac < acc / total_w - 1e-12:
                    return s
            return cfg.stages[-1]
        acc = 0
        for s in cfg.stages:
            acc += int(cfg.steps_per_stage.get(s, 0))
            if step < acc:
                return s
        return cfg.stages[-1]

    # -- checkpointing -----------------------------------------------------
    def _ckpt_path(self, tag: str) -> Path:
        return self.ckpt_dir / f"{tag}.pt"

    def _save_ckpt(self, agent: SACAgent, env, step: int, tag: str) -> Path:
        # The checkpoint is resuming AT `step`, so its ledger must describe
        # the state BEFORE that step was executed.  Otherwise the restored
        # counters replay this step's env/PDE once more.
        led = self.ledger.snapshot()
        led["n_env_steps"] = int(step)
        pde = dict(led.get("n_pde_by_level") or {})
        pde[L1] = min(int(pde.get(L1, 0)), int(step))
        led["n_pde_by_level"] = pde
        led["n_pde_total"] = int(sum(pde.values()))
        extra = {
            "step": step, "seed": self.cfg.seed, "method": self.cfg.method,
            "run_id": self.run_id, "stage": self._stage_for_step(step),
            "best_screen_R": env._best_screen_R,
            "best_screen_step": env._best_screen_step,
            "n_accepted": env._accepted,
            "stop_reason": self.stop_reason,
            "config": self.cfg.to_dict(),
            "panel": {k: list(v) for k, v in self.panel.items()},
            "events": list(self.events),
            # audit continuity across resume
            "geom_hashes": sorted(self._geom_hashes),
            "official_evals": list(self.official_evals),
            "n_official_solves": self._n_official_solves,
            "official_solve_seconds": self._official_solve_seconds,
            "n_thermal_solves": self._n_thermal_solves,
            "thermal_solve_seconds": self._thermal_solve_seconds,
            "n_selection_solves": self._n_selection_solves,
            # monitor progress so a resumed run cannot duplicate aggregate
            # rows, evaluations or best-solution records
            "monitor": self.monitor.state_dict(),
            "last_evaluation": self.monitor.last_evaluation(),
            # corrected-SAC continuity across resume
            "prev_features": self.prev_features,
            "transient": self._last_transient,
            "transient_solves": self._transient_solves,
            "transient_seconds": self._transient_seconds,
            "noop_shaping_suppressed": self._n_noop_shaping_suppressed,
            "constraint_log": list(self._constraint_log),
            # a resumed run must carry its PREVIOUS budget too, otherwise
            # physics cost looks artificially cheap in the fair table
            "ledger": led,
            "wall_seconds": round(time.perf_counter() - self._t0, 3),
        }
        p = agent.save(self._ckpt_path(tag), extra=extra)
        # current design lattice mask, for exact resume
        if env._grid is not None:
            np.save(self.ckpt_dir / f"{tag}_design.npy",
                    np.asarray(env._grid.mask, bool))
        return p

    def _latest_ckpt(self) -> Path | None:
        cands = sorted(self.ckpt_dir.glob("step_*.pt"))
        return cands[-1] if cands else None

    # -- anomaly / stagnation detection -----------------------------------
    def _guard(self, agent: SACAgent, step: int, losses: dict | None) -> str | None:
        if losses is not None and not losses.get("finite", True):
            return "ANOMALY_NONFINITE_LOSS"
        if losses is not None:
            for k in ("critic_loss", "actor_loss", "alpha"):
                v = losses.get(k)
                if v is not None and (not np.isfinite(v) or abs(v) > 1e7):
                    return f"ANOMALY_DIVERGED_{k.upper()}"
        W = self.cfg.repeat_window
        if len(self.panel["new_structure"]) >= W:
            recent = self.panel["new_structure"][-W:]
            if sum(recent) == 0:
                return "ANOMALY_ALL_ACTIONS_REPEAT_OR_INVALID"
        # PDE failure rate: VETO/open screens are counted, not hidden
        if len(self.panel["screen_R"]) >= W:
            recent = self.panel["screen_R"][-W:]
            bad = sum(1 for v in recent if v is None)
            if bad / W > self.cfg.max_pde_error_rate:
                return "ANOMALY_PDE_ERROR_RATE"
        S = self.cfg.stagnation_window
        if step > S and len(self.panel["new_structure"]) >= S:
            if sum(self.panel["new_structure"][-S:]) < \
                    self.cfg.stagnation_min_new_structures:
                return "REWARD_STAGNATION_NO_NEW_STRUCTURES"
        return None

    # -- main --------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        cfg = self.cfg
        if cfg.method in ("active_search", "hierarchical_rl"):
            raise ValueError("Use scripts/run_topology_policy_comparison.py for candidate policies")
        self._emit(f"START method={cfg.method} seed={cfg.seed} "
                   f"total_steps={cfg.total_steps} device={cfg.device}")
        # Any sac_* method is a real SAC run.  Module-level ablation methods
        # (C1/C2/B2/...) must be recognised without editing this list again;
        # method-specific historical behaviour below is still keyed by exact
        # name, so sac_full / sac_standard remain byte-compatible.
        is_rl = cfg.method.startswith("sac_")
        shared_feedback = is_rl or cfg.lifetime_reward_enabled
        agent = None
        buffer = None
        corrected = {}
        self._corrected = corrected
        if is_rl:
            corrected = self._setup_corrected_sac()
            self._corrected = corrected
            ccfg = self._constraint_config()
            sc = SACConfig(lr=cfg.lr, batch_size=cfg.batch_size,
                           warmup_steps=cfg.warmup_steps,
                           updates_per_step=cfg.updates_per_step,
                           buffer_capacity=cfg.total_steps + 64,
                           gamma=cfg.gamma, tau=cfg.tau,
                           aux_weight=cfg.aux_weight, device=cfg.device,
                           seed=cfg.seed,
                           use_constraint_critic=bool(cfg.use_constraint_critic),
                           mask_untrained_evaporation=cfg.lifetime_reward_enabled,
                           constraint_config=ccfg)
            agent = SACAgent(sc)
            buffer = ReplayBuffer(cfg.total_steps + 64)
            if cfg.freeze_policy:
                if not cfg.frozen_checkpoint:
                    raise ValueError("freeze_policy requires frozen_checkpoint")
                ckpt = Path(cfg.frozen_checkpoint)
                if not ckpt.is_absolute():
                    ckpt = (Path.cwd() / ckpt).resolve()
                info = agent.load(ckpt)
                self._emit(f"[FROZEN POLICY] loaded {ckpt} -> {info.get('status')} "
                           f"n_updates={agent.n_updates}; "
                           f"deterministic={not cfg.freeze_stochastic_actor}")
                self._frozen_policy = True
                self._frozen_checkpoint = str(ckpt)
                self._frozen_actor_n_updates = int(agent.n_updates)
            else:
                self._frozen_policy = False

        signal = TrainingSignal(
            "A_geometry_capability" if cfg.method != "sac_standard"
            else "B_electric_topology",
            thermal_period=cfg.thermal_period,
            internal_shaping=not bool(cfg.use_pbrs))
        # "standard SAC" = geometry + screen electric only, no thermal stage
        if cfg.method == "sac_standard":
            signal.set_stage("B_electric_topology",
                             STAGE_WEIGHTS["B_electric_topology"])

        env = OfficialRLEnv(
            self.spec, episode_length=cfg.total_steps + 2, seed=cfg.seed,
            root=cfg.root, run_id=self.run_id,
            record_history=bool(cfg.record_history),
            history_path=(self.history_path if cfg.record_history else None),
            action_mode=cfg.action_mode,
            allow_topology_change=cfg.allow_topology_change,
            bridge_thresh=cfg.bridge_thresh, edit_voxel_cells=cfg.edit_voxel_cells,
            lifetime_risk_enabled=cfg.lifetime_reward_enabled)
        # remove the duplicate advisory BFS; rankable verdicts are unchanged
        env.fast_gap_diagnostics = True
        # v6: a weak, bounded direction model may shape the reward toward
        # actions that LOOK like they raise band1.  It is loaded only when the
        # run explicitly asks for it and its held-out verdict allows it.
        if cfg.v6_objective and cfg.v6_direction_model:
            try:
                from .direction_model import DirectionModel
                self._v6_direction = DirectionModel.load(cfg.v6_direction_model)
                self._emit("V6 direction model: "
                           f"{self._v6_direction.report.get('verdict')} "
                           f"(noise floor "
                           f"{self._v6_direction.noise_floor_pct:.2f}%)")
            except Exception as exc:  # noqa: BLE001
                self._emit(f"V6 direction model NOT loaded: {exc}")
                self._v6_direction = None
        # v4 starting condition: a REAL feasible-library design or the solid
        # cylinder.  Resolved once so every reset uses the same seed geometry.
        init = self._resolve_init_options()
        self._init_info = init["info"]
        self._init_options = init["options"]
        if init["info"].get("applied"):
            self._emit(f"INIT strategy={init['info']['strategy']} "
                       f"candidate={init['info'].get('candidate_id')} "
                       f"grading={init['info'].get('grading')}")
        elif init["info"].get("error"):
            self._emit(f"INIT fallback to cylinder: {init['info']['error']}")
        # REAL history provenance: every step is in telemetry.jsonl, the
        # animation keeps one real frame per `history_stride` geometry change.
        env.history_stride = max(1, int(cfg.history_stride))
        env.history_provenance = (
            f"REAL SAC TRAINING HISTORY ({cfg.method}, seed {cfg.seed}, "
            f"{cfg.total_steps} steps); STRIDE={cfg.history_stride} real "
            "frames; no interpolation; full telemetry in telemetry.jsonl")
        env.training_provenance_note = (
            f"REAL SAC TRAINING HISTORY, method={cfg.method}, seed={cfg.seed}. "
            f"Only 1 in {cfg.history_stride} geometry-changing REAL steps is "
            "stored here (960 KB per 0.1 mm mask); ALL steps are in "
            "telemetry.jsonl. Frames are never interpolated. R/P are each "
            "candidate's own L1 SCREEN_ONLY coarse solve; VETOed/open circuits "
            "are flagged; formal reward stays None while radiation/lifetime "
            "are UNVERIFIED. Official 100 V is never claimed from this file.")
        if not is_rl:
            env.history_provenance = (
                f"REAL BASELINE HISTORY ({cfg.method}, seed {cfg.seed}); "
                f"STRIDE={cfg.history_stride} real frames; no interpolation")
            env.training_provenance_note = (
                f"REAL BASELINE SEARCH HISTORY ({cfg.method}, seed={cfg.seed}), "
                "no trained policy; SCREEN_ONLY physics; official 100 V is "
                "never claimed from this file.")

        # ---- monitoring setup (same training process, not a demo) -------
        def _gpu_memory() -> tuple[float | None, float | None]:
            try:
                import torch
                if not torch.cuda.is_available():
                    return None, None
                return (torch.cuda.memory_allocated() / 1048576.0,
                        torch.cuda.memory_reserved() / 1048576.0)
            except Exception:  # noqa: BLE001
                return None, None

        self.monitor.set_gpu_sampler(_gpu_memory)

        def _eval_env_factory():
            action_options = {}
            if cfg.edit_voxel_cells is not None:
                action_options = dict(action_mode=cfg.action_mode,
                                      allow_topology_change=cfg.allow_topology_change,
                                      bridge_thresh=cfg.bridge_thresh,
                                      edit_voxel_cells=cfg.edit_voxel_cells)
            return OfficialRLEnv(
                self.spec, episode_length=max(2, cfg.eval_steps + 2),
                seed=cfg.seed + cfg.eval_seed_offset,
                root=cfg.root, run_id=f"{self.run_id}_eval",
                record_history=False, history_path=None, **action_options)

        # ---- resume -----------------------------------------------------
        step0 = 0
        ck = self._latest_ckpt() if cfg.resume else None
        if ck is not None and agent is not None:
            ck_cfg = {}
            try:
                info = agent.load(ck)
                mask_file = self.ckpt_dir / f"{ck.stem}_design.npy"
                ex = info.get("extra", {})
                ck_cfg = ex.get("config") or {}
                lifetime_keys = ("lifetime_reward_enabled", "lifetime_ref_temperature_K",
                                 "lifetime_ref_width_m", "lifetime_cost_budget", "lifetime_reward_weight")
                if ((cfg.lifetime_reward_enabled or ck_cfg.get("lifetime_reward_enabled"))
                        and (any(ck_cfg.get(k) != getattr(cfg, k) for k in lifetime_keys)
                             or any(ck_cfg.get(k, True) != getattr(cfg, k) for k in
                                    ("lifetime_dense_feedback", "lifetime_critic_feedback")))):
                    raise RuntimeError("Checkpoint lifetime settings differ; use a new run ID")
                obs, _ = env.reset(seed=cfg.seed, options=getattr(self, "_init_options", None))
                if mask_file.exists():
                    from ..official3d.voxel import VoxelGrid
                    m = np.load(mask_file)
                    env._grid = VoxelGrid(np.ascontiguousarray(m, bool),
                                          env._grid.h, env._grid.origin,
                                          dict(env._grid.meta))
                    env._evaluation = self._evaluate_current(env)
                    # A restored grid MUST get its L1 SCREEN_ONLY screen
                    # re-attached.  Without this the evaluation carried by
                    # env._evaluation has no screen_meta; because a resumed
                    # policy rarely beats the restored best R, env.step never
                    # replaces that object, every post-resume screen_R is
                    # None, and the PDE-error-rate guard stops the run.
                    # This was the actual cause of the 20k continuation
                    # stopping at step 5858 after 63 s.
                    env._attach_l1(env._grid, env._evaluation)
                    env._accepted = int(ex.get("n_accepted", 0))
                    obs = env._observation()
                step0 = int(ex.get("step", 0))
                if ex.get("panel"):
                    for k, v in ex["panel"].items():
                        if k in self.panel:
                            self.panel[k] = list(v)
                self.events = list(ex.get("events", []))
                env._best_screen_R = ex.get("best_screen_R")
                env._best_screen_step = ex.get("best_screen_step")
                env._step_i = step0
                # restore real audit bookkeeping so resumed totals are true
                self._geom_hashes = set(ex.get("geom_hashes", []))
                led = dict(ex.get("ledger") or {})
                # `step0` is authoritative for already-executed environment
                # steps and their one L1 screen PDE each.
                self.ledger.n_env_steps = int(step0)
                self.ledger.n_gradient_updates = int(
                    led.get("n_gradient_updates", 0))
                self.ledger.n_geometry_candidates = int(
                    led.get("n_geometry_candidates", len(self._geom_hashes)))
                levels = dict(led.get("n_pde_by_level") or {})
                levels[L1] = int(step0)
                self.ledger.n_pde.update(levels)
                self.ledger.n_high_fidelity = int(
                    led.get("n_high_fidelity", 0))
                self.ledger._hashes = set(self._geom_hashes)
                self._ledger_restored = bool(ex.get("ledger"))
                self.official_evals = list(ex.get("official_evals", []))
                self._n_official_solves = int(ex.get("n_official_solves", 0))
                self._official_solve_seconds = float(
                    ex.get("official_solve_seconds", 0.0))
                self._n_thermal_solves = int(ex.get("n_thermal_solves", 0))
                self._thermal_solve_seconds = float(
                    ex.get("thermal_solve_seconds", 0.0))
                self._n_selection_solves = int(ex.get("n_selection_solves", 0))
                self.prev_features = ex.get("prev_features")
                self._last_transient = ex.get("transient")
                self._transient_solves = int(ex.get("transient_solves", 0))
                self._transient_seconds = float(ex.get("transient_seconds", 0.0))
                self._n_noop_shaping_suppressed = int(
                    ex.get("noop_shaping_suppressed", 0))
                self._constraint_log = list(ex.get("constraint_log", []))
                # the monitor re-reads its own CSV/JSONL on construction; the
                # checkpoint copy is authoritative for e.g. TB directory
                _mon = ex.get("monitor") or {}
                if _mon:
                    self.monitor._last_eval_step = max(
                        self.monitor._last_eval_step,
                        int(_mon.get("last_eval_step", -1)))
                    if _mon.get("best_solution"):
                        self.monitor._best = _mon["best_solution"]
                    last_ev = ex.get("last_evaluation") or {}
                    rm = last_ev.get("reward_mean")
                    if rm is not None:
                        self.monitor._last_eval_reward = float(rm)
                    if last_ev.get("success_rate") is not None:
                        self.monitor._last_eval_success = float(
                            last_ev["success_rate"])
                    if last_ev.get("physics_feasible_rate") is not None:
                        self.monitor._last_eval_phys = float(
                            last_ev["physics_feasible_rate"])
                self._resume_wall = float(ex.get("wall_seconds", 0.0))
                self.started_step = step0
                self._record_event("RESUMED", path=str(ck), step=step0)
            except Exception as exc:  # noqa: BLE001
                self._record_event("RESUME_FAILED", error=str(exc)[:160])
                if cfg.lifetime_reward_enabled or ck_cfg.get("lifetime_reward_enabled"):
                    raise
                step0 = 0
                obs, _ = env.reset(seed=cfg.seed, options=getattr(self, "_init_options", None))
        else:
            obs, _ = env.reset(seed=cfg.seed, options=getattr(self, "_init_options", None))

        self.monitor.start(total_steps=cfg.total_steps, start_step=step0,
                           episode_length=cfg.total_steps + 2,
                           config={"resume_wall_seconds": self._resume_wall,
                                   "n_updates": (agent.n_updates
                                                 if agent else 0)})
        rng = np.random.default_rng(cfg.seed + 991)
        # CMA-ES baseline: same 12-D continuous action, same env, same step
        # budget.  Candidates from one generation are consumed on successive
        # steps; the covariance update happens after the whole generation has
        # been evaluated, so its physical-evaluation count matches SAC
        # one-for-one instead of being a separate synthetic optimiser.
        cma = None
        cma_queue: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        cma_batch: dict[str, list] = {"y": [], "z": [], "fit": []}
        if cfg.method == "cmaes":
            from .actions import ACTION_DIM
            from .cmaes_baseline import CMAES
            cma = CMAES(ACTION_DIM,
                        popsize=max(2, int(cfg.cmaes_popsize)),
                        seed=cfg.seed, sigma=0.3)
        prev_best_R = env._best_screen_R
        last_stage = None
        # A step-0 100 V solve must describe the START, not the structure
        # after the first action.  Earlier v5 results labelled post-action
        # rechecks as step 0; those records are still usable, but their label
        # is reported honestly in the analysis.  New runs use this baseline.
        if cfg.official_eval_period > 0:
            self._official_eval(env, 0, "start_before_action")
        try:
            for step in range(step0, cfg.total_steps):
                stage = self._stage_for_step(step)
                if stage != last_stage:
                    # The dense learning signal must follow the SAME
                    # curriculum as the environment for EVERY RL method.
                    # Previously only sac_full advanced the signal's stage
                    # weights, so the corrected models (sac_pbrs /
                    # sac_physics) ran all 2000 steps with the
                    # A_geometry_capability weights (screen_R = 0.0,
                    # thermal = 0.0) -- i.e. no electric or thermal term in
                    # the base task reward at all.  That broke the
                    # equal-curriculum fairness contract of the A/B/C
                    # comparison and crippled the corrected models.
                    if shared_feedback:
                        signal.set_stage(stage, STAGE_WEIGHTS[stage])
                    env.training_stage = stage
                    self._record_event("STAGE_CHANGE", stage=stage, step=step)
                    last_stage = stage

                env.diagnostic_thermal = self._maybe_thermal(env, stage, step)
                t_step = time.perf_counter()

                # ---- choose action --------------------------------------
                act_meta: dict = {}
                if is_rl:
                    if getattr(self, "_frozen_policy", False):
                        # frozen policy: no warmup random phase, deterministic
                        # actor, so the ONLY variable is the start structure /
                        # env seed.  This is the generalisation test.
                        action, act_meta = agent.act(
                            obs, deterministic=not cfg.freeze_stochastic_actor)
                    elif buffer is not None and len(buffer) < cfg.warmup_steps:
                        action = rng.uniform(-1, 1, 12).astype(np.float32)
                        deterministic = False
                    else:
                        action, act_meta = agent.act(obs, deterministic=False)
                elif cfg.method == "random":
                    action = rng.uniform(-1, 1, 12).astype(np.float32)
                elif cfg.method == "cmaes":
                    if not cma_queue:
                        xs, ys, zs = cma.ask()
                        cma_queue = [(
                            np.asarray(x, np.float32),
                            np.asarray(y, np.float64),
                            np.asarray(z, np.float64))
                            for x, y, z in zip(xs, ys, zs)]
                    action, _cma_y, _cma_z = cma_queue.pop(0)
                    cma_batch["y"].append(_cma_y)
                    cma_batch["z"].append(_cma_z)
                elif cfg.method == "local_search":
                    action = self._local_search_action(env, rng)
                else:  # global_search: real global moves + greedy screen accept
                    action = self._global_search_action(env, rng, obs)

                # state BEFORE the step, for strict PBRS Phi(s) and no-op check
                transient_now = self._maybe_transient(env, step) if cfg.use_pbrs \
                    or cfg.use_constraint_critic else None
                f_before = (self._state_features(env, transient_now)
                            if self.shaper is not None else None)
                hash_before = (env._evaluation.geometry_hash
                               if env._evaluation else None)

                # ---- one REAL environment step ---------------------------
                obs2, reward, term, trunc, info = env.step(
                    action,
                    training_signal=(signal if shared_feedback else None),
                    acceptance_mode=("v5" if (cfg.v5_objective or
                                              cfg.v6_objective) else
                                     "screen_r"))
                done = bool(term or trunc)
                if cfg.v5_objective or cfg.v6_objective:
                    _reason = str((info.get("action") or {}).get(
                        "rejection_reason") or "")
                    if _reason:
                        self._v5_rejection_counts[_reason] = (
                            self._v5_rejection_counts.get(_reason, 0) + 1)
                if cfg.v5_objective and is_rl and not cfg.lifetime_reward_enabled:
                    reward = float(reward) + self._v5_reward_adjustment(
                        step, info)
                if (cfg.v6_objective or cfg.lifetime_reward_enabled) and shared_feedback:
                    # v6 ONLY: the real 100 V re-check must exist BEFORE the
                    # radiation reward is formed.  v4/v5 arms keep their
                    # original post-step timing and are never re-scored with
                    # a different learning signal.
                    if (step > 0 and cfg.official_eval_period > 0 and (
                            step % cfg.official_eval_period == 0 or
                            step == cfg.total_steps - 1)):
                        self._official_eval(env, step, f"step_{step:05d}")
                    reward = float(reward) + self._apply_lifetime_feedback(env, info)
                    if cfg.v5_objective and cfg.lifetime_reward_enabled:
                        reward += self._v5_reward_adjustment(step, info)
                    reward += self._v6_reward_adjustment(step, info)
                sm = dict(info.get("screen_meta", {}) or {})
                # attach real thermal/transient measurements for masked aux
                info["diagnostic_thermal"] = getattr(env, "diagnostic_thermal", None)
                info["transient"] = self._last_transient
                lab, msk = _aux_labels(info, prev_best_R)

                # ---- PBRS: bounded, versioned, no-op-safe (task §5) ------
                pbrs_rec: dict[str, Any] | None = None
                if self.shaper is not None:
                    transient_after = self._maybe_transient(env, step)
                    f_after = self._state_features(env, transient_after)
                    state_changed = bool(
                        (env._evaluation.geometry_hash if env._evaluation
                         else None) != hash_before)
                    pbrs_rec = self.shaper.shape(
                        reward, f_before or f_after, f_after,
                        terminated=bool(term), state_changed=state_changed)
                    if pbrs_rec["no_op_shaping_suppressed"]:
                        self._n_noop_shaping_suppressed += 1
                    reward = float(pbrs_rec["shaped_reward"])
                    info["pbrs"] = pbrs_rec

                # ---- constraint cost (task §6): conservative state cost --
                cost_vec = cost_mask = None
                ccfg_dict = None
                if cfg.use_constraint_critic:
                    cost_vec, cost_mask, ccfg_dict = self._constraint_cost(
                        env, self._last_transient)
                    rec = {"step": step, "costs": cost_vec.tolist(),
                           "valid": cost_mask.tolist(),
                           "transient_state": (self._last_transient or {}).get(
                               "state")}
                    self._constraint_log.append(rec)
                    info["constraint_cost"] = rec
                if cma is not None:
                    # Lower reward is worse; CMA-ES minimises -reward.
                    cma_batch["fit"].append(-float(reward))
                    if len(cma_batch["fit"]) >= int(cma.lam):
                        cma.tell(np.asarray(cma_batch["y"]),
                                 np.asarray(cma_batch["z"]),
                                 np.asarray(cma_batch["fit"], dtype=float))
                        cma_batch = {"y": [], "z": [], "fit": []}
                # REAL distinct-geometry ledger: only genuine geometry-changing
                # legal actions count (a REPEAT / REJECTED action is not a new
                # design).  The smoke run reported 0 here because the counter
                # was never incremented -- fixed.
                gh = info.get("geometry_hash")
                if info.get("action_status") == "OK" and gh:
                    self._geom_hashes.add(str(gh))
                    self.ledger.count_candidate(str(gh))
                if sm.get("rankable") and sm.get("R_Ohm") is not None:
                    prev_best_R = (max(prev_best_R, float(sm["R_Ohm"]))
                                   if prev_best_R is not None
                                   else float(sm["R_Ohm"]))

                losses = None
                upd_s = 0.0
                if is_rl and buffer is not None and getattr(self, "_frozen_policy", False):
                    # frozen policy: still record transitions for provenance,
                    # but perform NO gradient update -- actor/critic weights
                    # stay byte-identical to the loaded checkpoint.
                    buffer.add(obs, action, reward,
                               obs2 if not done else obs, done, lab, msk,
                               costs=cost_vec, cost_mask=cost_mask)
                elif is_rl and buffer is not None:
                    buffer.add(obs, action, reward,
                               obs2 if not done else obs, done, lab, msk,
                               costs=cost_vec, cost_mask=cost_mask)
                    if len(buffer) >= cfg.warmup_steps:
                        t_u = time.perf_counter()
                        for _ in range(cfg.updates_per_step):
                            b = buffer.sample(cfg.batch_size, rng)
                            # Multitask gradient is a REAL ablation control:
                            # sac_full keeps its historical behaviour (aux ON),
                            # sac_standard keeps its historical behaviour (aux
                            # OFF), and every corrected method follows the
                            # explicit use_physics_aux flag so that
                            # Model B (PBRS only) and Model C (PBRS+constraint
                            # +physics multitask) differ in what they train.
                            if cfg.method == "sac_full":
                                train_aux = True
                            elif cfg.method == "sac_standard":
                                train_aux = False
                            else:
                                train_aux = bool(cfg.use_physics_aux)
                            losses = agent.update(b, train_aux=train_aux)
                        upd_s = time.perf_counter() - t_u
                obs = obs2 if not done else env.reset(seed=cfg.seed, options=getattr(self, "_init_options", None))[0]

                # ---- telemetry (REAL events only) -----------------------
                dt = time.perf_counter() - t_step
                self.ledger.count_env_step()
                self.ledger.count_pde("L1_SCREEN", 1)
                self.panel["step"].append(step)
                self.panel["stage"].append(stage)
                self.panel["reward"].append(round(float(reward), 6))
                self.panel["actor_loss"].append(
                    round(losses["actor_loss"], 6) if losses else None)
                self.panel["critic_loss"].append(
                    round(losses["critic_loss"], 6) if losses else None)
                self.panel["alpha"].append(
                    round(losses["alpha"], 6) if losses else None)
                self.panel["aux_loss"].append(
                    round(losses["aux_loss"], 6) if losses else None)
                self.panel["best_screen_R"].append(env._best_screen_R)
                self.panel["screen_R"].append(sm.get("R_Ohm"))
                self.panel["valid_action"].append(
                    1 if info.get("action_status") == "OK" else 0)
                self.panel["new_structure"].append(
                    1 if info.get("action_status") == "OK" else 0)
                # Use the RUNNER ledger, not the ENV ledger: the global
                # searcher spends extra coarse electric PDEs ranking several
                # proposals per step, and only the runner sees them.  Reading
                # the env ledger made every method look equally cheap.
                self.panel["pde_calls"].append(
                    int(self.ledger.snapshot()["n_pde_total"]))
                self.panel["wall_seconds"].append(
                    round(time.perf_counter() - self._t0, 3))
                self.panel["update_seconds"].append(round(upd_s, 4))
                wd = (losses or {}).get("weight_delta", {})
                self.panel["actor_weight_delta"].append(
                    wd.get("actor_param_sum_delta"))
                self.panel["critic_weight_delta"].append(
                    wd.get("critic_param_sum_delta"))
                self.panel["n_updates"].append(
                    agent.n_updates if agent is not None else 0)
                th = env.diagnostic_thermal or {}
                self.panel["thermal_T_max_K"].append(
                    th.get("T_max_K") if th.get("status") == "OK" else None)
                self.panel["thermal_T_std_K"].append(
                    th.get("T_std_K") if th.get("status") == "OK" else None)
                # corrected-SAC optional series: append only real measurements.
                # Disabled algorithms leave the list short by one entry, which
                # _metrics_at tolerates (it filters None/missing).  We append
                # None so the series stays aligned with `step`.
                self.panel["pbrs_shaping"].append(
                    pbrs_rec.get("shaping") if pbrs_rec else None)
                self.panel["pbrs_phi_s"].append(
                    pbrs_rec.get("phi_s") if pbrs_rec else None)
                self.panel["pbrs_phi_s2"].append(
                    pbrs_rec.get("phi_s2") if pbrs_rec else None)
                self.panel["pbrs_noop_suppressed"].append(
                    1 if (pbrs_rec and pbrs_rec.get("no_op_shaping_suppressed"))
                    else 0)
                self.panel["lambda_hard"].append(
                    (losses or {}).get("lambda_hard"))
                self.panel["lambda_thermal"].append(
                    (losses or {}).get("lambda_thermal"))
                self.panel["j_cost_hard"].append(
                    (float(cost_vec[0])
                     if cost_vec is not None and len(cost_vec) > 0 else None))
                self.panel["j_cost_thermal"].append(
                    (float(cost_vec[1])
                     if cost_vec is not None and len(cost_vec) > 1 else None))
                # v11: expose every engineering constraint at the same step as
                # the reward/action, for all methods (baseline arms have no
                # constraint-critic cost vector but the env still measures
                # the geometry tier).  Masked thermal-tier entries stay None.
                _eng_now = getattr(env, "_engineering_costs", None) or {}
                _eng_valid = getattr(env, "_engineering_valid", None) or {}
                for _ename in ENGINEERING_CONSTRAINT_NAMES:
                    key = f"eng_{_ename}"
                    self.panel.setdefault(key, [])
                    self.panel[key].append(
                        float(_eng_now.get(_ename, 0.0))
                        if _eng_valid.get(_ename, False) else None)
                _ls_comp = ((info.get("learning_signal") or {}).get(
                    "components", {}) or {})
                self.panel.setdefault("eng_reward_component", []).append(
                    _num_or_none(_ls_comp.get("engineering")))
                self.panel["constraint_loss"].append(
                    (losses or {}).get("constraint_loss"))
                tr_now = self._last_transient or {}
                self.panel["transient_risk_level"].append(
                    tr_now.get("risk_level") if cfg.transient_period > 0 else None)
                self.panel["transient_t_hit_s"].append(
                    tr_now.get("t_hit_s") if cfg.transient_period > 0 else None)
                self.panel["transient_state"].append(
                    tr_now.get("state") if cfg.transient_period > 0 else None)
                _aux = (losses or {}).get("aux_trained")
                self.panel["aux_n_trained"].append(
                    (float(len(_aux)) if isinstance(_aux, list)
                     else None))
                # RAW engineering telemetry: objective, reward components,
                # hard-constraint violations, solver status and the exact
                # 12-D action are all kept per real step.  Formal reward is
                # still None -- never confused with the RL learning signal.
                if cfg.output_level != "minimal":
                    with self.jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({
                        "step": step, "stage": stage, "method": cfg.method,
                        "seed": cfg.seed, "reward": round(float(reward), 6),
                        "action_status": info.get("action_status"),
                        "episode": 1 + step // max(1, cfg.total_steps + 2),
                        "layer": info.get("layer"),
                        "cells_moved": info.get("cells_moved"),
                        "action_vector": [round(float(x), 6)
                                          for x in np.asarray(action, float).ravel()],
                        "raw_action": [round(float(x), 6)
                                       for x in np.asarray(action, float).ravel()],
                        "executed_action": [round(float(x), 6) for x in np.asarray(
                            (info.get("action") or {}).get("projected_action",
                                                           action), float).ravel()],
                        "projection_repair_fraction": _num_or_none(
                            (info.get("action") or {}).get("repair_fraction")),
                        "action_style": (info.get("action") or {}).get("style"),
                        "rejection_reason": (info.get("action") or {}).get(
                            "rejection_reason"),
                        "acceptance_mode": info.get("acceptance_mode"),
                        "shortcut_flag": (info.get("action") or {}).get(
                            "shortcut_flag"),
                        # Real physics fidelity actually used at this step.
                        # L1 = the 0.5 mm isothermal SCREEN_ONLY electric solve
                        # that produced the screening resistance; L2 = the
                        # 300 W DIAGNOSTIC thermal solve (never official);
                        # L3 = the OFFICIAL 100 V coupled electro-thermal
                        # re-check (only on the official_eval_period steps).
                        "fidelity": {
                            "screen_electric": L1,
                            "diagnostic_thermal": (
                                L2 if (th or {}).get("status") == "OK"
                                else None),
                            "official_100v": (
                                L3 if (cfg.official_eval_period > 0 and (
                                    step % cfg.official_eval_period == 0 or
                                    step == cfg.total_steps - 1)) else None),
                        },
                        "state_before_hash": hash_before,
                        "next_geometry_hash": (env._evaluation.geometry_hash
                                               if env._evaluation else None),
                        "terminated": bool(term), "truncated": bool(trunc),
                        "geometry_hash": info.get("geometry_hash"),
                        "accepted": bool(info.get("accepted")),
                        "screen_meta": sm,
                        "solver_status": (env._evaluation.solver_status
                                          if env._evaluation else None),
                        "hard_constraints": dict(info.get("hard_constraints") or {}),
                        "reward_components": ((info.get("learning_signal") or {})
                                              .get("components")),
                        "best_screen_R": env._best_screen_R,
                        "actor_loss": (losses or {}).get("actor_loss"),
                        "critic_loss": (losses or {}).get("critic_loss"),
                        "alpha": (losses or {}).get("alpha"),
                        "q_mean": (losses or {}).get("q_mean"),
                        "logp_mean": (losses or {}).get("logp_mean"),
                        "n_updates": (agent.n_updates if agent else 0),
                        "seconds": round(dt, 3),
                        "thermal": (th if th.get("status") == "OK" else None),
                        "lifetime_risk": info.get("lifetime_risk"),
                        "pbrs": pbrs_rec,
                        "constraint_cost": info.get("constraint_cost"),
                        "constraint_loss": (losses or {}).get("constraint_loss"),
                        "lambda_hard": (losses or {}).get("lambda_hard"),
                        "lambda_thermal": (losses or {}).get("lambda_thermal"),
                        "aux_trained": (losses or {}).get("aux_trained"),
                        "aux_loss": (losses or {}).get("aux_loss"),
                        "transient": (self._last_transient
                                      if cfg.transient_period > 0 else None),
                        "formal_reward": None,
                    }, default=str) + "\n")

                # ---- aggregated monitor (no extra physics / no GPU read) --
                self.monitor.observe(step, {
                    "stage": stage, "reward": reward, "info": info,
                    "screen_meta": sm, "layer": info.get("layer"),
                    "action": action, "action_vector": np.asarray(action, float),
                    "act_meta": act_meta,
                    "losses": losses, "n_updates": (agent.n_updates if agent else 0),
                    "best_screen_R": env._best_screen_R,
                    "dt": dt, "update_seconds": upd_s,
                    "wall_seconds": time.perf_counter() - self._t0,
                    "pde_calls": self.panel["pde_calls"][-1],
                    "thermal_T_max_K": self.panel["thermal_T_max_K"][-1],
                    "replay_size": (len(buffer) if buffer else None),
                    "actor_weight_delta": self.panel["actor_weight_delta"][-1],
                    "critic_weight_delta": self.panel["critic_weight_delta"][-1],
                    "action_norm_mean": float(np.mean(np.abs(action))),
                    "noop_shaping_suppressed_rate": (
                        self._n_noop_shaping_suppressed / max(1, step + 1)
                        if cfg.use_pbrs else None),
                    # The constraint projection in this architecture acts on
                    # the CANDIDATE GEOMETRY (grid -> grid), not on the 12-D
                    # action vector, so there is no "projected action vector"
                    # to differ from the raw one.  Reporting the raw-vs-
                    # projected action norm would therefore be a structural
                    # 0.0 -- exactly the "0 in place of a missing value"
                    # pattern the monitoring contract forbids.  The honest
                    # projection metric is the geometric repair fraction.
                    "action_projected_diff": None,
                    "projection_repair_fraction": _num_or_none(
                        (info.get("action") or {}).get("repair_fraction")),
                    "action_style": (info.get("action") or {}).get("style"),
                    "shortcut_flag": (info.get("action") or {}).get(
                        "shortcut_flag"),
                    "n_valid_physics_labels": int(sum(
                        1 for v in (info.get("hard_constraints") or {}).values()
                        if str(v) in ("PASS", "VIOLATED"))),
                    "final": step == cfg.total_steps - 1,
                })

                # ---- REAL official 100 V coupled re-check ---------------
                # A genuine electro-thermal solve at the OFFICIAL voltage on
                # the current accepted design.  This is what makes the
                # "official feasible structures" count an observation instead
                # of a hard-coded zero.
                if (not cfg.v6_objective and not cfg.lifetime_reward_enabled and cfg.official_eval_period > 0
                        and step > 0 and (
                            step % cfg.official_eval_period == 0 or
                            step == cfg.total_steps - 1)):
                    self._official_eval(env, step, f"step_{step:05d}")

                # ---- checkpoint -----------------------------------------
                ck_path = None
                if is_rl and step > 0 and step % cfg.checkpoint_every == 0:
                    tag = f"step_{step:05d}"
                    ck_path = str(self._save_ckpt(agent, env, step, tag))
                    self._record_event("CHECKPOINT", step=step)

                # ---- independent evaluation (never updates training) ----
                ev_rec = self.monitor.maybe_evaluate(
                    step, agent=agent if is_rl else None,
                    make_env=_eval_env_factory, checkpoint=ck_path,
                    n_updates=(agent.n_updates if agent else 0))
                if ev_rec is not None:
                    self._record_event("INDEPENDENT_EVAL", step=step,
                                       reward_mean=ev_rec["reward_mean"],
                                       success_rate=ev_rec["success_rate"],
                                       physics_feasible_rate=
                                       ev_rec["physics_feasible_rate"])

                # ---- anomaly / stagnation -------------------------------
                reason = self._guard(agent, step, losses)
                if reason is not None:
                    self.stop_reason = reason
                    self._record_event("AUTO_STOP", reason=reason,
                                       step=step)
                    break

                if step % 50 == 0:
                    self._emit(
                        f"step {step}/{cfg.total_steps} stage={stage} "
                        f"reward={reward:.3f} "
                        f"bestR={env._best_screen_R} "
                        f"updates={agent.n_updates if agent else 0} "
                        f"critic={(losses or {}).get('critic_loss')} "
                        f"dt={dt:.2f}s")
        except Exception as exc:  # noqa: BLE001
            import traceback
            self.stop_reason = f"FAILED_{type(exc).__name__}"
            self._record_event("EXCEPTION", error=str(exc)[:300],
                               trace=traceback.format_exc()[-800:])
            self._emit(traceback.format_exc()[-1200:])

        # ---- finalise ---------------------------------------------------
        final_step = int(self.panel["step"][-1]) if self.panel["step"] else 0
        hp = env.save_history()
        if is_rl and agent is not None:
            self._save_ckpt(agent, env, final_step, "final")
        weights = str(self._ckpt_path("final")) if is_rl else None
        status = (TRAIN_STATUS_STOPPED if self.stop_reason
                  else TRAIN_STATUS_OK)
        if self.stop_reason and self.stop_reason.startswith("FAILED"):
            status = TRAIN_STATUS_FAILED
        result = self._build_result(status, hp, weights, agent, env, buffer)
        result["monitor"] = {
            **self.monitor.state_dict(),
            "csv": str(self.monitor.csv_path),
            "aggregates_jsonl": str(self.monitor.agg_jsonl),
            "evaluations_jsonl": str(self.monitor.eval_jsonl),
            "best_solutions_jsonl": str(self.monitor.best_jsonl),
            "config_json": str(self.monitor.cfg_path),
            "n_evaluations": sum(
                1 for line in self.monitor.eval_jsonl.read_text(
                    encoding="utf-8").splitlines() if line.strip())
                if self.monitor.eval_jsonl.exists() else 0,
            "terminal": bool(cfg.terminal_monitor and cfg.monitor_enabled),
            "tensorboard": bool(self.monitor.writer is not None),
            "x_axis_by_group": self.monitor.state_dict()["x_axis_by_group"],
        }
        self.monitor.close()
        # ---- v6 output policy ------------------------------------------
        # Curves survive in metrics.csv at every level; the per-step JSONL is
        # opt-in.  Checkpoint pruning only runs after a normal finish.
        try:
            from . import outputs as OUTP
            mcsv = OUTP.write_metrics_csv(self.out, result.get("panel") or {})
            if mcsv is not None:
                result["metrics_csv"] = str(mcsv)
            _bf = result.get("best_feasible") or {}
            _best_step = _bf.get("step")
            if _best_step is None:
                _best_step = next((e.get("step") for e in reversed(
                    self.official_evals) if e.get("feasible")), None)
            if status == "TRAINED":
                result["checkpoint_policy"] = OUTP.prune_checkpoints(
                    self.ckpt_dir,
                    keep_last=2 if cfg.output_level == "minimal" else 10**9,
                    keep_best_step=_best_step)
            if cfg.output_level == "minimal":
                result = OUTP.strip_for_minimal(result)
            mask_for_best = (self.out / "best_feasible_mask.npy"
                             if (self.out / "best_feasible_mask.npy").exists()
                             else self.out / "best_screen_mask.npy")
            if mask_for_best.exists():
                result["model_archive"] = OUTP.archive_best_model(
                    self.out, mask_for_best,
                    config_path=(self.out / "config.yaml"),
                    best_step=_best_step)
                if cfg.publish_current:
                    result["current_dir"] = str(OUTP.publish_current(self.out))
        except Exception as exc:  # noqa: BLE001 -- never fail a finished run
            result["output_policy_error"] = f"{type(exc).__name__}: {exc}"[:200]
        self._save_result(result)
        self._emit(f"DONE status={status} steps={final_step + 1} "
                   f"stop_reason={self.stop_reason} "
                   f"bestR={env._best_screen_R} "
                   f"history={hp}")
        return result

    # -- local search baseline --------------------------------------------
    def _local_search_action(self, env, rng) -> np.ndarray:
        """Traditional local-optimisation baseline.

        One REAL local move proposal per step on the SAME action space; the
        environment's greedy screen acceptance decides whether it is kept.
        Cost is one screen PDE per step, identical to SAC, so the comparison
        is physics-budget fair.  This is a baseline, not an RL method.
        """
        a = rng.uniform(-1, 1, 12).astype(np.float32)
        a[0] = 0.9            # local layer selector
        return a

    # -- global search baseline -------------------------------------------
    def _global_search_action(self, env, rng, obs) -> np.ndarray:
        """The existing 3-D global optimiser: propose several REAL global
        moves, keep the one with the best RANKABLE screen resistance.  Same
        action space, same physics evaluator, same budget as SAC.
        """
        from .actions import HierarchicalActionSpace
        from ..official3d import multires3d as MR, design_eval as DE
        import copy
        sp = HierarchicalActionSpace(self.spec, env._grid, seed=int(rng.integers(1e6)))
        best_a, best_R = None, -1.0
        grid = env._grid
        k = int(round(self.spec.spec.solve_resolution_m /
                      self.spec.spec.design_resolution_m))
        for _ in range(3):
            a = rng.uniform(-1, 1, 12).astype(np.float32)
            a[0] = -0.9                # global layer
            gn, rec = sp.act(grid, a, step=0)
            if gn is None:
                continue
            try:
                co, guard = MR.coarsen_guard(gn, k, spec=self.spec.spec)
                if not guard.get("rankable_by_coarse_resistance"):
                    continue
                cs = DE.cold_screen(co, self.spec.spec)
                # `cold_screen` runs a REAL coarse electric PDE.  These
                # candidate solves used to be invisible in the budget ledger,
                # which made this searcher look as cheap as a single-candidate
                # method.  They are counted, because the comparison is about
                # physics cost.
                self.ledger.count_pde("L1_SCREEN", 1)
                self._n_selection_solves += 1
                R = float(cs["R_cold_Ohm"])
                if R > best_R:
                    best_R, best_a = R, a
            except Exception:  # noqa: BLE001
                continue
        return best_a if best_a is not None else \
            rng.uniform(-1, 1, 12).astype(np.float32)

    def _evaluate_current(self, env):
        from .evaluation import evaluate
        return evaluate(env._grid, name="resumed", cfg=self.spec)

    # -- result -----------------------------------------------------------
    def _build_result(self, status, hp, weights, agent, env, buffer) -> dict:
        cfg = self.cfg
        p = self.panel
        n = len(p["step"])
        def rate(key):
            v = p[key]
            return (round(sum(1 for x in v if x) / max(1, len(v)), 4)
                    if v else None)
        rankable_R = [x for x in p["screen_R"] if x is not None]
        upd = [x for x in p["n_updates"] if x is not None]
        nonzero_wd = [x for x in p["actor_weight_delta"]
                      if x is not None and abs(x) > 1e-12]
        best_struct = None
        if env._grid is not None:
            best_struct = {
                "geometry_hash": (env._evaluation.geometry_hash
                                  if env._evaluation else None),
                "n_cells": int(np.asarray(env._grid.mask, bool).sum()),
                "mask_npy": str(self.out / "best_design.npy"),
            }
            np.save(self.out / "best_design.npy",
                    np.asarray(env._grid.mask, bool))
        result = {
            "schema": "official_rl.train_result/1",
            "run_id": self.run_id,
            "method": cfg.method, "seed": cfg.seed,
            "status": status, "stop_reason": self.stop_reason,
            "steps_executed": n,
            "steps_planned": cfg.total_steps,
            "resumed_from_step": int(self.started_step),
            "pde_budget_includes_resume": bool(self._ledger_restored),
            "stages": list(cfg.stages),
            "steps_per_stage": dict(cfg.steps_per_stage),
            "trained_weights": weights,
            "checkpoint_dir": str(self.ckpt_dir),
            "n_checkpoints": len(list(self.ckpt_dir.glob("step_*.pt"))),
            "n_gradient_updates": (agent.n_updates if agent else 0),
            # v7: explicit frozen-policy provenance.  n_gradient_updates stays
            # at the checkpoint's loaded value; weight_delta must be zero.
            "frozen_policy": bool(getattr(self, "_frozen_policy", False)),
            "frozen_checkpoint": getattr(self, "_frozen_checkpoint", None),
            "frozen_n_updates_at_load": getattr(self, "_frozen_actor_n_updates", None),
            "weights_unchanged": bool(
                getattr(self, "_frozen_policy", False)
                and agent is not None
                and agent.n_updates == getattr(self, "_frozen_actor_n_updates", -1)),
            "replay_buffer_size": (len(buffer) if buffer else 0),
            "weight_update_verified": bool(len(nonzero_wd) > 0),
            "n_steps_with_nonzero_weight_delta": len(nonzero_wd),
            "device": (str(agent.device) if agent else "cpu-numpy"),
            "gpu": agent_status(),
            # ---- physical outcomes (all honestly labelled) ---------------
            "best_screen_R_Ohm": env._best_screen_R,
            "best_screen_basis": "L1 SCREEN_ONLY isothermal 0.5 mm PDE; NOT official",
            "n_rankable_screen_steps": len(rankable_R),
            "valid_action_ratio": rate("valid_action"),
            "invalid_action_ratio": (round(1.0 - rate("valid_action"), 4)
                                     if rate("valid_action") is not None else None),
            "n_accepted": env._accepted,
            "n_distinct_geometry_candidates": len(self._geom_hashes),
            "n_official_100v_evaluations": len(self.official_evals),
            "official_feasible_structures": sum(
                1 for e in self.official_evals if e.get("feasible")),
            "official_feasible_reason": self._official_reason(),
            "official_100v_evaluations": list(self.official_evals),
            "formal_reward": None,
            # the official 100 V temperature: a number ONLY if a real coupled
            # solve converged (status OK); otherwise None, never an iterate.
            "official_T_max_K": next(
                (e["T_max_K"] for e in reversed(self.official_evals)
                 if e.get("status") == "OK" and e.get("T_max_K") is not None),
                None),
            "corrected_sac": {
                "method": cfg.method,
                "pbrs_enabled": bool(cfg.use_pbrs),
                "pbrs_config": getattr(self, "_corrected", {}).get("pbrs"),
                "pbrs_noop_shaping_suppressed": self._n_noop_shaping_suppressed,
                "constraint_critic_enabled": bool(cfg.use_constraint_critic),
                "constraint_eta": cfg.constraint_eta,
                "constraint_d": cfg.constraint_d,
                "n_constraint_cost_records": len(self._constraint_log),
                "constraint_cost_valid_rate": (
                    round(sum(1 for r in self._constraint_log
                              if any(r.get("valid") or [])) /
                          max(1, len(self._constraint_log)), 4)
                    if self._constraint_log else None),
                "physics_aux_enabled": bool(cfg.use_physics_aux),
                "transient_period": int(cfg.transient_period),
                "n_transient_solves": self._transient_solves,
                "transient_seconds": round(self._transient_seconds, 3),
                "final_lambda": (agent.lagrangian.lam.tolist()
                                 if agent is not None and
                                 getattr(agent, "use_constraint", False)
                                 else None),
                "note": ("PBRS is bounded/versioned and suppressed on no-ops; "
                         "constraint critic uses conservative state costs, "
                         "never a fabricated 100 V steady temperature"),
            },
            "physics_cost": {
                "official_100v_solves": self._n_official_solves,
                "official_100v_seconds": round(self._official_solve_seconds, 3),
                "diagnostic_300w_solves": self._n_thermal_solves,
                "diagnostic_300w_seconds": round(self._thermal_solve_seconds, 3),
                "candidate_selection_solves": self._n_selection_solves,
                "screen_pde_per_step": 1,
                "n_env_steps": int(self.ledger.snapshot()["n_env_steps"]),
                "note": ("counts only solves actually executed by this runner; "
                         "no surrogate calls are counted as physics. "
                         "candidate_selection_solves are the real coarse "
                         "electric PDEs spent ranking several proposals per "
                         "step (non-zero only for global_search) and are "
                         "included in the ledger pde_calls"),
            },
            "history_sampling": {
                "stride": int(cfg.history_stride),
                "policy": ("every geometry-changing REAL step"
                           if cfg.history_stride <= 1 else
                           f"1 in {cfg.history_stride} geometry-changing REAL "
                           "steps; omitted steps are NOT interpolated and stay "
                           "in telemetry.jsonl"),
            },
            "thermal_diagnostic": {
                "basis": "DIAGNOSTIC_300W_NOT_OFFICIAL",
                "n_samples": sum(1 for x in p["thermal_T_max_K"] if x is not None),
                "T_max_K_last": next((x for x in reversed(p["thermal_T_max_K"])
                                      if x is not None), None),
                "T_std_K_last": next((x for x in reversed(p["thermal_T_std_K"])
                                      if x is not None), None),
                "note": "NOT the official 100 V temperature"},
            "stage_manifest": stage_manifest(),
            "config": cfg.to_dict(),
            "physics_hash": self.spec.physics_hash(),
            "config_hash": self.spec.config_hash(),
            "history": str(hp) if hp else None,
            "telemetry": str(self.jsonl),
            "panel": {k: list(v) for k, v in p.items()},
            "events": list(self.events),
            "wall_seconds": round(time.perf_counter() - self._t0, 2),
            "best_structure": best_struct,
            "integrity": {
                "official_voltage_modified": False,
                "temperature_limit_modified": False,
                "material_properties_modified": False,
                "volume_constraint_modified": False,
                "formal_reward_produced": False,
                "official_score_produced": False,
                "no_steady_state_temperature_fabricated": False,
            },
        }

        # ---- v4: honest feasible ranking + mandatory final_shape.png -------
        best_feasible = self._best_feasible_record()
        result["best_feasible"] = best_feasible
        if cfg.lifetime_reward_enabled:
            risks = [r["lifetime_risk"] for r in self.official_evals if "lifetime_risk" in r]
            idx = ENGINEERING_CONSTRAINT_NAMES.index("evaporation") + 2
            result["lifetime_risk_training"] = {
                "basis": LIFETIME_RISK_BASIS, "official_lifetime_status": "UNVERIFIED",
                "official_lifetime_ratio": None, "cost_budget": cfg.lifetime_cost_budget,
                "dense_feedback": cfg.lifetime_dense_feedback,
                "critic_feedback": cfg.lifetime_critic_feedback,
                "n_valid_rechecks": sum(r["cost"]["valid"] for r in risks),
                "n_research_screen_pass": sum(r["screen_pass"] is True for r in risks),
                "n_valid_cost_transitions": sum(bool(r["valid"][idx]) for r in self._constraint_log),
            }
        result["initialization"] = getattr(self, "_init_info", {
            "strategy": "cylinder", "applied": False})
        result["objective"] = {
            "mode": cfg.objective_mode,
            "band1_objective_verified": bool(cfg.band1_objective_verified),
            "ranking_basis": ((best_feasible or {}).get("ranking_basis")
                              if best_feasible else "NO_FEASIBLE_CANDIDATE"),
            "screen_R_is_not_the_ranking_basis": True,
            "formal_objective": None,
            "radiation_trust": ("NUMERICALLY_SOLVED_APPROXIMATE_RADIATION"
                                if cfg.band1_objective_verified
                                else "RESEARCH_PROXY_UNVALIDATED"),
        }
        try:
            if getattr(env, "best_screen_mask", None) is not None:
                np.save(self.out / "best_screen_mask.npy",
                        np.ascontiguousarray(env.best_screen_mask, bool))
        except Exception:  # noqa: BLE001
            pass
        result["final_shape"] = self._render_final_shape(result)
        result["resolution"] = self._resolution_override or {
            "solve_resolution_m": float(self.spec.spec.solve_resolution_m),
            "coarsen_k": int(round(self.spec.spec.solve_resolution_m /
                                   self.spec.spec.design_resolution_m)),
            "reason": "default official spec resolution",
        }
        if cfg.edit_voxel_cells is not None:
            h = self.spec.spec.design_resolution_m
            result["resolution"].update({
                "design_resolution_m": h,
                "edit_voxel_cells": cfg.edit_voxel_cells,
                "edit_voxel_m": cfg.edit_voxel_cells * h,
                "steady_recheck_resolution_m": self._official_coarsen_factor() * h,
            })

        # ---- v5: honest action-effect and feasible-retention statistics ----
        feas = [e for e in self.official_evals if e.get("feasible")]
        after0 = [e for e in feas if int(e.get("step") or 0) > 0]
        at0 = [e for e in feas if int(e.get("step") or 0) == 0]

        def _norm_hash(value: Any) -> str:
            s = str(value or "").split(":")[-1]
            return s[:20]

        # A feasible re-check at step>0 is NOT automatically a NEW structure:
        # the first global arm re-checked the SAME step-0 hash twice and would
        # have been credited with two discoveries.  Exclude every hash already
        # present at step 0 (and the recorded start hash), then de-duplicate.
        start_hashes = {_norm_hash(self._init_info.get("geometry_hash"))}
        start_hashes |= {_norm_hash(e.get("design_geometry_hash")) for e in at0}
        start_hashes.discard("")
        unique_new: dict[str, dict[str, Any]] = {}
        for e in after0:
            h = _norm_hash(e.get("design_geometry_hash"))
            if h and h not in start_hashes:
                unique_new.setdefault(h, e)
        new_rows = list(unique_new.values())
        result["v5"] = {
            "action_mode": cfg.action_mode,
            "allow_topology_change": bool(cfg.allow_topology_change),
            "bridge_thresh": int(cfg.bridge_thresh),
            "objective_verified_band1": bool(cfg.v5_objective),
            "lifetime_reward_enabled": bool(cfg.lifetime_reward_enabled),
            "cold_screen_R_is_primary_reward": not bool(cfg.v5_objective),
            "rejection_counts": dict(self._v5_rejection_counts),
            "n_rejected_actions": sum(self._v5_rejection_counts.values()),
            "n_official_rechecks": len(self.official_evals),
            "n_feasible_rechecks": len(feas),
            "n_feasible_at_step0": len(at0),
            "n_new_feasible_after_step0": len(new_rows),
            "new_feasible_geometry_hashes": sorted(unique_new),
            "new_feasible_band1_W": [e.get("P_rad_band1_W") for e in new_rows],
            "new_feasible_T_max_K": [e.get("T_max_K") for e in new_rows],
            "feasible_recheck_fraction": (len(feas) / len(self.official_evals)
                                          if self.official_evals else None),
            "note": ("feasible retention counts only REAL 100 V re-checks. "
                     "A step>0 re-check counts as NEW only when its geometry "
                     "hash differs from every step-0/start hash; repeated "
                     "re-checks of the start are not discoveries."),
        }
        # ---- v6: radiation-feedback bookkeeping (all from REAL solves) -----
        feas_b1 = [e for e in feas
                   if e.get("P_rad_band1_W") is not None
                   and e.get("safety_margin_K") is not None
                   and float(e["safety_margin_K"]) >= float(
                       cfg.v6_margin_guard_K)]
        best_b1 = (max(feas_b1, key=lambda e: float(e["P_rad_band1_W"]))
                   if feas_b1 else None)
        start_b1 = self._v6_band1_ref
        result["v6"] = {
            "objective": "VERIFIED_BAND1_RELATIVE_TO_START",
            "v6_objective": bool(cfg.v6_objective),
            "w_v6_band1": float(cfg.w_v6_band1),
            "w_v6_direction": float(cfg.w_v6_direction),
            "band1_scale_pct": float(cfg.v6_band1_scale_pct),
            "margin_guard_K": float(cfg.v6_margin_guard_K),
            "cold_screen_R_is_primary_reward": False,
            "lifetime_reward_enabled": bool(cfg.lifetime_reward_enabled),
            "n_100v_evals": len(self.official_evals),
            "n_feasible_evals": len(feas),
            "n_feasible_above_margin_guard": len(feas_b1),
            "band1_start_W": start_b1,
            "band1_best_W": (float(best_b1["P_rad_band1_W"])
                             if best_b1 else None),
            "band1_best_gain_pct_vs_start": (
                100.0 * (float(best_b1["P_rad_band1_W"]) - float(start_b1))
                / max(float(start_b1), 1e-30)
                if (best_b1 and start_b1) else None),
            "band1_best_T_max_K": (best_b1.get("T_max_K") if best_b1 else None),
            "band1_best_R_Ohm": (best_b1.get("R_Ohm") if best_b1 else None),
            "band1_best_P_in_W": (best_b1.get("P_W") if best_b1 else None),
            "band1_best_geometry_hash": (best_b1.get("design_geometry_hash")
                                         if best_b1 else None),
            "band1_best_step": (best_b1.get("step") if best_b1 else None),
            "n_margin_guard_blocks": int(self._v6_guard_hits),
            "n_direction_shaping_applied": int(self._v6_direction_used),
            "n_heat_prior_updates": int(self._v6_heat_prior_updates),
            "direction_model": (self._v6_direction.to_dict()
                                if self._v6_direction is not None else None),
            "radiation_trust": "NUMERICALLY_SOLVED_APPROXIMATE_RADIATION",
            "note": ("band1 is the REAL 100 V net 0-3 um power. A design whose "
                     "temperature margin is below the guard gets NO band1 "
                     "credit, so extra radiation bought by approaching the "
                     "limit cannot pay. The direction model is bounded shaping "
                     "only and never ranks a structure."),
        }
        return result

    def _official_reason(self) -> str:
        """A factual sentence built ONLY from solves that actually ran."""
        ev = self.official_evals
        if not ev:
            return ("NO_100V_EVALUATION_PERFORMED: no official-voltage coupled "
                    "solve was executed in this run, so no claim about official "
                    "feasibility is made; formal reward stays None "
                    "(AGENTS #55/#68/#87)")
        from collections import Counter
        cnt = Counter(str(e.get("status")) for e in ev)
        n_feas = sum(1 for e in ev if e.get("feasible"))
        detail = ", ".join(f"{k}={v}" for k, v in sorted(cnt.items()))
        return (f"{len(ev)} REAL 100 V coupled solves on accepted designs: "
                f"{detail}; feasible={n_feas}. A result below the official "
                "3000 C limit additionally requires an equal-volume design "
                "lattice, single connectivity and a rankable coarse guard. "
                "Radiation/lifetime remain UNVERIFIED, so formal reward stays "
                "None (AGENTS #55/#68/#87)")

    def _save_result(self, result: dict) -> Path:
        p = self.out / "result.json"
        p.write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                default=str), encoding="utf-8")
        return p


def run_training(config: TrainConfig) -> dict[str, Any]:
    return TrainingRunner(config).run()
