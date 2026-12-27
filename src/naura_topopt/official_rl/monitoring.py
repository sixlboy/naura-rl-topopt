"""Real-time, auditable monitoring for the REAL training loop.

This module is deliberately NOT a demo.  Every number it prints or writes is
handed to it by ``TrainingRunner.run`` from an actual environment step, an
actual SAC gradient update, an actual PDE result or an actual independent
evaluation.  Missing quantities are rendered ``N/A``; no value is imputed,
smoothed into existence or taken from a surrogate.

Design contract
---------------
* Six TensorBoard groups: rollout / eval / train / exploration / physics /
  system.  Each group has one explicitly documented x-axis (environment step
  or gradient-update count); the mapping is written to TensorBoard as text and
  to ``monitor_config.json`` on disk.
* One aggregate CSV/JSONL row every ``log_every_env_steps`` steps -- never one
  disk write or GPU read per step beyond the telemetry the runner already
  wrote.  GPU memory is sampled only on a terminal refresh or aggregate flush.
* Independent evaluation uses a SEPARATE environment, a fresh fixed
  ``TrainingSignal``, deterministic actions with normalisation updates
  disabled, no replay-buffer write and no gradient update.  It can therefore
  not contaminate the training environment, buffer or normaliser.
* Resume reads the existing CSV/JSONL files, seeds the rolling window from
  the existing telemetry and refuses to duplicate already-logged steps or
  evaluations.

INTEGRITY: ``success_rate`` and ``physics_feasible_rate`` here mean
"legal action with a RANKABLE L1 SCREEN_ONLY coarse solve" and "no hard
constraint VIOLATED plus a rankable screen".  They are NEVER an official 100 V
feasibility verdict; ``official_feasible_rate`` stays None unless a real
official-voltage solve says otherwise.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

GROUPS = ("rollout", "eval", "train", "exploration", "physics", "system")
X_AXIS = {
    "rollout": "environment step (env_step)",
    "eval": "environment step at which the independent evaluation ran (env_step)",
    "train": "gradient update count (gradient_update)",
    "exploration": "gradient update count (gradient_update); per-action means use env_step",
    "physics": "environment step (env_step)",
    "system": "environment step (env_step)",
}
NA = "N/A"

SUCCESS_DEFINITION = (
    "action_status==OK and coarse_guard rankable (L1 SCREEN_ONLY); "
    "NOT official feasibility")
PHYSICS_DEFINITION = (
    "no hard constraint VIOLATED and rankable L1 SCREEN_ONLY coarse solve; "
    "NOT the official 100 V steady-state verdict")
OFFICIAL_REASON = (
    "independent evaluation performs no official 100 V coupled solve; "
    "official_feasible_rate is None rather than 0")

CSV_COLUMNS = (
    "step", "env_step_x", "gradient_update_x", "stage", "n_updates",
    "reward_mean", "reward_std", "reward_last", "episode_return",
    "best_screen_R_Ohm", "best_official_feasible_R_Ohm",
    "valid_action_rate", "success_rate_window", "rankable_rate",
    "actor_loss", "critic_loss", "alpha_loss", "aux_loss",
    "q_mean", "logp_mean", "alpha", "actor_weight_delta",
    "critic_weight_delta", "action_norm_mean", "action_log_std_mean",
    "layer_global", "layer_meso", "layer_local",
    "screen_R_mean", "screen_R_last", "hard_violation_rate",
    "solver_failure_rate", "pde_calls_total", "thermal_T_max_K",
    "steps_per_second", "update_seconds", "wall_seconds",
    "gpu_memory_allocated_MiB", "gpu_memory_reserved_MiB", "replay_size",
    # ---- corrected-SAC signals (task book §3-§7) ------------------------
    "pbrs_shaping", "pbrs_phi_s", "pbrs_phi_s2", "pbrs_phi_R",
    "pbrs_phi_H", "pbrs_phi_G", "pbrs_noop_suppressed_rate",
    "electrical_feasibility_progress",
    "transient_t_hit_s", "transient_risk_level", "transient_censored_rate",
    "constraint_loss", "lambda_hard", "lambda_thermal",
    "j_cost_hard", "j_cost_thermal", "cost_valid_hard", "cost_valid_thermal",
    "aux_n_trained", "aux_pred_error", "aux_pred_uncertainty",
    "action_projected_diff", "projection_repair_fraction",
    "shortcut_flag_rate", "n_valid_physics_labels",
    "reward_hack_flags", "pde_L1", "pde_L3",
    "official_feasible_status", "formal_reward_status",
)


def _finite(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _fmt(v: Any, nd: int = 4) -> str:
    f = _finite(v)
    if f is None:
        return NA
    if f != 0 and (abs(f) < 1e-3 or abs(f) >= 1e5):
        return f"{f:.{max(1, nd - 1)}e}"
    return f"{f:.{nd}g}"


@dataclass
class MonitorConfig:
    enabled: bool = True
    terminal: bool = True
    terminal_refresh_s: float = 1.0
    tensorboard: bool = True
    log_every_env_steps: int = 50
    window: int = 100
    # independent evaluation (fixed configuration for the whole run)
    eval_period: int = 5000
    eval_steps: int = 16
    eval_stage: str = "B_electric_topology"
    eval_seed_offset: int = 10000
    eval_deterministic: bool = True
    record_best_solution: bool = True


class _Window:
    """Small deque of real per-step scalars; no GPU tensors are stored."""

    def __init__(self, size: int):
        self.rows: deque[dict[str, Any]] = deque(maxlen=max(2, int(size)))

    def push(self, row: dict[str, Any]) -> None:
        self.rows.append(row)

    def values(self, key: str) -> list[float]:
        out = []
        for r in self.rows:
            v = _finite(r.get(key))
            if v is not None:
                out.append(v)
        return out

    def mean(self, key: str) -> float | None:
        v = self.values(key)
        return float(np.mean(v)) if v else None

    def std(self, key: str) -> float | None:
        v = self.values(key)
        return float(np.std(v)) if len(v) > 1 else None

    def rate(self, key: str) -> float | None:
        v = self.values(key)
        return float(np.mean(v)) if v else None

    def last(self, key: str) -> Any:
        return self.rows[-1].get(key) if self.rows else None


class TrainingMonitor:
    """Aggregating monitor with TensorBoard, CSV/JSONL and isolated eval."""

    def __init__(self, config: MonitorConfig, out_dir: str | Path, *,
                 method: str, seed: int, run_id: str,
                 formal_reward: None = None):
        self.cfg = config
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.tb_dir = self.out / "tensorboard"
        self.csv_path = self.out / "monitor_metrics.csv"
        self.agg_jsonl = self.out / "monitor_aggregates.jsonl"
        self.eval_jsonl = self.out / "evaluations.jsonl"
        self.best_jsonl = self.out / "best_solutions.jsonl"
        self.cfg_path = self.out / "monitor_config.json"
        self.method = str(method)
        self.seed = int(seed)
        self.run_id = str(run_id)
        self.algorithm = {
            "sac_full": "SAC", "sac_standard": "SAC_STANDARD",
            "sac_pbrs": "SAC_PBRS", "sac_physics": "SAC_PHYSICS",
            "sac_pbrs_v2": "SAC_PBRS_V2", "sac_physics_v2": "SAC_PHYSICS_V2",
        }.get(str(method), "NONE")
        self.formal_reward = formal_reward  # intentionally always None
        self.window = _Window(config.window)
        self.writer: Any = None
        self.tb_error: str | None = None
        if config.enabled and config.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=str(self.tb_dir))
            except Exception as exc:  # noqa: BLE001
                self.tb_error = f"{type(exc).__name__}: {exc}"[:240]

        self._logged_steps: set[int] = set()
        self._last_eval_step = -1
        self._best: dict[str, Any] | None = None
        self._last_terminal = 0.0
        self._live: Any = None
        self._console: Any = None
        self._total_steps = 0
        self._started_step = 0
        self._episode_length = 0
        self._t0 = time.perf_counter()
        self._wall0 = 0.0
        self._last_update_step = 0
        self._last_eval_reward: float | None = None
        self._last_eval_success: float | None = None
        self._last_eval_phys: float | None = None
        self._gpu_fn: Callable[[], tuple[float | None, float | None]] | None = None
        self._reset_bucket()

        if self.csv_path.exists():
            try:
                with self.csv_path.open("r", encoding="utf-8", newline="") as fh:
                    for row in csv.DictReader(fh):
                        s = _finite(row.get("step"))
                        if s is not None:
                            self._logged_steps.add(int(s))
            except Exception:  # noqa: BLE001
                pass
        for path, key in ((self.eval_jsonl, "step"),
                          (self.best_jsonl, "step")):
            if not path.exists():
                continue
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    s = _finite(d.get(key))
                    if s is None:
                        continue
                    if path == self.eval_jsonl:
                        self._last_eval_step = max(self._last_eval_step, int(s))
                    elif self._best is None or s >= _finite(self._best.get(key), -1.0):
                        self._best = d
            except Exception:  # noqa: BLE001
                pass
        self._rehydrate_window()

    # -- setup -------------------------------------------------------------
    def _reset_bucket(self) -> None:
        self._bucket_n = 0
        self._bucket_sums: dict[str, float] = Counter()
        self._status = Counter()
        self._layers = Counter()
        self._hard = Counter()
        self._solver = Counter()
        self._action_sum = np.zeros(12, np.float64)
        self._action_sq = np.zeros(12, np.float64)

    def _rehydrate_window(self) -> None:
        """Seed the rolling window from REAL telemetry so a resumed run does
        not report a fake cold-start average for the first 100 steps."""
        p = self.out / "telemetry.jsonl"
        if not p.exists():
            return
        try:
            lines = p.read_text(encoding="utf-8").splitlines()[-self.cfg.window:]
        except Exception:  # noqa: BLE001
            return
        for line in lines:
            try:
                d = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            sm = d.get("screen_meta") or {}
            sig = d.get("learning_signal") or {}
            hc = d.get("hard_constraints") or {}
            act = d.get("action") or {}
            ls = sig.get("components") or {}
            self.window.push({
                "reward": d.get("reward"),
                "screen_R": sm.get("R_Ohm"),
                "valid_action": 1 if d.get("action_status") == "OK" else 0,
                "rankable": 1 if sm.get("rankable") else 0,
                "hard_violation": 1 if any(
                    str(v) == "VIOLATED" for v in hc.values()) else 0,
                "actor_loss": d.get("actor_loss"),
                "critic_loss": d.get("critic_loss"),
                "alpha": d.get("alpha"),
                "reward_component_sum": sum(
                    _finite(v) or 0.0 for v in ls.values()),
                "dt": d.get("seconds"),
                "layer": _layer_index(act.get("layer")),
            })

    def set_gpu_sampler(self, fn: Callable[[], tuple[float | None,
                                                    float | None]]) -> None:
        self._gpu_fn = fn

    def start(self, *, total_steps: int, start_step: int,
              episode_length: int, config: dict[str, Any]) -> None:
        self._total_steps = int(total_steps)
        self._started_step = int(start_step)
        self._episode_length = int(episode_length)
        self._t0 = time.perf_counter()
        self._wall0 = float(config.get("resume_wall_seconds", 0.0))
        self._last_update_step = int(config.get("n_updates", 0))
        payload = {
            "schema": "official_rl.monitor_config/1",
            "run_id": self.run_id, "method": self.method, "seed": self.seed,
            "algorithm": self.algorithm,
            "monitor": asdict(self.cfg),
            "x_axis_by_group": X_AXIS,
            "definitions": {
                "success_rate": SUCCESS_DEFINITION,
                "physics_feasible_rate": PHYSICS_DEFINITION,
                "official_feasible_rate": OFFICIAL_REASON,
                "best_screen_R_Ohm": (
                    "L1 SCREEN_ONLY isothermal 0.5 mm coarse PDE; NOT official"),
                "formal_reward": "None while radiation/lifetime UNVERIFIED",
            },
            "total_steps": self._total_steps, "resume_from_step": start_step,
            "written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if not self.cfg_path.exists():
            self.cfg_path.write_text(json.dumps(payload, indent=2,
                                                ensure_ascii=False),
                                     encoding="utf-8")
        if self.writer is not None:
            for group in GROUPS:
                self.writer.add_text(f"{group}/_x_axis", X_AXIS[group],
                                     global_step=max(0, start_step))
            self.writer.add_text("text/monitor_config",
                                 json.dumps(payload, ensure_ascii=False)[:8000],
                                 global_step=max(0, start_step))
            self.writer.flush()
        if self.cfg.enabled and self.cfg.terminal:
            try:
                from rich.console import Console
                from rich.live import Live
                self._console = Console(file=sys.stdout)
                self._live = Live(self._table(self.snapshot(start_step)),
                                  console=self._console,
                                  refresh_per_second=max(
                                      1.0, 1.0 / max(0.2, self.cfg.terminal_refresh_s)),
                                  transient=False)
                self._live.start()
            except Exception:  # noqa: BLE001 -- plain fallback
                self._live = None
                self._console = None

    # -- per-step observation ---------------------------------------------
    def observe(self, step: int, data: dict[str, Any]) -> None:
        if not self.cfg.enabled:
            return
        reward = _finite(data.get("reward"))
        sm = dict(data.get("screen_meta") or {})
        info = dict(data.get("info") or {})
        sig = dict(info.get("learning_signal") or {})
        comp = sig.get("components") or {}
        hc = dict(info.get("hard_constraints") or {})
        losses = dict(data.get("losses") or {})
        act_meta = dict(data.get("act_meta") or {})
        action = np.asarray(
            [] if data.get("action") is None else data["action"],
            np.float64).ravel()
        n_viol = sum(1 for v in hc.values() if str(v) == "VIOLATED")
        layer = _layer_index(data.get("layer") if "layer" in data
                             else info.get("layer"))
        dt = _finite(data.get("dt"))
        row = {
            "reward": reward,
            "episode_return": _finite(data.get("episode_return")),
            "screen_R": _finite(sm.get("R_Ohm")),
            "best_screen_R_Ohm": _finite(data.get("best_screen_R")),
            "valid_action": 1 if info.get("action_status") == "OK" else 0,
            "rankable": 1 if sm.get("rankable") else 0,
            "hard_violation": 1 if n_viol else 0,
            "solver_failure": 1 if sm and not sm.get("rankable")
                              and str(sm.get("status") or "").upper().startswith(
                                  ("FAIL", "ERROR", "SOLVE")) else 0,
            "actor_loss": _finite(losses.get("actor_loss")),
            "critic_loss": _finite(losses.get("critic_loss")),
            "alpha_loss": _finite(losses.get("alpha_loss")),
            "aux_loss": _finite(losses.get("aux_loss")),
            "q_mean": _finite(losses.get("q_mean")),
            "logp_mean": _finite(losses.get("logp_mean")),
            "alpha": _finite(losses.get("alpha")),
            "reward_component_sum": sum(_finite(v) or 0.0
                                        for v in comp.values()),
            "dt": dt,
            "layer": layer,
            # corrected-SAC per-step values (None when not enabled)
            "pbrs_shaping": _finite((info.get("pbrs") or {}).get("shaping")),
            "pbrs_phi_R": _finite(((info.get("pbrs") or {}).get("phi_terms_s")
                                   or {}).get("R")),
            "pbrs_phi_H": _finite(((info.get("pbrs") or {}).get("phi_terms_s")
                                   or {}).get("H")),
            "pbrs_phi_G": _finite(((info.get("pbrs") or {}).get("phi_terms_s")
                                   or {}).get("G")),
            "constraint_loss": _finite(losses.get("constraint_loss")),
            "lambda_hard": _finite(losses.get("lambda_hard")),
            "lambda_thermal": _finite(losses.get("lambda_thermal")),
            "j_cost_hard": _finite(losses.get("j_cost_hard")),
            "j_cost_thermal": _finite(losses.get("j_cost_thermal")),
            "aux_n_trained": (float(len(losses["aux_trained"]))
                              if isinstance(losses.get("aux_trained"), list)
                              else None),
            "transient_censored": (1 if (info.get("transient") or {}).get(
                "right_censored") else (0 if (info.get("transient") or {}).get(
                    "state") else None)),
        }
        self.window.push(row)
        self._bucket_n += 1
        for k in ("reward", "screen_R", "valid_action", "rankable",
                  "hard_violation", "solver_failure", "actor_loss",
                  "critic_loss", "alpha_loss", "aux_loss", "q_mean",
                  "logp_mean", "alpha", "reward_component_sum", "dt",
                  "pbrs_shaping", "pbrs_phi_R", "pbrs_phi_H", "pbrs_phi_G",
                  "constraint_loss", "lambda_hard", "lambda_thermal",
                  "j_cost_hard", "j_cost_thermal", "aux_n_trained",
                  "transient_censored"):
            v = _finite(row.get(k))
            if v is not None:
                self._bucket_sums[k] += v
        self._status[str(info.get("action_status") or "UNKNOWN")] += 1
        if layer is not None:
            self._layers[int(layer)] += 1
        for key, value in hc.items():
            if str(value) == "VIOLATED":
                self._hard[str(key)] += 1
        status = str(sm.get("status") or "UNKNOWN")
        if status.upper().startswith(("FAIL", "ERROR", "SOLVE")):
            self._solver[status] += 1
        if action.size == 12:
            self._action_sum += action
            self._action_sq += action * action
        self._last_update_step = max(
            self._last_update_step, int(data.get("n_updates") or 0))

        self._refresh_terminal(step, data)
        if self._bucket_n >= max(1, int(self.cfg.log_every_env_steps)) or \
                data.get("final"):
            self.flush(step, data, force=bool(data.get("final")))

    # -- aggregate logging -------------------------------------------------
    def flush(self, step: int, data: dict[str, Any] | None = None,
              *, force: bool = False) -> dict[str, Any] | None:
        data = data or {}
        if not self.cfg.enabled:
            return None
        # Resume must not duplicate an already-written step; a forced final
        # flush with an empty bucket is likewise a no-op.
        if step in self._logged_steps or self._bucket_n == 0:
            return None
        n = max(1, self._bucket_n)
        w = self.window
        gs_env = int(step)
        gs_upd = max(1, self._last_update_step)
        sm = dict(data.get("screen_meta") or {})
        info = dict(data.get("info") or {})
        losses = dict(data.get("losses") or {})
        act_meta = dict(data.get("act_meta") or {})
        alloc, reserved = self._gpu_sample()
        dt_mean = w.mean("dt")
        row: dict[str, Any] = {
            "step": gs_env,
            "env_step_x": gs_env,
            "gradient_update_x": gs_upd,
            "stage": data.get("stage"),
            "n_updates": self._last_update_step,
            "reward_mean": w.mean("reward"),
            "reward_std": w.std("reward"),
            "reward_last": w.last("reward"),
            "episode_return": w.last("episode_return"),
            "best_screen_R_Ohm": w.last("best_screen_R_Ohm"),
            "best_official_feasible_R_Ohm": None,
            "valid_action_rate": w.rate("valid_action"),
            "success_rate_window": w.rate("rankable"),
            "rankable_rate": w.rate("rankable"),
            "actor_loss": _finite(losses.get("actor_loss")) or w.mean("actor_loss"),
            "critic_loss": _finite(losses.get("critic_loss")) or w.mean("critic_loss"),
            "alpha_loss": _finite(losses.get("alpha_loss")) or w.mean("alpha_loss"),
            "aux_loss": _finite(losses.get("aux_loss")) or w.mean("aux_loss"),
            "q_mean": _finite(losses.get("q_mean")) or w.mean("q_mean"),
            "logp_mean": _finite(losses.get("logp_mean")) or w.mean("logp_mean"),
            "alpha": _finite(losses.get("alpha")) or w.mean("alpha"),
            "actor_weight_delta": _finite(data.get("actor_weight_delta")),
            "critic_weight_delta": _finite(data.get("critic_weight_delta")),
            "action_norm_mean": _finite(data.get("action_norm_mean")),
            "action_log_std_mean": _mean_list(act_meta.get("log_std")),
            "layer_global": self._layers.get(0, 0) / n,
            "layer_meso": self._layers.get(1, 0) / n,
            "layer_local": self._layers.get(2, 0) / n,
            "screen_R_mean": w.mean("screen_R"),
            "screen_R_last": _finite(sm.get("R_Ohm")) or w.last("screen_R"),
            "hard_violation_rate": self._bucket_sums["hard_violation"] / n,
            "solver_failure_rate": self._bucket_sums["solver_failure"] / n,
            "pde_calls_total": _finite(data.get("pde_calls")),
            "thermal_T_max_K": _finite(data.get("thermal_T_max_K")),
            "steps_per_second": (1.0 / dt_mean) if dt_mean else None,
            "update_seconds": _finite(data.get("update_seconds")),
            "wall_seconds": _finite(data.get("wall_seconds")) or (
                time.perf_counter() - self._t0),
            "gpu_memory_allocated_MiB": alloc,
            "gpu_memory_reserved_MiB": reserved,
            "replay_size": _finite(data.get("replay_size")),
            # corrected-SAC aggregates
            "pbrs_shaping": w.mean("pbrs_shaping"),
            "pbrs_phi_s": w.last("pbrs_shaping"),   # shaping last; phi_s via JSONL
            "pbrs_phi_s2": None,
            "pbrs_phi_R": w.mean("pbrs_phi_R"),
            "pbrs_phi_H": w.mean("pbrs_phi_H"),
            "pbrs_phi_G": w.mean("pbrs_phi_G"),
            "pbrs_noop_suppressed_rate": _finite(
                data.get("noop_shaping_suppressed_rate")),
            "electrical_feasibility_progress": w.mean("screen_R"),
            "transient_t_hit_s": _finite((info.get("transient") or {}).get(
                "t_hit_s")),
            "transient_risk_level": _finite((info.get("transient") or {}).get(
                "risk_level")),
            "transient_censored_rate": self._bucket_sums.get(
                "transient_censored", 0) / n,
            "constraint_loss": _finite(losses.get("constraint_loss"))
                               or w.mean("constraint_loss"),
            "lambda_hard": _finite(losses.get("lambda_hard")) or w.mean("lambda_hard"),
            "lambda_thermal": (_finite(losses.get("lambda_thermal"))
                               or w.mean("lambda_thermal")),
            "j_cost_hard": _finite(losses.get("j_cost_hard")) or w.mean("j_cost_hard"),
            "j_cost_thermal": (_finite(losses.get("j_cost_thermal"))
                               or w.mean("j_cost_thermal")),
            "cost_valid_hard": None, "cost_valid_thermal": None,
            "aux_n_trained": w.mean("aux_n_trained"),
            "aux_pred_error": _finite(losses.get("aux_loss")),
            "aux_pred_uncertainty": None,
            # action_projected_diff stays None on purpose: the constraint
            # projection acts on the candidate GEOMETRY, so no projected
            # action vector exists.  The real projection magnitude is the
            # geometric repair fraction.
            "action_projected_diff": _finite(data.get("action_projected_diff")),
            "projection_repair_fraction": _finite(
                data.get("projection_repair_fraction")),
            "shortcut_flag_rate": _finite(data.get("shortcut_flag_rate")),
            "n_valid_physics_labels": _finite(data.get("n_valid_physics_labels")),
            "reward_hack_flags": (1 if self._bucket_sums.get(
                "transient_censored", 0) > n else 0),
            "pde_L1": _finite(data.get("pde_calls")),
            "pde_L3": _finite((info.get("ledger") or {}).get(
                "n_pde_by_level", {}).get("L3_OFFICIAL_100V_ELECTRO_THERMAL")),
            "official_feasible_status": str(
                (info.get("official_eval") or {}).get("status", "NOT_RUN")),
            "formal_reward_status": "None_UNVERIFIED",
        }
        header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        with self.csv_path.open("a", encoding="utf-8", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            if header:
                wr.writeheader()
            wr.writerow({k: ("" if row.get(k) is None else row[k])
                         for k in CSV_COLUMNS})
        with self.agg_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self._logged_steps.add(gs_env)
        self._write_tb(row, data)
        self._reset_bucket()
        return row

    def _write_tb(self, row: dict[str, Any], data: dict[str, Any]) -> None:
        if self.writer is None:
            return
        ge, gu = row["env_step_x"], row["gradient_update_x"]

        def sc(group: str, name: str, value: Any, *, upd: bool = False) -> None:
            v = _finite(value)
            if v is None:
                return  # missing data is absent, never faked as zero
            self.writer.add_scalar(f"{group}/{name}", v,
                                   global_step=gu if upd else ge)

        sc("rollout", "reward_mean", row["reward_mean"])
        sc("rollout", "reward_std", row["reward_std"])
        sc("rollout", "reward_last", row["reward_last"])
        sc("rollout", "episode_return", row["episode_return"])
        sc("rollout", "valid_action_rate", row["valid_action_rate"])
        sc("rollout", "success_rate_window", row["success_rate_window"])
        sc("train", "actor_loss", row["actor_loss"], upd=True)
        sc("train", "critic_loss", row["critic_loss"], upd=True)
        sc("train", "alpha_loss", row["alpha_loss"], upd=True)
        sc("train", "aux_loss", row["aux_loss"], upd=True)
        sc("train", "q_mean", row["q_mean"], upd=True)
        sc("train", "actor_weight_delta", row["actor_weight_delta"], upd=True)
        sc("train", "critic_weight_delta", row["critic_weight_delta"], upd=True)
        if self.algorithm == "SAC":
            sc("train", "alpha", row["alpha"], upd=True)
            sc("exploration", "logp_mean", row["logp_mean"], upd=True)
            sc("exploration", "action_log_std_mean",
               row["action_log_std_mean"], upd=True)
        av = np.asarray(
            [] if data.get("action_vector") is None else data["action_vector"],
            np.float64).ravel()
        if av.size == 12:
            for i in range(12):
                sc("exploration", f"action_dim_{i:02d}_mean", av[i])
        sc("exploration", "action_norm_mean", row["action_norm_mean"])
        sc("exploration", "layer_global", row["layer_global"])
        sc("exploration", "layer_meso", row["layer_meso"])
        sc("exploration", "layer_local", row["layer_local"])
        sc("physics", "screen_R_mean", row["screen_R_mean"])
        sc("physics", "best_screen_R_Ohm", row["best_screen_R_Ohm"])
        sc("physics", "rankable_rate", row["rankable_rate"])
        sc("physics", "hard_violation_rate", row["hard_violation_rate"])
        sc("physics", "solver_failure_rate", row["solver_failure_rate"])
        sc("physics", "pde_calls_total", row["pde_calls_total"])
        sc("physics", "thermal_T_max_K", row["thermal_T_max_K"])
        sc("system", "steps_per_second", row["steps_per_second"])
        sc("system", "update_seconds", row["update_seconds"])
        sc("system", "wall_seconds", row["wall_seconds"])
        sc("system", "gpu_memory_allocated_MiB",
           row["gpu_memory_allocated_MiB"])
        sc("system", "gpu_memory_reserved_MiB",
           row["gpu_memory_reserved_MiB"])
        sc("system", "replay_size", row["replay_size"])
        # ---- corrected-SAC groups (same six groups, task §3-§7) ----------
        sc("train", "constraint_loss", row["constraint_loss"], upd=True)
        sc("train", "lambda_hard", row["lambda_hard"], upd=True)
        sc("train", "lambda_thermal", row["lambda_thermal"], upd=True)
        sc("train", "aux_n_trained", row["aux_n_trained"], upd=True)
        sc("train", "j_cost_hard", row["j_cost_hard"], upd=True)
        sc("train", "j_cost_thermal", row["j_cost_thermal"], upd=True)
        sc("rollout", "pbrs_shaping", row["pbrs_shaping"])
        sc("exploration", "pbrs_phi_R", row["pbrs_phi_R"])
        sc("exploration", "pbrs_phi_H", row["pbrs_phi_H"])
        sc("exploration", "pbrs_phi_G", row["pbrs_phi_G"])
        sc("exploration", "action_projected_diff", row["action_projected_diff"])
        sc("exploration", "projection_repair_fraction",
           row["projection_repair_fraction"])
        sc("physics", "electrical_feasibility_progress",
           row["electrical_feasibility_progress"])
        sc("physics", "transient_risk_level", row["transient_risk_level"])
        sc("physics", "transient_t_hit_s", row["transient_t_hit_s"])
        sc("physics", "transient_censored_rate", row["transient_censored_rate"])
        sc("physics", "pde_L3", row["pde_L3"])
        sc("system", "noop_shaping_suppressed_rate",
           row["pbrs_noop_suppressed_rate"])
        for key, count in self._status.items():
            sc("rollout", f"action_status_{key}_count", count)
        for key, count in self._hard.items():
            sc("physics", f"hard_violated_{key}_count", count)
        for key, count in self._solver.items():
            sc("physics", f"solver_failure_{key}_count", count)
        self.writer.flush()

    # -- independent evaluation -------------------------------------------
    def maybe_evaluate(self, step: int, *, agent: Any,
                       make_env: Callable[[], Any],
                       checkpoint: str | None = None,
                       n_updates: int | None = None) -> dict[str, Any] | None:
        """Fixed-config evaluation, fully isolated from training state."""
        if not self.cfg.enabled or int(self.cfg.eval_period) <= 0:
            return None
        if step % int(self.cfg.eval_period) != 0:
            return None
        if step <= self._last_eval_step:
            return None  # resume: this evaluation is already on disk
        if agent is None:
            return None
        from .training_signal import TrainingSignal

        env = make_env()
        signal = TrainingSignal(self.cfg.eval_stage)  # FRESH, never shared
        obs, _ = env.reset(seed=self.seed + self.cfg.eval_seed_offset + int(step))
        rewards: list[float] = []
        successes: list[float] = []
        phys_ok: list[float] = []
        rankables: list[float] = []
        rs: list[float] = []
        best_local = -1
        best_R: float | None = None
        best_action: list[float] | None = None
        best_hash: str | None = None
        try:
            for j in range(int(self.cfg.eval_steps)):
                action, meta = agent.act(
                    obs, deterministic=bool(self.cfg.eval_deterministic),
                    update_normalizer=False)
                obs2, reward, term, trunc, info = env.step(
                    action, training_signal=signal)
                sm = dict(info.get("screen_meta") or {})
                hc = dict(info.get("hard_constraints") or {})
                rank = bool(sm.get("rankable"))
                status_ok = str(info.get("action_status")) == "OK"
                no_viol = all(str(v) != "VIOLATED" for v in hc.values())
                rv = _finite(reward)
                rewards.append(rv if rv is not None else 0.0)
                successes.append(1.0 if (rank and status_ok) else 0.0)
                phys_ok.append(1.0 if (rank and no_viol) else 0.0)
                rankables.append(1.0 if rank else 0.0)
                r = _finite(sm.get("R_Ohm"))
                if r is not None:
                    rs.append(r)
                    if best_R is None or r > best_R:
                        best_R, best_local = r, j
                        best_action = [round(float(x), 6) for x in
                                       np.asarray(action, float).ravel()]
                        best_hash = info.get("geometry_hash")
                obs = obs2
                if term or trunc:
                    break
        except Exception as exc:  # noqa: BLE001 -- record the real failure
            err = f"{type(exc).__name__}: {exc}"[:240]
        else:
            err = None

        n = max(1, len(rewards))
        rec: dict[str, Any] = {
            "kind": "independent_evaluation", "step": int(step),
            "checkpoint": checkpoint, "n_updates": int(
                n_updates if n_updates is not None else self._last_update_step),
            "config": {
                "eval_steps": int(self.cfg.eval_steps),
                "eval_stage": self.cfg.eval_stage,
                "eval_seed": self.seed + self.cfg.eval_seed_offset + int(step),
                "deterministic": bool(self.cfg.eval_deterministic),
                "isolated_env": True, "isolated_signal": True,
                "normaliser_updated": False,
                "replay_buffer_writes": 0, "gradient_updates": 0,
                "training_signal_updated": False,
            },
            "reward_mean": float(np.mean(rewards)),
            "reward_std": float(np.std(rewards)),
            "reward_samples": [round(x, 6) for x in rewards],
            "success_rate": float(np.mean(successes)),
            "physics_feasible_rate": float(np.mean(phys_ok)),
            "rankable_rate": float(np.mean(rankables)),
            "best_screen_R_Ohm": best_R,
            "best_screen_R_samples": len(rs),
            "success_definition": SUCCESS_DEFINITION,
            "physics_feasible_definition": PHYSICS_DEFINITION,
            "official_feasible_rate": None,
            "official_feasible_reason": OFFICIAL_REASON,
            "formal_reward": None,
            "error": err,
        }
        with self.eval_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._last_eval_step = int(step)
        self._last_eval_reward = float(rec["reward_mean"])
        self._last_eval_success = float(rec["success_rate"])
        self._last_eval_phys = float(rec["physics_feasible_rate"])
        if self.writer is not None:
            for k in ("reward_mean", "reward_std", "success_rate",
                      "physics_feasible_rate", "rankable_rate"):
                self.writer.add_scalar(f"eval/{k}", float(rec[k]),
                                       global_step=int(step))
            if best_R is not None:
                self.writer.add_scalar("eval/best_screen_R_Ohm", best_R,
                                       global_step=int(step))
            self.writer.flush()
        if self.cfg.record_best_solution and best_R is not None and \
                self._better_than_best(best_R):
            self._record_best(step, env, best_action, best_R, best_hash,
                              best_local, checkpoint, n_updates)
        return rec

    def _better_than_best(self, R: float) -> bool:
        cur = _finite((self._best or {}).get("objective_R_Ohm"))
        return cur is None or R > cur

    def _record_best(self, step: int, env: Any, action: list[float] | None,
                     R: float, geometry_hash: str | None, local_step: int,
                     checkpoint: str | None, n_updates: int | None) -> None:
        """Persist best accepted state + action + objective, with honesty
        labels.  No official-feasible state exists while 100 V diverges."""
        d = self.out / "best_solutions"
        d.mkdir(parents=True, exist_ok=True)
        state = d / f"state_step_{step:06d}.npy"
        np.save(state, np.asarray(env._grid.mask, bool))
        rec = {
            "kind": "best_solution", "step": int(step),
            "local_eval_step": int(local_step),
            "checkpoint": checkpoint,
            "n_updates": int(n_updates if n_updates is not None
                             else self._last_update_step),
            "state_npy": str(state),
            "state_description": "0.1 mm design-lattice boolean mask of the "
                                 "best ACCEPTED candidate during evaluation",
            "action": action,
            "action_dim": 12,
            "objective_R_Ohm": R,
            "objective_basis": "L1_SCREEN_ONLY_ISOTHERMAL_0.5mm_PDE",
            "geometry_hash": geometry_hash,
            "official_feasible": False,
            "official_feasible_reason": (
                "no official 100 V coupled solve in independent evaluation; "
                "formal feasibility and official score stay None"),
            "formal_reward": None,
        }
        with self.best_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._best = rec
        if self.writer is not None:
            self.writer.add_scalar("eval/best_accepted_screen_R_Ohm", R,
                                   global_step=int(step))
            self.writer.flush()

    # -- terminal ----------------------------------------------------------
    def _gpu_sample(self) -> tuple[float | None, float | None]:
        if self._gpu_fn is not None:
            try:
                a, r = self._gpu_fn()
                return _finite(a), _finite(r)
            except Exception:  # noqa: BLE001
                return None, None
        return None, None

    def _refresh_terminal(self, step: int, data: dict[str, Any]) -> None:
        if not self.cfg.enabled or not self.cfg.terminal:
            return
        now = time.perf_counter()
        if now - self._last_terminal < max(0.05, self.cfg.terminal_refresh_s):
            return
        self._last_terminal = now
        snap = self.snapshot(step)
        if self._live is not None:
            try:
                self._live.update(self._table(snap))
            except Exception:  # noqa: BLE001
                self._live = None
        elif self._console is not None:
            self._console.print(" | ".join(
                f"{k}={v}" for k, v in snap.items()
                if k in ("step", "reward", "reward_mean50", "bestR", "success",
                         "steps_s", "eta")))

    def snapshot(self, step: int) -> dict[str, str]:
        """Formatted true values (or N/A).  Exposed for tests and CI."""
        w = self.window
        gs = _finite(w.last("best_screen_R_Ohm"))
        alloc, _ = self._gpu_sample()
        dt = w.mean("dt")
        sps = (1.0 / dt) if dt else None
        remain = max(0, self._total_steps - int(step))
        elapsed = time.perf_counter() - self._t0 + self._wall0
        return {
            "algorithm": self.algorithm if self.algorithm != "NONE" else NA,
            "episode": (_fmt(1 + int(step) // max(1, self._episode_length), 0)
                        if self._episode_length else NA),
            "step": f"{int(step)}/{self._total_steps or NA}",
            "reward": _fmt(w.last("reward")),
            "reward_mean50": _fmt(w.mean("reward")),
            "eval_reward": (_fmt(self._last_eval_reward)
                            if self._last_eval_reward is not None else NA),
            "success": (_fmt(self._last_eval_success, 2)
                        if self._last_eval_success is not None else NA),
            "phys_feasible": (_fmt(self._last_eval_phys, 2)
                              if self._last_eval_phys is not None else NA),
            "actor_loss": _fmt(w.mean("actor_loss"))
                if self.algorithm == "SAC" else NA,
            "critic_loss": _fmt(w.mean("critic_loss"))
                if self.algorithm == "SAC" else NA,
            "q_mean": _fmt(w.mean("q_mean")) if self.algorithm == "SAC" else NA,
            "entropy_logp": _fmt(w.mean("logp_mean"))
                if self.algorithm == "SAC" else NA,
            "alpha": _fmt(w.mean("alpha")) if self.algorithm == "SAC" else NA,
            "valid_rate": _fmt(w.rate("valid_action"), 3),
            "bestR": _fmt(gs) if gs is not None else NA,
            "best_feasible": NA + " (no official feasible)",
            "steps_s": _fmt(sps, 2),
            "gpu_MiB": _fmt(alloc, 1),
            "elapsed_s": _fmt(elapsed, 1),
            "eta_s": _fmt(remain / sps, 0) if sps else NA,
        }

    def _table(self, snap: dict[str, str]):
        from rich.table import Table
        pairs = list(snap.items())
        t = Table(title=f"REAL TRAINING MONITOR · {self.run_id}",
                  expand=False, show_lines=False)
        t.add_column("Metric", style="cyan", no_wrap=True)
        t.add_column("Value", style="white", no_wrap=True)
        t.add_column("Metric", style="cyan", no_wrap=True)
        t.add_column("Value", style="white", no_wrap=True)
        for i in range(0, len(pairs), 2):
            a = pairs[i]
            b = pairs[i + 1] if i + 1 < len(pairs) else ("", "")
            t.add_row(*(str(x) for x in (a[0], a[1], b[0], b[1])))
        return t

    def close(self) -> None:
        if self._live is not None:
            try:
                self._live.stop()
            except Exception:  # noqa: BLE001
                pass
            self._live = None
        if self.writer is not None:
            try:
                self.writer.close()
            except Exception:  # noqa: BLE001
                pass

    def last_evaluation(self) -> dict[str, Any] | None:
        """The most recent real independent evaluation, for checkpoint pairing."""
        if not self.eval_jsonl.exists():
            return None
        for line in reversed(self.eval_jsonl.read_text(
                encoding="utf-8").splitlines()):
            if line.strip():
                try:
                    return json.loads(line)
                except Exception:  # noqa: BLE001
                    return None
        return None

    def state_dict(self) -> dict[str, Any]:
        return {
            "last_logged_step": (max(self._logged_steps)
                                 if self._logged_steps else -1),
            "last_eval_step": self._last_eval_step,
            "best_solution": self._best,
            "tb_dir": str(self.tb_dir),
            "tb_error": self.tb_error,
            "x_axis_by_group": X_AXIS,
            "monitor_enabled": self.cfg.enabled,
        }


def _layer_index(layer: Any) -> int | None:
    s = str(layer or "").lower()
    if "global" in s:
        return 0
    if "meso" in s:
        return 1
    if "local" in s:
        return 2
    return None


def _mean_list(v: Any) -> float | None:
    if v is None:
        return None
    try:
        arr = np.asarray(v, float).ravel()
    except Exception:  # noqa: BLE001
        return None
    return float(np.mean(arr)) if arr.size else None
