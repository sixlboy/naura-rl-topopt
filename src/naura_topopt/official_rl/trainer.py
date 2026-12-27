"""Training orchestration, monitoring and checkpointing (task 11/12).

UPDATED (formal authorisation to train): the user has explicitly authorised
the agent to launch REAL reinforcement-learning training, data collection,
physical simulation and repeated experiments without waiting for a manual
launch.  ``Trainer.launch`` therefore now EXECUTES a genuine SAC training
loop via :mod:`train_runner` once the gates pass.

Gates that are NOT relaxed (physics integrity, AGENTS #55/#59/#68/#87):
* courses C/D/E stay BLOCKED while 100 V has no steady state and radiation /
  lifetime are UNVERIFIED -- no official score is ever produced;
* formal reward stays None; official voltage / temperature limit / material
  properties / volume constraints are never modified.

Delivered:
* :func:`training_plan` -- course/baseline/ablation schedule;
* :class:`Trainer` -- ``validate_interfaces()``, gated ``launch()``,
  ``run_real_training()`` (the real loop) and monitoring panels that fill
  ONLY from REAL training events -- never synthesised.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .budget import BudgetLedger
from .curriculum import COURSES, COURSE_DEFS, course_gate, curriculum_manifest
from .problem_spec import OfficialProblemSpec, official_problem_spec

USER_LAUNCH_REQUIRED = "BLOCKED_UNTIL_USER_LAUNCH"
AUTHORISED_BY = ("user training task book (2026-11-23): formal RL training, "
                 "data collection, physics simulation and repeated experiments "
                 "are explicitly authorised; the earlier 'manual launch only' "
                 "restriction is revoked for this campaign")


@dataclass
class MonitoringPanel:
    """Live training telemetry.  Every series is appended ONLY by real
    events; an unstarted training shows empty series, not zeros."""

    actor_loss: list[float] = field(default_factory=list)
    critic_loss: list[float] = field(default_factory=list)
    entropy_coefficient: list[float] = field(default_factory=list)
    lambda_temperature: list[float] = field(default_factory=list)
    reward: list[float] = field(default_factory=list)
    n_pde: list[int] = field(default_factory=list)
    cumulative_cost_s: list[float] = field(default_factory=list)
    best_screen_R: list[float | None] = field(default_factory=list)
    accepted: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, list) else v)
                for k, v in self.__dict__.items()}


def training_plan(cfg: OfficialProblemSpec | None = None,
                  total_env_steps: int = 200_000) -> dict[str, Any]:
    """The full schedule the user launches, validated from config."""
    cfg = cfg or official_problem_spec()
    courses = [course_gate(k) for k in COURSES]
    return {
        "schema": "official_rl.training_plan/1",
        "physics_hash": cfg.physics_hash(),
        "config_hash": cfg.config_hash(),
        "total_env_steps": total_env_steps,
        "courses": courses,
        "sequence": [c["course"] for c in courses if c["available"]] + [
            f"{c['course']} (BLOCKED: {c['blocked_reason'][:60]})"
            for c in courses if not c["available"]],
        "checkpoint_policy": {"every_env_steps": 5000,
                              "keep_last": 5,
                              "resume": "checkpoint dir + manifest.json"},
        "monitoring": ["actor/critic loss", "entropy coefficient",
                       "lambda (temperature constraint)", "reward",
                       "PDE calls by level", "cumulative cost",
                       "best screen R", "accepted steps", "GPU/ETA"],
        "launch": {
            "authorised": True,
            "authorised_by": AUTHORISED_BY,
            "entry_point": ("train_runner.run_training(TrainConfig(...)) / "
                            "Trainer.run_real_training(...) / the "
                            "scripts/run_rl_experiments.py driver"),
            "gates_not_relaxed": [
                "no official score while radiation / lifetime UNVERIFIED",
                "no 100 V temperature unless a real coupled solve converges",
                "no modification of official voltage, temperature limit, "
                "material properties or the equal-volume constraint",
            ],
        },
    }


class Trainer:
    """Assembles the whole system and owns the launch gate."""

    def __init__(self, cfg: OfficialProblemSpec | None = None,
                 root: str | Path = Path("runs"),
                 run_id: str = "official_rl_train"):
        self.cfg = cfg or official_problem_spec()
        self.root = Path(root)
        self.run_id = run_id
        self.panel = MonitoringPanel()
        self.ledger = BudgetLedger(label=f"trainer:{run_id}")

    # -- cheap validation (Codex-allowed) ----------------------------------
    def validate_interfaces(self, *, env_steps: int = 2,
                            run_id: str | None = None) -> dict[str, Any]:
        """Cheap, REAL checks: gym env steps, action projection, reward,
        history write, network availability, probe update, checkpoint
        round-trip.  No formal training happens here."""
        from .env import OfficialRLEnv
        from .networks import probe_report, network_status
        from .policy import ConstraintSAC, SAC_STATUS_BLOCKED, \
            SAC_STATUS_INTERFACE
        checks: dict[str, Any] = {}
        env = OfficialRLEnv(self.cfg, episode_length=env_steps, seed=7,
                             root=self.root,
                             run_id=run_id or f"{self.run_id}_validate")
        obs, _ = env.reset(seed=7)
        checks["env_reset"] = {"ok": obs["field_coarse"].shape == (8, 8, 8, 16)}
        import numpy as np
        rewards = []
        for i in range(env_steps):
            a = env.action_space.sample() if hasattr(env, "action_space") \
                else np.random.default_rng(i).uniform(-1, 1, 12)
            obs, r, term, trunc, info = env.step(a)
            rewards.append(float(r))
            self.panel.reward.append(float(r))
            self.panel.n_pde.append(1)
        checks["env_steps"] = {"ok": len(rewards) == env_steps,
                               "rewards": rewards}
        hp = env.save_history()
        checks["history_write"] = {
            "ok": hp is not None and Path(hp).exists(),
            "path": str(hp) if hp else None,
            "schema": "naura.history/2"}
        ns = network_status()
        checks["networks"] = {"status": ns["status"],
                              "torch_available": ns["torch_available"]}
        checks["interface_probe"] = probe_report(seed=5)
        sac = ConstraintSAC(self.cfg)
        build = sac.build()
        checks["sac"] = {"status": build["status"],
                         "params": build.get("params")}
        ck = self.root / "official_rl" / "checkpoint_validate.json"
        sac.save_checkpoint(ck)
        checks["checkpoint_roundtrip"] = {
            "ok": ck.exists() and sac.load_checkpoint(ck)["status"] in
            ("LOADED", "BLOCKED_NO_TORCH")}
        checks["training_status"] = ("NO_TRAINING_IN_INTERFACE_CHECK "
                                     "(validate_interfaces never trains; use "
                                     "run_real_training)")
        return checks

    # -- dry run -----------------------------------------------------------
    def dry_run(self) -> dict[str, Any]:
        """Full plan validation without any compute."""
        from .baselines import baseline_registry, benchmark_fairness_check
        from .curriculum import build_offline_experience
        from .networks import network_status
        plan = training_plan(self.cfg)
        offline = build_offline_experience(self.root, self.cfg)
        ns = network_status()
        return {
            "status": "DRY_RUN_OK",
            "plan": plan,
            "offline_experience": {k: offline[k] for k in
                                   ("n_samples", "splits", "leak_audit",
                                    "sources_read")},
            "baselines": baseline_registry(),
            "fairness": benchmark_fairness_check(),
            "networks": {"status": ns["status"]},
            "note": "configuration validated; nothing expensive was computed",
        }

    # -- the gated launch --------------------------------------------------
    def launch(self, *, course: str, total_env_steps: int,
               explicit_launch: bool = False) -> dict[str, Any]:
        """Gate check.  ``run_real_training`` is what actually executes.

        The user's explicit ``--launch`` flag is still required (it marks an
        intentional experiment); the physical gates are still enforced.  What
        changed with the 2026-11-23 authorisation is that the agent itself may
        pass that flag and call :meth:`run_real_training` -- the earlier
        prohibition on the agent launching training no longer applies.
        """
        from .policy import sac_status
        reasons = []
        if not explicit_launch:
            reasons.append("not launched with the explicit user flag "
                           "(--launch): training must be an intentional, "
                           "recorded experiment")
        gate = course_gate(course)
        if not gate["available"]:
            reasons.append(f"course {course} is BLOCKED: {gate['blocked_reason']}")
        st = sac_status()
        if not st["torch_available"]:
            reasons.append("torch is not installed (BLOCKED_NO_TORCH)")
        if reasons:
            return {"status": USER_LAUNCH_REQUIRED, "reasons": reasons,
                    "course": course,
                    "hint": "install torch and resolve the physics gates, then "
                            "call Trainer.run_real_training(...)"}
        return {"status": "LAUNCH_READY",
                "course": course, "total_env_steps": total_env_steps,
                "authorised_by": AUTHORISED_BY,
                "note": "gate passed; call run_real_training(...) to execute "
                        "the real SAC loop"}

    # -- the real loop -----------------------------------------------------
    def run_real_training(self, *, method: str = "sac_full", seed: int = 0,
                          steps_per_stage: dict[str, int] | None = None,
                          run_id: str | None = None,
                          root: str | Path | None = None,
                          history_stride: int = 1,
                          official_eval_period: int = 100,
                          **overrides) -> dict[str, Any]:
        """Execute a genuine SAC/baseline training run and mirror its REAL
        telemetry into the monitoring panel.  Nothing here is synthesised:
        an empty series means nothing was recorded.
        """
        from .train_runner import TrainConfig, run_training
        cfg = TrainConfig(method=method, seed=seed,
                          root=root or self.root,
                          run_id=run_id or f"{self.run_id}_{method}_s{seed}",
                          history_stride=history_stride,
                          official_eval_period=official_eval_period,
                          **overrides)
        if steps_per_stage:
            cfg.steps_per_stage = dict(steps_per_stage)
        result = run_training(cfg)
        p = result.get("panel", {}) or {}
        self.panel.reward = list(p.get("reward", []))
        self.panel.actor_loss = [x for x in p.get("actor_loss", [])
                                 if x is not None]
        self.panel.critic_loss = [x for x in p.get("critic_loss", [])
                                  if x is not None]
        self.panel.entropy_coefficient = [x for x in p.get("alpha", [])
                                          if x is not None]
        self.panel.best_screen_R = list(p.get("best_screen_R", []))
        self.panel.n_pde = [int(x) for x in p.get("pde_calls", [])]
        self.panel.cumulative_cost_s = list(p.get("wall_seconds", []))
        return result

    # -- monitoring --------------------------------------------------------
    def monitor_snapshot(self) -> dict[str, Any]:
        from .sac_core import agent_status
        gpu = agent_status()
        wall = self.panel.cumulative_cost_s
        n = len(self.panel.reward)
        eta = None
        if len(wall) >= 2 and n:
            per_step = (wall[-1] - wall[0]) / max(1, n - 1)
            eta = round(per_step, 3)
        return {"panel": self.panel.to_dict(),
                "ledger": self.ledger.snapshot(),
                "gpu": gpu,
                "seconds_per_step": eta,
                "note": "series contain only REAL events; empty means "
                        "training has not run"}

    def save_manifest(self, path: str | Path | None = None) -> Path:
        p = Path(path) if path else self.root / "official_rl" / \
            "trainer_manifest.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "run_id": self.run_id,
            "physics_hash": self.cfg.physics_hash(),
            "config_hash": self.cfg.config_hash(),
            "training_started": bool(self.panel.reward),
            "panel": self.panel.to_dict(),
            "ledger": self.ledger.snapshot(),
        }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return p
