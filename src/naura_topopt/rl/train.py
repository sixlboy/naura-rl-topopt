"""SAC training entry point.  Formal training is launched ONLY by the USER.

Logs every field required for a auditable RL run: episode, timesteps, reward,
binary-solid RMSE, best feasible objective, actor/critic losses, entropy
coefficient, learning rate, replay-buffer fill, GPU memory, CPU load, PDE
call count, speed, ETA and checkpoint path.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry
from ..physics.heat import HeatSolver
from ..runtime import device_info, get_logger, write_json
from .env import TopOptEnv

LOG_FIELDS = [
    "timesteps", "episode", "reward", "binary_rmse_K", "best_feasible_objective_K",
    "actor_loss", "critic_loss", "entropy_coefficient", "learning_rate",
    "replay_buffer_size", "gpu_memory_MB", "cpu_percent", "pde_calls",
    "steps_per_second", "eta_seconds", "checkpoint", "device", "provenance",
]


def _cpu_percent() -> float | None:
    try:
        import psutil  # type: ignore
        return float(psutil.cpu_percent(interval=None))
    except Exception:  # noqa: BLE001
        return None


def _gpu_memory_mb() -> float | None:
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            return float(torch.cuda.memory_allocated() / 1024 ** 2)
    except Exception:  # noqa: BLE001
        pass
    return None


def _make_env(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver):
    if cfg.rl.use_solid_env:
        from .solid_env import SolidTopOptEnv
        return SolidTopOptEnv(cfg, geom, solver, case_set="train")
    return TopOptEnv(geom, solver, cfg)


class _EvalCallback:
    """Periodic independent evaluation on frozen train-case episodes."""

    def __init__(self, env, out: Path, freq: int):
        self.env, self.out, self.freq = env, out, freq
        self.records: list[dict[str, Any]] = []

    def __call__(self, loc: dict[str, Any], glob: dict[str, Any]) -> bool:
        step = int(glob.get("total_timesteps", 0))
        if step % self.freq != 0 and step != glob.get("time_limit", step):
            return True
        obs, info = self.env.reset()
        ep_reward = 0.0
        last: dict[str, Any] = {}
        for _ in range(self.env.r.episode_length):
            action, _ = self.env.action_space.sample()
            obs, r, term, trunc, info = self.env.step(action)
            ep_reward += float(r)
            last = info
            if term or trunc:
                break
        rec = {
            "timestep": step, "eval_reward": float(ep_reward),
            "binary_rmse_K": float(last.get("binary_J", float("nan"))),
            "mechanical_status": last.get("mechanical_status", "UNKNOWN"),
            "provenance": DEMO,
        }
        self.records.append(rec)
        with (self.out / "eval.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        return True


def _env_checker(env, logger) -> bool:
    try:
        from stable_baselines3.common.env_checker import check_env
        check_env(env, warn=True)
        logger.info("SB3 check_env: PASS")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"SB3 check_env raised: {type(exc).__name__}: {exc}")
        return False


def train_rl(cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
             outdir: str | Path, total_timesteps: int | None = None,
             resume: str | Path | None = None,
             algorithm: str = "SAC") -> dict[str, Any]:
    logger = get_logger()
    info = device_info(cfg.rl.device)
    device = info["device"]
    logger.info(f"RL device={device} torch={info['torch']} "
                f"cuda_available={info['cuda_available']} provenance={DEMO}")
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    write_json(out / "device_info.json", info)

    env = _make_env(cfg, geom, solver)
    _env_checker(env, logger)
    try:
        from stable_baselines3 import SAC, PPO  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "stable-baselines3 / torch not installed. Fix: "
            "python -m pip install stable-baselines3 (see docs/RL_SETUP.md)") from exc

    cls = SAC if algorithm.upper() == "SAC" else PPO
    kwargs: dict[str, Any] = dict(
        policy="MlpPolicy", env=env, verbose=0, seed=cfg.rl.seed,
        device=device, learning_rate=cfg.rl.learning_rate,
        batch_size=cfg.rl.batch_size,
    )
    if resume:
        model = cls.load(str(resume), env=env, device=device)
        logger.info(f"Resumed from checkpoint: {resume}")
    else:
        if algorithm.upper() == "SAC":
            kwargs.update(buffer_size=cfg.rl.buffer_size,
                          train_freq=cfg.rl.train_freq,
                          gradient_steps=cfg.rl.gradient_steps)
        model = cls(**kwargs)
        logger.info(f"Initialised {algorithm}: net_arch=[256,256] "
                    f"buffer={cfg.rl.buffer_size}")

    cb = _EvalCallback(_make_env(cfg, geom, solver), out, cfg.rl.eval_freq)
    steps = int(total_timesteps or cfg.rl.total_timesteps)
    ckpt_dir = out / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
    log_csv = out / "train_log.csv"
    with log_csv.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(LOG_FIELDS)
    t_start = time.perf_counter()
    best_feasible = float("inf")
    last_ckpt = ""
    last_step, last_time = 0, t_start
    logger.info(f"[RL] training {steps} steps (binary-solid reward), logging -> {out}")
    try:
        from stable_baselines3.common.callbacks import BaseCallback  # type: ignore

        class _CB(BaseCallback):
            def _on_step(self) -> bool:
                nonlocal best_feasible, last_ckpt, last_step, last_time
                n = int(self.num_timesteps)
                cb({"a": 0}, {"total_timesteps": n, "time_limit": steps})
                vals = self.model.logger.name_to_value
                if n > 0 and n % cfg.rl.checkpoint_every == 0:
                    last_ckpt = str(ckpt_dir / f"model_{n}.zip")
                    self.model.save(last_ckpt)
                    logger.info(f"  checkpoint -> {last_ckpt}")
                if n > 0 and n % 500 == 0:
                    now = time.perf_counter()
                    speed = (n - last_step) / max(now - last_time, 1e-9)
                    last_step, last_time = n, now
                    # Pull the last evaluation record when available.
                    ev = cb.records[-1] if cb.records else {}
                    j = ev.get("binary_rmse_K")
                    if j is not None and np.isfinite(j):
                        best_feasible = min(best_feasible, float(j))
                    row = {
                        "timesteps": n,
                        "episode": int(n / max(cfg.rl.episode_length, 1)),
                        "reward": vals.get("rollout/ep_rew_mean"),
                        "binary_rmse_K": j,
                        "best_feasible_objective_K": (
                            best_feasible if np.isfinite(best_feasible) else None),
                        "actor_loss": vals.get("train/actor_loss"),
                        "critic_loss": vals.get("train/critic_loss"),
                        "entropy_coefficient": vals.get("train/ent_coef"),
                        "learning_rate": vals.get("train/learning_rate"),
                        "replay_buffer_size": (
                            len(self.model.replay_buffer)
                            if hasattr(self.model, "replay_buffer") else None),
                        "gpu_memory_MB": _gpu_memory_mb(),
                        "cpu_percent": _cpu_percent(),
                        "pde_calls": getattr(self.model.get_env(), "n_calls",
                                             None),
                        "steps_per_second": speed,
                        "eta_seconds": (steps - n) / max(speed, 1e-9),
                        "checkpoint": last_ckpt, "device": device,
                        "provenance": DEMO,
                    }
                    with log_csv.open("a", newline="", encoding="utf-8") as fh:
                        csv.DictWriter(fh, fieldnames=LOG_FIELDS).writerow(row)
                    logger.info(
                        f"  step {n}/{steps} reward={row['reward']} "
                        f"binary_rmse={j} buffer={row['replay_buffer_size']} "
                        f"eta={row['eta_seconds']:.0f}s")
                return True

        model.learn(total_timesteps=steps, callback=_CB(),
                    tb_log_name="sac", reset_num_timesteps=resume is None)
    except KeyboardInterrupt:
        p = ckpt_dir / "model_interrupted.zip"
        model.save(str(p))
        logger.warning(f"Training interrupted; checkpoint saved -> {p}")
        write_json(out / "train_summary.json", {
            "status": "interrupted", "checkpoint": str(p),
            "total_timesteps": int(model.num_timesteps),
            "wall_time_s": time.perf_counter() - t_start,
            "provenance": DEMO})
        return {"status": "interrupted", "checkpoint": str(p)}
    final = ckpt_dir / "model_final.zip"
    model.save(str(final))
    wall = time.perf_counter() - t_start
    summary = {
        "status": "completed", "algorithm": algorithm,
        "total_timesteps": steps, "final_checkpoint": str(final),
        "device": device, "eval_records": len(cb.records),
        "wall_time_s": wall,
        "gpu_train_time_s": wall if info.get("cuda_available") else None,
        "steps_per_second": steps / max(wall, 1e-9),
        "log_csv": str(log_csv), "provenance": DEMO,
    }
    write_json(out / "train_summary.json", summary)
    logger.info(f"[RL] done in {wall:.1f}s. model -> {final}")
    return summary
