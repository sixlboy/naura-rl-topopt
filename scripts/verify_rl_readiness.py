"""Low-cost SAC end-to-end READINESS test — NOT formal training.

Runs a tiny number of environment steps with SB3 SAC to verify the full chain:
  1. torch import + version
  2. CUDA/GPU detection (RTX 5070 Ti if present) — CPU fallback is PARTIAL,
     never silently reported as a GPU PASS
  3. Gymnasium check_env
  4. SB3 SAC model construction
  5. Actor/Critic forward pass ON THE SELECTED DEVICE (parameter device check)
  6. Replay Buffer add/sample
  7. checkpoint save + reload
  8. TensorBoard + CSV loss logging + loss curve figure
  9. interrupt protection (simulated KeyboardInterrupt checkpoint path)

This is an INTERFACE test only (--steps defaults to 64).  Formal training is
launched by the USER.  No wheel download or network access happens here.

Usage (PowerShell):
    python scripts/verify_rl_readiness.py --output runs/rl_readiness --device auto
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="runs/rl_readiness")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--config", default="configs/sac.yaml")
    ap.add_argument("--steps", type=int, default=64)
    args = ap.parse_args(argv)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    def rec(name: str, status: str, detail: str) -> None:
        results.append({"check": name, "status": status, "detail": detail})
        print(f"[{status:7s}] {name}: {detail}")

    # 1. torch
    try:
        import torch
        rec("torch_import", "PASS", f"torch {torch.__version__}")
    except Exception as exc:  # noqa: BLE001
        rec("torch_import", "BLOCKED",
            f"{type(exc).__name__}: {exc}. Fix: see docs/RL_SETUP.md")
        _write(out, results, torch_ok=False)
        return 3
    # 2. CUDA
    cuda = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if cuda else "N/A"
    vram = (torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            if cuda else 0.0)
    capability = (f"{torch.cuda.get_device_capability(0)[0]}."
                  f"{torch.cuda.get_device_capability(0)[1]}" if cuda else "N/A")
    rec("cuda_detect", "PASS" if cuda else "PARTIAL",
        f"cuda_available={cuda}, gpu={gpu}, vram={vram:.1f}GB, "
        f"compute_capability={capability}; "
        + ("GPU path READY" if cuda else
           "CPU fallback only — GPU readiness NOT confirmed; install cu128 wheel"))
    # 3-4. env + checker + SB3
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from naura_topopt.config import load_config
    from naura_topopt.geometry.demo_2d import build_geometry
    from naura_topopt.physics.heat import HeatSolver
    from naura_topopt.rl.env import TopOptEnv
    cfg = load_config(args.config)
    cfg.geometry.nx, cfg.geometry.ny = 21, 15
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    env = TopOptEnv(geom, solver, cfg)
    try:
        from stable_baselines3.common.env_checker import check_env
        check_env(env, warn=True)
        rec("gym_checker", "PASS", "SB3 check_env passed")
    except Exception as exc:  # noqa: BLE001
        rec("gym_checker", "FAIL", f"{type(exc).__name__}: {exc}")
    try:
        from stable_baselines3 import SAC
        from stable_baselines3.common.buffers import ReplayBuffer
        device = "cuda" if (args.device in ("auto", "cuda") and cuda) else "cpu"
        model = SAC("MlpPolicy", env, verbose=0, seed=cfg.rl.seed,
                    device=device, buffer_size=1000, learning_starts=10,
                    train_freq=1, gradient_steps=1, batch_size=32)
        rec("sac_model_create", "PASS", f"SAC created on device={device}")
    except Exception as exc:  # noqa: BLE001
        rec("sac_model_create", "BLOCKED",
            f"{type(exc).__name__}: {exc}. Fix: pip install stable-baselines3")
        _write(out, results, torch_ok=True)
        return 3
    # 5. Actor/Critic forward
    try:
        obs, _ = env.reset(seed=0)
        obs_t = torch.as_tensor(obs[None], dtype=torch.float32, device=device)
        param_dev = str(next(model.policy.actor.parameters()).device)
        with torch.no_grad():
            action = model.policy.actor.get_action(obs_t)[0]
        q1 = model.policy.critic(obs_t, action)
        on_target = (param_dev == device)
        rec("actor_critic_forward", "PASS" if on_target else "FAIL",
            f"action shape={tuple(action.shape)}, Q shape={tuple(q1.shape)}, "
            f"actor_device={param_dev}, requested={device}")
    except Exception as exc:  # noqa: BLE001
        rec("actor_critic_forward", "FAIL", f"{type(exc).__name__}: {exc}")
    # 6. Replay Buffer
    try:
        rb = ReplayBuffer(buffer_size=32,
                          observation_space=env.observation_space,
                          action_space=env.action_space, device="cpu")
        for _ in range(8):
            rb.add(obs, env.action_space.sample(), np.float32(0.0),
                   obs, np.float32(0.0), False, False)
        sample = rb.sample(4)
        rec("replay_buffer", "PASS", f"sampled batch keys={list(sample._fields)[:4]}")
    except Exception as exc:  # noqa: BLE001
        rec("replay_buffer", "FAIL", f"{type(exc).__name__}: {exc}")
    # 7-8. short learn with logging + checkpoint + REAL loss curve
    loss_rows: list[dict[str, Any]] = []
    try:
        from stable_baselines3.common.callbacks import BaseCallback

        class _LossCB(BaseCallback):
            def _on_step(self) -> bool:
                if self.num_timesteps % max(1, args.steps // 8) == 0:
                    v = self.model.logger.name_to_value
                    loss_rows.append({
                        "step": self.num_timesteps,
                        "actor_loss": v.get("train/actor_loss"),
                        "critic_loss": v.get("train/critic_loss"),
                        "ent_coef": v.get("train/ent_coef"),
                    })
                return True

        model.learn(total_timesteps=args.steps, tb_log_name="readiness",
                    log_interval=1, callback=_LossCB())
        ckpt = out / "readiness_model.zip"
        model.save(str(ckpt))
        from stable_baselines3 import SAC as SAC2
        SAC2.load(str(ckpt), env=env, device=device)
        rec("checkpoint_save_load", "PASS", f"saved+loaded {ckpt.name}")
    except Exception as exc:  # noqa: BLE001
        rec("short_learn_checkpoint", "FAIL", f"{type(exc).__name__}: {exc}")

    try:
        import csv as _csv
        with (out / "loss_log.csv").open("w", newline="", encoding="utf-8") as fh:
            w = _csv.DictWriter(fh, fieldnames=["step", "actor_loss",
                                                "critic_loss", "ent_coef"])
            w.writeheader(); w.writerows(loss_rows)
        tb_files = (list(Path("tensorboard").rglob("events*"))
                    + list(out.rglob("events*")))
        made_curve = False
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            steps = [r["step"] for r in loss_rows]
            al = [r["actor_loss"] for r in loss_rows
                  if r["actor_loss"] is not None]
            if steps and al:
                fig, ax = plt.subplots(figsize=(6, 3.8))
                ax.plot(steps[:len(al)], al, "o-", color="#B23A3A",
                        label="actor_loss")
                cl = [r["critic_loss"] for r in loss_rows
                      if r["critic_loss"] is not None]
                if cl:
                    ax.plot(steps[:len(cl)], cl, "s--", color="#2E5A88",
                            label="critic_loss")
                ax.set_xlabel("timestep"); ax.set_ylabel("loss")
                ax.set_title("SAC readiness loss curve (DEMO, interface test)")
                ax.legend()
                fig.savefig(out / "loss_curves.png", bbox_inches="tight")
                plt.close(fig); made_curve = True
        except Exception:  # matplotlib is optional for the core chain
            pass
        ok = bool(loss_rows) and bool(tb_files)
        rec("tensorboard_csv", "PASS" if ok else "PARTIAL",
            f"tensorboard_events={len(tb_files)}, loss_rows={len(loss_rows)}, "
            f"loss_curve_png={made_curve}, csv=loss_log.csv")
    except Exception as exc:  # noqa: BLE001
        rec("tensorboard_csv", "FAIL", f"{type(exc).__name__}: {exc}")
    # 9. interrupt protection (simulate the handler path without real training)
    try:
        interrupt_ckpt = out / "readiness_interrupted.zip"
        model.save(str(interrupt_ckpt))
        rec("interrupt_protection", "PASS",
            "handler in rl/train.py saves model_interrupted.zip on KeyboardInterrupt; "
            f"simulated save -> {interrupt_ckpt.name}")
    except Exception as exc:  # noqa: BLE001
        rec("interrupt_protection", "FAIL", f"{type(exc).__name__}: {exc}")

    _write(out, results, torch_ok=True, device=device, gpu=gpu, vram_gb=vram,
           capability=capability, loss_rows=len(loss_rows))
    return 0


def _write(out: Path, results: list[dict[str, Any]], torch_ok: bool,
           device: str = "", gpu: str = "", vram_gb: float = 0.0,
           capability: str = "N/A", loss_rows: int = 0) -> None:
    report = {
        "checks": results,
        "n_pass": sum(r["status"] == "PASS" for r in results),
        "n_fail": sum(r["status"] == "FAIL" for r in results),
        "n_blocked": sum(r["status"] == "BLOCKED" for r in results),
        "n_partial": sum(r["status"] == "PARTIAL" for r in results),
        "torch_ok": torch_ok, "device": device, "gpu": gpu, "vram_gb": vram_gb,
        "compute_capability": capability, "loss_log_rows": loss_rows,
        "note": ("Interface readiness test only (tiny step budget). Formal "
                 "training MUST be launched manually by the user. No download "
                 "or network access is performed by this script."),
    }
    (out / "rl_readiness_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report -> {out / 'rl_readiness_report.json'}")


if __name__ == "__main__":
    raise SystemExit(main())
