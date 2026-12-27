"""Constraint-aware hierarchical SAC (task 6 of the brief) -- interface
preparation ONLY; no training is started by this repo.

Architecture
------------
* state    : multi-scale 3-D CNN encoding (state.py + networks.Encoder3D)
* high level: the layer intent is CONTINUOUS, embedded in action slot 0
  (global / meso / local bands).  No incompatible discrete head is handed
  to SAC -- the brief explicitly forbids that.
* low level : 10 continuous morphology parameters (agent-owned field).
* constraints:
  - geometry hard constraints -> guaranteed by the action projection;
  - physical safety (temperature) -> Lagrange multiplier from
    reward.ConstrainedReward, updated OUTSIDE the critic, so no reward
    shaping can compensate a violation;
  - engineering performance -> gated to feasible steps only.
* twin critics + entropy temperature, standard SAC update, plus a
  feasibility-first target selection.

This module delivers: the model assembly, checkpoint save/load, an
``update_once`` interface (a SINGLE gradient step -- used by interface
tests and dry-runs, never by an automated training loop), and the training
ENTRY that the USER launches manually from PowerShell.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import SOURCE_RL
from .problem_spec import OfficialProblemSpec, official_problem_spec

try:
    import torch
    _TORCH = True
except Exception:  # noqa: BLE001
    torch = None
    _TORCH = False

SAC_STATUS_UNTRAINED = "UNTRAINED"
SAC_STATUS_INTERFACE = "INTERFACE_READY"
SAC_STATUS_BLOCKED = "BLOCKED_NO_TORCH"


@dataclass
class SACConfig:
    latent_dim: int = 128
    action_dim: int = 12
    n_scalars: int = 18
    learning_rate: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    target_entropy: float | None = None   # None -> -action_dim
    initial_alpha: float = 0.2
    batch_size: int = 64
    buffer_size: int = 100_000
    device: str = "auto"


def sac_status() -> dict[str, Any]:
    from .networks import network_status
    ns = network_status()
    return {"sac_status": (SAC_STATUS_INTERFACE if _TORCH
                           else SAC_STATUS_BLOCKED),
            "torch_available": _TORCH,
            "training_started": False,
            "note": ("no training has been launched by this repo; formal "
                     "training is a manual user launch"),
            **ns}


class ConstraintSAC:
    """SAC with feasibility-first constraint handling (torch-backed).

    When torch is unavailable the object still exists for configuration
    and serialisation but every network op raises a clear BLOCKED error.
    """

    def __init__(self, cfg: OfficialProblemSpec | None = None,
                 config: SACConfig | None = None):
        self.cfg = cfg or official_problem_spec()
        self.config = config or SACConfig()
        self.status = SAC_STATUS_INTERFACE if _TORCH else SAC_STATUS_BLOCKED
        self.n_updates = 0
        self._modules: dict[str, Any] = {}

    # -- assembly ----------------------------------------------------------
    def build(self) -> dict[str, Any]:
        """Assemble encoder/actor/critics/aux heads.  No training happens."""
        if not _TORCH:
            return {"status": SAC_STATUS_BLOCKED,
                    "reason": "torch not installed (see networks.status)"}
        from .networks import Encoder3D, HierarchicalActor, TwinCritic, \
            AuxiliaryHeads
        c = self.config
        dev = torch.device("cpu" if c.device == "auto" and
                           not torch.cuda.is_available() else
                           (c.device if c.device != "auto" else "cuda"))
        enc = Encoder3D(n_scalars=c.n_scalars, latent=c.latent_dim)
        actor = HierarchicalActor(c.latent_dim, c.action_dim)
        critic = TwinCritic(c.latent_dim, c.action_dim)
        critic_t = TwinCritic(c.latent_dim, c.action_dim)
        critic_t.load_state_dict(critic.state_dict())
        aux = AuxiliaryHeads(c.latent_dim)
        alpha = torch.tensor(float(np.log(c.initial_alpha)),
                             requires_grad=True)
        self._modules = {"encoder": enc, "actor": actor, "critic": critic,
                         "critic_target": critic_t, "aux": aux,
                         "log_alpha": alpha, "device": dev}
        for m in (enc, actor, critic, critic_t, aux):
            m.to(dev)
        self.n_updates = 0
        return {"status": self.status, "device": str(dev),
                "params": {
                    "encoder": sum(p.numel() for p in enc.parameters()),
                    "actor": sum(p.numel() for p in actor.parameters()),
                    "critic": sum(p.numel() for p in critic.parameters()),
                    "aux": sum(p.numel() for p in aux.parameters())}}

    # -- single-step interface (for interface tests / dry-runs) ------------
    def update_once(self, batch: dict[str, np.ndarray]) -> dict[str, Any]:
        """ONE SAC critic gradient step on ONE minibatch.  Used by interface
        validation only -- an automated training loop must never be started
        by this repo (AGENTS.md hard rule; the user launches training)."""
        if not _TORCH:
            return {"status": SAC_STATUS_BLOCKED,
                    "reason": "torch not installed"}
        if not self._modules:
            self.build()
        import torch.nn.functional as TF
        M = self._modules
        c = self.config
        dev = M["device"]
        z = torch.as_tensor(batch["latents"], dtype=torch.float32, device=dev)
        a = torch.as_tensor(batch["actions"], dtype=torch.float32, device=dev)
        r = torch.as_tensor(batch["rewards"], dtype=torch.float32,
                            device=dev).reshape(-1, 1)
        d = torch.as_tensor(batch["dones"], dtype=torch.float32,
                            device=dev).reshape(-1, 1)
        z2 = torch.as_tensor(batch["latents_next"], dtype=torch.float32,
                             device=dev)
        opt = torch.optim.Adam(M["critic"].parameters(), lr=c.learning_rate)
        with torch.no_grad():
            mu, log_std, _ = M["actor"](z2)
            std = log_std.exp()
            a2 = torch.tanh(mu + std * torch.randn_like(mu))
            q1t, q2t = M["critic_target"](z2, a2)
            target = r + (1.0 - d) * c.gamma * torch.min(q1t, q2t)
        q1, q2 = M["critic"](z, a)
        critic_loss = TF.mse_loss(q1, target) + TF.mse_loss(q2, target)
        opt.zero_grad()
        critic_loss.backward()
        opt.step()
        self.n_updates += 1
        return {"status": "SINGLE_UPDATE_DONE", "n_updates": self.n_updates,
                "critic_loss": float(critic_loss.detach()),
                "note": "interface validation step, NOT a training run"}

    # -- checkpoints -------------------------------------------------------
    def save_checkpoint(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not _TORCH or not self._modules:
            import json
            p.write_text(json.dumps({
                "status": self.status,
                "n_updates": self.n_updates,
                "torch_available": False,
                "note": "no weights to save: torch unavailable; checkpoint "
                        "records state honestly"}), encoding="utf-8")
            return p
        torch.save({"encoder": self._modules["encoder"].state_dict(),
                    "actor": self._modules["actor"].state_dict(),
                    "critic": self._modules["critic"].state_dict(),
                    "critic_target":
                        self._modules["critic_target"].state_dict(),
                    "aux": self._modules["aux"].state_dict(),
                    "log_alpha": self._modules["log_alpha"].detach(),
                    "n_updates": self.n_updates,
                    "status": self.status}, p)
        return p

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        if not p.exists():
            return {"status": "MISSING"}
        if not _TORCH:
            return {"status": SAC_STATUS_BLOCKED,
                    "reason": "torch not installed"}
        ck = torch.load(p, map_location="cpu")
        if not self._modules:
            self.build()
        self._modules["encoder"].load_state_dict(ck["encoder"])
        self._modules["actor"].load_state_dict(ck["actor"])
        self._modules["critic"].load_state_dict(ck["critic"])
        self._modules["critic_target"].load_state_dict(ck["critic_target"])
        self._modules["aux"].load_state_dict(ck["aux"])
        self.n_updates = int(ck.get("n_updates", 0))
        return {"status": "LOADED", "n_updates": self.n_updates}


def policy_summary() -> dict[str, Any]:
    """Honest self-description for reports."""
    from .actions import ACTION_DIM, LAYERS
    return {
        "algorithm": "SAC (continuous, twin critics, entropy temperature) "
                     "+ Lagrangian temperature constraint OUTSIDE the critic",
        "action_space": {
            "dim": ACTION_DIM,
            "layout": "[layer_slot, style_slot, 10 morphology params]",
            "layers": list(LAYERS),
            "discrete_mixing": "NONE -- layer choice is continuous in slot 0, "
                               "SAC-compatible (brief requirement)",
        },
        "hard_constraints": "guaranteed by the action projection (volume, "
                            "electrode, connectivity, self-intersection, "
                            "minimum scale)",
        "safety_constraints": "temperature violation -> reward contains ONLY "
                               "the constraint cost scaled by a growing "
                               "lambda; performance bonus is gated to "
                               "feasible steps",
        "training": "NOT STARTED by this repo; manual user launch",
        **sac_status(),
    }
