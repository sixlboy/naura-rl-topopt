"""REAL trainable SAC core for the official 3-D tungsten design problem.

This module is the missing training engine.  The pre-existing
``policy.ConstraintSAC`` only exposed a single critic probe step and
``trainer.Trainer.launch`` never executed a loop; this module implements an
actual off-policy Soft Actor-Critic agent that can be trained against
``OfficialRLEnv``:

* a real replay buffer (shared next-observation storage, no wrap for a
  pre-allocated capacity >= planned steps);
* deterministic observation normalisation (fields fixed-scale, scalars
  running mean/std with validity masks -- unverified physics never reads as 0);
* complete SAC updates: twin critics + target polyak, reparameterised actor,
  automatic entropy-temperature tuning, plus masked 9-head auxiliary losses
  whose labels come only from REAL per-step measurements;
* NaN/Inf loss detection, gradient clipping, checkpoint/resume, and an
  explicit weight-update fingerprint (proves gradients really changed weights).

INTEGRITY CONTRACT (unchanged from AGENTS.md): nothing here computes an
official score.  The reward supplied by the runner is a SCREEN_ONLY
engineering/training signal.  ``formal_reward`` is never produced here, the
100 V coupled temperature stays ``None`` when there is no steady state, and
radiation/lifetime/temperature-ranking gates stay UNVERIFIED.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as TF
    _TORCH = True
except Exception as exc:  # noqa: BLE001
    torch = None
    nn = None
    TF = None
    _TORCH = False
    _TORCH_ERR = str(exc)

from .state import N_SCALARS, PYRAMID_LEVELS
from .actions import ACTION_DIM
from .networks import (Encoder3D, HierarchicalActor, TwinCritic,
                       ConstraintCritic, AuxiliaryHeads, AUX_HEAD_SHAPES,
                       AUX_TASKS)
from .constraint_sac import (ConstraintConfig, Lagrangian,
                             CONSTRAINT_NAMES)

COARSE_SHAPE = (8, *PYRAMID_LEVELS["coarse"])
MEDIUM_SHAPE = (8, *PYRAMID_LEVELS["medium"])
AUX_DIM = int(sum(AUX_HEAD_SHAPES.values()))
AUX_SLICES: dict[str, tuple[int, int]] = {}
_i = 0
for _t in AUX_TASKS:
    AUX_SLICES[_t] = (_i, _i + AUX_HEAD_SHAPES[_t])
    _i += AUX_HEAD_SHAPES[_t]


@dataclass
class SACConfig:
    latent_dim: int = 128
    action_dim: int = ACTION_DIM
    n_scalars: int = N_SCALARS          # FIX: was 18, real state has 11
    lr: float = 3e-4
    aux_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    alpha_init: float = 0.2
    target_entropy: float | None = None      # None -> -action_dim
    batch_size: int = 64
    buffer_capacity: int = 6000
    grad_clip: float = 10.0
    warmup_steps: int = 64
    updates_per_step: int = 1
    aux_weight: float = 0.05
    device: str = "auto"
    seed: int = 0
    # ---- constraint SAC (task §6); opt-in so legacy checkpoints are intact --
    use_constraint_critic: bool = False
    n_constraints: int = len(CONSTRAINT_NAMES)
    constraint_config: ConstraintConfig | None = None
    mask_untrained_evaporation: bool = False


# ---------------------------------------------------------------------------
# observation normalisation
# ---------------------------------------------------------------------------
class ObsNormalizer:
    """Fields use a fixed, documented scaling; scalars use Welford running
    statistics accumulated ONLY on valid entries.  Invalid scalars are
    zeroed and stay masked downstream (``Encoder3D`` multiplies by the mask).
    """

    def __init__(self, n_scalars: int = N_SCALARS, clip: float = 5.0):
        self.n = n_scalars
        self.clip = float(clip)
        self.count = 0
        self.mean = np.zeros(n_scalars, np.float64)
        self.m2 = np.zeros(n_scalars, np.float64)
        self.var = np.ones(n_scalars, np.float64)

    def observe(self, scalars: np.ndarray, valid: np.ndarray) -> None:
        s = np.asarray(scalars, np.float64).reshape(-1)
        v = np.asarray(valid, bool).reshape(-1)
        for i in range(self.n):
            if not v[i] or not np.isfinite(s[i]):
                continue
            self.count += 1
            d = s[i] - self.mean[i]
            self.mean[i] += d / self.count
            self.m2[i] += d * (s[i] - self.mean[i])
            self.var[i] = max(self.m2[i] / self.count, 1e-8)

    def normalise(self, scalars: np.ndarray, valid: np.ndarray) -> np.ndarray:
        s = np.asarray(scalars, np.float32).reshape(-1).copy()
        v = np.asarray(valid, bool).reshape(-1)
        sd = np.sqrt(self.var).astype(np.float32)
        out = np.zeros(self.n, np.float32)
        for i in range(self.n):
            if v[i] and np.isfinite(s[i]):
                out[i] = float(np.clip((s[i] - self.mean[i]) / max(sd[i], 1e-4),
                                       -self.clip, self.clip))
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"count": self.count, "mean": self.mean.tolist(),
                "m2": self.m2.tolist(), "var": self.var.tolist()}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.count = int(d["count"])
        self.mean = np.asarray(d["mean"], np.float64)
        self.m2 = np.asarray(d["m2"], np.float64)
        self.var = np.asarray(d["var"], np.float64)


def _field_scaling(x: np.ndarray) -> np.ndarray:
    """state.py clips channels to [0, 2]; map to [-1, 1] deterministically."""
    return np.clip(np.asarray(x, np.float32) / 1.0 - 1.0, -1.0, 1.0)


# ---------------------------------------------------------------------------
# replay buffer (observations stored once, next via idx+1)
# ---------------------------------------------------------------------------
class ReplayBuffer:
    """No-wrap transition store.  ``capacity`` must exceed the planned number
    of environment steps; an assertion enforces it so a wrapped buffer can
    never silently pair a state with the wrong successor.
    """

    def __init__(self, capacity: int):
        if capacity < 16:
            raise ValueError("capacity too small")
        self.cap = int(capacity) + 2
        self.coarse = np.zeros((self.cap, *COARSE_SHAPE), np.float16)
        self.medium = np.zeros((self.cap, *MEDIUM_SHAPE), np.float16)
        self.scalars = np.zeros((self.cap, N_SCALARS), np.float32)
        self.valid = np.zeros((self.cap, N_SCALARS), np.float32)
        self.actions = np.zeros((capacity, ACTION_DIM), np.float32)
        self.rewards = np.zeros((capacity,), np.float32)
        self.dones = np.zeros((capacity,), np.float32)
        self.aux_labels = np.zeros((capacity, AUX_DIM), np.float32)
        self.aux_mask = np.zeros((capacity, AUX_DIM), np.float32)
        # constraint cost vector C(s,a) and its validity mask (task §6)
        self.costs = np.zeros((capacity, len(CONSTRAINT_NAMES)), np.float32)
        self.cost_mask = np.zeros((capacity, len(CONSTRAINT_NAMES)), np.float32)
        self.n = 0

    def _put(self, slot: int, obs: dict[str, np.ndarray]) -> None:
        self.coarse[slot] = _field_scaling(obs["field_coarse"]).astype(np.float16)
        self.medium[slot] = _field_scaling(obs["field_medium"]).astype(np.float16)
        self.scalars[slot] = np.asarray(obs["scalars"], np.float32)
        self.valid[slot] = np.asarray(obs["scalar_valid"], np.float32)

    def add(self, obs, action, reward, next_obs, done,
            aux_labels: np.ndarray | None = None,
            aux_mask: np.ndarray | None = None,
            costs: np.ndarray | None = None,
            cost_mask: np.ndarray | None = None) -> None:
        i = self.n
        if i + 1 >= self.cap or i >= len(self.actions):
            raise RuntimeError("ReplayBuffer capacity exceeded: increase "
                               "buffer_capacity above total env steps")
        self._put(i, obs)
        self._put(i + 1, next_obs)
        self.actions[i] = np.asarray(action, np.float32)
        self.rewards[i] = float(reward)
        self.dones[i] = float(bool(done))
        if aux_labels is not None:
            self.aux_labels[i] = np.asarray(aux_labels, np.float32)
        if aux_mask is not None:
            self.aux_mask[i] = np.asarray(aux_mask, np.float32)
        if costs is not None:
            self.costs[i] = np.asarray(costs, np.float32).reshape(
                -1)[:len(CONSTRAINT_NAMES)]
        if cost_mask is not None:
            self.cost_mask[i] = np.asarray(cost_mask, np.float32).reshape(
                -1)[:len(CONSTRAINT_NAMES)]
        self.n += 1

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict:
        m = min(self.n, len(self.actions))
        idx = rng.integers(0, m, size=min(batch_size, m))
        nxt = idx + 1

        def take(arr, ii, dtype=np.float32):
            return np.asarray(arr[ii], dtype)

        return {
            "coarse": take(self.coarse, idx),
            "medium": take(self.medium, idx),
            "scalars": take(self.scalars, idx),
            "valid": take(self.valid, idx),
            "actions": take(self.actions, idx),
            "rewards": take(self.rewards, idx).reshape(-1, 1),
            "dones": take(self.dones, idx).reshape(-1, 1),
            "coarse2": take(self.coarse, nxt),
            "medium2": take(self.medium, nxt),
            "scalars2": take(self.scalars, nxt),
            "valid2": take(self.valid, nxt),
            "aux_labels": take(self.aux_labels, idx),
            "aux_mask": take(self.aux_mask, idx),
            "costs": take(self.costs, idx),
            "cost_mask": take(self.cost_mask, idx),
        }

    def __len__(self) -> int:
        return self.n


# ---------------------------------------------------------------------------
# SAC agent
# ---------------------------------------------------------------------------
class SACAgent:
    """A genuinely trainable SAC agent.  Every ``update`` performs critic,
    actor, entropy-temperature and (optionally) masked-auxiliary gradient
    steps, then polyak-averages the target critics.
    """

    def __init__(self, config: SACConfig | None = None):
        if not _TORCH:
            raise RuntimeError(f"torch unavailable: {_TORCH_ERR}")
        self.cfg = config or SACConfig()
        c = self.cfg
        torch.manual_seed(c.seed)
        self.rng = np.random.default_rng(c.seed)
        if c.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available()
                                       else "cpu")
        else:
            self.device = torch.device(c.device)

        self.encoder = Encoder3D(n_channels=8, n_scalars=c.n_scalars,
                                 latent=c.latent_dim).to(self.device)
        self.actor = HierarchicalActor(c.latent_dim, c.action_dim).to(self.device)
        self.critic = TwinCritic(c.latent_dim, c.action_dim).to(self.device)
        self.critic_target = TwinCritic(c.latent_dim, c.action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.aux = AuxiliaryHeads(c.latent_dim).to(self.device)

        self.log_alpha = torch.tensor(math.log(c.alpha_init),
                                      dtype=torch.float32, device=self.device,
                                      requires_grad=True)
        self.target_entropy = (float(-c.action_dim) if c.target_entropy is None
                               else float(c.target_entropy))
        self.opt_critic = torch.optim.Adam(
            list(self.critic.parameters()) + list(self.encoder.parameters()),
            lr=c.lr)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=c.lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=c.lr)
        self.opt_aux = torch.optim.Adam(self.aux.parameters(), lr=c.aux_lr)
        self.norm = ObsNormalizer(c.n_scalars)
        # --- independent constraint critic (optional, task §6) -------------
        self.use_constraint = bool(c.use_constraint_critic)
        self.lagrangian = Lagrangian(c.constraint_config or ConstraintConfig())
        if self.use_constraint:
            self.constraint_critic = ConstraintCritic(
                c.latent_dim, c.action_dim, c.n_constraints).to(self.device)
            self.constraint_target = ConstraintCritic(
                c.latent_dim, c.action_dim, c.n_constraints).to(self.device)
            self.constraint_target.load_state_dict(
                self.constraint_critic.state_dict())
            # Constraint critic trains ONLY its own heads; the shared encoder's
            # gradient path stays with the reward critic (task §7).  The
            # constraint target encodes z2 through the main encoder detached.
            self.opt_constraint = torch.optim.Adam(
                list(self.constraint_critic.parameters()), lr=c.lr)
        else:
            self.constraint_critic = None
            self.constraint_target = None
            self.opt_constraint = None
        self.n_updates = 0
        self.last_losses: dict[str, float] = {}
        self.last_weight_delta: dict[str, float] = {}

    # -- helpers -----------------------------------------------------------
    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().detach()

    def _encode(self, coarse, medium, scalars, valid, *, detach=False):
        z = self.encoder(coarse, medium, scalars, valid)
        return z.detach() if detach else z

    @staticmethod
    def _rsample(mu: torch.Tensor, log_std: torch.Tensor):
        std = log_std.exp()
        eps = torch.randn_like(mu)
        pre = mu + std * eps
        a = torch.tanh(pre)
        # Gaussian log-prob with the tanh squashing correction
        logp = (-0.5 * ((pre - mu) / std) ** 2 - log_std
                - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - torch.log(1.0 - a.pow(2) + 1e-6).sum(-1)
        return a, logp.unsqueeze(-1)

    # -- acting ------------------------------------------------------------
    def act(self, obs: dict[str, np.ndarray], deterministic: bool = False,
            *, update_normalizer: bool = True
            ) -> tuple[np.ndarray, dict[str, Any]]:
        # Independent evaluation MUST pass False: observing eval states would
        # alter the Welford statistics used by training (AGENTS: no eval
        # contamination).  Training calls keep the default True.
        if update_normalizer:
            self.norm.observe(obs["scalars"], obs["scalar_valid"])
        coarse = torch.as_tensor(_field_scaling(obs["field_coarse"])[None],
                                 dtype=torch.float32, device=self.device)
        medium = torch.as_tensor(_field_scaling(obs["field_medium"])[None],
                                 dtype=torch.float32, device=self.device)
        sc = torch.as_tensor(self.norm.normalise(obs["scalars"],
                                                 obs["scalar_valid"])[None],
                             dtype=torch.float32, device=self.device)
        vm = torch.as_tensor(np.asarray(obs["scalar_valid"], np.float32)[None],
                             dtype=torch.float32, device=self.device)
        with torch.no_grad():
            z = self._encode(coarse, medium, sc, vm, detach=True)
            mu, log_std, _ = self.actor(z)
            if deterministic:
                a = torch.tanh(mu)
                logp = torch.zeros_like(a[:, :1])
            else:
                a, logp = self._rsample(mu, log_std)
        return (a[0].cpu().numpy().astype(np.float32),
                {"mu": mu[0].detach().cpu().numpy().tolist(),
                 "log_std": log_std[0].detach().cpu().numpy().tolist(),
                 "log_prob": float(logp[0, 0]),
                 "alpha": float(self.alpha.item())})

    # -- one full SAC update ----------------------------------------------
    def update(self, batch: dict[str, np.ndarray], *, train_aux: bool = True
               ) -> dict[str, Any]:
        c = self.cfg
        dev = self.device

        def T(x, dtype=torch.float32):
            return torch.as_tensor(np.asarray(x, np.float32), dtype=dtype,
                                   device=dev)

        co, me = T(batch["coarse"]), T(batch["medium"])
        sc, vm = T(batch["scalars"]), T(batch["valid"])
        co2, me2 = T(batch["coarse2"]), T(batch["medium2"])
        sc2, vm2 = T(batch["scalars2"]), T(batch["valid2"])
        a = T(batch["actions"])
        r, d = T(batch["rewards"]), T(batch["dones"])

        # ---- fingerprint BEFORE (proves real weight change) ----
        def fp(net):
            with torch.no_grad():
                return sum(float(p.sum().item()) for p in net.parameters())

        fp_critic_0, fp_actor_0 = fp(self.critic), fp(self.actor)

        # ---- critics ----
        z = self._encode(co, me, sc, vm)
        with torch.no_grad():
            z2 = self._encode(co2, me2, sc2, vm2, detach=True)
            mu2, ls2, _ = self.actor(z2)
            a2, logp2 = self._rsample(mu2, ls2)
            q1t, q2t = self.critic_target(z2, a2)
            y = r + (1.0 - d) * c.gamma * (
                torch.min(q1t, q2t) - self.alpha * logp2)
        q1, q2 = self.critic(z, a)
        critic_loss = TF.mse_loss(q1, y) + TF.mse_loss(q2, y)
        self.opt_critic.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.critic.parameters()) + list(self.encoder.parameters()),
            c.grad_clip)
        self.opt_critic.step()

        # ---- independent constraint critic (task §6) ---------------------
        # Target is a PLAIN discounted cost sum: NO entropy, NO reward term.
        # Costs are the conservative state costs (hard violations + 100 V
        # transient risk class), with a validity mask; unmeasured components
        # are excluded from the loss rather than read as a real zero.
        constraint_loss = None
        j_cost_hat = None
        cost_valid_batch = None
        if self.use_constraint:
            cc = T(batch.get("costs", np.zeros((len(r), c.n_constraints),
                                               np.float32)))
            cm = T(batch.get("cost_mask", np.zeros((len(r), c.n_constraints),
                                                   np.float32)))
            with torch.no_grad():
                qc_t = self.constraint_target(z2, a2)     # (B, K), no entropy
                cfg_c = c.constraint_config or ConstraintConfig()
                yc = cc + (1.0 - d) * float(cfg_c.gamma_C) * qc_t
            qc = self.constraint_critic(z.detach(), a)
            diff = (qc - yc) ** 2 * cm
            denom = cm.sum().clamp(min=1.0)
            constraint_loss = diff.sum() / denom
            self.opt_constraint.zero_grad(set_to_none=True)
            constraint_loss.backward()
            nn.utils.clip_grad_norm_(self.constraint_critic.parameters(),
                                     c.grad_clip)
            self.opt_constraint.step()
            cost_valid_batch = cm.mean(dim=0).cpu().numpy()
            # independent constraint target polyak
            cfg_c = c.constraint_config or ConstraintConfig()
            with torch.no_grad():
                for p, tp in zip(self.constraint_critic.parameters(),
                                 self.constraint_target.parameters()):
                    tp.data.mul_(1.0 - cfg_c.tau_C).add_(cfg_c.tau_C * p.data)

        # ---- actor (encoder detached to avoid representation conflict) ----
        z_actor = self._encode(co, me, sc, vm, detach=True)
        mu, ls, _ = self.actor(z_actor)
        a_pi, logp_pi = self._rsample(mu, ls)
        q1_pi, q2_pi = self.critic(z_actor, a_pi)
        actor_loss = (self.alpha * logp_pi - torch.min(q1_pi, q2_pi)).mean()
        if self.use_constraint:
            # L_pi = E[alpha log pi - min Q_R + sum_i lambda_i Q_C_i]
            qc_pi = self.constraint_critic(z_actor, a_pi)
            # on-policy cost estimate J_C_hat = mean Q_C(s, a~pi) over the
            # CURRENT policy (NOT the non-stationary replay sample mean).
            j_cost_hat = qc_pi.detach().mean(dim=0).cpu().numpy()
            lam_t = torch.as_tensor(self.lagrangian.lam, dtype=torch.float32,
                                    device=dev)
            if c.mask_untrained_evaporation:
                idx = CONSTRAINT_NAMES.index("evaporation")
                if cost_valid_batch[idx] == 0:
                    lam_t[idx] = 0.0
            actor_loss = actor_loss + (qc_pi * lam_t).sum(dim=1).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        for p in self.critic.parameters():
            p.requires_grad_(False)
        if self.use_constraint:
            for p in self.constraint_critic.parameters():
                p.requires_grad_(False)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), c.grad_clip)
        self.opt_actor.step()
        for p in self.critic.parameters():
            p.requires_grad_(True)
        if self.use_constraint:
            for p in self.constraint_critic.parameters():
                p.requires_grad_(True)
            # dual ascent/descent AFTER the policy gradient (uses the NEW pi)
            if j_cost_hat is not None:
                self.lagrangian.update(j_cost_hat, valid=cost_valid_batch)

        # ---- entropy temperature ----
        alpha_loss = -(self.log_alpha *
                       (logp_pi.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.opt_alpha.step()

        # ---- masked auxiliary heads (REAL labels only) ----
        aux_total = torch.zeros((), device=dev)
        aux_trained: list[str] = []
        if train_aux:
            preds = self.aux(self._encode(co, me, sc, vm, detach=True))
            labels = T(batch["aux_labels"])
            masks = T(batch["aux_mask"])
            for name, pred in preds.items():
                lo, hi = AUX_SLICES[name]
                lab, m = labels[:, lo:hi], masks[:, lo:hi]
                if float(m.sum().item()) == 0.0:
                    continue
                loss = ((pred - lab) ** 2 * m).sum() / m.sum()
                aux_total = aux_total + loss
                aux_trained.append(name)
            if aux_trained:
                self.opt_aux.zero_grad(set_to_none=True)
                (c.aux_weight * aux_total).backward()
                nn.utils.clip_grad_norm_(self.aux.parameters(), c.grad_clip)
                self.opt_aux.step()

        # ---- target polyak ----
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(),
                             self.critic_target.parameters()):
                tp.data.mul_(1.0 - c.tau).add_(c.tau * p.data)

        self.n_updates += 1
        vals = {
            "critic_loss": float(critic_loss.detach().item()),
            "actor_loss": float(actor_loss.detach().item()),
            "alpha_loss": float(alpha_loss.detach().item()),
            "alpha": float(self.alpha.item()),
            "aux_loss": float(aux_total.detach().item()) if aux_trained else 0.0,
            "aux_trained": aux_trained,
            "logp_mean": float(logp_pi.detach().mean().item()),
            "q_mean": float(q1.detach().mean().item()),
        }
        if self.use_constraint:
            vals["constraint_loss"] = float(constraint_loss.detach().item())
            for i, name in enumerate(CONSTRAINT_NAMES):
                vals[f"lambda_{name}"] = float(self.lagrangian.lam[i])
                if j_cost_hat is not None:
                    vals[f"j_cost_{name}"] = float(j_cost_hat[i])
        self.last_losses = {k: v for k, v in vals.items()
                            if isinstance(v, (int, float))}
        fp_critic_1, fp_actor_1 = fp(self.critic), fp(self.actor)
        self.last_weight_delta = {
            "critic_param_sum_delta": fp_critic_1 - fp_critic_0,
            "actor_param_sum_delta": fp_actor_1 - fp_actor_0,
        }
        vals["weight_delta"] = dict(self.last_weight_delta)
        finite_keys = ("critic_loss", "actor_loss", "alpha_loss",
                       "aux_loss", "alpha", "logp_mean", "q_mean")
        if self.use_constraint:
            finite_keys += ("constraint_loss", "lambda_hard", "lambda_thermal")
        finite = all(np.isfinite(v) for k, v in vals.items()
                     if k in finite_keys)
        vals["finite"] = bool(finite)
        return vals

    # -- checkpoints -------------------------------------------------------
    def save(self, path: str | Path, *, extra: dict | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "encoder": self.encoder.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "aux": self.aux.state_dict(),
            "constraint_critic": (self.constraint_critic.state_dict()
                                  if self.use_constraint else None),
            "constraint_target": (self.constraint_target.state_dict()
                                  if self.use_constraint else None),
            "opt_constraint": (self.opt_constraint.state_dict()
                               if self.use_constraint else None),
            "lagrangian": self.lagrangian.state_dict(),
            "use_constraint": self.use_constraint,
            "log_alpha": self.log_alpha.detach().cpu(),
            "opt_critic": self.opt_critic.state_dict(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_alpha": self.opt_alpha.state_dict(),
            "opt_aux": self.opt_aux.state_dict(),
            "norm": self.norm.state_dict(),
            "n_updates": self.n_updates,
            "config": vars(self.cfg),
            "device": str(self.device),
            "extra": extra or {},
        }, p)
        return p

    def load(self, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        if not p.exists():
            return {"status": "MISSING", "path": str(p)}
        ck = torch.load(p, map_location=self.device, weights_only=False)
        self.encoder.load_state_dict(ck["encoder"])
        self.actor.load_state_dict(ck["actor"])
        self.critic.load_state_dict(ck["critic"])
        self.critic_target.load_state_dict(ck["critic_target"])
        self.aux.load_state_dict(ck["aux"])
        if self.use_constraint and ck.get("constraint_critic") is not None:
            self.constraint_critic.load_state_dict(ck["constraint_critic"])
            self.constraint_target.load_state_dict(ck["constraint_target"])
            if ck.get("opt_constraint"):
                try:
                    self.opt_constraint.load_state_dict(ck["opt_constraint"])
                except Exception:  # noqa: BLE001
                    pass
        if ck.get("lagrangian"):
            self.lagrangian.load_state_dict(ck["lagrangian"])
        with torch.no_grad():
            self.log_alpha.copy_(ck["log_alpha"].to(self.device))
        for key, opt in (("opt_critic", self.opt_critic),
                         ("opt_actor", self.opt_actor),
                         ("opt_alpha", self.opt_alpha),
                         ("opt_aux", self.opt_aux)):
            if key in ck:
                try:
                    opt.load_state_dict(ck[key])
                except Exception:  # noqa: BLE001 -- optimizer state is optional
                    pass
        self.norm.load_state_dict(ck["norm"])
        self.n_updates = int(ck.get("n_updates", 0))
        return {"status": "LOADED", "path": str(p),
                "n_updates": self.n_updates,
                "extra": ck.get("extra", {})}


def agent_status() -> dict[str, Any]:
    return {"torch_available": _TORCH,
            "torch_version": torch.__version__ if _TORCH else None,
            "cuda_available": bool(torch.cuda.is_available()) if _TORCH else False,
            "device_name": (torch.cuda.get_device_name(0)
                            if _TORCH and torch.cuda.is_available() else None),
            "n_scalars": N_SCALARS, "action_dim": ACTION_DIM,
            "aux_dim": AUX_DIM,
            "coarse_shape": list(COARSE_SHAPE),
            "medium_shape": list(MEDIUM_SHAPE)}
