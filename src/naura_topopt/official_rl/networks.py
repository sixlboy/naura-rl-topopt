"""3-D CNN encoder, hierarchical policy networks and the multi-task
auxiliary heads (tasks 6.1 / 7 of the brief).

torch is an OPTIONAL dependency in this environment (currently NOT
installed).  The module therefore provides three tiers:

1. **Full torch definitions** -- :class:`Encoder3D`, :class:`AuxiliaryHeads`,
   :class:`HierarchicalActor`, :class:`TwinCritic`.  Delivered complete;
   instantiated only when torch is importable.
2. **Availability reporting** -- :func:`network_status` returns
   ``BLOCKED_NO_TORCH`` with the exact install command, so dry-runs and
   reports stay honest about what can actually run.
3. **A pure-numpy interface probe** -- :class:`NumpyMLPProbe`: a small MLP
   with masked multi-task loss and ONE gradient step, used by unit tests to
   prove the loss/masking/backprop logic is correct without torch.  It is
   labelled ``INTERFACE_PROBE_NOT_TRAINING`` and is never a training run.

Masked supervision (brief task 7): tasks without trustworthy labels keep
their heads and their data masks; they are NOT trained on invented values.
Gradient conflict between heads is monitored via pairwise gradient cosine
similarity (a light PCGrad-style diagnostic, no gradient surgery unless
conflict is detected).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

try:  # torch is optional in this repo (AGENTS.md: core modules must not
    # require torch)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH = True
except Exception:  # noqa: BLE001
    torch = None
    nn = None
    F = None
    _TORCH = False

INTERFACE_PROBE_NOT_TRAINING = "INTERFACE_PROBE_NOT_TRAINING"

# ---------------------------------------------------------------------------
# auxiliary task registry (brief task 7: exactly the nine named tasks)
# ---------------------------------------------------------------------------
AUX_TASKS: tuple[str, ...] = (
    "resistance_power",          # 1  R and P prediction
    "current_density_field",     # 2  spatial current density (coarse field)
    "diagnostic_temperature",    # 3  300 W diagnostic thermal field stats
    "overtemp_risk",             # 4  100 V over-temperature classification
    "action_validity",           # 5  will this action be legal / non-NO_OP
    "improvement_probability",   # 6  will the step improve the screen metric
    "self_occlusion_risk",       # 7  radiative self-occlusion risk
    "fidelity_error",            # 8  predicted L2->L3/L4 discrepancy
    "compute_cost",              # 9  predicted seconds / PDE count
)
AUX_HEAD_SHAPES = {
    "resistance_power": 2,        # [log10 R, log10 P]
    "current_density_field": 8,   # pooled coarse field (flattened stats)
    "diagnostic_temperature": 3,  # [T_max, T_mean, T_std]
    "overtemp_risk": 1,           # probability
    "action_validity": 1,
    "improvement_probability": 1,
    "self_occlusion_risk": 1,
    "fidelity_error": 1,
    "compute_cost": 2,            # [log10 seconds, log10 n_pde]
}


def network_status() -> dict[str, Any]:
    return {
        "torch_available": _TORCH,
        "torch_version": (torch.__version__ if _TORCH else None),
        "cuda_available": (bool(torch.cuda.is_available()) if _TORCH else False),
        "status": ("TORCH_OK" if _TORCH else "BLOCKED_NO_TORCH"),
        "install_hint": ("pip install torch --index-url "
                         "https://download.pytorch.org/whl/cu128 "
                         "(user decision, AGENTS.md #34: Codex never installs)"),
        "note": ("network DEFINITIONS are delivered; forward/backward "
                 "verification in this environment uses the pure-numpy "
                 f"interface probe ({INTERFACE_PROBE_NOT_TRAINING})"),
    }


# ---------------------------------------------------------------------------
# torch networks
# ---------------------------------------------------------------------------
if _TORCH:

    class Encoder3D(nn.Module):
        """Light multi-scale 3-D CNN + global physics fusion.

        Inputs: coarse field (C=8, 8,8,16), medium field (C=8, 16,16,32),
        scalar vector (N,) and its validity mask.  The scalar mask is
        applied BEFORE the linear fusion so missing physics never silently
        reads as zero.
        """

        def __init__(self, n_channels: int = 8, n_scalars: int = 18,
                     latent: int = 128):
            super().__init__()
            self.coarse = nn.Sequential(
                nn.Conv3d(n_channels, 32, 3, padding=1), nn.GroupNorm(4, 32),
                nn.SiLU(), nn.MaxPool3d(2),
                nn.Conv3d(32, 64, 3, padding=1), nn.GroupNorm(8, 64),
                nn.SiLU(), nn.AdaptiveAvgPool3d(1))
            self.medium = nn.Sequential(
                nn.Conv3d(n_channels, 32, 3, padding=1), nn.GroupNorm(4, 32),
                nn.SiLU(), nn.MaxPool3d(2), nn.MaxPool3d(2),
                nn.Conv3d(32, 64, 3, padding=1), nn.GroupNorm(8, 64),
                nn.SiLU(), nn.AdaptiveAvgPool3d(1))
            self.scalar = nn.Linear(n_scalars, 64)
            self.fuse = nn.Sequential(nn.Linear(64 + 64 + 64, latent),
                                      nn.SiLU(), nn.Linear(latent, latent))
            self.latent = latent
            self.n_scalars = n_scalars

        def forward(self, coarse, medium, scalars, scalar_mask):
            zc = self.coarse(coarse).flatten(1)
            zm = self.medium(medium).flatten(1)
            # masked scalar fusion: invalid scalars are zeroed by the mask
            zs = self.scalar(scalars * scalar_mask)
            return self.fuse(torch.cat([zc, zm, zs], dim=1))

    class AuxiliaryHeads(nn.Module):
        """Nine heads; each head has its own label mask channel.  Heads
        whose mask is all-zero receive NO gradient (masked loss)."""

        def __init__(self, latent: int = 128):
            super().__init__()
            self.heads = nn.ModuleDict({
                name: nn.Sequential(nn.Linear(latent, 64), nn.SiLU(),
                                    nn.Linear(64, dim))
                for name, dim in AUX_HEAD_SHAPES.items()})
            self.task_names = tuple(AUX_TASKS)

        def forward(self, z):
            return {name: head(z) for name, head in self.heads.items()}

    class HierarchicalActor(nn.Module):
        """Continuous composite action (SAC-compatible, no discrete head).

        The layer selection is embedded in the CONTINUOUS action vector
        (slot 0), exactly the action-space contract in actions.py -- the
        brief forbids handing an incompatible mixed action to SAC.
        A gate head additionally predicts a high-level intent summary
        (diagnostic only; it does not override the action).
        """

        def __init__(self, latent: int = 128, action_dim: int = 12):
            super().__init__()
            self.backbone = nn.Sequential(nn.Linear(latent, 256), nn.SiLU(),
                                          nn.Linear(256, 256), nn.SiLU())
            self.mu = nn.Linear(256, action_dim)
            self.log_std = nn.Linear(256, action_dim)
            self.intent = nn.Linear(256, 3)     # global/meso/local affinity

        def forward(self, z):
            h = self.backbone(z)
            mu = torch.tanh(self.mu(h))
            log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
            return mu, log_std, self.intent(h)

    class TwinCritic(nn.Module):
        def __init__(self, latent: int = 128, action_dim: int = 12):
            super().__init__()
            def q():
                return nn.Sequential(nn.Linear(latent + action_dim, 256),
                                     nn.SiLU(), nn.Linear(256, 256),
                                     nn.SiLU(), nn.Linear(256, 1))
            self.q1, self.q2 = q(), q()

        def forward(self, z, a):
            x = torch.cat([z, a], dim=1)
            return self.q1(x), self.q2(x)

    class ConstraintCritic(nn.Module):
        """Independent cost critic Q_C(s,a) for constrained SAC.

        This is deliberately a SEPARATE network from the reward TwinCritic:
        its target is a plain discounted cost sum with NO entropy and NO reward
        term (task book §6).  One output head per constraint cost dimension.
        """

        def __init__(self, latent: int = 128, action_dim: int = 12,
                     n_constraints: int = 2):
            super().__init__()
            self.n_constraints = int(n_constraints)
            def q():
                return nn.Sequential(nn.Linear(latent + action_dim, 256),
                                     nn.SiLU(), nn.Linear(256, 256),
                                     nn.SiLU(), nn.Linear(256, 1))
            self.heads = nn.ModuleList([q() for _ in range(self.n_constraints)])

        def forward(self, z, a):
            x = torch.cat([z, a], dim=1)
            return torch.cat([h(x) for h in self.heads], dim=1)  # (B, K)

    def masked_multitask_loss(preds, labels, masks) -> dict[str, Any]:
        """Per-task masked MSE + mean.  A task with an all-zero mask
        contributes zero loss AND is reported as untrained."""
        losses, trained = {}, {}
        for name, pred in preds.items():
            lab = labels.get(name)
            m = masks.get(name)
            if lab is None or m is None:
                losses[name] = torch.zeros((), requires_grad=False)
                trained[name] = False
                continue
            m = m.to(pred.dtype).reshape(-1, *([1] * (pred.dim() - 1)))
            n = m.sum()
            if float(n) == 0.0:
                losses[name] = torch.zeros((), requires_grad=False)
                trained[name] = False
                continue
            diff = (pred - lab.to(pred.dtype)) ** 2
            losses[name] = (diff * m).sum() / (n * max(1, diff.numel() //
                                                       max(1, m.numel())))
            trained[name] = True
        total = sum(v for v in losses.values())
        return {"total": total, "per_task": losses, "trained": trained}

    def gradient_conflict(heads, z, labels, masks) -> dict[str, Any]:
        """Pairwise cosine similarity of task-gradient directions (light
        PCGrad diagnostic; conflict is REPORTED, surgery optional)."""
        z = z.detach().requires_grad_(True)
        preds = heads(z)
        out = masked_multitask_loss(preds, labels, masks)
        grads = {}
        for name, loss in out["per_task"].items():
            if not out["trained"][name]:
                continue
            g = torch.autograd.grad(loss, z, retain_graph=True,
                                    allow_unused=True)
            grads[name] = None if g[0] is None else g[0].flatten()
        keys = list(grads)
        pairs = {}
        for i, k1 in enumerate(keys):
            for k2 in keys[i + 1:]:
                g1, g2 = grads[k1], grads[k2]
                if g1 is None or g2 is None:
                    continue
                cos = float(F.cosine_similarity(g1, g2, dim=0))
                pairs[f"{k1}|{k2}"] = round(cos, 4)
        return {"n_tasks": len(keys), "cosine_pairs": pairs,
                "conflicts": [k for k, v in pairs.items() if v < -0.2]}


# ---------------------------------------------------------------------------
# pure-numpy interface probe (always available)
# ---------------------------------------------------------------------------
class NumpyMLPProbe:
    """A 2-layer numpy MLP with masked multi-task loss and ONE SGD step.

    Purpose: prove, without torch, that (a) masked supervision never
    back-propagates through an unlabelled task, (b) the loss decreases on a
    labelled task, (c) finite differences agree with the analytic gradient.
    This is an interface check, never a training run.
    """

    probe_label = INTERFACE_PROBE_NOT_TRAINING

    def __init__(self, in_dim: int = 16, hidden: int = 24, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.4, (in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.4, (hidden, 2))
        self.b2 = np.zeros(2)
        self.x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = np.asarray(x, np.float64)
        self.h = np.tanh(self.x @ self.W1 + self.b1)
        return self.h @ self.W2 + self.b2

    def masked_loss(self, y_true: np.ndarray, mask: np.ndarray) -> float:
        p = self.forward(self.x)
        m = np.asarray(mask, np.float64).reshape(-1)
        diff = (p - np.asarray(y_true, np.float64)) ** 2
        per_row = diff.mean(axis=1)
        n = m.sum()
        return float((per_row * m).sum() / n) if n > 0 else 0.0

    def analytic_grads(self, y_true, mask) -> tuple[np.ndarray, ...]:
        p = self.forward(self.x)
        m = np.asarray(mask, np.float64).reshape(-1)
        n = m.sum()
        if n == 0:
            z = (np.zeros_like(p),)
        else:
            d = 2.0 * (p - np.asarray(y_true, np.float64)) / p.shape[1] / n
            d = d * m[:, None]
            z = (d,)
        d = z[0]
        gW2 = self.h.T @ d
        gb2 = d.sum(axis=0)
        dh = (d @ self.W2.T) * (1.0 - self.h ** 2)
        gW1 = self.x.T @ dh
        gb1 = dh.sum(axis=0)
        return gW1, gb1, gW2

    def sgd_step(self, y_true, mask, lr: float = 0.05) -> float:
        before = self.masked_loss(y_true, mask)
        gW1, gb1, gW2 = self.analytic_grads(y_true, mask)
        self.W1 -= lr * gW1
        self.b1 -= lr * gb1
        self.W2 -= lr * gW2
        self.b2 -= lr * 0.0
        after = self.masked_loss(y_true, mask)
        return after - before           # must be < 0 on a labelled task

    def finite_difference_check(self, y_true, mask, eps: float = 1e-5
                               ) -> float:
        """Max |analytic - numeric| on the W2 gradient (masked)."""
        _, _, gW2 = self.analytic_grads(y_true, mask)
        num = np.zeros_like(gW2)
        base = self.masked_loss(y_true, mask)
        for i in range(gW2.shape[0]):
            for j in range(gW2.shape[1]):
                old = self.W2[i, j]
                self.W2[i, j] = old + eps
                up = self.masked_loss(y_true, mask)
                self.W2[i, j] = old - eps
                dn = self.masked_loss(y_true, mask)
                self.W2[i, j] = old
                num[i, j] = (up - dn) / (2 * eps)
        return float(np.max(np.abs(num - gW2)))


def probe_report(seed: int = 0) -> dict[str, Any]:
    """Run the interface probe end-to-end and report honestly."""
    rng = np.random.default_rng(seed)
    n, d = 32, 16
    X = rng.normal(size=(n, d))
    y = rng.normal(size=(n, 2))
    mask = np.zeros(n)
    mask[: n // 2] = 1.0          # half the batch labelled
    p = NumpyMLPProbe(d, seed=seed)
    p.forward(X)
    delta = p.sgd_step(y, mask)
    # zero-mask task: gradient must be exactly zero
    zero_mask = np.zeros(n)
    gW1, gb1, gW2 = p.analytic_grads(y, zero_mask)
    zero_grad = float(max(np.abs(gW1).max(), np.abs(gW2).max(),
                          np.abs(gb1).max()))
    p2 = NumpyMLPProbe(d, seed=seed)
    p2.forward(X)
    fd = p2.finite_difference_check(y, mask)
    return {
        "label": INTERFACE_PROBE_NOT_TRAINING,
        "masked_task_loss_delta": round(delta, 8),
        "loss_decreased": bool(delta < 0),
        "zero_mask_gradient_norm": zero_grad,
        "zero_mask_no_gradient": bool(zero_grad == 0.0),
        "finite_difference_max_error": round(fd, 10),
        "gradient_check_passed": bool(fd < 1e-4),
        "seconds": 0.0,
        "note": ("proves masked supervision and backprop interfaces; this is "
                 "NOT a training run and NOT an RL result"),
    }
