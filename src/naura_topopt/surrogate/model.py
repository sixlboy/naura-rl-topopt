"""PyTorch MLP ensemble surrogate (lazy import)."""
from __future__ import annotations

from typing import Sequence

import numpy as np


class MLPEnsemble:
    """Ensemble of MLPs; spread across members = prediction uncertainty."""

    def __init__(self, in_dim: int, out_dim: int, hidden: Sequence[int] = (128, 128),
                 n_members: int = 3, device: str = "auto", seed: int = 0):
        try:
            import torch
            import torch.nn as nn
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("torch not installed; fix: pip install torch") from exc
        self.torch = torch
        self.nn = nn
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") \
            if device == "auto" else device
        self.models: list = []
        for m in range(n_members):
            torch.manual_seed(seed + m)
            layers: list = []
            prev = in_dim
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.SiLU()]
                prev = h
            layers += [nn.Linear(prev, out_dim)]
            self.models.append(nn.Sequential(*layers).to(self.device))

    def parameters(self):
        for m in self.models:
            yield from m.parameters()

    def save(self, path: str) -> None:
        self.torch.save({"state": [m.state_dict() for m in self.models]}, path)

    def load(self, path: str) -> None:
        ck = self.torch.load(path, map_location=self.device, weights_only=True)
        for m, sd in zip(self.models, ck["state"]):
            m.load_state_dict(sd)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, uncertainty=std across ensemble members)."""
        torch = self.torch
        xb = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
        preds = []
        self.eval()
        with torch.no_grad():
            for m in self.models:
                preds.append(m(xb).cpu().numpy())
        p = np.asarray(preds)
        return p.mean(axis=0), p.std(axis=0)

    def train(self) -> None:
        for m in self.models:
            m.train()

    def eval(self) -> None:
        for m in self.models:
            m.eval()
