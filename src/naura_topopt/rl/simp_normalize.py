"""Simple, persistable observation normaliser (no torch dependency).

Statistics are updated ONLY when ``updatestatistics()`` is explicitly called,
so the trained agent's normalisation stays frozen at inference / evaluation
time.  Save/load makes the transforms reproducible across checkpoint resume.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class ObservationNormalizer:
    def __init__(self, n_features: int, clip: float = 5.0,
                 eps: float = 1e-4):
        self.n = int(n_features)
        self.clip = float(clip)
        self.eps = float(eps)
        self.count = 0
        self.mean = np.zeros(self.n, dtype=np.float64)
        self.m2 = np.zeros(self.n, dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).ravel()
        if x.size != self.n:
            return
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    @property
    def std(self) -> np.ndarray:
        if self.count < 2:
            return np.ones(self.n, dtype=np.float64)
        return np.sqrt(self.m2 / self.count + self.eps)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(x, dtype=np.float64).ravel()
                        - self.mean) / self.std, -self.clip, self.clip)

    def state_dict(self) -> dict:
        return {"count": self.count, "mean": self.mean.tolist(),
                "m2": self.m2.tolist(), "n": self.n,
                "clip": self.clip, "eps": self.eps}

    def save(self, path: str | Path) -> Path:
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.state_dict()), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ObservationNormalizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(d["n"], clip=d.get("clip", 5.0), eps=d.get("eps", 1e-4))
        obj.count = int(d["count"])
        obj.mean = np.asarray(d["mean"], dtype=np.float64)
        obj.m2 = np.asarray(d["m2"], dtype=np.float64)
        return obj
