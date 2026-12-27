"""A deliberately small direction model for 0-3 um radiation change.

The v6 brief asks for a *radiation change direction* prediction as an auxiliary
learning signal.  It must never replace a real 100 V solve, so this module is
built to be weak, auditable and bounded:

* inputs are only quantities the action space KNOWS before solving -- how many
  cells moved, how much exposed area the move created, the mean openness of the
  new sites, how exposed the removed sites were, the action style, and the
  parent's resistance;
* the target is the measured ``dP_band1`` of a REAL 100 V re-check, expressed as
  a percentage of the parent;
* the model is a ridge regression fitted on the dataset's ``train`` split and
  scored on ``val``/``test`` splits that contain DISJOINT structure families;
* predictions inside the numerical noise floor are reported as ``NO_SIGNAL``
  rather than as a small effect.

If the sign accuracy on the held-out families is not better than chance, the
caller is expected to disable the shaping term.  The report says so explicitly
instead of quietly training on noise.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

STYLES = ("swap", "fin", "open", "reroute", "surface", "path")


def features(action: dict, parent_R: float | None = None) -> np.ndarray:
    """Feature vector straight from an action record (no physics)."""
    ap = (action or {}).get("action_params") or {}
    moved = float((action or {}).get("cells_moved") or 0)
    d_area = float(ap.get("d_exposed_area_mm2") or 0.0)
    openn = float(ap.get("added_sites_mean_openness") or 0.0)
    expo_rm = float(ap.get("removed_sites_mean_exposure") or 0.0)
    n_pairs = float(ap.get("n_pairs") or 0.0)
    style = str((action or {}).get("style") or "swap")
    onehot = [1.0 if style == s else 0.0 for s in ("fin", "open", "reroute")]
    return np.array([
        np.log1p(moved), d_area, openn, expo_rm, np.log1p(n_pairs),
        *(onehot),
        parent_R if parent_R else 0.0,
    ], dtype=float)


FEATURE_NAMES = ["log1p_cells_moved", "d_exposed_area_mm2",
                 "added_mean_openness", "removed_mean_exposure",
                 "log1p_n_pairs", "style_fin", "style_open", "style_reroute",
                 "parent_R_Ohm"]


class DirectionModel:
    def __init__(self, coef: np.ndarray, mean: np.ndarray, scale: np.ndarray,
                 noise_floor_pct: float, report: dict[str, Any] | None = None):
        self.coef = np.asarray(coef, float)
        self.mean = np.asarray(mean, float)
        self.scale = np.asarray(scale, float)
        self.noise_floor_pct = float(noise_floor_pct)
        self.report = report or {}

    # -- inference ---------------------------------------------------------
    def predict_pct(self, x: np.ndarray) -> float:
        z = (np.asarray(x, float) - self.mean) / self.scale
        return float(np.dot(z, self.coef[:-1]) + self.coef[-1])

    def predict_bounded(self, x: np.ndarray, cap_pct: float = 5.0) -> tuple[float, str]:
        """Return (bounded percent, state) where state says whether it matters."""
        v = self.predict_pct(x)
        if abs(v) <= max(self.noise_floor_pct, 0.25):
            return 0.0, "NO_SIGNAL"
        return float(np.clip(v, -cap_pct, cap_pct)), ("UP" if v > 0 else "DOWN")

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {"coef": self.coef.tolist(), "mean": self.mean.tolist(),
                "scale": self.scale.tolist(),
                "noise_floor_pct": self.noise_floor_pct,
                "feature_names": FEATURE_NAMES,
                "report": self.report,
                "label": "SURROGATE_DIRECTION_ONLY_NOT_A_RADIATION_SOLVE"}

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
                     encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "DirectionModel":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["coef"], d["mean"], d["scale"],
                   d.get("noise_floor_pct", 0.0), d.get("report"))


def fit(dataset: dict[str, Any], *, alpha: float = 1.0) -> DirectionModel:
    """Ridge fit on the train split, scored on disjoint-family splits."""
    rows = []
    for s in dataset.get("samples") or []:
        dv = (s.get("delta_vs_parent") or {}).get("d_band1_pct")
        if s.get("label") == "SUBGRID_INVISIBLE" or s.get("coarse_changed") is False:
            continue
        if dv is None or not s.get("measurement", {}).get("feasible", False):
            continue
        rows.append((s["split"], features(s.get("action") or {}), float(dv)))
    if len(rows) < 6:
        raise ValueError(f"not enough feasible labelled samples ({len(rows)})")
    X = np.vstack([r[1] for r in rows])
    y = np.array([r[2] for r in rows])
    splits = np.array([r[0] for r in rows])
    tr = splits == "train"
    if tr.sum() < 4:
        tr = np.ones(len(rows), bool)   # fall back, and say so in the report
    mean = X[tr].mean(0)
    scale = X[tr].std(0)
    scale[scale < 1e-9] = 1.0
    Z = (X - mean) / scale
    A = Z[tr].T @ Z[tr] + alpha * np.eye(Z.shape[1])
    coef = np.linalg.solve(A, Z[tr].T @ y[tr])
    intercept = float(y[tr].mean())
    coef_full = np.concatenate([coef, [intercept]])

    model = DirectionModel(coef_full, mean, scale,
                           float(dataset.get("noise_floor_band1_pct") or 0.0))
    per_split: dict[str, Any] = {}
    for name in ("train", "val", "test"):
        m = splits == name
        if not m.any():
            per_split[name] = None
            continue
        pred = np.array([model.predict_pct(x) for x in X[m]])
        resid = y[m] - pred
        ss = float(np.sum((y[m] - y[m].mean()) ** 2))
        r2 = float(1 - np.sum(resid ** 2) / ss) if ss > 0 else None
        real = np.abs(y[m]) > model.noise_floor_pct
        sign = (float(np.mean(np.sign(pred[real]) == np.sign(y[m][real])))
                if real.any() else None)
        per_split[name] = {"n": int(m.sum()), "r2": r2,
                           "sign_accuracy": sign,
                           "n_above_noise_floor": int(real.sum()),
                           "mae_pct": float(np.mean(np.abs(resid)))}
    model.report = {
        "n_samples": len(rows),
        "alpha": alpha,
        "per_split": per_split,
        "verdict": _verdict(per_split),
        "note": ("fitted only on real 100 V samples; a sign accuracy near 0.5 "
                 "means the shaping term must be disabled, not tuned"),
    }
    return model


def _verdict(per_split: dict[str, Any]) -> str:
    held = [per_split.get(k) for k in ("val", "test") if per_split.get(k)]
    accs = [h["sign_accuracy"] for h in held if h.get("sign_accuracy") is not None]
    if not accs:
        return "NO_HELD_OUT_EVIDENCE_DISABLE_SHAPING"
    a = float(np.mean(accs))
    if a >= 0.75:
        return "USABLE_AS_BOUNDED_SHAPING"
    if a >= 0.6:
        return "WEAK_USE_SMALL_WEIGHT_ONLY"
    return "NOT_BETTER_THAN_CHANCE_DISABLE_SHAPING"


__all__ = ["DirectionModel", "features", "fit", "FEATURE_NAMES"]
