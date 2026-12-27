"""Surrogate training loop with early stopping, AMP and metrics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..runtime import get_logger, write_json
from .dataset import SurrogateDataset, grouped_split
from .model import MLPEnsemble


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    err = p - y
    ss = np.sum((y - y.mean(axis=0)) ** 2)
    r2 = 1 - np.sum(err ** 2) / ss if ss > 0 else float("nan")
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(r2),
    }


def train_surrogate(cfg: RunConfig, dataset: SurrogateDataset,
                    outdir: str | Path, max_epochs: int | None = None) -> dict[str, Any]:
    logger = get_logger()
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("torch not installed; fix: pip install torch") from exc
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    sc = cfg.surrogate
    masks = grouped_split(dataset, sc.group_fraction)
    X, y = dataset.X.astype(np.float32), dataset.y.astype(np.float32)
    # normalise using stats from TRAIN split only (no leakage)
    xt = X[masks["train"]]; yt = y[masks["train"]]
    xmu, xsd = xt.mean(0), np.maximum(xt.std(0), 1e-8)
    ymu, ysd = yt.mean(0), np.maximum(yt.std(0), 1e-8)
    np.savez(out / "scaler.npz", xmu=xmu, xsd=xsd, ymu=ymu, ysd=ysd)

    model = MLPEnsemble(X.shape[1], y.shape[1], sc.hidden,
                        sc.n_ensemble, sc.device, sc.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=sc.lr,
                            weight_decay=sc.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs or sc.max_epochs)
    lossf = torch.nn.MSELoss()
    Xt = torch.as_tensor((X - xmu) / xsd, dtype=torch.float32, device=model.device)
    yt_ = torch.as_tensor((y - ymu) / ysd, dtype=torch.float32, device=model.device)
    tr_idx = torch.as_tensor(np.flatnonzero(masks["train"]), device=model.device)
    va_idx = np.flatnonzero(masks["val"])
    n_ep = max_epochs or sc.max_epochs
    best, patience, best_state = float("inf"), 0, None
    history: list[dict[str, Any]] = []
    for ep in range(n_ep):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=model.device)]
        for start in range(0, len(perm), sc.batch_size):
            idx = perm[start:start + sc.batch_size]
            opt.zero_grad()
            preds = torch.stack([m(Xt[idx]) for m in model.models]).mean(0)
            loss = lossf(preds, yt_[idx])
            loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = np.stack([m(Xt[va_idx]).cpu().numpy() for m in model.models]).mean(0)
        v_mae = float(np.mean(np.abs(pv * ysd + ymu - y[va_idx])))
        history.append({"epoch": ep, "val_mae": v_mae,
                        "lr": sched.get_last_lr()[0]})
        if v_mae < best - 1e-6:
            best, patience = v_mae, 0
            best_state = [m.state_dict().copy() for m in model.models]
        else:
            patience += 1
        if ep % 10 == 0:
            logger.info(f"  epoch {ep}/{n_ep} val_mae={v_mae:.4f} "
                        f"lr={sched.get_last_lr()[0]:.2e}")
        if patience >= sc.patience:
            logger.info("Early stopping triggered")
            break
    for m, sd in zip(model.models, best_state):
        m.load_state_dict(sd)
    model.save(str(out / "surrogate.pt"))
    preds, unc = model.predict((X - xmu) / xsd)
    preds = preds * ysd + ymu
    te = masks["test"]
    test_metrics = _metrics(y[te], preds[te])
    report = {
        "status": "trained", "provenance": DEMO,
        "n_train": int(masks["train"].sum()), "n_val": int(masks["val"].sum()),
        "n_test": int(te.sum()), "best_val_mae": best,
        "test_metrics": test_metrics,
        "test_uncertainty_mean": float(unc[te].mean()),
        "model": str(out / "surrogate.pt"),
    }
    write_json(out / "surrogate_report.json", report)
    write_json(out / "history.json", history)
    logger.info(f"[Surrogate] test MAE={test_metrics['mae']:.4f} "
                f"R2={test_metrics['r2']:.3f} -> {out / 'surrogate.pt'}")
    return report
