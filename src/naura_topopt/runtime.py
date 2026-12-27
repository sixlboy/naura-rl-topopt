"""Runtime utilities: logging, progress, GPU/CPU info, ETA, run directories."""
from __future__ import annotations

import json
import logging
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

try:
    from rich.console import Console
    from rich.logging import RichHandler
    _RICH = True
except Exception:  # pragma: no cover
    Console = None  # type: ignore
    RichHandler = None  # type: ignore
    _RICH = False

_CONSOLE = Console(stderr=False) if _RICH else None


def get_logger(level: str = "INFO") -> logging.Logger:
    name = "naura_topopt"
    logger = logging.getLogger(name)
    if logger.handlers:
        logger.setLevel(level.upper())
        return logger
    logger.setLevel(level.upper())
    if _RICH:
        handler = RichHandler(console=_CONSOLE, show_time=True, show_path=False,
                              markup=False, rich_tracebacks=False)
        fmt = logging.Formatter("%(message)s")
    else:  # pragma: no cover
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def progress(iterable: Iterable, desc: str = "", total: int | None = None):
    """tqdm progress bar when available, else plain iterable."""
    try:
        from tqdm import tqdm
        return tqdm(iterable, desc=desc, total=total, file=sys.stdout,
                    dynamic_ncols=True, mininterval=0.2)
    except Exception:  # pragma: no cover
        return iterable


@dataclass
class ETATracker:
    total: int
    t0: float = field(default_factory=time.perf_counter)
    n: int = 0

    def tick(self) -> None:
        self.n += 1

    def snapshot(self) -> dict[str, float]:
        el = time.perf_counter() - self.t0
        rate = self.n / el if el > 0 else 0.0
        eta = (self.total - self.n) / rate if rate > 1e-9 else float("inf")
        return {"iteration": self.n, "total": self.total,
                "elapsed_s": round(el, 3), "eta_s": round(eta, 3)}


def device_info(requested: str = "auto") -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "requested": requested,
        "torch": None, "cuda_available": False, "device": "cpu",
    }
    try:
        import torch  # type: ignore
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if requested == "cuda" and not info["cuda_available"]:
            info["device"] = "cpu"
            info["warning"] = "CUDA requested but unavailable; fell back to CPU"
        elif requested == "cuda":
            info["device"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
        elif info["cuda_available"]:
            info["device"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            info["gpu_vram_gb"] = round(props.total_memory / 1024 ** 3, 2)
            info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
    except Exception as exc:
        info["torch"] = f"not installed ({type(exc).__name__})"
    # CPU usage (best-effort, no psutil dependency required).
    try:
        info["cpu_percent_avg_lifetime"] = _cpu_percent()
        info["cpu_percent_note"] = ("coarse lifetime average via os.times; "
                                    "use Task Manager/psutil for live usage")
    except Exception:  # pragma: no cover
        info["cpu_percent_avg_lifetime"] = None
    return info


def _cpu_percent() -> float | None:
    """Coarse *average* CPU utilisation across all cores since process start.

    Uses only the stdlib (os.times).  This is an indicative lifetime average,
    NOT an instantaneous reading; for exact live usage use Task Manager or
    install psutil.  Labeled as such in device_info.
    """
    t = os.times()
    cpu_seconds = t.user + t.system + t.children_user + t.children_system
    uptime = time.perf_counter()
    if uptime <= 0:
        return None
    return round(min(100.0, 100.0 * cpu_seconds / uptime), 1)


def new_run_dir(root: str | Path, prefix: str) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    d = root / f"{prefix}_{stamp}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8")
    return path
