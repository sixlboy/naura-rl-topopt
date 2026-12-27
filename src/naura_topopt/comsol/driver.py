"""COMSOL driver — detects installation/MPh/licence, refuses to fabricate data.

COMSOL is NOT installed on this machine.  This module implements the real
detection and a *working* evaluate() path when COMSOL+MPh are available, and
otherwise reports BLOCKED with a precise reason.  No result is ever invented.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import BLOCKED, DATA_VALIDITY_COMSOL, DEMO
from .backend import SimulationResult, design_fingerprint

DEFAULT_ROOTS = [
    r"E:\Apps\comsol",           # detected on this machine (COMSOL60/Multiphysics)
    r"C:\Program Files\COMSOL",
    r"C:\Program Files (x86)\COMSOL",
    r"D:\Program Files\COMSOL",
]


def detect_comsol(configured_root: str = "") -> dict[str, Any]:
    info: dict[str, Any] = {
        "installed": False, "root": "", "version": "",
        "comsol_exe": "", "java": "", "mph": False, "jpype": False,
        "licence_checked": False, "reason": "",
    }
    roots = ([configured_root] if configured_root else []) + DEFAULT_ROOTS
    for r in roots:
        if r and Path(r).is_dir():
            exe_candidates = list(Path(r).rglob("comsol.exe"))
            if exe_candidates:
                exe = exe_candidates[0]
                # real install root = Multiphysics dir containing comsol.exe's bin/../..
                mp = exe.parent.parent.parent  # .../Multiphysics/bin/win64 -> Multiphysics
                mp = mp if mp.name.lower() == "multiphysics" else exe.parent.parent
                version = mp.parent.name
                info.update(installed=True, root=str(mp),
                            version=version, comsol_exe=str(exe))
                break
    if not info["installed"]:
        info["reason"] = ("No COMSOL installation found under "
                          + ", ".join(roots) + f". [{BLOCKED}]")
    info["java"] = shutil.which("java") or ""
    info["cpu_threads"] = os.cpu_count() or 0
    if info["installed"]:
        # COMSOL ships its own JRE; prefer it
        jres = list((Path(info["root"]) / "java").rglob("java.exe"))
        if jres:
            info["java"] = str(jres[0])
        lic = Path(info["root"]) / "license"
        info["license_files"] = [p.name for p in lic.glob("license.*")] if lic.exists() else []
        # Honest note: we do NOT judge licence legality; presence of a licence
        # file is not proof of an authorised licence.  User must confirm.
        info["licence_checked"] = bool(info["license_files"])
        if info["licence_checked"]:
            info["licence_note"] = ("licence files present; LEGAL VALIDITY UNVERIFIED. "
                                    "User must confirm an authorised COMSOL licence.")
        else:
            info["licence_note"] = "no licence file detected in install root."
        # search two levels above Multiphysics for patch dirs
        # (e.g. E:\Apps\comsol\COMSOL6.0(64bit)\_SolidSQUAD_)
        search_root = Path(info["root"]).parent.parent
        patches = list(search_root.rglob("_SolidSQUAD_"))
        if patches:
            info["warning"] = ("non-standard patch directory detected: "
                               + str(patches[0]) + "; licence legality must be "
                               "confirmed by user")
    try:
        import jpype  # noqa: F401
        info["jpype"] = True
    except Exception:
        pass
    try:
        import mph  # noqa: F401
        info["mph"] = True
    except Exception:
        pass
    return info


class ComsolBackend:
    def __init__(self, cfg: Any):
        self.cfg = cfg
        self.info = detect_comsol(getattr(cfg, "comsol_root", ""))
        self.unavailable_reason = self.info["reason"]
        self._client = None
        self._cache: dict[str, SimulationResult] = {}

    def available(self) -> bool:
        if not self.info["installed"]:
            self.unavailable_reason = self.info["reason"]
            return False
        if not self.info["comsol_exe"]:
            self.unavailable_reason = "comsol.exe not found under install root"
            return False
        if not self.info["mph"]:
            self.unavailable_reason = (
                "COMSOL installed but MPh Python package missing. "
                "Fix: python -m pip install MPh JPype1 (user action).")
            return False
        if not self.info["jpype"]:
            self.unavailable_reason = "JPype1 missing; install MPh dependencies"
            return False
        return True

    def evaluate(self, design: np.ndarray,
                 physical_case: dict[str, Any]) -> SimulationResult:
        """Run COMSOL via MPh.  Raises on failure; never fabricates a result."""
        if not self.available():
            return SimulationResult(
                solver_status="failed", source_backend="comsol",
                data_validity="invalid",
                notes=f"{BLOCKED}: {self.unavailable_reason}")
        fp = design_fingerprint(design)
        if self.cfg.cache_enabled and fp in self._cache:
            return self._cache[fp]
        t0 = time.perf_counter()
        try:
            import mph  # type: ignore
            if self._client is None:
                self._client = mph.start(cores=self.cfg.workers)
            model = self._client.load(str(physical_case["mph_path"]))
            # write density field to file consumed by the COMSOL model
            density_file = Path(physical_case.get("density_file", "density.txt"))
            np.savetxt(density_file, np.asarray(design).ravel())
            model.parameter("density_file", str(density_file))
            for k, v in physical_case.get("parameters", {}).items():
                model.parameter(k, str(v))
            model.solve()
            # export metrics through configured COMSOL result table
            table = model.evaluate(physical_case.get("metric_expr", "rmse"))
            res = SimulationResult(
                temperature_rmse=float(np.asarray(table).ravel()[0]),
                solver_status="ok", source_backend="comsol_mph",
                model_version=self.info["version"],
                data_validity=DATA_VALIDITY_COMSOL,
                elapsed_seconds=time.perf_counter() - t0,
                provenance="COMSOL / requires official verification",
                artifact_paths={"mph": str(physical_case["mph_path"]),
                                "density": str(density_file)},
            )
            if self.cfg.cache_enabled:
                self._cache[fp] = res
            return res
        except Exception as exc:  # noqa: BLE001
            return SimulationResult(
                solver_status="license_error" if "license" in str(exc).lower()
                else "failed",
                source_backend="comsol_mph",
                elapsed_seconds=time.perf_counter() - t0,
                data_validity="invalid",
                notes=f"COMSOL evaluate failed: {type(exc).__name__}: {exc}")
