"""COMSOL/Python/GPU diagnostics output."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..runtime import device_info
from .driver import detect_comsol


def run_doctor(configured_root: str = "") -> dict[str, Any]:
    comsol = detect_comsol(configured_root)
    # Required-module availability cannot be confirmed without an authorised
    # running COMSOL session; report as UNVERIFIED rather than guessing.
    comsol["required_modules_status"] = "UNVERIFIED"
    comsol["licence_legal_status"] = (
        "UNVERIFIED - non-standard patch directory detected"
        if comsol.get("warning") else "UNVERIFIED - user must confirm")
    usable = (comsol["installed"] and comsol.get("mph") and comsol.get("jpype")
              and bool(comsol.get("comsol_exe")))
    comsol["interface_status"] = "READY" if usable else "BLOCKED"
    return {
        "device": device_info("auto"),
        "comsol": comsol,
        "status_legend": (
            "interface_status=READY requires installation + authorised licence "
            "(user-confirmed) + MPh + JPype1. Licence legality is NEVER "
            "auto-verified or circumvented."),
    }
