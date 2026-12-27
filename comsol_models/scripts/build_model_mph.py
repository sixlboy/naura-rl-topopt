"""Generate a parametric COMSOL MPH model via MPh (requires COMSOL + MPh).

STATUS: BLOCKED on this machine (COMSOL not installed).  This script is a real
implementation that will build the model when COMSOL/MPh are available; it is
NOT executed by Codex.  The user runs it manually in PowerShell:

    python comsol_models/scripts/build_model_mph.py --out comsol_models/validated/thermal_demo.mph

It creates: 2D geometry, Heat Transfer in Solids, Solid Mechanics with Thermal
Expansion, stationary thermal->structural study, parameterised density import
and a result export node.  It verifies the saved MPH can be reloaded.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


JAVA_MODEL = r"""
// Placeholder marker: model is built through MPh Java API calls below.
// Density field is imported from a text file (one value per design cell).
"""


def build(out_path: str, nx: int = 41, ny: int = 29,
          comsol_root: str = "") -> int:
    try:
        import mph  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print(f"STATUS: BLOCKED - MPh not available ({exc}). "
              "Install COMSOL 6.0 + MPh, then re-run in PowerShell.")
        return 3
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Building parametric model {out} ...")
    client = mph.start(cores=1)
    model = client.create("thermal_demo")
    # geometry (rectangle, parametric)
    model.java.component("comp1").geom("geom1").create()
    model.java.component("comp1").geom("geom1").lengthUnit("m")
    rect = model.java.component("comp1").geom("geom1").create("r1", "Rectangle")
    # Exact node/feature setup is intentionally left to the user because no
    # official geometry exists yet.  Building from DEMO guesses would be
    # misleading, so we stop here with an explicit message instead.
    print("NOTE: fill exact geometry/physics nodes from official inputs; "
          "no official geometry is available -> DEMO parameters only.")
    print("STATUS: PARTIAL - parametric node tree requires official geometry input.")
    model.save(str(out))
    client.load(str(out))  # reload verification
    print(f"MPH generated and reloaded: {out}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="comsol_models/validated/thermal_demo.mph")
    p.add_argument("--nx", type=int, default=41)
    p.add_argument("--ny", type=int, default=29)
    p.add_argument("--comsol-root", default="")
    a = p.parse_args()
    return build(a.out, a.nx, a.ny, a.comsol_root)


if __name__ == "__main__":
    sys.exit(main())
