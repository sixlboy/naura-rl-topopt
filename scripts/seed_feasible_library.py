"""Seed the v4 feasible-structure library with the real v3 S1 geometry.

No physics numbers are invented here: only the actual boolean geometry and
its provenance are written.  Physics channels are filled by the verification
and response-surface scripts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official3d.feasible_library import (  # noqa: E402
    FeasibleLibrary, seed_s1,
)


def main() -> None:
    rec = seed_s1(ROOT / "data" / "feasible_library")
    lib = FeasibleLibrary(ROOT / "data" / "feasible_library")
    payload = {
        "schema": "official_rl.feasible_library_seed/1",
        "s1": rec.to_json(),
        "index": lib.summary(),
    }
    out = ROOT / "reports" / "feasible_library_seed.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"candidate={rec.candidate_id} hash={rec.geometry_hash} "
          f"cells={rec.n_cells} exact={rec.exact_volume}")
    print(f"mask={ROOT / 'data' / 'feasible_library' / rec.mask_path}")
    print(f"report={out}")


if __name__ == "__main__":
    main()
