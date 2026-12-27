"""Probe the resolution-aware v6 radiation action on S1.

The v6 audit found that a 1-design-cell fin is ERASED by the k=2 majority
coarsening, so a "surface gain" move could leave the solved structure -- and
therefore R and band1 -- bit-identical to the parent.  This probe checks the
replacement (whole-q^3-block moves) on the real start structure:

* accept rate and rejection reasons,
* whether the COARSE occupancy really changes (the PDE sees only that),
* how many design cells and how much exposed area move.

Nothing here claims a radiation gain; the numbers are geometric.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naura_topopt.official_rl import radiation_actions as RDA  # noqa: E402
from naura_topopt.official_rl.actions import HierarchicalActionSpace  # noqa: E402
from naura_topopt.official3d.feasible_library import FeasibleLibrary  # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="s1_series_box")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--solve-k", type=int, default=2)
    ap.add_argument("--out", default="reports/v6_block_action_probe.json")
    a = ap.parse_args()

    spec = official_problem_spec()
    lib = FeasibleLibrary(ROOT / "data" / "feasible_library")
    g0 = lib.load_grid(a.start)
    rng = np.random.default_rng(a.seed)
    sp = HierarchicalActionSpace(spec, design_grid=g0, seed=a.seed,
                                 action_mode="radiation_sensitive")
    cm0 = RDA._block_solid(np.asarray(g0.mask, bool), a.solve_k)
    rows, reasons = [], Counter()
    t0 = time.perf_counter()
    for i in range(a.n):
        act = sp.sample()
        act[0] = -0.9 + 1.8 * (i % 3) / 2.0        # cycle fin/open/reroute
        act[3] = -0.2 + 0.9 * ((i % 5) / 4.0)
        ng, rec = sp.act(g0, act, step=i)
        if ng is None:
            reasons[str(rec.rejection_reason or rec.status)] += 1
            continue
        reasons["OK"] += 1
        p = rec.action_params or {}
        cm1 = RDA._block_solid(np.asarray(ng.mask, bool), a.solve_k)
        rows.append({
            "style": p.get("style"),
            "n_blocks": p.get("n_blocks"),
            "n_attempts": p.get("n_attempts"),
            "cells_moved": rec.cells_moved,
            "d_exposed_area_mm2": p.get("d_exposed_area_mm2"),
            "coarse_cells_before": int(cm0.sum()),
            "coarse_cells_after": int(cm1.sum()),
            "coarse_changed": bool(int((cm0 ^ cm1).sum())),
            "coarse_delta": int((cm1.astype(int) - cm0.astype(int)).sum()),
            "hash": rec.hash_after,
        })
    dt = time.perf_counter() - t0
    ok = [r for r in rows if r["coarse_changed"]]
    payload = {
        "start": a.start,
        "solve_k": a.solve_k,
        "n_proposed": a.n,
        "n_accepted": len(rows),
        "accept_rate": round(len(rows) / max(a.n, 1), 3),
        "n_coarse_changed": len(ok),
        "coarse_changed_rate": round(len(ok) / max(len(rows), 1), 3),
        "reasons": dict(reasons),
        "unique_hashes": len({r["hash"] for r in rows}),
        "seconds_total": round(dt, 1),
        "seconds_per_proposal": round(dt / max(a.n, 1), 2),
        "cells_moved_median": (float(np.median([r["cells_moved"] for r in rows]))
                               if rows else None),
        "d_area_median_mm2": (float(np.median([r["d_exposed_area_mm2"]
                                               for r in rows]))
                              if rows else None),
        "rows": rows,
    }
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"},
                     indent=1, ensure_ascii=False))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
