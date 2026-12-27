"""Calibrate the bounded PBRS potential from REAL project telemetry (task §5).

This produces a FROZEN, version-hashed calibration JSON that every Model B/C
run must reference via ``pbrs_config`` in its YAML entry.  Bounds come from
percentiles of actually-measured L1 screen resistances / powers and 300 W
diagnostic uniformity -- NOT from an invented feasibility window.  The formal
reward stays None; this only bounds the auxiliary learning potential.

Usage:
    E:\\Apps\\Python312\\python.exe scripts\\calibrate_pbrs.py \
        --out configs/pbrs_calibration.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official_rl.pbrs import (  # noqa: E402
    calibrate_from_telemetry, save_calibration, PotentialConfig)

DEFAULT_TELEMETRY = [
    "runs/official_rl_train/sac_full_s0_20000_resume/telemetry.jsonl",
    "runs/official_rl_train/sac_full_s0_6000/telemetry.jsonl",
    "runs/official_rl_train/sac_full_s0_2000/telemetry.jsonl",
    "runs/official_rl_train/sac_full_s1_2000/telemetry.jsonl",
    "runs/official_rl_train/sac_full_s2_2000/telemetry.jsonl",
    "runs/official_rl_train/global_search_s0_2000/telemetry.jsonl",
    "runs/official_rl_train/random_s0_2000/telemetry.jsonl",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "configs" /
                                        "pbrs_calibration.json"))
    ap.add_argument("--gamma", type=float, default=0.99,
                    help="MUST equal the SAC gamma used by Model B/C")
    ap.add_argument("--telemetry", nargs="*", default=None)
    args = ap.parse_args()

    tele = args.telemetry or DEFAULT_TELEMETRY
    paths = [str(ROOT / t) if not Path(t).is_absolute() else t for t in tele]
    present = [p for p in paths if Path(p).exists()]
    if not present:
        print("ERROR: no real telemetry found; refusing to fabricate a "
              "calibration from defaults", file=sys.stderr)
        return 2

    cfg = calibrate_from_telemetry(present, gamma=args.gamma)
    out = Path(args.out)
    save_calibration(cfg, out)
    payload = {
        "schema": "official_rl.pbrs_calibration/1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_telemetry": [str(Path(p).relative_to(ROOT)) for p in present],
        "gamma": args.gamma,
        "method": ("5th/95th percentile of measured log10(R_SCREEN_ONLY) and "
                   "P_in=U^2/R; median measured 300 W diagnostic uniformity; "
                   "no fitted feasibility window; formal reward stays None"),
        "calibration": cfg.to_dict(),
    }
    side = out.with_suffix(".provenance.json")
    side.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\nWROTE {out} and {side}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
