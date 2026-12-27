"""Measure the blue dotted curve in figures 2/3 of the official problem image.

Purpose: decide, from pixels rather than impression, whether the curve inside
the cylinder is (a) a 2D sinusoid drawn along the axis or (b) a helix, and how
its period and amplitude compare with the 500 um / 200 um numbers printed in the
optional-task text.  No upscaling is used for the measurement itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "research" / "official_problem" / "original" / "cdn_002.jpg"
OUT = ROOT / "research" / "official_problem" / "index"

REGIONS = {
    "fig2": (760, 5330, 1580, 5630),
    "fig3": (760, 5640, 1580, 5960),
}


def blue_mask(arr: np.ndarray) -> np.ndarray:
    r = arr[:, :, 0].astype(int)
    g = arr[:, :, 1].astype(int)
    b = arr[:, :, 2].astype(int)
    return (b > 110) & (b - r > 45) & (b - g > 25)


def dark_mask(arr: np.ndarray) -> np.ndarray:
    return (arr[:, :, 0] < 110) & (arr[:, :, 1] < 110) & (arr[:, :, 2] < 110)


def analyse(name: str, box: tuple[int, int, int, int]) -> dict:
    with Image.open(SRC) as im:
        arr = np.asarray(im.convert("RGB").crop(box))

    bm = blue_mask(arr)
    dm = dark_mask(arr)
    h, w = bm.shape

    # curve: mean y of blue pixels per column
    ys = np.full(w, np.nan)
    for x in range(w):
        idx = np.flatnonzero(bm[:, x])
        if idx.size:
            ys[x] = idx.mean()

    valid = np.flatnonzero(~np.isnan(ys))
    if valid.size < 50:
        return {"region": name, "error": "curve not found"}

    x0, x1 = int(valid.min()), int(valid.max())
    seg = ys[x0 : x1 + 1]
    ok = ~np.isnan(seg)
    seg_i = np.interp(np.arange(seg.size), np.flatnonzero(ok), seg[ok])
    centre = float(np.median(seg_i))
    amp_px = float(np.percentile(seg_i, 95) - np.percentile(seg_i, 5)) / 2.0

    # zero crossings of the de-meaned curve -> half periods
    d = seg_i - centre
    sign = np.sign(d)
    crossings = np.flatnonzero(np.diff(sign) != 0)
    n_periods = crossings.size / 2.0 if crossings.size else 0.0

    # cylinder wall: longest dark horizontal run in a few columns
    return {
        "region": name,
        "box_in_source": list(box),
        "curve_x_span_px": [x0, x1],
        "curve_y_centre_px": round(centre, 1),
        "amplitude_px": round(amp_px, 1),
        "n_half_periods": int(crossings.size),
        "n_periods": round(n_periods, 2),
        "period_px": round((x1 - x0) / n_periods, 1) if n_periods else None,
        "amplitude_over_period": round(amp_px / ((x1 - x0) / n_periods), 3) if n_periods else None,
    }


def main() -> int:
    res = {k: analyse(k, v) for k, v in REGIONS.items()}

    # scale check against the printed geometry: 15 mm long, 5 mm diameter
    for k, r in res.items():
        if r.get("period_px") and r.get("curve_x_span_px"):
            span = r["curve_x_span_px"][1] - r["curve_x_span_px"][0]
            r["period_over_length"] = round(r["period_px"] / span, 3)
            r["implied_period_mm_if_length_15mm"] = round(r["period_over_length"] * 15.0, 2)
            r["official_amplitude_over_period"] = 200.0 / 500.0

    res["official_text_values"] = {
        "period_um": 500.0,
        "amplitude_um": 200.0,
        "note": "from optional task 2; the figure is a schematic, not to scale",
    }
    (OUT / "curve_measurement.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
