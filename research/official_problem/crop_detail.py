"""Extract native-resolution detail panels from the official problem figure.

Boxes are in native pixels of ``cdn_002.jpg`` (2266 x 18417).  Each panel is
written twice: at native size, and as a 2x nearest-neighbour copy.  The 2x copy
adds no information -- it only makes glyph edges readable on a normal screen.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ORIG = ROOT / "research" / "official_problem" / "original" / "cdn_002.jpg"
DET = ROOT / "research" / "official_problem" / "crops" / "detail"

PANELS = {
    "fig1_evaporation_curve": (330, 5020, 1620, 5900),
    "fig2_working_condition": (700, 5340, 1600, 5620),
    "fig3_perturbation": (700, 5650, 1600, 6060),
    "fig4_bounding_sphere": (400, 8230, 1960, 8880),
}


def main() -> int:
    DET.mkdir(parents=True, exist_ok=True)
    meta = {}
    with Image.open(ORIG) as im:
        im = im.convert("RGB")
        print(f"source {ORIG.name} {im.width}x{im.height}")
        for name, box in PANELS.items():
            p1 = DET / f"{name}.png"
            im.crop(box).save(p1)
            w, h = box[2] - box[0], box[3] - box[1]
            p2 = DET / f"{name}_x2.png"
            im.crop(box).resize((w * 2, h * 2), Image.LANCZOS).save(p2)
            meta[name] = {"box": list(box), "size": [w, h], "zoom2x": [w * 2, h * 2]}
            print(f"  {name:26s} box={box} -> {w}x{h}  (+2x)")
    (ROOT / "research" / "official_problem" / "index" / "detail_panels.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
