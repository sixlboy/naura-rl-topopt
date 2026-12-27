"""Slice official problem images at native resolution.

No resampling of the content is performed: every crop keeps the original pixel
width (or a native-width horizontal column of a wide image).  Only the
contact sheet is downscaled, and it is explicitly marked as a locator only.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research" / "official_problem"
ORIG = OUT / "original"
CROPS = OUT / "crops"
INDEX = OUT / "index"

SEG_H = 1100          # target segment height
OVERLAP = 120         # overlap between adjacent segments


def _grid(total: int, seg: int, overlap: int) -> list[tuple[int, int]]:
    """Return [(top, bottom)] covering ``total`` with the requested overlap."""
    if total <= seg:
        return [(0, total)]
    spans: list[tuple[int, int]] = []
    step = seg - overlap
    top = 0
    while True:
        bottom = min(top + seg, total)
        spans.append((top, bottom))
        if bottom >= total:
            break
        top += step
    return spans


def _save(im: Image.Image, path: Path, box: tuple[int, int, int, int]) -> None:
    im.crop(box).save(path, optimize=False)


def main() -> int:
    CROPS.mkdir(parents=True, exist_ok=True)
    INDEX.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    counter = 0

    jobs = [
        ("cdn_002.jpg", ["vertical"]),
        ("cdn_003.png", ["vertical", "horizontal"]),
        ("cdn_001.webp", ["whole"]),
        ("cdn_004.webp", ["whole"]),
    ]

    for fname, modes in jobs:
        src = ORIG / fname
        if not src.exists():
            continue
        with Image.open(src) as im:
            im = im.convert("RGB")
            W, H = im.size
            if "whole" in modes:
                counter += 1
                box = (0, 0, W, H)
                p = CROPS / f"part_{counter:03d}.png"
                _save(im, p, box)
                records.append(
                    {
                        "part": p.name,
                        "source": fname,
                        "source_size": [W, H],
                        "box": list(box),
                        "kind": "whole",
                        "size": [W, H],
                    }
                )
                print(f"{p.name}  whole            {W}x{H}")
                continue

            if "vertical" in modes:
                for top, bottom in _grid(H, SEG_H, OVERLAP):
                    counter += 1
                    box = (0, top, W, bottom)
                    p = CROPS / f"part_{counter:03d}.png"
                    _save(im, p, box)
                    records.append(
                        {
                            "part": p.name,
                            "source": fname,
                            "source_size": [W, H],
                            "box": list(box),
                            "kind": "vertical_segment",
                            "size": [W, bottom - top],
                        }
                    )
                    print(f"{p.name}  y {top:>5d}-{bottom:<5d}  {W}x{bottom - top}")

            if "horizontal" in modes:
                # wide figure: native-width columns, with overlap
                col_w = 1300
                for left, right in _grid(W, col_w, 120):
                    counter += 1
                    box = (left, 0, right, H)
                    p = CROPS / f"part_{counter:03d}.png"
                    _save(im, p, box)
                    records.append(
                        {
                            "part": p.name,
                            "source": fname,
                            "source_size": [W, H],
                            "box": list(box),
                            "kind": "horizontal_column",
                            "size": [right - left, H],
                        }
                    )
                    print(f"{p.name}  x {left:>5d}-{right:<5d}  {right - left}x{H}")

    meta = {
        "segment_height": SEG_H,
        "overlap": OVERLAP,
        "note": (
            "All crops keep native resolution in the retained axis. "
            "No upscaling was applied; a 2x nearest-neighbour zoom copy is "
            "written separately under crops/zoom2x/ purely for human reading."
        ),
        "parts": records,
    }
    (OUT / "index" / "crop_index.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------ contact sheet
    # Locator only -- explicitly not for detail reading.
    files = sorted(CROPS.glob("part_*.png"))
    if files:
        thumb_w = 320
        thumbs = []
        for f in files:
            with Image.open(f) as im:
                r = thumb_w / im.width
                thumbs.append((f.name, im.convert("RGB").resize((thumb_w, max(1, int(im.height * r))))))
        pad = 8
        cols = 5
        rows = (len(thumbs) + cols - 1) // cols
        cell_h = max(t.height for _, t in thumbs)
        sheet = Image.new("RGB", (cols * (thumb_w + pad) + pad, rows * (cell_h + pad) + pad), "white")
        from PIL import ImageDraw

        dr = ImageDraw.Draw(sheet)
        for i, (name, t) in enumerate(thumbs):
            cx = pad + (i % cols) * (thumb_w + pad)
            cy = pad + (i // cols) * (cell_h + pad)
            sheet.paste(t, (cx, cy))
            dr.rectangle([cx - 1, cy - 1, cx + thumb_w, cy + t.height], outline="black")
            dr.text((cx + 3, cy + 3), name.replace("part_", "").replace(".png", ""), fill="red")
        sheet.save(INDEX / "contact_sheet.png")
        print(f"\ncontact_sheet.png  {sheet.width}x{sheet.height}  ({len(thumbs)} parts, thumb {thumb_w}px, LOCATOR ONLY)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
