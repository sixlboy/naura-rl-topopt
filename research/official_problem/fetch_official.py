"""Fetch the official CICIEC problem page and its embedded images.

This script only performs ordinary HTTPS GET requests with a normal browser
User-Agent.  It does not bypass any authentication, paywall or robots rule.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import ssl
import sys
import urllib.parse
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research" / "official_problem"

PAGE_URL = "https://univ.ciciec.com/nd.jsp?id=1010"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "close",
}


def _ctx() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def fetch(url: str, referer: str | None = None) -> tuple[bytes, dict]:
    headers = dict(HEADERS)
    if referer:
        headers["Referer"] = referer
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=90, context=_ctx()) as resp:
        raw = resp.read()
        info = {
            "status": resp.status,
            "content_type": resp.headers.get("Content-Type"),
            "content_encoding": resp.headers.get("Content-Encoding"),
            "content_length": resp.headers.get("Content-Length"),
            "raw_bytes": len(raw),
        }
        enc = (resp.headers.get("Content-Encoding") or "").lower()
        if enc == "gzip":
            raw = gzip.decompress(raw)
        elif enc == "deflate":
            try:
                raw = zlib.decompress(raw)
            except zlib.error:
                raw = zlib.decompress(raw, -zlib.MAX_WBITS)
        info["decoded_bytes"] = len(raw)
    return raw, info


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "original").mkdir(exist_ok=True)
    (OUT / "raw").mkdir(exist_ok=True)

    html_bytes, info = fetch(PAGE_URL)
    html_path = OUT / "raw" / "nd_1010.html"
    html_path.write_bytes(html_bytes)
    html = html_bytes.decode("utf-8", errors="replace")

    # ---------------------------------------------------------------- images
    # faiusr CDN uses both <img src> and lazy-load attributes.
    urls: list[str] = []
    for m in re.finditer(r'(?:src|data-original|data-src|_src)\s*=\s*["\']([^"\']+)["\']', html):
        u = m.group(1)
        if "faiusr.com" in u or "/2/ABUI" in u:
            urls.append(u)
    # plain-text URLs inside embedded JSON / style blocks
    for m in re.finditer(r'https?://[\w.\-]*faiusr\.com/[^\s"\'<>)]+', html):
        urls.append(m.group(0))

    norm: list[str] = []
    seen: set[str] = set()
    for u in urls:
        u = urllib.parse.urljoin(PAGE_URL, u)
        if u not in seen:
            seen.add(u)
            norm.append(u)

    # ------------------------------------------------------------ attachments
    attachments: list[dict] = []
    for m in re.finditer(r'href\s*=\s*["\']([^"\']+)["\'][^>]*>(.*?)</a>', html, re.S):
        href, text = m.group(1), re.sub(r"<[^>]+>", "", m.group(2)).strip()
        full = urllib.parse.urljoin(PAGE_URL, href)
        if re.search(r"\.(pdf|docx?|xlsx?|zip|rar|7z|step|stp|igs|iges)(\?|$)", full, re.I):
            attachments.append({"url": full, "text": text})

    manifest = {
        "page_url": PAGE_URL,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "page_http": info,
        "page_file": str(html_path.relative_to(ROOT)).replace("\\", "/"),
        "page_sha256": hashlib.sha256(html_bytes).hexdigest(),
        "image_urls": norm,
        "attachments": attachments,
        "downloads": [],
    }

    for i, url in enumerate(norm, start=1):
        ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}:
            ext = ".bin"
        name = f"cdn_{i:03d}{ext}"
        try:
            blob, binfo = fetch(url, referer=PAGE_URL)
        except Exception as exc:  # noqa: BLE001 - report, never fake
            manifest["downloads"].append({"url": url, "file": None, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[FAIL] {url} -> {type(exc).__name__}: {exc}")
            continue
        path = OUT / "original" / name
        path.write_bytes(blob)
        rec = {
            "url": url,
            "file": str(path.relative_to(ROOT)).replace("\\", "/"),
            "bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "http": binfo,
        }
        # real image format from magic bytes
        try:
            from PIL import Image

            with Image.open(io.BytesIO(blob)) as im:
                rec["format"] = im.format
                rec["width"], rec["height"] = im.size
                rec["mode"] = im.mode
                rec["n_frames"] = getattr(im, "n_frames", 1)
        except Exception as exc:  # noqa: BLE001
            rec["format"] = "UNDECODABLE"
            rec["format_error"] = f"{type(exc).__name__}: {exc}"
        manifest["downloads"].append(rec)
        print(f"[OK] {name:16s} {len(blob):>8d} B  {rec.get('width')}x{rec.get('height')}  {rec.get('format')}")

    (OUT / "raw" / "page_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # also dump the readable text of the page for the transcription step
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</p>|</div>|</tr>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    (OUT / "raw" / "nd_1010_text.txt").write_text(text.strip(), encoding="utf-8")

    print(f"\nimages found: {len(norm)}   attachments: {len(attachments)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
