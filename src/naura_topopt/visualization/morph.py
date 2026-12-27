"""Shape interpolation and video assembly for ``p9v-morph``.

**What this module is not.**  It is not an optimisation history.  The frames it
produces are a *visual interpolation* between two static structures that were
built independently; no solver ever moved the design from A to B.  Every frame
is stamped ``DEMO MORPH / NOT TRUE OPTIMIZATION TRAJECTORY`` and the manifest
records the same thing in machine-readable form, so the label cannot be lost by
copying a PNG out of the folder.

**How the interpolation works.**  Occupancy blending (``t*A + (1-t)*B`` thresholded
at 0.5) makes isolated cells flash in and out as ``t`` crosses cell volumes.  The
signed distance field does not: two solids that overlap produce a continuous
family of level sets, so material appears and disappears as a *front* rather than
as noise.  The cost is that intermediate frames do not conserve volume -- the
manifest reports the cell count of every frame rather than pretending otherwise.

``distance_transform_edt`` is the only dependency beyond NumPy/SciPy that is
already used by the physics modules.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

#: morph schedule, see :func:`occupancy_sequence` for how these were chosen
_T_REMOVAL_END = 0.85
_T_ADD_START = 0.40

# ---------------------------------------------------------------------------
# lattice alignment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Lattice:
    """A voxel lattice in physical space: ``shape``, ``h`` and ``origin``."""

    shape: tuple[int, int, int]
    h: float
    origin: tuple[float, float, float]

    def as_dict(self) -> dict:
        return {"shape": list(self.shape), "h_m": self.h,
                "origin_m": list(self.origin)}


def union_lattice(grids) -> Lattice:
    """The smallest common lattice at the coarsest ``h`` of the inputs.

    Two grids only morph onto each other if every cell centre of the result can
    be answered from both inputs, so the union must cover both boxes and the
    spacing must be identical (0.5 mm vs 0.25 mm would silently resample the
    physics, which is worse than refusing).
    """
    hs = {g.h for g in grids}
    if len(hs) != 1:
        raise ValueError(f"cannot morph across lattices with different h: {sorted(hs)}")
    h = hs.pop()
    lo = np.min([np.asarray(g.origin, float) for g in grids], axis=0)
    hi = np.max([np.asarray(g.origin, float) + np.asarray(g.shape) * g.h
                 for g in grids], axis=0)
    shape = tuple(int(round(v)) for v in (hi - lo) / h)
    return Lattice(shape, h, tuple(float(v) for v in lo))


def resample(mask: np.ndarray, h: float, origin, lat: Lattice) -> np.ndarray:
    """Nearest-cell resample of ``mask`` onto ``lat`` (same ``h``, new box)."""
    src = np.asarray(mask, bool)
    out = np.zeros(lat.shape, bool)
    # integer offset in cells between the two origins
    off = np.round((np.asarray(origin, float) - np.asarray(lat.origin, float)) / h
                   ).astype(int)
    src_lo = np.zeros(3, int)
    src_hi = np.asarray(src.shape)
    dst_lo = np.maximum(off, 0)
    dst_hi = np.minimum(off + src_hi, np.asarray(lat.shape))
    if np.any(dst_hi <= dst_lo):
        return out
    sl_dst = tuple(slice(int(a), int(b)) for a, b in zip(dst_lo, dst_hi))
    sl_src = tuple(slice(int(a) - int(o), int(b) - int(o))
                   for a, b, o in zip(dst_lo, dst_hi, off))
    out[sl_dst] = src[sl_src]
    return out


# ---------------------------------------------------------------------------
# signed distance field
# ---------------------------------------------------------------------------
def sdf(mask: np.ndarray, h: float) -> np.ndarray:
    """Signed distance in metres: **positive inside** the solid.

    ``distance_transform_edt`` measures distance to the nearest zero, so the two
    transforms below give "distance to the solid" outside and "depth in the
    solid" inside.  Sampling is physical (``h``) so the field is in metres and a
    later blend is resolution independent.
    """
    m = np.asarray(mask, bool)
    if not m.any():
        return np.full(m.shape, -np.inf)
    if m.all():
        return np.full(m.shape, np.inf)
    d_out = ndimage.distance_transform_edt(~m, sampling=h)
    d_in = ndimage.distance_transform_edt(m, sampling=h)
    return d_in - d_out


def blend_sdf(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Linear interpolation of two signed distance fields (in metres)."""
    return (1.0 - float(t)) * a + float(t) * b


def occupancy_from_sdf(phi: np.ndarray) -> np.ndarray:
    """Threshold a distance field at zero: the surface is where phi == 0."""
    return phi > 0.0


def _dilate6(m: np.ndarray) -> np.ndarray:
    """Six-neighbour dilation (no diagonals: voxels are face-connected)."""
    out = m.copy()
    p = np.pad(m, 1, constant_values=False)
    out |= p[:-2, 1:-1, 1:-1]
    out |= p[2:, 1:-1, 1:-1]
    out |= p[1:-1, :-2, 1:-1]
    out |= p[1:-1, 2:, 1:-1]
    out |= p[1:-1, 1:-1, :-2]
    out |= p[1:-1, 1:-1, 2:]
    return out


def geodesic_distance(mask: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Hops from ``seeds`` to every cell of ``mask``, travelling only inside it.

    Euclidean distance to the other shape is not the same thing as "how far along
    the body am I": two points either side of a wall can be 0.5 mm apart in space
    and 20 hops apart through the material.  Using the Euclidean version makes
    the growth front jump across gaps and shatter the body into pieces, which is
    exactly what the first attempt did (112 components at t = 0.86).
    """
    dist = np.full(mask.shape, -1, dtype=np.int32)
    if not seeds.any():
        return dist
    dist[seeds & mask] = 0
    frontier = seeds & mask
    k = 0
    while True:
        k += 1
        nxt = _dilate6(frontier) & mask & (dist < 0)
        if not nxt.any():
            break
        dist[nxt] = k
        frontier = nxt
    return dist


def occupancy_sequence(a: np.ndarray, b: np.ndarray, h: float,
                       n_frames: int = 48) -> list[dict]:
    """A monotone dissolve/grow between two occupancies -- the default method.

    Blending two signed distance fields is the textbook morph and it is what the
    first implementation did; measured on the billet -> meander pair it breaks
    the body into **21 disconnected blobs** at the halfway point, because a
    deep-interior point of A and a deep-void point of B cancel on the 0.5 level
    set.  A fragmenting morph is not *wrong* -- it is a visual interpolation --
    but it is unreadable, and a reader cannot tell the interpolation artefact
    from a physical claim.

    This schedule keeps every frame legible while staying honest:

    * cells in both shapes never move (``common``);
    * cells of A leave between t=0 and t=0.85, the ones **furthest along A** from
      the contact zone leaving first, so the body retreats towards the shape it
      is becoming;
    * cells of B arrive between t=0.40 and t=1, the ones **closest along B** to
      the contact zone arriving first, so the new shape grows out of the old;
    * the two windows overlap on purpose: a strict "A gone at 0.5, B starts at
      0.5" schedule leaves an empty-ish frame that shatters into 95 pieces.

    Distances are geodesic (hops through the material), not Euclidean.  Each
    cell changes state at most once: no flicker, no blinking voxels.  The
    endpoints are exact (t=0 is A, t=1 is B).
    """
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)

    # The seed of the "flow" is the material that already touches the other
    # shape.  Seeding with A & B instead (the first attempt) splits the body into
    # 75 pieces, because a 1-cell wire crossing a cylinder wall intersects it in
    # dozens of disconnected arcs -- and every one of them was being held fixed.
    s_a = a & _dilate6(b)
    s_b = b & _dilate6(a)
    ga = geodesic_distance(a, s_a) if s_a.any() else np.zeros(a.shape, np.int32)
    gb = geodesic_distance(b, s_b) if s_b.any() else np.zeros(b.shape, np.int32)
    gmax_a = max(int(ga[a].max()) if a.any() else 0, 1)
    gmax_b = max(int(gb[b].max()) if b.any() else 0, 1)

    # The two windows deliberately overlap (removal runs to 0.85, addition
    # starts at 0.40).  Measured on billet -> meander with 48 frames, the
    # maximum number of connected components per frame is:
    #   removal_end / addition_start = 0.50/0.50 -> 95   (a gap in the middle)
    #                                  0.70/0.45 -> 16
    #                                  0.60/0.55 -> 17
    #                                  0.85/0.40 ->  1   <- used
    # Both ends stay exact: at t=0 no cell of B has arrived and every cell of A
    # is still there; at t=1 the opposite.
    t_rm = _T_REMOVAL_END * (gmax_a + 1 - ga) / (gmax_a + 1)
    t_add = _T_ADD_START + (1.0 - _T_ADD_START) * gb / (gmax_b + 1)

    n_frames = max(2, int(n_frames))
    frames = []
    for i in range(n_frames):
        t = i / (n_frames - 1)
        m = (a & (t <= t_rm)) | (b & (t >= t_add))
        lab, ncomp = ndimage.label(m)
        sizes = np.bincount(lab.ravel())[1:] if ncomp else np.array([])
        frames.append({
            "index": i, "t": t, "mask": m,
            "n_cells": int(m.sum()),
            "volume_mm3": float(m.sum() * h ** 3 * 1e9),
            "n_components": int(ncomp),
            "largest_component_fraction":
                float(sizes.max() / m.sum()) if ncomp and m.sum() else 0.0,
            "n_removed": int((a & ~m).sum()),
            "n_added": int((b & m).sum()),
        })
    return frames


def morph_sequence(a: np.ndarray, b: np.ndarray, lat: Lattice,
                   n_frames: int = 48) -> list[dict]:
    """SDF-blend morph (the alternative method; fragments in the middle)."""
    if a.shape != b.shape:
        raise ValueError("a and b must already share the lattice")
    n_frames = max(2, int(n_frames))
    pa, pb = sdf(a, lat.h), sdf(b, lat.h)
    frames = []
    for i in range(n_frames):
        t = i / (n_frames - 1)
        phi = blend_sdf(pa, pb, t)
        m = occupancy_from_sdf(phi)
        lab, ncomp = ndimage.label(m)
        sizes = np.bincount(lab.ravel())[1:] if ncomp else np.array([])
        frames.append({
            "index": i,
            "t": t,
            "mask": m,
            "n_cells": int(m.sum()),
            "volume_mm3": float(m.sum() * lat.h ** 3 * 1e9),
            "n_components": int(ncomp),
            "largest_component_fraction":
                float(sizes.max() / m.sum()) if ncomp and m.sum() else 0.0,
        })
    return frames


# ---------------------------------------------------------------------------
# video
# ---------------------------------------------------------------------------
def _pil():
    from PIL import Image
    return Image


def write_gif(frame_paths, out_path: Path, *, fps: int = 12,
              loop: int = 0) -> dict:
    """Animated GIF through Pillow (no external binary needed)."""
    Image = _pil()
    frames = [Image.open(p).convert("P", palette=Image.ADAPTIVE, colors=128)
              for p in frame_paths]
    if not frames:
        return {"status": "FAILED", "reason": "no frames"}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=int(round(1000 / max(fps, 1))), loop=loop,
                   optimize=False, disposal=2)
    return {"status": "OK", "path": str(out_path), "fps": fps,
            "bytes": out_path.stat().st_size, "encoder": "Pillow"}


def _ffmpeg_exe() -> str | None:
    try:                                                  # bundled wheel
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    return shutil.which("ffmpeg")                         # system install


def _read_rgb(paths):
    """All frames as HxWx3 uint8, cropped to the smallest common size."""
    Image = _pil()
    import numpy as np
    arrs = []
    for p in paths:
        with Image.open(p) as im:
            arrs.append(np.asarray(im.convert("RGB")))
    h = min(a.shape[0] for a in arrs) // 2 * 2        # yuv420p needs even dims
    w = min(a.shape[1] for a in arrs) // 2 * 2
    return [a[:h, :w] for a in arrs], h, w


def _write_with_av(frame_paths, out_path: Path, fps: int) -> dict:
    """H.264 through PyAV (a bundled FFmpeg -- no external process)."""
    import av
    frames, h, w = _read_rgb(frame_paths)
    container = av.open(str(out_path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=int(fps))
        stream.width, stream.height = w, h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20", "preset": "medium"}
        for arr in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():                     # flush
            container.mux(packet)
    finally:
        container.close()
    return {"status": "OK", "path": str(out_path), "fps": int(fps),
            "bytes": out_path.stat().st_size,
            "encoder": f"PyAV {av.__version__} / libx264"}


def write_mp4(frame_paths, out_path: Path, *, fps: int = 12) -> dict:
    """H.264 MP4.  ``status='BLOCKED_NO_ENCODER'`` rather than a fake file.

    Three encoders are tried in order, because a deliverable that silently
    degrades to "no video" is worse than one that says which encoder it used:
    PyAV (bundled FFmpeg), then an ffmpeg binary, then imageio-ffmpeg.
    """
    if not frame_paths:
        return {"status": "FAILED", "reason": "no frames"}
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        return _write_with_av(frame_paths, out_path, fps)
    except Exception as exc:                              # noqa: BLE001
        av_error = f"PyAV: {type(exc).__name__}: {exc}"

    exe = _ffmpeg_exe()
    if not exe:
        return {"status": "BLOCKED_NO_ENCODER", "path": None,
                "reason": av_error + "; no ffmpeg binary and no imageio-ffmpeg. "
                          "Install one with: python -m pip install av"}
    with tempfile.TemporaryDirectory() as td:
        for k, p in enumerate(frame_paths):
            shutil.copyfile(p, Path(td) / f"f{k:05d}.png")
        cmd = [exe, "-y", "-loglevel", "error", "-framerate", str(int(fps)),
               "-i", str(Path(td) / "f%05d.png"),
               "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
               "-movflags", "+faststart", str(out_path)]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.SubprocessError) as exc:
            return {"status": "FAILED", "reason": f"{type(exc).__name__}: {exc}"}
    if res.returncode != 0 or not out_path.exists():
        return {"status": "FAILED", "reason": (res.stderr or "")[-400:],
                "cmd": " ".join(cmd)}
    return {"status": "OK", "path": str(out_path), "fps": int(fps),
            "bytes": out_path.stat().st_size, "encoder": f"ffmpeg ({exe})"}


def write_manifest(path: Path, obj: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8")
    return path
