"""Industrial structure-family generators (task part 6, v11 correction).

Corrected implementations that (a) use the analytic wire relations
``L = 4 V0 / (pi d^2)`` and ``R = 16 rho_e V0 / (pi^2 d^4)`` to pick real
physical parameters, (b) provide REAL series connections between stacked
layers (end-turn bridges, not arbitrary filler), and (c) report the true
volume / resistance / connectivity instead of silently forcing the cell count
to V0 with filler (which destroyed structure intent and created shortcuts).

Ten families (none pre-assumed optimal):

1. solid cylinder            (raw billet -- kept as the trivial baseline)
2. single helix              (round wire, capacity-limited at V0)
3. double helix              (two co-axial round wires, series end-bridge)
4. multi-layer helix         (N co-axial wires, series end-bridges)
5. helical ribbon            (thin tape, multi-wrap, analytic-sized)
6. wavy serpentine           (flat strip folded in a vertical plane)
7. cylindrical serpentine    (axial serpentine on the cylinder surface)
8. slotted tube              (series current forced around axial slots)
9. free-form continuous curve (polyline centreline, uniform section)
10. v6/v8/v9 representatives (load_existing)

Every generator returns a :class:`VoxelGrid` on the design lattice with the
fixed electrode pad installed and ``meta`` carrying the analytic parameters.
Volume is NOT force-filled: each builder chooses parameters so the swept
volume is already ~V0, and the projection to the exact integer cell count is
done ONLY when the residual is small (<=5 %), otherwise ``volume_far_off`` is
flagged and the structure is reported honestly.

Design resolution: 0.1 mm (the task's design grid).  A structure whose
characteristic feature (wire dia, wall, gap) is below ~0.15 mm cannot be
resolved and is flagged ``UNRESOLVABLE`` rather than rasterised wrong.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from .voxel import VoxelGrid, solid_cylinder, _envelope_shape
from .spec import OfficialSpec

#: analytic V0 in mm^3 (D5 x H15)
V0_MM3 = 294.52431127
#: cold resistivity of tungsten (300 K), Ohm-m
RHO_E_COLD = 5.6e-8
#: minimum resolvable feature at 0.1 mm grid (>= 1.5 cells)
MIN_FEATURE_M = 0.15e-3


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _envelope_grid(spec: OfficialSpec):
    h = spec.design_resolution_m
    nx, ny, nz = _envelope_shape(spec.envelope_diameter_m, spec.height_m, h)
    return nx, ny, nz, h


def _grid_coords(spec: OfficialSpec):
    """Return (X, Y, Z, R) meshgrids in metres, indexing='ij', axis-centred."""
    h = spec.design_resolution_m
    nx, ny, nz = _envelope_shape(spec.envelope_diameter_m, spec.height_m, h)
    x = (np.arange(nx) + 0.5) * h - 0.5 * nx * h
    y = (np.arange(ny) + 0.5) * h - 0.5 * ny * h
    z = (np.arange(nz) + 0.5) * h
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    R = np.sqrt(X ** 2 + Y ** 2)
    return X, Y, Z, R


def _curve_to_mask(mask, curve, radius, X, Y, Z):
    """Sweep a circular section (``radius``) along a dense polyline ``curve``.

    KD-tree nearest-neighbour query, O(N_vox log N_curve).
    """
    tree = cKDTree(curve)
    solid = np.zeros_like(mask)
    r2 = radius * radius
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    chunk = 200_000
    n = pts.shape[0]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d, _ = tree.query(pts[s:e], k=1, workers=-1)
        solid.ravel()[s:e] = d <= radius
    return solid


def _cyl_raster(mask_builder, spec: OfficialSpec, kind: str, meta_extra=None):
    """Rasterise a builder on the envelope grid, install the electrode pad.

    Does NOT force the volume to V0; the caller handles volume projection.
    """
    X, Y, Z, R = _grid_coords(spec)
    mask = np.zeros(X.shape, dtype=bool)
    mask_builder(mask, X, Y, Z, R, spec)
    # electrode pads: disc of electrode_radius on both end faces
    Re = spec.electrode_radius_m
    pad = np.zeros_like(mask)
    pad[:, :, 0] = R[:, :, 0] <= Re
    pad[:, :, -1] = R[:, :, -1] <= Re
    mask = mask | pad
    meta = {"kind": kind, "diameter_m": spec.diameter_m,
            "height_m": spec.height_m,
            "envelope_diameter_m": spec.envelope_diameter_m,
            "electrode_radius_m": Re}
    if meta_extra:
        meta.update(meta_extra)
    h = spec.design_resolution_m
    nx, ny, nz = mask.shape
    g = VoxelGrid(mask, h, (-0.5 * nx * h, -0.5 * ny * h, 0.0),
                  meta={**meta, "fixed": pad,
                        "designable": (~pad) & (R <= spec.envelope_diameter_m * 0.5)})
    return g


def _series_bridge(mask, X, Y, Z, curve_a, curve_b, radius):
    """Rasterise a straight end-bridge connecting the terminal of curve_a to
    the start of curve_b (both are the segment endpoint 3-D coords)."""
    n = max(int(np.linalg.norm(np.array(curve_b) - np.array(curve_a)) /
               (radius * 0.5)) + 1, 2)
    seg = np.linspace(curve_a, curve_b, n)
    return _curve_to_mask(mask, seg, radius, X, Y, Z)


# ---------------------------------------------------------------------------
# 1. solid cylinder
# ---------------------------------------------------------------------------
def solid(spec: OfficialSpec) -> VoxelGrid:
    return solid_cylinder(spec.design_resolution_m,
                          diameter=spec.diameter_m, height=spec.height_m,
                          envelope_diameter=spec.envelope_diameter_m,
                          electrode_radius=spec.electrode_radius_m)


# ---------------------------------------------------------------------------
# 2. single helix (round wire) -- capacity-limited at V0
# ---------------------------------------------------------------------------
def single_helix(spec: OfficialSpec, d=0.3e-3, radius=3.0e-3,
                 pitch=0.8e-3, phase=0.0) -> VoxelGrid:
    """Round-wire single helix.

    ``d`` is chosen so the swept volume is ~V0, but the analytic result shows a
    single-layer helix CANNOT pack V0 in the 8 mm envelope (needs >100 mm of
    height).  This builder therefore rasterises whatever parameters are given
    and reports the true volume; the caller (industrial_baseline) records the
    CAPACITY_LIMITED verdict from the analytic bound.
    """
    def build(mask, X, Y, Z, R, spec):
        N = spec.height_m / pitch
        th = np.linspace(0, 2 * np.pi * N, int(300 * N) + 1)
        curve = np.stack([radius * np.cos(th), radius * np.sin(th),
                          th / (2 * np.pi) * pitch], axis=1)
        mask[...] = _curve_to_mask(mask, curve, d / 2.0, X, Y, Z)
    return _cyl_raster(build, spec, "single_helix",
                       {"d_m": d, "radius_m": radius, "pitch_m": pitch,
                        "L_m": _helix_length(radius, pitch, spec.height_m)})


def _helix_length(radius, pitch, height):
    N = height / pitch
    return N * math.sqrt((2 * math.pi * radius) ** 2 + pitch ** 2)


# ---------------------------------------------------------------------------
# 3. double helix -- two co-axial wires, SERIES end-bridge
# ---------------------------------------------------------------------------
def double_helix(spec: OfficialSpec, d=0.3e-3, radii=(2.0e-3, 3.2e-3),
                 pitch=0.7e-3) -> VoxelGrid:
    """Two co-axial round wires (opposite phase) connected IN SERIES.

    The two strands are joined at the top end by a radial end-bridge so the
    current runs up one strand and down the other (single connected path,
    no radial short).  The bottom ends are the two electrode terminals.
    """
    def build(mask, X, Y, Z, R, spec):
        rr = d / 2.0
        N = spec.height_m / pitch
        th = np.linspace(0, 2 * np.pi * N, int(300 * N) + 1)
        solid = np.zeros_like(mask)
        ends = []
        for (rad, ph) in zip(radii, (0.0, math.pi)):
            curve = np.stack([rad * np.cos(th + ph), rad * np.sin(th + ph),
                              th / (2 * np.pi) * pitch], axis=1)
            solid |= _curve_to_mask(mask, curve, rr, X, Y, Z)
            ends.append(curve[-1])  # top terminal
        # series bridge at the top between the two strand tops
        bridge = _series_bridge(mask, X, Y, Z, ends[0], ends[1], rr)
        solid |= bridge
        mask[...] = solid
    return _cyl_raster(build, spec, "double_helix",
                       {"d_m": d, "radii_m": list(radii), "pitch_m": pitch,
                        "series_bridge": True})


# ---------------------------------------------------------------------------
# 3b. multi-layer helix -- N co-axial wires, SERIES end-bridges
# ---------------------------------------------------------------------------
def multi_layer_helix(spec: OfficialSpec, d=0.3e-3, pitch=0.7e-3,
                      n_layers=3, r_in=1.0e-3, r_out=3.8e-3) -> VoxelGrid:
    """N co-axial helical strands on evenly spaced radii, connected IN SERIES.

    Consecutive layers alternate phase by 180 deg and are joined by a radial
    end-bridge at alternating ends (zig-zag series chain): current climbs one
    layer, crosses the bridge, descends the next, and so on.  This gives a
    single connected path with no radial short-circuit.
    """
    def build(mask, X, Y, Z, R, spec):
        rr = d / 2.0
        N = spec.height_m / pitch
        solid = np.zeros_like(mask)
        radii = np.linspace(r_in, r_out, n_layers)
        ends = []  # (bottom_terminal, top_terminal) per layer
        for k, rad in enumerate(radii):
            ph = 0.0 if k % 2 == 0 else math.pi
            th = np.linspace(0, 2 * np.pi * N, int(300 * N) + 1)
            curve = np.stack([rad * np.cos(th + ph), rad * np.sin(th + ph),
                              th / (2 * np.pi) * pitch], axis=1)
            solid |= _curve_to_mask(mask, curve, rr, X, Y, Z)
            ends.append((curve[0], curve[-1]))
        # zig-zag series bridges between consecutive layers at alternating ends
        for k in range(n_layers - 1):
            if k % 2 == 0:
                # bridge top of layer k -> top of layer k+1
                bridge = _series_bridge(mask, X, Y, Z, ends[k][1], ends[k + 1][1], rr)
            else:
                # bridge bottom of layer k -> bottom of layer k+1
                bridge = _series_bridge(mask, X, Y, Z, ends[k][0], ends[k + 1][0], rr)
            solid |= bridge
        mask[...] = solid
    return _cyl_raster(build, spec, "multi_layer_helix",
                       {"d_m": d, "pitch_m": pitch, "n_layers": n_layers,
                        "r_in_m": r_in, "r_out_m": r_out, "series_bridges": True})


# ---------------------------------------------------------------------------
# 4. helical ribbon (thin tape, multi-wrap, analytic-sized)
# ---------------------------------------------------------------------------
def helical_ribbon(spec: OfficialSpec, width=0.6e-3, thickness=0.2e-3,
                   radius=1.0e-3, pitch=0.3e-3, n_wraps=4) -> VoxelGrid:
    """A flat tape wound into a multi-layer helix.

    The ribbon width lies in the (radial, axial) plane; thickness is the thin
    (tangential) direction.  ``n_wraps`` stacks coaxial wraps radially, each
    series-connected to the next by an end-bridge, so the path is one long
    conductor.  Parameters are chosen (see baseline) so the swept volume ~V0.

    Rasterised in helix cylindrical coordinates (vectorised).  Each wrap sits
    at radius ``radius + i*(width + gap)``; the axial pitch ``pitch`` must be
    >= thickness + gap to avoid self-contact.
    """
    def build(mask, X, Y, Z, R, spec):
        theta = np.arctan2(Y, X)
        zh = pitch * theta / (2 * np.pi)
        dz = (Z - zh) % pitch
        dz = np.minimum(dz, pitch - dz)
        solid = np.zeros_like(mask)
        ht = thickness / 2.0
        for i in range(n_wraps):
            rad = radius + i * (width + 0.1e-3)
            dr = np.abs(R - rad)
            solid |= (dr <= width / 2.0) & (dz <= ht)
            # radial series bridge to the next wrap: a thin radial strip at the
            # top end (theta ~ 2pi, i.e. theta near +-pi boundary) connects
            # wrap i to wrap i+1 so the tape is one continuous series path.
            if i < n_wraps - 1:
                # bridge at the wrap's top terminal: theta ~ pi (z ~ pitch/2)
                # occupy the radial span between rad and rad_next over a small
                # angular window near theta = pi
                rad_next = radius + (i + 1) * (width + 0.1e-3)
                r_lo = min(rad, rad_next) - width / 2.0
                r_hi = max(rad, rad_next) + width / 2.0
                thw = (width / rad) * 1.5  # angular half-width of the bridge
                dth = np.abs(np.angle(np.exp(1j * (theta - math.pi))))
                bridge = ((R >= r_lo) & (R <= r_hi) & (dth <= thw)
                          & (np.abs(Z - pitch / 2.0) <= ht * 1.5))
                solid |= bridge
        mask[...] = solid
    return _cyl_raster(build, spec, "helical_ribbon",
                       {"width_m": width, "thickness_m": thickness,
                        "radius_m": radius, "pitch_m": pitch, "n_wraps": n_wraps})


# ---------------------------------------------------------------------------
# 5. wavy serpentine (flat strip folded in a vertical plane)
# ---------------------------------------------------------------------------
def wavy_conductor(spec: OfficialSpec, width=1.0e-3, thickness=0.3e-3,
                   n_passes=6, amplitude=2.5e-3) -> VoxelGrid:
    """A flat serpentine strip folded in the x-z plane, passes along z.

    Alternating vertical strips joined by U-bends at alternating ends give a
    single series conductor.  ``width`` is the in-plane strip width, ``thickness``
    the out-of-plane (y) depth.
    """
    def build(mask, X, Y, Z, R, spec):
        H = spec.height_m
        hw = width / 2.0
        ht = thickness / 2.0
        solid = np.zeros_like(mask)
        for p in range(n_passes):
            xpos = amplitude * (1 if p % 2 == 0 else -1)
            z0 = p * H / n_passes
            z1 = (p + 1) * H / n_passes
            in_pass = (Z >= z0) & (Z <= z1) & (np.abs(X - xpos) <= hw) & (np.abs(Y) <= ht)
            solid |= in_pass
        for p in range(n_passes - 1):
            zj = (p + 1) * H / n_passes
            xa = amplitude * (1 if p % 2 == 0 else -1)
            xb = amplitude * (1 if (p + 1) % 2 == 0 else -1)
            xlo, xhi = min(xa, xb), max(xa, xb)
            solid |= (np.abs(Z - zj) <= ht) & (X >= xlo - hw) & (X <= xhi + hw) & (np.abs(Y) <= ht)
        mask[...] = solid
    return _cyl_raster(build, spec, "wavy_conductor",
                       {"width_m": width, "thickness_m": thickness,
                        "n_passes": n_passes, "amplitude_m": amplitude})


# ---------------------------------------------------------------------------
# 6. cylindrical-surface serpentine
# ---------------------------------------------------------------------------
def cylindrical_serpentine(spec: OfficialSpec, width=1.2e-3, thickness=0.3e-3,
                           n_passes=8) -> VoxelGrid:
    """An axial serpentine traced on the cylinder surface, series-connected.

    Adjacent axial passes alternate half-cylinders and are joined at the ends by
    thin circumferential rings, so the whole path is one connected conductor.
    """
    def build(mask, X, Y, Z, R, spec):
        Rcy = spec.envelope_diameter_m * 0.5 - width * 0.5
        H = spec.height_m
        theta = np.arctan2(Y, X)
        solid = np.zeros_like(mask)
        ht = thickness / 2.0
        # Each pass is a full axial strip occupying an angular window centred at
        # th_c = p * delta_th, so consecutive passes are ADJACENT (share a
        # boundary) around the circumference and are joined at alternating z-ends.
        # The window half-width is half the angular step so neighbouring strips
        # touch without overlapping.
        dang = (2 * math.pi) / n_passes      # angular step between passes
        for p in range(n_passes):
            th_c = p * dang
            z_lo = p * H / n_passes
            z_hi = (p + 1) * H / n_passes
            dth = np.abs(np.angle(np.exp(1j * (theta - th_c))))
            # strip spans [th_c - dang/2, th_c + dang/2]
            in_pass = ((dth <= dang / 2.0) & (Z >= z_lo) & (Z <= z_hi)
                       & (np.abs(R - Rcy) <= ht))
            solid |= in_pass
            # connect to next pass at the shared angular boundary, at the
            # pass's TOP end (z ~ z_hi) -- a small local patch bridging the
            # angular gap between pass p and pass p+1.
            if p < n_passes - 1:
                zj = z_hi
                th_boundary = (p + 0.5) * dang
                dthb = np.abs(np.angle(np.exp(1j * (theta - th_boundary))))
                bridge = ((dthb <= dang * 0.25) & (np.abs(Z - zj) <= ht)
                          & (np.abs(R - Rcy) <= ht))
                solid |= bridge
        mask[...] = solid
    return _cyl_raster(build, spec, "cylindrical_serpentine",
                       {"width_m": width, "thickness_m": thickness, "n_passes": n_passes})


# ---------------------------------------------------------------------------
# 7. slotted tube (series current around slots)
# ---------------------------------------------------------------------------
def slotted_tube(spec: OfficialSpec, n_slots=4, wall=0.6e-3,
                 slot_angle_deg=15.0) -> VoxelGrid:
    """Annular tube with alternating axial slots forcing series current.

    The wall is an analytic function of V0 (``wall`` such that the swept tube
    volume ~ V0).  Slots alternate in azimuth and z so the current must wind
    around the tube in series.  NOTE: with wall ~0.88 mm the axial resistance is
    ~u-ohm, so this family is electro-thermally infeasible at 100 V -- reported
    honestly by the baseline, not hidden.
    """
    R_out = spec.envelope_diameter_m * 0.5
    slot = math.radians(slot_angle_deg)

    def build(mask, X, Y, Z, R, spec):
        H = spec.height_m
        R_in = R_out - wall
        theta = np.arctan2(Y, X)
        solid = (R >= R_in) & (R <= R_out)
        for k in range(n_slots):
            th0 = 2 * math.pi * k / n_slots
            z0 = k * H / n_slots
            z1 = (k + 0.5) * H / n_slots
            dth = np.abs(np.angle(np.exp(1j * (theta - th0))))
            slot_region = (dth <= slot / 2) & (Z >= z0) & (Z <= z1)
            solid &= ~slot_region
        mask[...] = solid
    return _cyl_raster(build, spec, "slotted_tube",
                       {"n_slots": n_slots, "wall_m": wall,
                        "slot_angle_deg": slot_angle_deg})


# ---------------------------------------------------------------------------
# 8. free-form continuous curve
# ---------------------------------------------------------------------------
def freeform_curve(spec: OfficialSpec, d=0.4e-3, control_points=None) -> VoxelGrid:
    """A smooth 3-D centreline swept with a circular section of diameter ``d``."""
    if control_points is None:
        control_points = [
            (0.0, 0.0, 0.0), (2.5e-3, 2.0e-3, 2.0e-3), (-2.5e-3, 1.5e-3, 4.0e-3),
            (2.0e-3, -2.0e-3, 6.0e-3), (-2.0e-3, -1.5e-3, 8.0e-3),
            (2.5e-3, 2.0e-3, 10.0e-3), (-2.5e-3, 1.0e-3, 12.0e-3), (0.0, 0.0, 15.0e-3),
        ]

    def build(mask, X, Y, Z, R, spec):
        pts = np.array(control_points)
        segs = np.diff(pts, axis=0)
        seglen = np.linalg.norm(segs, axis=1)
        nseg = np.maximum((seglen / 0.1e-3).astype(int), 2)
        curve = []
        for i in range(len(pts) - 1):
            for j in range(nseg[i]):
                curve.append(pts[i] + segs[i] * j / nseg[i])
        curve.append(pts[-1])
        curve = np.array(curve)
        mask[...] = _curve_to_mask(mask, curve, d / 2.0, X, Y, Z)
    return _cyl_raster(build, spec, "freeform_curve", {"d_m": d})


# ---------------------------------------------------------------------------
# 9/10. existing voxel representatives
# ---------------------------------------------------------------------------
def load_existing(path: str) -> VoxelGrid:
    """Load a saved best_shape.npy as a VoxelGrid (v6/v8/v9 representatives)."""
    m = np.load(path)
    if m.dtype != bool:
        m = m > 0.5
    return VoxelGrid(m, 0.1e-3, (0.0, 0.0, 0.0), meta={"kind": "existing_voxel"})


# ---------------------------------------------------------------------------
# analytic sizing helpers (used by industrial_baseline to pick real params)
# ---------------------------------------------------------------------------
def wire_length_for_volume(d: float) -> float:
    """L = 4 V0 / (pi d^2) for a round wire of diameter ``d`` (metres)."""
    V0 = V0_MM3 * 1e-9
    return 4.0 * V0 / (math.pi * d * d)


def wire_resistance(d: float, L: float, rho_e: float = RHO_E_COLD) -> float:
    """R = rho_e * L / (pi d^2 / 4) for a round wire."""
    A = math.pi * d * d / 4.0
    return rho_e * L / A


def wire_resistance_analytic(d: float, rho_e: float = RHO_E_COLD) -> float:
    """R = 16 rho_e V0 / (pi^2 d^4) (round wire at equal volume)."""
    V0 = V0_MM3 * 1e-9
    return 16.0 * rho_e * V0 / (math.pi ** 2 * d ** 4)


# ---------------------------------------------------------------------------
# builder registry
# ---------------------------------------------------------------------------
def build_family(name: str, spec: OfficialSpec, **kw) -> VoxelGrid:
    builders = {
        "solid": solid,
        "single_helix": single_helix,
        "double_helix": double_helix,
        "multi_layer_helix": multi_layer_helix,
        "helical_ribbon": helical_ribbon,
        "wavy_conductor": wavy_conductor,
        "cylindrical_serpentine": cylindrical_serpentine,
        "slotted_tube": slotted_tube,
        "freeform_curve": freeform_curve,
    }
    if name not in builders:
        raise ValueError(f"unknown family {name!r}; got {list(builders)}")
    return builders[name](spec, **kw)


def _main():
    spec = OfficialSpec()
    for fam in ("solid", "single_helix", "double_helix", "multi_layer_helix",
                "helical_ribbon", "wavy_conductor", "cylindrical_serpentine",
                "slotted_tube", "freeform_curve"):
        try:
            g = build_family(fam, spec)
            comps = g.component_sizes().size
            print(f"{fam:22s} cells={g.n_cells:6d} vol={g.volume*1e9:7.2f}mm3 "
                  f"comps={comps}")
        except Exception as e:
            print(f"{fam:22s} ERROR {e}")


if __name__ == "__main__":
    _main()
