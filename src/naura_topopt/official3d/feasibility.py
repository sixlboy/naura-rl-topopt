"""P1 (supplementary) — is 100 V feasible for a 3-D shape at all?

The phase-9 answer was "the initial billet is 2.8e4x over the radiative
capacity", which is a statement about **that shape**, not about the design
space.  The task is explicit that the two must not be conflated, so this module
does the opposite: it treats the resistance as a free variable and asks what
range of shapes makes ``P = U^2 / R`` land inside the radiative capacity at the
temperature limit.

The whole analysis rests on one exact identity for a conductor of uniform
cross-section and fixed material volume ``V``::

    R = rho L / A_w,   V = A_w L     =>     R = rho L^2 / V

so the *only* lever on the resistance is the **length of the current path**.
A wire of side ``w`` and length ``L`` has ``A_s ~ 4 w L = 4 sqrt(V L)``, hence::

    P_el(L)     = U^2 V / (rho L^2)
    P_rad(L,T)  = eta * eps(T) sigma (T^4 - T_env^4) * 4 sqrt(V L)

```P_el / P_rad``` decreases as ``L^-2.5``, so there is a **critical length**
above which 100 V is sustainable::

    L_min = [ U^2 sqrt(V) / (4 eta rho eps sigma (T^4 - T_env^4)) ]^(2/5)

Every number in that formula is either official or explicitly flagged, and the
result is a *necessary* condition, not a design.  The design question -- does a
path of that length fit in the envelope, and is it manufacturable at 0.1 mm --
is answered separately by :func:`feasibility_scan`.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from . import materials
from .spec import OfficialSpec
from .voxel import VoxelGrid


# ---------------------------------------------------------------------------
# closed-form window
# ---------------------------------------------------------------------------
def critical_length(spec: OfficialSpec, T_K: float | None = None,
                    eta: float = 1.0) -> dict:
    """``L_min``: the current-path length above which 100 V is sustainable.

    ``eta`` is the *escape efficiency* of the surface: how much of the
    geometric area actually radiates away instead of being re-absorbed after
    hitting a neighbour.  ``eta = 1`` is an isolated wire (upper bound on
    capacity, lower bound on the required length); ``eta = 0.5`` is a densely
    packed bundle, which is what a real folded conductor looks like.
    """
    T = spec.T_limit_K if T_K is None else float(T_K)
    V = spec.volume_m3
    U = spec.voltage_V
    rho = float(materials.rho_e(T))
    eps = float(materials.emissivity_total(T))
    sb = materials.SIGMA_SB * (T ** 4 - spec.T_env_K ** 4)
    k = 4.0 * eta * rho * eps * sb
    L_min = (U ** 2 * math.sqrt(V) / k) ** 0.4

    # quantities at the critical length
    w = math.sqrt(V / L_min)
    R = rho * L_min ** 2 / V
    P = U ** 2 / R
    A = 4.0 * math.sqrt(V * L_min)
    return {
        "temperature_K": T,
        "eta_escape": eta,
        "rho_e_Ohm_m": rho,
        "eps_total": eps,
        "volume_m3": V,
        "voltage_V": U,
        "L_min_m": L_min,
        "wire_side_at_L_min_m": w,
        "wire_side_voxels": w / spec.design_resolution_m,
        "R_at_L_min_Ohm": R,
        "P_at_L_min_W": P,
        "area_at_L_min_m2": A,
        "P_over_capacity": 1.0,
        "label": "THEORY_NECESSARY_CONDITION",
    }


def wire_state(spec: OfficialSpec, L_m: float, T_K: float | None = None,
               eta: float = 1.0, fold: float = 1.0) -> dict:
    """Every quantity of the uniform-wire model at a given path length.

    ``fold`` multiplies the ideal ``rho L^2 / V``: a folded conductor measures
    0.87-0.94 of it (see :func:`feasibility_scan`), and since
    ``P = U^2 / R`` a smaller R means *more* power, so ignoring the factor makes
    the feasibility verdict optimistic.  Set ``fold=1.0`` to get the ideal
    upper bound on R.
    """
    T = spec.T_limit_K if T_K is None else float(T_K)
    V = spec.volume_m3
    U = spec.voltage_V
    rho = float(materials.rho_e(T))
    eps = float(materials.emissivity_total(T))
    sb = materials.SIGMA_SB
    A_w = V / L_m
    w = math.sqrt(A_w)
    R = fold * rho * L_m ** 2 / V
    P = U ** 2 / R
    A_s = 4.0 * math.sqrt(V * L_m)
    cap = eta * eps * sb * (T ** 4 - spec.T_env_K ** 4) * A_s
    # the temperature that balances the same power (0-D energy balance, with
    # eps(T) iterated because the emissivity of tungsten is temperature
    # dependent: 0.15 far below 3 um, 0.35 above)
    T_eq = T
    for _ in range(80):
        e = float(materials.emissivity_total(T_eq))
        T_new = (P / (eta * e * sb * A_s) + spec.T_env_K ** 4) ** 0.25
        T_eq = 0.5 * (T_eq + T_new)
    return {
        "L_m": L_m,
        "wire_side_m": w,
        "wire_side_voxels": w / spec.design_resolution_m,
        "R_Ohm": R,
        "P_at_100V_W": P,
        "area_geometric_m2": A_s,
        "capacity_at_limit_W": cap,
        "P_over_capacity": P / cap,
        "T_equilibrium_K": T_eq,
        "feasible_by_energy_balance": bool(P <= cap),
        "fill_of_envelope": V / _envelope_volume(spec, "cylinder"),
    }


def _envelope_volume(spec: OfficialSpec, kind: str = "cylinder") -> float:
    R = 0.5 * spec.envelope_diameter_m
    if kind == "cylinder":
        return math.pi * R ** 2 * spec.height_m
    if kind == "box":
        return (2 * R) ** 2 * spec.height_m
    if kind == "unbounded":
        return float("inf")
    raise ValueError(kind)


def max_path_in_envelope(spec: OfficialSpec, kind: str = "cylinder",
                         w: float | None = None) -> dict:
    """Longest current path that fits, for a space-filling boustrophedon.

    A path that fills the envelope at pitch ``p`` has ``L = V_env / p^2``; the
    material constraint fixes ``w^2 = fill * p^2`` with
    ``fill = V_mat / V_env``.  Combining them gives ``L_max = V_mat / w^2``,
    which is the same identity the resistance uses -- so *the path length is
    fixed by the wire thickness alone*, and the envelope only decides whether
    that thickness is packable::

        p = w / sqrt(fill),   and   p >= w + h  (at least one voxel of gap)
    """
    V_env = _envelope_volume(spec, kind)
    if w is None:
        w = float(np.sqrt(spec.volume_m3 / (V_env / spec.volume_m3)))
    if not np.isfinite(V_env):
        # no envelope limit: the only constraint left is that two adjacent
        # passes need one voxel of gap, so the tightest legal pitch is w + h.
        L = spec.volume_m3 / w ** 2
        return {
            "envelope": kind, "envelope_volume_m3": float("inf"),
            "fill_fraction": 0.0, "wire_side_m": w,
            "pitch_m": w + spec.design_resolution_m,
            "gap_m": spec.design_resolution_m,
            "gap_voxels": 1.0, "path_length_m": L, "packable": True,
        }
    fill = spec.volume_m3 / V_env
    L = spec.volume_m3 / w ** 2
    p = w / math.sqrt(fill) if fill > 0 else float("inf")
    gap = p - w
    return {
        "envelope": kind,
        "envelope_volume_m3": V_env,
        "fill_fraction": fill,
        "wire_side_m": w,
        "pitch_m": p,
        "gap_m": gap,
        "gap_voxels": gap / spec.design_resolution_m,
        "path_length_m": L,
        "packable": bool(gap >= spec.design_resolution_m),
    }


# ---------------------------------------------------------------------------
# path generator
# ---------------------------------------------------------------------------
def boustrophedon(h: float, width: float, depth: float, height: float,
                  wire: float, pitch: float,
                  envelope: str = "box",
                  electrode_radius: float | None = None,
                  envelope_diameter: float | None = None,
                  flip: bool = False) -> VoxelGrid:
    """A 3-D boustrophedon conductor: the generic space-filling path.

    Deliberately **not** a helix, a sine wave or any other named morphology:
    it is the simplest path that (a) connects the two end faces, (b) can be
    packed at an arbitrary pitch and (c) is not axisymmetric.  It exists to
    measure what a given path length buys in resistance, not to be a target.

    The centreline is dilated to a square cross-section ``wire`` by three
    separable maximum filters, so the result is a binary voxel solid on the
    same lattice as everything else (no sub-voxel fiction).
    """
    nx = int(round(2 * 0.5 * (envelope_diameter or width) / h))
    ny = int(round(2 * 0.5 * (envelope_diameter or depth) / h))
    nz = int(round(height / h))
    nx = max(nx, int(round(width / h)))
    ny = max(ny, int(round(depth / h)))
    w = max(1, int(round(wire / h)))
    p = max(w + 1, int(round(pitch / h)))

    # Grid extents are snapped to the pitch.  Appending an extra pass to reach
    # the face is what a first implementation does, and it is wrong: the extra
    # pass ends up one cell away from its neighbour, i.e. electrically in
    # contact, which shorts the serpentine (R_fv/R_analytic -> 0.5).
    #
    # The centreline is dilated by a CENTRED maximum filter of size ``w``, so
    # a centreline at z reaches z + w//2.  Snapping with ``... - w`` leaves the
    # final pass w//2 cells short of the upper electrode; the modelled contact
    # layer is then empty and the "feasible" path is an OPEN CIRCUIT.  Snap the
    # LAST centreline so its dilated half-width exactly reaches nz-1 instead.
    half_w = w // 2
    n_layers = max(1, int((nz - 1 - half_w) // p) + 1)
    nz = (n_layers - 1) * p + half_w + 1
    ny = int(math.ceil(ny / float(p))) * p
    centre = np.zeros((nx, ny, nz), bool)
    zs = list(range(0, n_layers * p, p))
    ys = list(range(0, ny, p))

    # Walk the path as a turtle, cell by cell.  A per-layer "paint the strips"
    # formulation looks equivalent but is not: the connector then lands on
    # whichever end the loop happens to be at, which puts the passes in
    # PARALLEL and halves the resistance (measured: R_fv/R_analytic = 0.40-0.50
    # before this rewrite).  Walking the path guarantees a series chain.
    cur = [0, 0, zs[0]]
    start_xy = (cur[0], cur[1])
    centre[0, 0, zs[0]] = True
    length_cells = 0

    def move_to(target: list[int]) -> None:
        nonlocal length_cells
        for axis in range(3):
            while cur[axis] != target[axis]:
                cur[axis] += 1 if target[axis] > cur[axis] else -1
                centre[cur[0], cur[1], cur[2]] = True
                length_cells += 1

    dirx = 1
    for li, z in enumerate(zs):
        ys_it = list(ys) if li % 2 == 0 else list(reversed(ys))
        for y in ys_it:
            move_to([cur[0], y, cur[2]])
            move_to([nx - 1 if dirx > 0 else 0, cur[1], cur[2]])
            dirx = -dirx
        if li + 1 < len(zs):
            move_to([cur[0], cur[1], zs[li + 1]])
    path_length_m = length_cells * h

    # 膨胀到方形截面（三次一维最大值滤波 = 分离式立方体膨胀）
    solid = centre.copy()
    for axis in (0, 1, 2):
        solid = ndimage.maximum_filter1d(solid.astype(np.uint8), size=w,
                                        axis=axis, mode="constant").astype(bool)

    if envelope == "cylinder":
        R = 0.5 * (envelope_diameter or width)
        x = (np.arange(nx) + 0.5) * h - 0.5 * nx * h
        y = (np.arange(ny) + 0.5) * h - 0.5 * ny * h
        X, Y, _ = np.meshgrid(x, y, np.arange(nz), indexing="ij")
        solid &= (X ** 2 + Y ** 2) <= R ** 2

    # 电极：只标记电流路径的**两个端点斑块**，绝不把端面圆盘内所有折返段
    # 都设为电极。 后者会把整条串联路径在端面上并联：实测 13 个接触斑块、
    # R_fv/R_analytic 从 0.89 掉到 0.66，正是这类短路。电极接触面积与位置
    # 官方未给（ELECTRODE_AREA_UNVERIFIED），端点斑块是一个显式假设，必须
    # 在结果里标记，不能冒充官方电极几何。
    end_xy = (int(cur[0]), int(cur[1]))
    pad = np.zeros_like(solid)

    def endpoint_pad(z_index: int, xy: tuple[int, int]) -> None:
        cx, cy = xy
        # ogrid returns one array per axis in order: axis-0 (x) first,
        # axis-1 (y) second.  Swapping these names silently moves the pad to
        # (cy, cx) and can make the real endpoint pad empty.
        xx, yy = np.ogrid[:nx, :ny]
        local = ((xx - cx) ** 2 + (yy - cy) ** 2) <= max(1, w) ** 2
        pad[:, :, z_index] = solid[:, :, z_index] & local

    endpoint_pad(0, start_xy)
    endpoint_pad(nz - 1, end_xy)
    if not pad[:, :, 0].any() or not pad[:, :, -1].any():
        raise ValueError("path-end electrode pads are empty: invalid path")

    g = VoxelGrid(solid, h, (-0.5 * nx * h, -0.5 * ny * h, 0.0),
                  meta={"kind": "boustrophedon", "wire_m": wire, "pitch_m": pitch,
                        "envelope": envelope,
                        "electrode_basis": "PATH_ENDPOINT_PADS_UNVERIFIED_AREA",
                        "electrode_radius_requested_m": electrode_radius,
                        "electrode_endpoints_xy_cells": [start_xy, end_xy],
                        "fixed": pad, "path_length_m": path_length_m,
                        "path_length_cells": int(length_cells)})
    g.meta["designable"] = np.ones_like(solid)
    return g


def path_length_estimate(grid: VoxelGrid, wire_m: float) -> float:
    """Electrical path length implied by the volume: ``L = V_mat / w^2``."""
    return float(grid.volume / wire_m ** 2)


# ---------------------------------------------------------------------------
# occlusion calibration on a unit cell
# ---------------------------------------------------------------------------
def unit_cell_escape(spec: OfficialSpec, h: float = 0.25e-3,
                     wire: float = 0.5e-3, pitch: float = 0.8e-3,
                     n_passes: int = 4, n_layers: int = 3,
                     T_K: float = 2900.0, n_rays: int = 256) -> dict:
    """Measure ``eta``: the share of band-1 emission that actually escapes.

    A bundle of parallel wires shadows itself, so the area that radiates is
    strictly smaller than the geometric area.  That factor cannot be guessed;
    it is measured on a patch small enough for the dense radiosity solve
    (a few passes over a few layers) and then applied to the full-length
    conductor.  Applying it to a *longer* conductor is an approximation -- the
    ends radiate more freely -- so the number is reported as a range, with the
    isolated-wire value (eta = 1) as the optimistic end.
    """
    from .radiation import RadiationModel

    L_patch = n_passes * (pitch) * 1.0
    g = boustrophedon(h, L_patch, 2.5e-3, n_layers * pitch,
                      wire, pitch, envelope="box",
                      electrode_radius=1.0e-3)
    r = RadiationModel(g, n_rays=n_rays, near_field_cells=2.0)
    sol = r.solve(np.full(g.shape, float(T_K)), spec.T_env_K, with_reference=True)
    A = float(r.areas.sum())
    f1 = float(materials.planck_band_fraction(T_K))
    sb = materials.SIGMA_SB * (T_K ** 4 - spec.T_env_K ** 4)
    ideal = materials.EMISSIVITY_BAND1 * f1 * sb * A
    geo = float(g.facets().total_area)
    return {
        "h_m": h, "n_passes": n_passes, "n_layers": n_layers,
        "wire_m": wire, "pitch_m": pitch,
        "fill_of_patch": float(wire / pitch) ** 2,
        "n_facets": int(r.n_facets),
        "area_model_m2": A,
        "area_raw_m2": geo,
        "self_view_mean": float(r.vf.mean_hit_fraction),
        "occlusion_loss_fraction": float(sol.occlusion_loss_fraction),
        "P_band1_W": sol.P_net_band1_W,
        "P_if_all_escapes_W": float(ideal),
        "eta_escape": float(sol.P_net_band1_W / ideal) if ideal else float("nan"),
        "note": ("eta is measured at the patch scale; a longer conductor "
                 "radiates relatively more from its ends, so eta_full >= eta"),
    }


# ---------------------------------------------------------------------------
# the scan
# ---------------------------------------------------------------------------
def feasibility_scan(spec: OfficialSpec,
                     wire_list=(0.3e-3, 0.4e-3, 0.5e-3, 0.6e-3, 0.8e-3, 1.0e-3),
                     eta_list=(1.0, 0.9, 0.7, 0.5),
                     envelopes=("cylinder", "box", "unbounded"),
                     fold: float = 1.0) -> dict:
    """Which (wire, envelope, occlusion) combinations are feasible at 100 V?

    ``feasible = energy balance holds AND the path fits AND the gap is at
    least one design voxel``.  The third condition is what turns the theory
    into a *design* statement: a wire that cannot be packed cannot exist.
    """
    rows = []
    for kind in envelopes:
        for w in wire_list:
            pack = max_path_in_envelope(spec, kind, w=w)
            L_pack = pack["path_length_m"]
            for eta in eta_list:
                st = wire_state(spec, L_pack, eta=eta, fold=fold)
                rows.append({
                    "envelope": kind, "wire_m": w, "eta": eta,
                    "path_length_m": L_pack,
                    "pitch_m": pack["pitch_m"],
                    "gap_voxels": pack["gap_voxels"],
                    "packable": pack["packable"],
                    "R_Ohm": st["R_Ohm"],
                    "P_100V_W": st["P_at_100V_W"],
                    "T_equilibrium_K": st["T_equilibrium_K"],
                    "P_over_capacity": st["P_over_capacity"],
                    "feasible": bool(st["feasible_by_energy_balance"]
                                     and pack["packable"]),
                })
    feas = [r for r in rows if r["feasible"]]
    best = None
    if feas:
        best = max(feas, key=lambda r: r["T_equilibrium_K"])
    return {
        "voltage_V": spec.voltage_V,
        "T_limit_K": spec.T_limit_K,
        "rows": rows,
        "n_feasible": len(feas),
        "n_total": len(rows),
        "best_margin_case": best,
        "label": "THEORY_NECESSARY_CONDITION",
        "note": ("a 'feasible' row is a NECESSARY condition met: the energy "
                 "balance closes at 100 V and the path is packable at the "
                 "design resolution. It is not a manufacturable design, and "
                 "nothing here has been solved as a 3-D field"),
    }
