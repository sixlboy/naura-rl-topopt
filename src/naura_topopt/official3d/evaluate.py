"""P6 — one unified evaluation for any 3-D structure.

The eight quantities below are the ones the official statement actually scores
or constrains; every structure in phase 9 is measured with this same function
so that comparisons are like-for-like.

============================  ===========================================
quantity                      official basis
============================  ===========================================
band-1 net radiative power    "0-3 微米波段内的净辐射功率尽可能大"
total radiative power         "整个生命周期内的平均辐射功率尽可能大"
steady peak temperature       "稳态...温度均应小于 3000°C"
transient peak temperature    "瞬态温度均应小于 3000°C"
temperature uniformity        advanced task 1
evaporation / life            "任意特征尺度变化 >= 20% 认为失效"
volume                        "体积应与原材料体积严格相等"
connectivity + electrodes     "避免孤立碎片" / "电极相对位置不变"
============================  ===========================================

Cost (wall-clock seconds per evaluation) is recorded too, because the official
iteration budget of 500 only means something together with it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import evaporate
from . import materials
from .coupled import (DIAGNOSTIC, OperatingPoint, solve_operating_point,
                      solve_prescribed_power)
from .spec import OfficialSpec
from .voxel import VoxelGrid


@dataclass
class StructureMetrics:
    name: str
    label: str
    volume_m3: float
    volume_error: float
    n_components: int
    n_isolated_cells: int
    connectivity_ok: bool
    min_feature_fraction: float
    area_m2: float
    resistance_Ohm: float
    power_W: float
    voltage_V: float
    T_max_K: float
    T_max_C: float
    T_min_K: float
    T_mean_K: float
    T_std_K: float
    uniformity_std_over_mean: float
    uniformity_span_K: float
    P_rad_band1_W: float
    P_rad_total_W: float
    occlusion_loss_fraction: float
    evaporation_rate_kg_s: float
    life_h_range: tuple[float, float] | None
    within_temperature_limit: bool
    seconds: float
    status: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["life_h_range"] = list(self.life_h_range) if self.life_h_range else None
        return d

    def row(self) -> dict:
        """Flat row for markdown tables."""
        return {
            "name": self.name,
            "P_03 [W]": f"{self.P_rad_band1_W:.2f}",
            "P_rad [W]": f"{self.P_rad_total_W:.2f}",
            "T_max [K]": f"{self.T_max_K:.0f}",
            "T_std [K]": f"{self.T_std_K:.1f}",
            "R [Ohm]": f"{self.resistance_Ohm:.3e}",
            "P_J [W]": f"{self.power_W:.2e}",
            "V [m3]": f"{self.volume_m3*1e9:.1f}",
            "conn": "OK" if self.connectivity_ok else "FAIL",
            "status": self.status,
        }


def evaluate_structure(grid: VoxelGrid, spec: OfficialSpec, name: str,
                       voltage: float | None = None,
                       power_W: float | None = None,
                       n_rays: int = 64,
                       transient_cap_K: float | None = None) -> StructureMetrics:
    """Evaluate one structure either at a voltage or at a prescribed power.

    Exactly one of ``voltage`` / ``power_W`` must be given.  ``power_W`` switches
    the run to ``DIAGNOSTIC_NOT_OFFICIAL`` mode.
    """
    t0 = time.perf_counter()
    if (voltage is None) == (power_W is None):
        raise ValueError("give exactly one of voltage / power_W")
    notes: list[str] = []

    if power_W is not None:
        op: OperatingPoint = solve_prescribed_power(grid, spec, power_W, n_rays=n_rays)
        label = DIAGNOSTIC
        notes.append(f"prescribed power {power_W:.1f} W; equivalent U = {op.voltage_V:.3f} V")
    else:
        U = spec.voltage_V if voltage is None else float(voltage)
        op = solve_operating_point(grid, spec, U, n_rays=n_rays)
        label = "OFFICIAL_VOLTAGE" if abs(U - spec.voltage_V) < 1e-12 else "NON_OFFICIAL_VOLTAGE"
        if label != "OFFICIAL_VOLTAGE":
            notes.append(f"applied voltage {U:.4g} V differs from the official 100 V")

    sizes = grid.component_sizes()
    iso = grid.isolated_cells()
    conn_ok = bool(sizes.size == 1 and iso == 0)
    if not conn_ok:
        notes.append("official constraint (c) violated: isolated material present")
    if op.T_max_K > spec.T_limit_K:
        notes.append("official constraint (b) violated: T_max above 3000 degC")

    # transient peak only if a cap is requested (expensive)
    if transient_cap_K is not None and op.q_joule is not None:
        from . import thermal as th
        from .radiation import RadiationModel
        rad = RadiationModel(grid, n_rays=n_rays)
        tr = th.solve_transient(grid, op.q_joule, rad, T_env=spec.T_env_K,
                                t_end=120.0, dt=2.0, T_init=op.T_max_K,
                                T_cap_K=transient_cap_K, max_steps=200,
                                q_unit=op.q_unit)
        hist = tr["history"]["T_max"]
        if hist and hist[-1] > op.T_max_K * 1.05:
            notes.append(f"transient overshoot to {hist[-1]:.0f} K")

    facets = grid.facets()
    ml = evaporate.mass_loss_rate(grid, op.T, facets) if op.T is not None else None
    life = None
    if ml is not None and ml.rate_kg_s > 0:
        lc = evaporate.lifetime_candidates(grid, spec, op.T, facets)
        life = (lc["time_h_min"], lc["time_h_max"])

    Tm = op.T[grid.mask] if op.T is not None else np.array([np.nan])
    return StructureMetrics(
        name=name, label=label,
        volume_m3=grid.volume,
        volume_error=grid.volume / spec.volume_m3 - 1.0,
        n_components=int(sizes.size), n_isolated_cells=int(iso),
        connectivity_ok=conn_ok,
        min_feature_fraction=grid.thin_fraction(1),
        area_m2=op.area_m2,
        resistance_Ohm=op.resistance_Ohm, power_W=op.power_W,
        voltage_V=op.voltage_V,
        T_max_K=op.T_max_K, T_max_C=op.T_max_C,
        T_min_K=op.T_min_K, T_mean_K=op.T_mean_K, T_std_K=op.T_std_K,
        uniformity_std_over_mean=op.T_std_K / max(abs(op.T_mean_K), 1e-30),
        uniformity_span_K=op.T_max_K - op.T_min_K,
        P_rad_band1_W=op.P_rad_band1_W, P_rad_total_W=op.P_rad_W,
        occlusion_loss_fraction=op.occlusion_loss_fraction,
        evaporation_rate_kg_s=ml.rate_kg_s if ml else float("nan"),
        life_h_range=life,
        within_temperature_limit=bool(op.T_max_K <= spec.T_limit_K),
        seconds=time.perf_counter() - t0,
        status=op.status, notes=notes + ([op.note] if op.note else []))


# ---------------------------------------------------------------------------
# canonical structures for the phase-9 baseline
# ---------------------------------------------------------------------------
def canonical_structures(spec: OfficialSpec,
                         solve_resolution_m: float | None = None,
                         amplitudes=(0.5, -0.5, 0.8)) -> list[tuple[str, VoxelGrid]]:
    """Volume-preserving 3-D shapes used to exercise the whole chain.

    These are *not* optimised designs and none of them is a target shape.  The
    barrel family is used because its volume is exactly the billet volume for
    any amplitude and its DC resistance is known in closed form, so every
    number it produces can be checked rather than trusted.

    **Every structure is built on the official 0.1 mm design lattice and then
    projected onto the exact integer cell count of the billet**, so the volume
    constraint ``n_cells == n_billet`` holds by construction rather than
    approximately.  Only afterwards is the shape coarsened to the solver mesh,
    which is what the task means by keeping the design resolution and the
    physics mesh apart.  The reported volume error is therefore the
    *coarsening* error, not a modelling error.
    """
    from . import voxel as V
    hd = spec.design_resolution_m
    hs = spec.solve_resolution_m if solve_resolution_m is None else solve_resolution_m
    env = V.cylinder_envelope(hd, spec.diameter_m, spec.height_m,
                              spec.envelope_diameter_m, spec.electrode_radius_m)
    ref = V.solid_cylinder(hd, spec.diameter_m, spec.height_m,
                           spec.envelope_diameter_m, spec.electrode_radius_m)
    n_target = int(ref.n_cells)

    out: list[tuple[str, VoxelGrid]] = []
    specs = [("billet_a0.00", 0.0)] + [(f"barrel_a{a:+.2f}", a) for a in amplitudes]
    for name, a in specs:
        raw = V.barrel(hd, spec.diameter_m, spec.height_m, a,
                       spec.envelope_diameter_m, spec.electrode_radius_m)
        proj, rep = raw.match_cell_count(n_target, envelope=env,
                                        freeze=raw.meta.get("fixed"))
        proj.meta["label"] = name
        proj.meta["design_cells"] = n_target
        proj.meta["volume_projection"] = rep
        k = int(round(hs / hd))
        g = proj.coarsen(k) if k > 1 else proj.copy()
        g.meta["label"] = name
        g.meta["design_cells"] = n_target
        g.meta["volume_projection"] = rep
        out.append((name, g))
    return out
