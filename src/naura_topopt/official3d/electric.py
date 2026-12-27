"""P2 — 3-D DC conduction and Joule heating on the voxel mesh.

Governing equations (official, transcription §2 part_004)::

    div( sigma(T) grad V ) = 0
    Q_J = sigma(T) |grad V|^2

Discretisation: cell-centred finite volume, one unknown per material cell,
face conductance ``G = sigma_face * h`` (area ``h^2`` over distance ``h``,
harmonic mean of the two cell conductivities) so the discrete power identity
``sum(Q_J) = I * V`` holds exactly for the discrete solution, not just
approximately.  That identity is check V4 of the phase-9 verification suite.

Boundary conditions:
  * electrode A: ``V = +U/2`` on the pad cells of the ``z = 0`` face
  * electrode B: ``V = -U/2`` on the pad cells of the ``z = nz-1`` face
  * every other face: natural (zero normal current)

Floating material: only the connected component that touches an electrode
carries current.  Any other component is reported as electrically isolated and
gets ``Q = 0``; it is also a violation of official constraint (c) and the
caller is expected to mark the design infeasible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import materials
from .voxel import VoxelGrid

#: Unit tags.  Two objects in this code base carry a Joule-heating field, and
#: they do **not** use the same unit:
#:
#:   ``ElectricSolution.q_joule``  W per cell   (what the FV assembly produces)
#:   ``OperatingPoint.q_joule``    W / m^3      (what the thermal solvers eat)
#:
#: Passing one where the other is expected is a silent factor ``h^3`` error
#: (1.25e-10 at 0.5 mm) that turns a 2e8 W case into 0.024 W and still reports
#: "converged".  Both dataclasses therefore carry an explicit ``q_unit`` tag,
#: and the thermal solvers refuse a field whose tag is not ``W_PER_M3``.
W_PER_CELL = "W_per_cell"
W_PER_M3 = "W_per_m3"


@dataclass
class ElectricSolution:
    V: np.ndarray              # (n_active,) nodal potentials V
    idx: np.ndarray            # (nx,ny,nz) int, -1 outside the active set
    current_A: float
    power_W: float
    resistance_Ohm: float
    voltage_V: float
    q_joule: np.ndarray        # (nx,ny,nz) W per cell
    i_in_A: float
    i_out_A: float
    n_active: int
    n_floating_cells: int
    converged: bool = True
    note: str = ""
    #: 1-D "series of discs" reference, see :func:`series_resistance`
    series_resistance_Ohm: float = float("nan")
    #: unit of :attr:`q_joule`; never assume it, always read it
    q_unit: str = W_PER_CELL

    # -- unit-safe accessors ----------------------------------------------
    def q_volumetric(self, grid: "VoxelGrid") -> np.ndarray:
        """Same field expressed in W/m^3 (what the thermal solvers take)."""
        return self.q_joule / grid.h ** 3

    def q_per_cell(self) -> np.ndarray:
        """Same field expressed in W per cell (what this object stores)."""
        return self.q_joule

    def joule_integral_W(self, grid: "VoxelGrid") -> float:
        """Integrate the field: must equal ``power_W`` for a correct solution."""
        if self.q_unit == W_PER_CELL:
            return float(self.q_joule.sum())
        return float(self.q_volumetric(grid).sum() * grid.h ** 3)

    @property
    def three_d_excess(self) -> float:
        """How much the true 3-D resistance exceeds the 1-D series reference."""
        if not np.isfinite(self.series_resistance_Ohm) or self.series_resistance_Ohm <= 0:
            return float("nan")
        return self.resistance_Ohm / self.series_resistance_Ohm - 1.0

    @property
    def current_imbalance(self) -> float:
        denom = max(abs(self.i_in_A), abs(self.i_out_A), 1e-30)
        return abs(self.i_in_A - self.i_out_A) / denom

    @property
    def power_imbalance(self) -> float:
        """|sum Q_J - I*V| / (I*V).  Must be ~1e-14 for a correct assembly."""
        denom = max(abs(self.current_A * self.voltage_V), 1e-30)
        return abs(float(self.q_joule.sum()) - self.current_A * self.voltage_V) / denom


def _active_and_pads(grid: VoxelGrid):
    """Active (current-carrying) cells = component containing electrode A."""
    mask = grid.mask
    lab, n = grid.label_components()
    fixed = grid.meta.get("fixed")
    if fixed is None:
        fixed = np.zeros_like(mask)
    if n == 0:
        raise ValueError("empty structure: no material to solve")

    padA = np.zeros_like(mask)
    padA[:, :, 0] = fixed[:, :, 0] & mask[:, :, 0]
    if not padA.any():
        padA[:, :, 0] = mask[:, :, 0]
    padB = np.zeros_like(mask)
    padB[:, :, -1] = fixed[:, :, -1] & mask[:, :, -1]
    if not padB.any():
        padB[:, :, -1] = mask[:, :, -1]

    labs = np.unique(lab[padA])
    labs = labs[labs > 0]
    if labs.size == 0:
        raise ValueError("electrode A does not touch any material")
    active = np.isin(lab, labs) & mask
    floating = int(mask.sum() - active.sum())
    if not (padB & active).any():
        raise ValueError("electrode B is not connected to electrode A "
                         "(open circuit): the structure does not conduct")
    return active, padA & active, padB & active, floating


def solve_electric(grid: VoxelGrid, voltage: float,
                   T: np.ndarray | None = None,
                   sigma_scale: float = 1.0) -> ElectricSolution:
    """Solve the DC conduction problem and return potentials + Joule heat.

    Parameters
    ----------
    grid
        Voxel structure (already coarsened to the solver mesh).
    voltage
        Applied DC voltage between the two electrodes, in volts.  The solver is
        linear so the magnitude only scales ``I`` and ``Q``; it never changes
        the geometry or the resistance.
    T
        Cell temperature field in K used to evaluate ``sigma(T)``.  ``None``
        means isothermal at 300 K.
    sigma_scale
        Multiplicative factor on ``sigma``, used only by the verification
        suite to check the analytic ``R = rho L / A`` limit.
    """
    mask = grid.mask
    active, padA, padB, floating = _active_and_pads(grid)
    nx, ny, nz = mask.shape
    h = grid.h

    idx = -np.ones(mask.shape, dtype=np.int64)
    idx[active] = np.arange(int(active.sum()))
    n = int(active.sum())

    if T is None:
        sig = np.full(mask.shape, materials.sigma_e(300.0) * sigma_scale)
    else:
        sig = materials.sigma_e(np.asarray(T, dtype=float)) * sigma_scale
    sig = np.where(active, sig, 0.0)

    rows, cols, vals = [], [], []

    def add_pair(a_idx, b_idx, g):
        rows.append(a_idx); cols.append(b_idx); vals.append(-g)
        rows.append(b_idx); cols.append(a_idx); vals.append(-g)
        rows.append(a_idx); cols.append(a_idx); vals.append(g)
        rows.append(b_idx); cols.append(b_idx); vals.append(g)

    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax] = slice(0, -1)
        b[ax] = slice(1, None)
        a, b = tuple(a), tuple(b)
        both = active[a] & active[b]
        if not both.any():
            continue
        sa = sig[a][both]
        sb = sig[b][both]
        gm = h * 2.0 * sa * sb / np.maximum(sa + sb, 1e-300)
        ia = idx[a][both]
        ib = idx[b][both]
        rows.append(ia); cols.append(ib); vals.append(-gm)
        rows.append(ib); cols.append(ia); vals.append(-gm)
        rows.append(ia); cols.append(ia); vals.append(gm)
        rows.append(ib); cols.append(ib); vals.append(gm)

    A = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()

    VA, VB = +0.5 * voltage, -0.5 * voltage
    dirichlet = np.zeros(n, dtype=bool)
    Vfixed = np.zeros(n, dtype=float)
    ia = idx[padA]
    ib = idx[padB]
    dirichlet[ia] = True
    Vfixed[ia] = VA
    dirichlet[ib] = True
    Vfixed[ib] = VB
    if not dirichlet.any():
        raise ValueError("no Dirichlet electrode cells found")

    free = ~dirichlet
    V = np.zeros(n)
    V[dirichlet] = Vfixed[dirichlet]
    A_ff = A[free][:, free]
    A_fd = A[free][:, dirichlet]
    rhs = -A_fd @ Vfixed[dirichlet]
    lu = splu(A_ff.tocsc())
    V[free] = lu.solve(rhs)
    if not np.all(np.isfinite(V[free])):
        raise RuntimeError("electric solve produced non-finite potentials")

    # ---- currents: sum the flux over every face leaving the electrode pads ---
    def pad_current(pad_mask, sign):
        tot = 0.0
        Va = V[idx[pad_mask]]
        for ax in range(3):
            for step in (-1, 1):
                sl_src = [slice(None)] * 3
                sl_dst = [slice(None)] * 3
                rng = slice(0, -1) if step == 1 else slice(1, None)
                sl_src[ax] = rng
                sl_dst[ax] = slice(1, None) if step == 1 else slice(0, -1)
                src_pad = pad_mask[tuple(sl_src)]
                dst_act = active[tuple(sl_dst)]
                pair = src_pad & dst_act
                if not pair.any():
                    continue
                sa = sig[tuple(sl_src)][pair]
                sb = sig[tuple(sl_dst)][pair]
                g = h * 2.0 * sa * sb / np.maximum(sa + sb, 1e-300)
                isrc = idx[tuple(sl_src)][pair]
                idst = idx[tuple(sl_dst)][pair]
                other = dirichlet[idst]
                # only faces leaving the pad into a *free* cell carry net current
                keep = ~other
                if keep.any():
                    dV = V[isrc][keep] - V[idst][keep]
                    tot += float((g[keep] * dV).sum())
        return tot * sign

    i_in = abs(pad_current(padA, +1.0))
    i_out = abs(pad_current(padB, -1.0))
    current = 0.5 * (i_in + i_out)

    # ---- Joule heat per cell, face-wise (exactly conservative) --------------
    q = np.zeros(mask.shape)
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax] = slice(0, -1)
        b[ax] = slice(1, None)
        a, b = tuple(a), tuple(b)
        both = active[a] & active[b]
        if not both.any():
            continue
        sa = sig[a][both]
        sb = sig[b][both]
        gm = h * 2.0 * sa * sb / np.maximum(sa + sb, 1e-300)
        ia = idx[a][both]
        ib = idx[b][both]
        dv = V[ia] - V[ib]
        p = gm * dv ** 2
        # half to each side: the face is shared, so this splits the dissipation
        q[a][both] += 0.5 * p
        q[b][both] += 0.5 * p

    power = float(q.sum())
    R = abs(voltage) / current if current > 1e-300 else float("inf")
    try:
        R_series = series_resistance(grid, 300.0 if T is None else float(np.mean(T[mask])),
                                     sigma_scale)
    except Exception:                                   # pragma: no cover - defensive
        R_series = float("nan")
    return ElectricSolution(
        V=V, idx=idx, current_A=current, power_W=power, resistance_Ohm=R,
        voltage_V=voltage, q_joule=q, i_in_A=i_in, i_out_A=i_out,
        n_active=n, n_floating_cells=floating,
        note=("floating material present: official constraint (c) violated"
              if floating else ""),
        series_resistance_Ohm=R_series)


def analytic_resistance(spec, T: float = 300.0) -> float:
    """``R = rho_e(T) * H / A`` for the initial solid billet."""
    return materials.rho_e(T) * spec.height_m / spec.end_area_m2


def layer_overlaps(grid: VoxelGrid) -> np.ndarray:
    """Number of faces shared by consecutive ``z`` layers (exact cell overlap)."""
    m = grid.mask
    return (m[:, :, :-1] & m[:, :, 1:]).sum(axis=(0, 1)).astype(float)


def series_resistance(grid: VoxelGrid, T: float = 300.0,
                      sigma_scale: float = 1.0) -> float:
    """One-dimensional "series of discs" resistance ``sum dz / (sigma A(z))``.

    This is the resistance a structure would have if every ``z`` cross-section
    were an equipotential, i.e. if the current density were uniform over each
    section.  It requires no linear solve, so it is a cheap *lower* reference
    for the true 3-D resistance: forcing current to turn into a constriction
    adds dissipation on top of it, and the excess grows with the square of the
    area slope.

    For a straight prismatic rod it is exact.  For a barrel it reproduces the
    closed form ``rho H / (pi R^2 sqrt(1-a^2))`` up to the rasterisation error
    and therefore serves as the geometric check that the 3-D solver is *not*
    allowed to replace.
    """
    ov = np.maximum(layer_overlaps(grid), 1.0)
    sig = float(materials.sigma_e(T)) * sigma_scale
    return float((grid.h / (sig * ov * grid.h ** 2)).sum())


def low_voltage_diagnostic_voltage(p_target_W: float, R_ohm: float) -> float:
    """Voltage that dissipates ``p_target_W`` -- used ONLY for diagnostics.

    The official 100 V is never replaced by this value in any reported
    operating point; it is used to build a well-conditioned verification case.
    """
    return float(np.sqrt(max(p_target_W, 0.0) * max(R_ohm, 1e-300)))
