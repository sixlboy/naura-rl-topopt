"""P3a — surface radiation: ray-traced view factors + two-band radiosity.

The official statement asks for two separate things that are easy to conflate:

1. a **spectral split** of the emissivity (0.35 below 3 um, 0.15 above), and
2. a **net** 0-3 um power that has already deducted what the structure
   re-absorbs because it shadows itself ("须考虑结构自身对其发出辐射的遮挡
   引起的净出射辐射功率下降").

So the code does not sum local surface fluxes and call it escaping power.
It solves the radiosity system on the *actual* geometry::

    J_i      = E_i + (1 - alpha_i) G_i
    G_i      = sum_j F_ij J_j + F_i,env * sigma T_env^4
    q_net,i  = (E_i - alpha_i G_i) A_i

with ``F_ij`` obtained by cosine-weighted ray shooting against the voxel
structure, so a facet that is shadowed simply has a smaller ``sum_j F_ij``.
``sum_i q_net,i`` is then the power that actually crosses the bounding surface,
which is exactly the official statistical definition.

Two bands are solved separately with ``alpha_b = eps_b`` (Kirchhoff).  Because
the geometry-only view factors do not depend on wavelength, the same ``F`` is
reused for both bands -- this is the standard band model and is exact for the
step emissivity the official text specifies.

Electrode contact faces are adiabatic (they are current injection points, not
radiators) but they still **block** radiation: a ray that hits one is counted
as absorbed by the enclosure rather than as escaping.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from . import materials
from .voxel import FacetSet, VoxelGrid

__all__ = ["ViewFactorResult", "build_view_factors", "RadiationModel",
           "RadiationSolution", "radiating_facets"]


# ---------------------------------------------------------------------------
# which facets radiate
# ---------------------------------------------------------------------------
def electrode_face_mask(grid: VoxelGrid, facets: FacetSet) -> np.ndarray:
    """True for facets that sit on an electrode contact pad (blocked, adiabatic).

    The pad is the ``fixed`` region of the end layers, so the contact face is
    the outermost axial facet owned by a fixed cell.
    """
    fixed = grid.meta.get("fixed")
    if fixed is None:
        return np.zeros(len(facets), dtype=bool)
    nz = grid.shape[2]
    c = facets.cells
    on_fixed = fixed[c[:, 0], c[:, 1], c[:, 2]]
    axial = facets.axis == 2
    end = ((facets.sign < 0) & (c[:, 2] == 0)) | ((facets.sign > 0) & (c[:, 2] == nz - 1))
    return on_fixed & axial & end


def radiating_facets(grid: VoxelGrid, area_model: str = "subcell",
                     coarea_sigma: float = 0.7):
    """Return ``(all_facets, free_mask)``: every facet plus which ones radiate."""
    f = grid.facets(area_model=area_model, coarea_sigma=coarea_sigma)
    blocked = electrode_face_mask(grid, f)
    return f, ~blocked


@dataclass
class ViewFactorResult:
    F: np.ndarray            # (Nf, Nf) float, F[i,j] = view factor i -> j
    F_env: np.ndarray        # (Nf,) to the black enclosure
    n_rays: int
    n_facets: int
    hit_fraction: float
    seconds: float
    method: str = "cosine-weighted ray shooting, DDA voxel traversal"

    @property
    def row_sum_error(self) -> float:
        row = (np.asarray(self.F.sum(axis=1)).ravel()
               if sp.issparse(self.F) else self.F.sum(axis=1))
        s = row + self.F_env
        return float(np.max(np.abs(s - 1.0)))

    @property
    def mean_hit_fraction(self) -> float:
        """Mean share of rays that land on the structure (0 = convex body)."""
        row = (np.asarray(self.F.sum(axis=1)).ravel()
               if sp.issparse(self.F) else self.F.sum(axis=1))
        return float(np.mean(row))

    @property
    def is_sparse(self) -> bool:
        return bool(sp.issparse(self.F))


def _hemisphere_basis(normals: np.ndarray):
    """Orthonormal tangent pair for each axis-aligned normal."""
    t1 = np.zeros_like(normals)
    t2 = np.zeros_like(normals)
    ax = np.argmax(np.abs(normals), axis=1)
    for a in (0, 1, 2):
        m = ax == a
        if not m.any():
            continue
        if a == 0:
            t1[m] = (0.0, 1.0, 0.0)
            t2[m] = (0.0, 0.0, 1.0)
        elif a == 1:
            t1[m] = (1.0, 0.0, 0.0)
            t2[m] = (0.0, 0.0, 1.0)
        else:
            t1[m] = (1.0, 0.0, 0.0)
            t2[m] = (0.0, 1.0, 0.0)
    return t1, t2


def build_view_factors(grid: VoxelGrid, facets: FacetSet,
                       free_mask: np.ndarray | None = None,
                       n_rays: int = 64, seed: int = 0,
                       max_dense_facets: int = 9000,
                       near_field_cells: float = 2.0,
                       far_field_cells: float = 0.0) -> ViewFactorResult:
    """Monte-Carlo view factors by cosine-weighted ray shooting.

    Each radiating facet shoots ``n_rays`` cosine-distributed rays over its
    outward hemisphere.  The first solid cell hit identifies the receiving
    facet; if a ray leaves the envelope, or lands on a blocked (electrode)
    face, it counts towards ``F_env`` -- the room-temperature blackbody that
    encloses the part.

    Because the sampling distribution is cosine weighted, ``F_ij`` is simply
    the fraction of rays from ``i`` that hit ``j``; no extra cosine kernel is
    needed.  The matrix is then symmetrised with the exact reciprocity
    ``A_i F_ij = A_j F_ji`` and rows are renormalised, which removes the
    Monte-Carlo noise that would otherwise break the energy balance.

    Near-field cutoff
    -----------------
    A voxel surface is a staircase, and two facets that belong to one step face
    each other across a notch that is one voxel wide.  That mutual view is a
    discretisation artefact, not a property of the smooth part: measured on a
    convex cylinder it is ~15 % of the hemisphere and, unlike every other
    discretisation error, it does **not** vanish under refinement (the local
    step geometry is self-similar).  Rays that land closer than
    ``near_field_cells * h`` are therefore counted as escaping, which is
    equivalent to saying "features at the scale of one voxel are not resolved
    by the discretisation".  The cutoff is verified in
    ``verify.check_occlusion``: it leaves the 4 mm plate-to-plate view factor
    unchanged and still forces the shielded-plate case to zero.  Set
    ``near_field_cells=0`` to disable it and see the raw artefact.

    Far-field truncation
    -------------------
    ``far_field_cells > 0`` additionally drops pairs whose centres are farther
    apart than that, and returns ``F`` as a **sparse** matrix.  That turns the
    radiosity solve from an ``O(N^3)`` dense factorisation into a sparse one,
    which is what makes a many-pass folded conductor (10^4 facets) solvable at
    all.  It is an *approximation*: a deep channel whose opposite walls are many
    voxels apart is genuinely occluded and truncation would let that radiation
    escape.  It is therefore only allowed where verified against the dense
    model -- see ``audit.check_truncation``.
    """
    t0 = time.perf_counter()
    nf_all = len(facets)
    if free_mask is None:
        free_mask = np.ones(nf_all, dtype=bool)
    free_ids = np.flatnonzero(free_mask)
    nf = int(free_ids.size)
    if nf == 0:
        return ViewFactorResult(np.zeros((0, 0)), np.zeros(0), n_rays, 0, 0.0, 0.0)
    if nf > max_dense_facets and far_field_cells <= 0:
        raise ValueError(
            f"{nf} radiating facets exceeds the dense radiosity limit "
            f"({max_dense_facets}). Use a coarser radiation mesh: the view "
            f"factor matrix is O(N^2) and a dense solve is the honest choice "
            f"below this limit. (The official 0.1 mm is the DESIGN resolution, "
            f"not necessarily the radiation mesh.) For a validated sparse "
            f"model pass far_field_cells>0.")

    rng = np.random.default_rng(seed)
    mask = grid.mask
    nx, ny, nz = mask.shape
    h = grid.h
    origin = np.array(grid.origin)

    # face lookup: (nx,ny,nz,6) -> global facet id
    lut = -np.ones((nx, ny, nz, 6), dtype=np.int32)
    flat = np.ravel_multi_index(facets.cells.T, mask.shape)
    code = facets.axis * 2 + (facets.sign > 0).astype(int)
    lut[np.unravel_index(flat, mask.shape) + (code,)] = np.arange(nf_all, dtype=np.int32)
    # local id for radiating facets, -1 for blocked
    remap = -np.ones(nf_all, dtype=np.int32)
    remap[free_ids] = np.arange(nf, dtype=np.int32)

    sub = _subset(facets, free_ids)
    t1, t2 = _hemisphere_basis(sub.normals)
    nrm = sub.normals

    N = nf * n_rays
    fid = np.repeat(np.arange(nf), n_rays)
    u1 = rng.random(N)
    u2 = rng.random(N)
    r = np.sqrt(u1)
    phi = 2.0 * np.pi * u2
    d = (r[:, None] * (np.cos(phi)[:, None] * t1[fid]
                       + np.sin(phi)[:, None] * t2[fid])
         + np.sqrt(np.maximum(0.0, 1.0 - u1))[:, None] * nrm[fid])
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-300
    o = sub.centers[fid] + 1e-4 * h * nrm[fid]

    cell = np.floor((o - origin) / h).astype(np.int64)
    # a facet that sits on the outer boundary of the grid starts outside it;
    # keep it, but launch it as an immediate escape instead of clamping the
    # origin back inside the solid (which would fake a self-hit).
    outside_start = ((cell[:, 0] < 0) | (cell[:, 0] >= nx) |
                     (cell[:, 1] < 0) | (cell[:, 1] >= ny) |
                     (cell[:, 2] < 0) | (cell[:, 2] >= nz))
    np.clip(cell, 0, np.array([nx - 1, ny - 1, nz - 1]), out=cell)
    step = np.sign(d).astype(np.int64)
    step[step == 0] = 1
    with np.errstate(divide="ignore", invalid="ignore"):
        t_delta = np.where(np.abs(d) > 1e-15, h / np.abs(d), np.inf)
        nxt = origin + (cell + (step > 0)) * h
        t_max = np.where(np.abs(d) > 1e-15, (nxt - o) / d, np.inf)

    alive = ~outside_start
    hit_id = np.full(N, -1, dtype=np.int64)   # -1 -> enclosure
    arange = np.arange(N)
    local_rows = None
    max_steps = 2 * (nx + ny + nz) + 8
    for _ in range(max_steps):
        if not alive.any():
            break
        a = arange[alive]
        local_rows = np.arange(a.size)
        ax = np.argmin(t_max[a], axis=1)
        c = cell[a]
        c[local_rows, ax] += step[a, ax]
        t_max[a, ax] += t_delta[a, ax]
        inside = ((c[:, 0] >= 0) & (c[:, 0] < nx) &
                  (c[:, 1] >= 0) & (c[:, 1] < ny) &
                  (c[:, 2] >= 0) & (c[:, 2] < nz))
        if (~inside).any():
            alive[a[~inside]] = False
        if inside.any():
            ai = a[inside]
            ci = c[inside]
            axs = ax[inside]
            solid = mask[ci[:, 0], ci[:, 1], ci[:, 2]]
            if solid.any():
                bi = ai[solid]
                cc = ci[solid]
                sgn = step[bi, axs[solid]]
                code_in = axs[solid] * 2 + (sgn < 0).astype(int)
                fidx = lut[cc[:, 0], cc[:, 1], cc[:, 2], code_in]
                local = np.where(fidx >= 0, remap[np.maximum(fidx, 0)], -1)
                if near_field_cells > 0 or far_field_cells > 0:
                    good = local >= 0
                    if good.any():
                        gi = np.flatnonzero(good)
                        d2 = np.sum((sub.centers[local[gi]]
                                     - sub.centers[fid[bi[gi]]]) ** 2, axis=1)
                        cut = local[gi]
                        if near_field_cells > 0:
                            cut[d2 < (near_field_cells * h) ** 2] = -1
                        if far_field_cells > 0:
                            cut[d2 > (far_field_cells * h) ** 2] = -1
                        local[gi] = cut
                hit_id[bi] = local
                alive[bi] = False
        cell[a] = c

    hits = hit_id >= 0
    A = sub.areas

    if far_field_cells > 0:
        # sparse path: only pairs within the truncation radius are kept
        counts = sp.coo_matrix(
            (np.ones(int(hits.sum())), (fid[hits], hit_id[hits])),
            shape=(nf, nf)).tocsr()
        F = counts.multiply(1.0 / float(n_rays)).tocsr()
        F.setdiag(0.0)
        F.eliminate_zeros()
        AF = sp.diags(A) @ F
        AF = 0.5 * (AF + AF.T)
        F = (sp.diags(1.0 / A) @ AF).tocsr()
        F.setdiag(0.0)
        F.eliminate_zeros()
        F_env = np.clip(1.0 - np.asarray(F.sum(axis=1)).ravel(), 0.0, 1.0)
        return ViewFactorResult(F=F, F_env=F_env, n_rays=n_rays, n_facets=nf,
                                hit_fraction=float(hits.mean()),
                                seconds=time.perf_counter() - t0,
                                method=("cosine-weighted ray shooting, DDA voxel "
                                        f"traversal, truncated at "
                                        f"{far_field_cells:g} cells"))

    counts = np.zeros((nf, nf), dtype=np.float64)
    np.add.at(counts, (fid[hits], hit_id[hits]), 1.0)
    F = counts / float(n_rays)
    np.fill_diagonal(F, 0.0)
    F_env = np.clip(1.0 - F.sum(axis=1), 0.0, 1.0)

    AF = F * A[:, None]
    AF = 0.5 * (AF + AF.T)
    F = AF / A[:, None]
    np.fill_diagonal(F, 0.0)
    F_env = np.clip(1.0 - F.sum(axis=1), 0.0, 1.0)

    return ViewFactorResult(F=F, F_env=F_env, n_rays=n_rays, n_facets=nf,
                            hit_fraction=float(hits.mean()),
                            seconds=time.perf_counter() - t0)


def _subset(f: FacetSet, ids: np.ndarray) -> FacetSet:
    return FacetSet(f.cells[ids], f.axis[ids], f.sign[ids], f.centers[ids],
                    f.normals[ids], f.areas[ids], f.h, f.shape)


@dataclass
class RadiationSolution:
    q_net_W: np.ndarray          # (Nf,) net radiative loss per facet, W
    q_net_band1_W: np.ndarray    # 0-3 um band
    q_net_band2_W: np.ndarray
    emissive_W: np.ndarray       # (Nf,) total emitted, W
    emissive_band1_W: np.ndarray
    irradiation_W: np.ndarray    # (Nf,) alpha*G*A
    radiosity_W: np.ndarray
    P_net_W: float
    P_net_band1_W: float
    P_net_band2_W: float
    P_emit_W: float
    P_emit_band1_W: float
    P_absorbed_W: float
    occlusion_loss_W: float
    occlusion_loss_fraction: float
    eps_eff_band1: float
    T_facet_K: np.ndarray

    def summary(self) -> dict:
        out = {}
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                continue
            out[k] = float(v)
        return out


class RadiationModel:
    """Two-band radiosity on a fixed geometry (LU factorisations cached)."""

    def __init__(self, grid: VoxelGrid, n_rays: int = 64, seed: int = 0,
                 occlude: bool = True, facets: FacetSet | None = None,
                 free_mask: np.ndarray | None = None,
                 near_field_cells: float = 2.0,
                 far_field_cells: float = 0.0,
                 max_dense_facets: int = 9000,
                 area_model: str = "subcell",
                 coarea_sigma: float = 0.7):
        self.grid = grid
        if facets is None:
            facets, free_mask = radiating_facets(grid, area_model=area_model,
                                                 coarea_sigma=coarea_sigma)
        self.all_facets = facets
        if free_mask is None:
            free_mask = np.ones(len(facets), dtype=bool)
        self.occlude = bool(occlude)
        self.facets = _subset(facets, np.flatnonzero(free_mask))
        self.n_facets = len(self.facets)
        self.far_field_cells = float(far_field_cells)

        if occlude:
            self.vf = build_view_factors(grid, facets, free_mask,
                                         n_rays=n_rays, seed=seed,
                                         near_field_cells=near_field_cells,
                                         far_field_cells=far_field_cells,
                                         max_dense_facets=max_dense_facets)
            self.F = self.vf.F
            self.F_env = self.vf.F_env
        else:
            self.vf = ViewFactorResult(np.zeros((self.n_facets, self.n_facets)),
                                       np.ones(self.n_facets), 0, self.n_facets,
                                       0.0, 0.0)
            self.F = self.vf.F
            self.F_env = self.vf.F_env
        self._lu = {}
        self._prepare()

    def _prepare(self) -> None:
        """Factor the radiosity matrix, dense or sparse depending on F."""
        if sp.issparse(self.F):
            from scipy.sparse.linalg import splu
            for band, eps in ((1, materials.EMISSIVITY_BAND1),
                              (2, materials.EMISSIVITY_BAND2)):
                M = (sp.eye(self.n_facets, format="csc")
                     - (1.0 - eps) * self.F.tocsc())
                self._lu[band] = splu(M, permc_spec="COLAMD")
            return
        from scipy.linalg import lu_factor
        for band, eps in ((1, materials.EMISSIVITY_BAND1),
                          (2, materials.EMISSIVITY_BAND2)):
            M = np.eye(self.n_facets) - (1.0 - eps) * self.F
            self._lu[band] = lu_factor(M, check_finite=False)

    @property
    def areas(self) -> np.ndarray:
        return self.facets.areas

    @property
    def total_area(self) -> float:
        return float(self.facets.areas.sum())

    def _band_emission(self, T: np.ndarray):
        f = materials.planck_band_fraction(T)
        sb = materials.SIGMA_SB * np.maximum(T, 0.0) ** 4
        return materials.EMISSIVITY_BAND1 * f * sb, materials.EMISSIVITY_BAND2 * (1.0 - f) * sb

    def _solve_band(self, band: int, E: np.ndarray, T_env: float):
        from scipy.linalg import lu_solve
        eps = (materials.EMISSIVITY_BAND1 if band == 1
               else materials.EMISSIVITY_BAND2)
        f_env = float(materials.planck_band_fraction(T_env))
        f_env = f_env if band == 1 else 1.0 - f_env
        g = self.F_env * materials.SIGMA_SB * T_env ** 4 * f_env
        rhs = E + (1.0 - eps) * g
        if sp.issparse(self.F):
            J = self._lu[band].solve(rhs)
            G = self.F @ J + g
        else:
            J = lu_solve(self._lu[band], rhs, check_finite=False)
            G = self.F @ J + g
        return J, np.asarray(G).ravel(), (E - eps * np.asarray(G).ravel()) * self.areas

    def solve(self, T_cell: np.ndarray, T_env: float = 300.0,
              with_reference: bool = True) -> RadiationSolution:
        """Radiate from a cell temperature field."""
        Tf = np.asarray(T_cell, dtype=float)[
            self.facets.cells[:, 0], self.facets.cells[:, 1], self.facets.cells[:, 2]]
        e1, e2 = self._band_emission(Tf)
        A = self.areas
        J1, G1, q1 = self._solve_band(1, e1, T_env)
        J2, G2, q2 = self._solve_band(2, e2, T_env)
        q = q1 + q2
        P_emit = float(((e1 + e2) * A).sum())
        P_abs = float((materials.EMISSIVITY_BAND1 * G1 * A).sum()
                      + (materials.EMISSIVITY_BAND2 * G2 * A).sum())

        if with_reference and self.occlude and self.n_facets > 1:
            f1 = materials.planck_band_fraction(Tf)
            f1_env = float(materials.planck_band_fraction(T_env))
            e1_bb = materials.SIGMA_SB * np.maximum(Tf, 0.0) ** 4 * f1
            g_env1 = materials.SIGMA_SB * T_env ** 4 * f1_env
            p_ref1 = float((materials.EMISSIVITY_BAND1 * (e1_bb - g_env1) * A).sum())
            loss = p_ref1 - float(q1.sum())
        else:
            loss = 0.0

        eps_eff = (float((e1 * A).sum()) /
                   max(float((materials.SIGMA_SB * Tf ** 4 * A).sum()), 1e-30))

        return RadiationSolution(
            q_net_W=q, q_net_band1_W=q1, q_net_band2_W=q2,
            emissive_W=(e1 + e2) * A, emissive_band1_W=e1 * A,
            irradiation_W=(materials.EMISSIVITY_BAND1 * G1
                           + materials.EMISSIVITY_BAND2 * G2) * A,
            radiosity_W=(J1 + J2) * A,
            P_net_W=float(q.sum()),
            P_net_band1_W=float(q1.sum()),
            P_net_band2_W=float(q2.sum()),
            P_emit_W=P_emit, P_emit_band1_W=float((e1 * A).sum()),
            P_absorbed_W=P_abs,
            occlusion_loss_W=float(loss),
            occlusion_loss_fraction=float(loss / (float(q1.sum()) + loss))
            if (float(q1.sum()) + loss) > 0 else 0.0,
            eps_eff_band1=eps_eff,
            T_facet_K=Tf,
        )

    def flux_density(self, sol: RadiationSolution) -> np.ndarray:
        return sol.q_net_W / np.maximum(self.facets.areas, 1e-30)
