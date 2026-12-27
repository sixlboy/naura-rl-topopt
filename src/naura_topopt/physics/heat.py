"""Fast Python-only steady 2D heat-conduction solver (flux-conservative FV).

PDE:  div(k(rho) grad T) + Q = 0
Discretisation: node-centred finite volumes on the DEMO structured grid.
Interface conductivity uses the harmonic mean (exact for 1-D series
resistance) so inter-cell fluxes are conservative.  Dirichlet, prescribed
heat-flux and convection boundaries are supported.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..comsol.backend import SimulationResult
from ..config import GeometryConfig, PhysicsConfig, RunConfig
from ..constants import DATA_VALIDITY_DEMO, DEMO
from ..geometry.demo_2d import DemoGeometry, build_geometry


@dataclass
class HeatSolution:
    T: np.ndarray                 # (N,) temperature field, K
    A: sp.csr_matrix
    b: np.ndarray
    k: np.ndarray                 # (N,) conductivity used, W/(m*K)
    residual: float
    converged: bool
    edges: tuple[np.ndarray, np.ndarray, np.ndarray]  # (a, b, geom_factor)


class HeatSolver:
    """Reusable solver bound to a geometry + physics config.

    Phase-6 additions (all optional, default reproduces phase-1..5 physics):
    ``dirichlet_idx`` / ``dirichlet_val`` override the config window so a
    geometry can place the sink explicitly; ``source_weight`` (or the
    ``source_area_weighting`` flag together with ``geom.source_rect``) makes the
    injected power equal to ``q''' * A_true * t`` instead of
    ``q''' * n_nodes * hx*hy*t``, which is what makes the load grid-independent.
    """

    def __init__(self, geom: DemoGeometry, cfg: PhysicsConfig,
                 dirichlet_idx: np.ndarray | None = None,
                 dirichlet_val: np.ndarray | None = None,
                 source_weight: np.ndarray | None = None,
                 robin_groups: list[dict[str, Any]] | None = None):
        self.geom = geom
        self.cfg = cfg
        hx = (geom.xs[-1] - geom.xs[0]) / (geom.nx - 1)
        hy = (geom.ys[-1] - geom.ys[0]) / (geom.ny - 1)
        t = geom.cfg.thickness
        self.hx, self.hy, self.t = hx, hy, t
        self.cell_area = hx * hy * t

        # neighbour edges (a, b, geometry conductance factor A/d)
        idx = np.arange(geom.n_nodes).reshape(geom.ny, geom.nx)
        ea: list[int] = []
        eb: list[int] = []
        fac: list[float] = []
        # horizontal neighbours
        a = idx[:, :-1].ravel(); b = idx[:, 1:].ravel()
        ea += a.tolist(); eb += b.tolist(); fac += [hy * t / hx] * a.size
        # vertical neighbours
        a = idx[:-1, :].ravel(); b = idx[1:, :].ravel()
        ea += a.tolist(); eb += b.tolist(); fac += [hx * t / hy] * a.size
        self.edges = (np.asarray(ea), np.asarray(eb), np.asarray(fac))

        # Dirichlet: explicit override > geometric cold plate > config window
        if dirichlet_idx is not None:
            self.dirichlet_idx = np.asarray(dirichlet_idx, dtype=int)
        elif getattr(geom, "cold", None) is not None and np.any(geom.cold):
            self.dirichlet_idx = np.flatnonzero(geom.cold)
        else:
            g = object.__new__(DemoGeometry)
            g.cfg, g.xs, g.ys = geom.cfg, geom.xs, geom.ys
            dmask = g._window_mask(cfg.dirichlet_window)
            self.dirichlet_idx = np.flatnonzero(dmask)
        if dirichlet_val is not None:
            self.dirichlet_val = np.asarray(dirichlet_val, dtype=float)
        else:
            self.dirichlet_val = np.full(self.dirichlet_idx.size, cfg.dirichlet_T)
        self.dirichlet_mode = ("explicit" if dirichlet_idx is not None else
                               "cold_plate" if (getattr(geom, "cold", None) is not None
                                                and np.any(geom.cold)) else "window")

        # convection on top edge
        # BUGFIX (phase 6): ``np.flatnonzero(idx[-1, :])`` returns positions
        # *inside* the slice (0..nx-1), i.e. the BOTTOM row, not the node ids of
        # the top row.  The convection then landed on the Dirichlet row, where
        # the pin at ambient temperature absorbs it, so the declared top-edge
        # convection was silently INACTIVE in every phase-1..5 run.  The node ids
        # of the top row are simply ``idx[-1, :].ravel()``.
        if cfg.legacy_convection_row0:
            top = np.flatnonzero(idx[-1, :])          # historical (buggy) ids
        else:
            top = idx[-1, :].ravel()
        self.conv_idx = top if cfg.convection_enabled else np.array([], dtype=int)
        self.conv_g = cfg.convection_h * hx * t

        # ---- phase 8: per-wall Robin groups (liquid cold plates) ----------
        # Each group is one physical cooling interface:
        #   {"name", "idx", "g_total", "T_inf", "h", "area_m2"}
        # ``g_total = h_eq * A_interface`` is the TOTAL surface conductance in
        # W/K and is distributed evenly over the nodes of that interface.  The
        # total therefore does not depend on the grid: refining only splits the
        # same conductance over more nodes, exactly like ``power_weights`` for
        # the heat source.  Applying ``h * hy * t`` per node instead would make
        # the cooling area grow with the node count and silently weaken the
        # sink on fine grids.
        self.robin: list[dict[str, Any]] = []
        for grp in (robin_groups or []):
            idx = np.asarray(grp.get("idx", []), dtype=int).ravel()
            if idx.size == 0:
                continue
            g_total = float(grp.get("g_total", 0.0))
            if g_total <= 0.0:
                continue
            self.robin.append({
                "name": str(grp.get("name", f"robin{len(self.robin)}")),
                "idx": idx,
                "g": np.full(idx.size, g_total / idx.size),
                "g_total": g_total,
                "T_inf": float(grp.get("T_inf", cfg.ambient_T)),
                "h_W_m2K": float(grp.get("h", 0.0)),
                "area_m2": float(grp.get("area_m2", 0.0)),
                "n_nodes": int(idx.size),
            })

        # volumetric heat source (per-node power, W)
        self.source_idx = np.flatnonzero(geom.source)
        self.source_w = self._source_weights(source_weight)
        self.source_q = cfg.volumetric_heat * self.cell_area * self.source_w

        # prescribed heat flux (optional)
        if cfg.flux_window is not None:
            fmask = g._window_mask(cfg.flux_window)
            self.flux_idx = np.flatnonzero(fmask)
            self.flux_q = cfg.flux_value * hx * t
        else:
            self.flux_idx = np.array([], dtype=int)
            self.flux_q = 0.0

    # -- source weighting ---------------------------------------------------
    def _source_weights(self, explicit: np.ndarray | None) -> np.ndarray:
        """Per-node power multiplier (dimensionless, applied to q'''*cell_vol).

        Three modes:
        * default -> 1.0 on every source node (phase-1..5 behaviour);
        * ``explicit`` array -> used as-is;
        * ``source_area_weighting`` + ``geom.source_rect`` -> nodes weighted by
          their exact sub-cell overlap with the physical rectangle and then
          rescaled so that ``sum(q) == q''' * A_rect * t`` exactly.  Without
          this rescaling the injected power jumps between grids because
          boundary nodes are included/excluded by a centre-in-rect test.
        """
        n_src = self.source_idx.size
        if n_src == 0:
            return np.zeros(0)
        if explicit is not None:
            w = np.asarray(explicit, dtype=float).ravel()
            if w.size == self.geom.n_nodes:
                w = w[self.source_idx]
            return np.clip(w, 0.0, None)
        rect = getattr(self.geom, "source_rect", None)
        if not self.cfg.source_area_weighting or rect is None:
            return np.ones(n_src)
        x0, x1, y0, y1 = rect
        X, Y = self.geom.meshgrid()
        xc = X.ravel()[self.source_idx]
        yc = Y.ravel()[self.source_idx]
        ox = (np.minimum(xc + 0.5 * self.hx, x1)
              - np.maximum(xc - 0.5 * self.hx, x0))
        oy = (np.minimum(yc + 0.5 * self.hy, y1)
              - np.maximum(yc - 0.5 * self.hy, y0))
        w = np.clip(ox, 0.0, None) * np.clip(oy, 0.0, None) / (self.hx * self.hy)
        total_w = w.sum()
        if total_w <= 0:
            return np.ones(n_src)
        # A_rect/(hx*hy) is the number of "cells" the true area occupies
        return w * ((x1 - x0) * (y1 - y0) / (self.hx * self.hy)) / total_w

    # -- material interpolation --------------------------------------------
    def conductivity(self, rho: np.ndarray, p: float) -> np.ndarray:
        rho = np.clip(np.asarray(rho, dtype=float), 0.0, 1.0)
        return self.cfg.k_void + (self.cfg.k_solid - self.cfg.k_void) * rho ** p

    # -- assembly -----------------------------------------------------------
    def assemble(self, k: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
        n = self.geom.n_nodes
        ea, eb, fac = self.edges
        ka, kb = k[ea], k[eb]
        denom = ka + kb
        gh = 2.0 * ka * kb / np.maximum(denom, 1e-30) * fac  # harmonic interface
        rows = np.concatenate([ea, eb, ea, eb])
        cols = np.concatenate([ea, eb, eb, ea])
        vals = np.concatenate([gh, gh, -gh, -gh])
        A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        b = np.zeros(n)

        # convection
        if self.conv_idx.size:
            conv_w = np.full(self.conv_idx.size, self.conv_g)
            A = A + sp.diags(
                np.bincount(self.conv_idx, weights=conv_w, minlength=n))
            np.add.at(b, self.conv_idx, self.conv_g * self.cfg.ambient_T)
        # liquid cold plates (Robin): A[i,i] += g_i ; b_i += g_i * T_inf
        for grp in self.robin:
            gi, ii = grp["g"], grp["idx"]
            A = A + sp.diags(np.bincount(ii, weights=gi, minlength=n))
            np.add.at(b, ii, gi * grp["T_inf"])
        # volumetric + prescribed flux
        np.add.at(b, self.source_idx, self.source_q)
        if self.flux_idx.size:
            np.add.at(b, self.flux_idx, self.flux_q)

        # Dirichlet: symmetric row/column elimination (vectorised).
        #   for free i:  b_i -= A[i,D] * T_D ; then zero row/col D
        #   zero row D, set A[D,D]=1 and b[D]=T_D
        # The historical implementation looped over the Dirichlet nodes with a
        # LIL matrix, which is O(n_D * n_nodes) and made the 241x161 audit grid
        # take minutes.  The form below is algebraically identical and O(nnz).
        D = self.dirichlet_idx
        if D.size:
            n = self.geom.n_nodes
            d_mask = np.zeros(n)
            d_mask[D] = 1.0
            keep = 1.0 - d_mask
            t_d = np.zeros(n)
            t_d[D] = self.dirichlet_val
            b = keep * (b - A @ t_d) + d_mask * t_d
            A = (sp.diags(keep) @ A @ sp.diags(keep) + sp.diags(d_mask)).tocsr()
        return A.tocsr(), b

    # -- solve --------------------------------------------------------------
    def solve(self, rho: np.ndarray, p: float = 3.0) -> HeatSolution:
        k = self.conductivity(rho, p)
        A, b = self.assemble(k)
        if self.cfg.solver == "cg":
            T, info = spla.cg(A, b, rtol=self.cfg.rtol, maxiter=self.cfg.max_iter)
            converged = info == 0
        else:
            # scipy >=1.14 removed the useUmfpack keyword; call accordingly.
            try:
                T = spla.spsolve(A, b, useUmfpack=False)
            except TypeError:
                T = spla.spsolve(A, b)
            converged = bool(np.all(np.isfinite(T)))
        resid = float(np.linalg.norm(A @ T - b) / max(np.linalg.norm(b), 1e-30))
        converged = converged and resid < 1e-6
        if not converged:
            raise RuntimeError(
                f"Heat solve did not converge (residual={resid:.3e}). "
                "Fix: verify Dirichlet BC exists; reduce penalty p; check k bounds.")
        return HeatSolution(T=T, A=A.tocsr(), b=b, k=k, residual=resid,
                            converged=True, edges=self.edges)

    # -- metrics ------------------------------------------------------------
    def metrics(self, sol: HeatSolution) -> dict[str, float]:
        T = sol.T
        mask = self.geom.eval_surface
        Te = T[mask]
        mean = float(Te.mean()); std = float(Te.std(ddof=0))
        rng = float(Te.max() - Te.min())
        rmse = float(np.sqrt(np.mean((Te - self.cfg.target_T) ** 2)))
        excess = float(Te.mean() - self.cfg.dirichlet_T)
        q_in = float(np.sum(self.source_q) + self.flux_q * self.flux_idx.size)
        t_max = float(Te.max())
        out = {
            "temperature_mean_K": mean,
            "temperature_std_K": std,
            "temperature_range_K": rng,
            "temperature_rmse_K": rmse,
            "temperature_max_K": t_max,
            "temperature_min_K": float(Te.min()),
            "excess_temperature_K": excess,
            "target_T_K": float(self.cfg.target_T),
            "heat_input_W": q_in,
            # ---- phase-7: explicitly defined working-surface metrics -------
            # hotspot rise = max(T_working_surface) - T_cold   (primary objective)
            "hotspot_rise_K": float(t_max - self.cfg.dirichlet_T),
            # R_th with T_ref = MAX working-surface temperature (documented once,
            # never mixed with the area-mean definition below)
            "thermal_resistance_max_K_W": (float((t_max - self.cfg.dirichlet_T) / q_in)
                                           if q_in else float("nan")),
            "thermal_resistance_mean_K_W": (float(excess / q_in) if q_in else
                                            float("nan")),
            "field_max_K": float(T.max()),
            "field_min_K": float(T.min()),
        }
        # per-source-group temperatures (v3 has two dies)
        groups = getattr(self.geom, "source_groups", None)
        if groups:
            for k, g in enumerate(groups):
                if g is not None and np.any(g):
                    out[f"source{k+1}_max_K"] = float(T[g].max())
                    out[f"source{k+1}_mean_K"] = float(T[g].mean())
        return out

    # -- flux / energy balance (phase 6) ------------------------------------
    def edge_fluxes(self, sol: HeatSolution) -> tuple[np.ndarray, ...]:
        """Heat flow (W) on every edge, positive from ``a`` to ``b``."""
        ea, eb, fac = self.edges
        ka, kb = sol.k[ea], sol.k[eb]
        gh = 2.0 * ka * kb / np.maximum(ka + kb, 1e-30) * fac
        return ea, eb, gh, gh * (sol.T[ea] - sol.T[eb])

    def node_outflow(self, sol: HeatSolution) -> np.ndarray:
        """Net conductive power leaving each node (W), positive = outwards."""
        ea, eb, _, q = self.edge_fluxes(sol)
        out = np.zeros(self.geom.n_nodes)
        np.add.at(out, ea, q)      # a -> b carries heat OUT of a
        np.add.at(out, eb, -q)     # ... and INTO b
        return out

    def energy_balance(self, sol: HeatSolution) -> dict[str, float]:
        """Global heat balance from the CONSERVATIVE edge operator.

        Uses the un-eliminated conductance weights, so the numbers are the true
        boundary fluxes and the imbalance measures only discretisation/solve
        error (it must be ~1e-10 relative for a converged direct solve).
        """
        out = self.node_outflow(sol)
        q_in = float(np.sum(self.source_q) + self.flux_q * self.flux_idx.size)
        # heat ARRIVING at a Dirichlet node from the domain is removed by the
        # sink, so the sink outflow is minus the net conductive outflow.
        q_dir = float(-out[self.dirichlet_idx].sum())
        q_conv = (float(np.sum(self.conv_g * (sol.T[self.conv_idx]
                                              - self.cfg.ambient_T)))
                  if self.conv_idx.size else 0.0)
        q_robin: dict[str, float] = {}
        for grp in self.robin:
            q_robin[grp["name"]] = float(
                np.sum(grp["g"] * (sol.T[grp["idx"]] - grp["T_inf"])))
        q_robin_tot = float(sum(q_robin.values()))
        imbalance = q_in - q_dir - q_conv - q_robin_tot
        return {
            "heat_in_W": q_in,
            "sink_out_W": q_dir,
            "convection_out_W": q_conv,
            "robin_out_W": q_robin_tot,
            "robin_by_group_W": q_robin,
            "imbalance_W": imbalance,
            "rel_error": (abs(imbalance) / q_in) if q_in else 0.0,
            "conduction_share_via_sink": q_dir / q_in if q_in else 0.0,
            "convection_share": q_conv / q_in if q_in else 0.0,
            "robin_share": q_robin_tot / q_in if q_in else 0.0,
        }

    def vertical_flux_profile(self, sol: HeatSolution) -> np.ndarray:
        """Upward heat flow (W) crossing each horizontal row interface."""
        ea, eb, _, q = self.edge_fluxes(sol)
        nx, ny = self.geom.nx, self.geom.ny
        iya, iyb = ea // nx, eb // nx
        prof = np.zeros(max(ny - 1, 1))
        vert = iyb == iya + 1
        if np.any(vert):
            np.add.at(prof, iya[vert], q[vert])
        return prof

    def horizontal_flux_profile(self, sol: HeatSolution) -> np.ndarray:
        """Net rightward heat flow (W) crossing each vertical column interface."""
        ea, eb, _, q = self.edge_fluxes(sol)
        nx = self.geom.nx
        ixa, ixb = ea % nx, eb % nx
        prof = np.zeros(max(nx - 1, 1))
        horiz = ixb == ixa + 1
        if np.any(horiz):
            np.add.at(prof, ixa[horiz], q[horiz])
        return prof

    def to_result(self, sol: HeatSolution, rho_field: np.ndarray,
                  elapsed: float = 0.0) -> SimulationResult:
        m = self.metrics(sol)
        return SimulationResult(
            temperature_mean=m["temperature_mean_K"],
            temperature_std=m["temperature_std_K"],
            temperature_range=m["temperature_range_K"],
            temperature_rmse=m["temperature_rmse_K"],
            volume_fraction=float(np.mean(rho_field)),
            max_stress=None, max_displacement=None,   # NOT computed by fast solver
            solver_status="ok", elapsed_seconds=elapsed,
            source_backend="fast_fv_python", model_version="heat_fv_v1",
            data_validity=DATA_VALIDITY_DEMO, provenance=DEMO,
            notes="Thermal only; stress/displacement NOT computed (set None).",
            temperature_field=sol.T.copy(),
        )

    # -- objective + adjoint gradient ---------------------------------------
    def objective(self, rho: np.ndarray, p: float,
                  kind: str = "rmse") -> tuple[float, np.ndarray]:
        """Return (J, dJ/d rho) with analytic adjoint gradient.

        rho is the *physical* density field (post filter+projection).  The
        caller chains filter/projection derivatives.
        """
        sol = self.solve(rho, p)
        Te = sol.T[self.geom.eval_surface]
        n = Te.size
        if kind == "std":
            mean = Te.mean()
            var = float(np.mean((Te - mean) ** 2))
            J = float(np.sqrt(var + 1e-30))
            dJdTe = (Te - mean) / (n * max(J, 1e-12))
        elif kind == "rmse":
            diff = Te - self.cfg.target_T
            J = float(np.sqrt(np.mean(diff ** 2)))
            dJdTe = diff / (n * max(J, 1e-12))
        elif kind == "mean":
            # mean eval-surface temperature == excess temperature + T_sink, i.e.
            # the physically meaningful "thermal resistance" objective when the
            # target is the cold-sink temperature.
            J = float(np.mean(Te))
            dJdTe = np.full(n, 1.0 / n)
        elif kind == "max":
            i = int(np.argmax(Te))
            J = float(Te[i])
            dJdTe = np.zeros(n); dJdTe[i] = 1.0
        elif kind == "hotspot":
            # phase-7 primary objective: max working-surface temperature RISE.
            # Same gradient as "max"; only the reported value is shifted by the
            # sink temperature, so the optimum is identical by construction.
            i = int(np.argmax(Te))
            J = float(Te[i] - self.cfg.dirichlet_T)
            dJdTe = np.zeros(n); dJdTe[i] = 1.0
        else:  # pragma: no cover
            raise ValueError(f"Unknown objective kind {kind!r}")

        dJdT = np.zeros(self.geom.n_nodes)
        dJdT[self.geom.eval_surface] = dJdTe
        try:
            lam = spla.spsolve(sol.A.T, dJdT, useUmfpack=False)  # A symmetric
        except TypeError:
            lam = spla.spsolve(sol.A.T, dJdT)

        ea, eb, fac = self.edges
        ka, kb = sol.k[ea], sol.k[eb]
        s = ka + kb
        dh_a = 2.0 * kb ** 2 / np.maximum(s, 1e-30) ** 2 * fac
        dh_b = 2.0 * ka ** 2 / np.maximum(s, 1e-30) ** 2 * fac
        dlam = lam[ea] - lam[eb]
        dT = sol.T[ea] - sol.T[eb]
        dJdk = np.zeros(self.geom.n_nodes)
        contrib = -dh_a * dlam * dT
        contrib_b = -dh_b * dlam * dT
        np.add.at(dJdk, ea, contrib)
        np.add.at(dJdk, eb, contrib_b)

        drho = np.clip(rho, 1e-6, 1.0) ** (p - 1)
        dJdrho = dJdk * p * (self.cfg.k_solid - self.cfg.k_void) * drho
        return J, dJdrho


def solver_from_config(cfg: RunConfig) -> tuple[DemoGeometry, HeatSolver]:
    geom = build_geometry(cfg.geometry)
    return geom, HeatSolver(geom, cfg.physics)
