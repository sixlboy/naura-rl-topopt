"""Seven separate verdicts instead of one misleading word.

The bug this module exists to prevent is a naming bug with physical
consequences.  ``candidate_feasible`` converges at 100 V, so ``op.status`` is
``OK``, so the phase-9v page printed it in a table next to the word "feasible" --
while its peak temperature is **3554 K, i.e. 281 K above the 3000 degC
(3273.15 K) limit**.  A converged solve is not a feasible design.

So feasibility is not one flag.  It is six independent checks plus the solver
state they all rest on:

======================  ==================================================
``solver_status``       did the coupled solve reach a fixed point at all
``thermal_constraint``  ``T_max <= T_limit``
``volume_constraint``   design-lattice cell count ``<=`` official cell count
``connectivity``        one body, no floating material
``electrode``           both terminal faces actually contacted
``radiation_validation``is the *number* the objective is read from trustworthy
``overall_feasibility`` ``FEASIBLE`` only if every gate above passes
======================  ==================================================

Two conventions matter and are easy to get wrong:

1. **A non-converged thermal solve is a violation, not an unknown.**  The
   thermal solver aborts when ``T_max`` exceeds 8000 K, i.e. it has *proved*
   there is no fixed point below 8000 K -- hence none below 3273.15 K either.
   Reporting that as ``UNVERIFIED`` would be softer than the physics allows.

2. **The volume constraint lives on the 0.1 mm design lattice.**  The 0.5 mm
   solve grid is a different discretisation of the same nominal shape and gives
   a different cell count (271.9 vs 246.2 mm3 for the same meander -- a 10.4 %
   rasterisation gap).  The constraint is checked where it is defined, on the
   design lattice, and both numbers are reported so the gap cannot hide.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..official3d import materials
from ..official3d.spec import OfficialSpec, default_spec

# -- vocabulary -------------------------------------------------------------
PASS = "PASS"
VIOLATED = "VIOLATED"
UNVERIFIED = "UNVERIFIED"
NOT_APPLICABLE = "NOT_APPLICABLE"

CONVERGED = "CONVERGED"
NOT_SOLVED = "NOT_SOLVED"

FEASIBLE = "FEASIBLE"
INFEASIBLE = "INFEASIBLE"
UNDETERMINED = "UNDETERMINED"

#: the official design lattice, mm
DESIGN_H_MM = 0.1

_OFFICIAL_CACHE: dict[int, int] = {}


def official_cells(spec: OfficialSpec | None = None) -> int:
    """Cells of the raw billet on the 0.1 mm design lattice.

    **296 400**, and note it is *not* ``V_analytic / h^3`` (= 294 524): a lattice
    cannot represent ``pi R^2`` exactly, so the rasterised billet is 0.64 %
    larger than the analytic one.  ``runs/phase9b/volume_ledger.json`` records
    exactly this pair, and the constraint is enforced on the rasterised count --
    so the count is obtained by rasterising, not by dividing.
    """
    spec = spec or default_spec()
    key = id(spec)
    if key in _OFFICIAL_CACHE:
        return _OFFICIAL_CACHE[key]
    from ..official3d import voxel as V

    h = spec.design_resolution_m
    g = V.solid_cylinder(h, spec.diameter_m, spec.height_m,
                         spec.envelope_diameter_m, spec.electrode_radius_m)
    n = int(g.n_cells)
    _OFFICIAL_CACHE[key] = n
    return n


def geometry_hash(grid, *, precision: int = 12) -> str:
    """A stable fingerprint of *the geometry*, not of the file it lives in.

    ``h`` and ``origin`` are in the digest because the same boolean array at a
    different pitch is a different solid.  The mask is packed (``np.packbits``)
    so the hash does not depend on numpy's array strides or memory layout.
    """
    m = np.ascontiguousarray(np.asarray(grid.mask, dtype=bool))
    h = hashlib.sha256()
    h.update(np.asarray(m.shape, dtype="<i8").tobytes())
    h.update(np.asarray(grid.h, dtype="<f8").tobytes())
    h.update(np.asarray(grid.origin, dtype="<f8").tobytes())
    h.update(np.packbits(m).tobytes())
    return "sha256:" + h.hexdigest()[:32]


def block_expanded_count(mask: np.ndarray, h_m: float, *,
                         spec: OfficialSpec | None = None) -> int:
    """The *coarse* solid re-expressed on the 0.1 mm lattice.

    Each solve cell becomes an exact ``n^3`` block, so this is the 0.5 mm
    geometry painted at 0.1 mm -- **not** the design.  It is reported next to
    the design count precisely because the two differ: rasterisation at 0.5 mm
    inflates this meander by 10.4 % relative to the same nominal path built
    natively at 0.1 mm.
    """
    spec = spec or default_spec()
    hd = spec.design_resolution_m
    k = h_m / hd
    n = int(round(k))
    if abs(k - n) > 1e-9 or n < 1:
        raise ValueError(f"h={h_m} is not an integer multiple of {hd}")
    return int(np.asarray(mask, bool).sum()) * n ** 3


def _pad_report(grid, electrode_mask) -> dict:
    m = np.asarray(grid.mask, bool)
    fx = np.asarray(electrode_mask, bool) if electrode_mask is not None else None
    if fx is None:
        fx = np.asarray(grid.meta.get("fixed", np.zeros_like(m)), bool)
    nz = m.shape[2]
    out = {"cells": int((fx & m).sum()), "faces": [], "per_face_cells": []}
    for zk in (0, nz - 1):
        sl = fx[:, :, zk] & m[:, :, zk]
        out["faces"].append(zk)
        out["per_face_cells"].append(int(sl.sum()))
    return out


@dataclass
class Status:
    """The seven verdicts plus the numbers each one was decided on."""

    solver_status: str = NOT_SOLVED
    thermal_constraint_status: str = UNVERIFIED
    volume_constraint_status: str = UNVERIFIED
    connectivity_status: str = UNVERIFIED
    electrode_status: str = UNVERIFIED
    radiation_validation_status: str = UNVERIFIED
    overall_feasibility: str = UNDETERMINED
    detail: dict = field(default_factory=dict)

    #: which checks gate ``overall_feasibility``; radiation is an objective
    #: property, not a feasibility gate -- an unverified objective does not make
    #: an infeasible structure feasible, and a verified one does not save it
    GATES = ("thermal_constraint_status", "volume_constraint_status",
             "connectivity_status", "electrode_status")

    @property
    def is_feasible(self) -> bool:
        return self.overall_feasibility == FEASIBLE

    def as_dict(self) -> dict:
        d = {
            "solver_status": self.solver_status,
            "thermal_constraint_status": self.thermal_constraint_status,
            "volume_constraint_status": self.volume_constraint_status,
            "connectivity_status": self.connectivity_status,
            "electrode_status": self.electrode_status,
            "radiation_validation_status": self.radiation_validation_status,
            "overall_feasibility": self.overall_feasibility,
        }
        d["detail"] = self.detail
        return d

    def row(self) -> str:
        """One-line summary used by logs and the report."""
        return (f"solver={self.solver_status} thermal={self.thermal_constraint_status} "
                f"volume={self.volume_constraint_status} "
                f"conn={self.connectivity_status} elec={self.electrode_status} "
                f"rad={self.radiation_validation_status} -> {self.overall_feasibility}")


def evaluate(grid, spec: OfficialSpec | None = None, *, op=None,
             electrode_mask=None, design_cells: int | None = None,
             design_source: str = "unknown",
             radiation_status: str = UNVERIFIED,
             radiation_reason: str = "") -> Status:
    """Decide the seven verdicts for one structure.

    ``op`` is a :class:`~naura_topopt.official3d.coupled.OperatingPoint` at the
    official 100 V, or ``None`` if it was never solved.  Nothing here re-solves;
    every number is read off the objects that were already computed.
    """
    spec = spec or default_spec()
    st = Status()
    lim = float(spec.T_limit_K)

    # -- solver ---------------------------------------------------------
    if op is None:
        st.solver_status = NOT_SOLVED
        solver_note = "no coupled solve was run for this structure"
    else:
        raw = str(getattr(op, "status", "") or "")
        st.solver_status = CONVERGED if raw == "OK" else f"ABORTED_{raw}"
        solver_note = str(getattr(op, "note", "") or "")

    # -- thermal --------------------------------------------------------
    vol_solve_mm3 = float(grid.volume * 1e9)
    t_max = float(op.T_max_K) if op is not None and np.isfinite(
        getattr(op, "T_max_K", float("nan"))) else None
    if op is None:
        st.thermal_constraint_status = UNVERIFIED
        thermal_note = "no temperature field exists"
    elif st.solver_status != CONVERGED:
        # the thermal solver aborts at 8000 K: no fixed point below 8000 K
        # means none below 3273.15 K either.  This is a proof, not a gap.
        st.thermal_constraint_status = VIOLATED
        last = ("" if t_max is None else
                f"; the diverging iterate had already passed {t_max:.3g} K, "
                f"which is not a temperature")
        thermal_note = (f"no steady state exists below the 8000 K abort "
                        f"temperature, therefore none below the {lim:.2f} K "
                        f"limit{last}")
    elif t_max is not None and t_max > lim:
        st.thermal_constraint_status = VIOLATED
        thermal_note = f"T_max {t_max:.1f} K exceeds {lim:.2f} K by {t_max-lim:.1f} K"
    else:
        st.thermal_constraint_status = PASS
        thermal_note = f"T_max {t_max:.1f} K <= {lim:.2f} K"

    # -- volume (on the design lattice, where the constraint is defined) --
    n_off = official_cells(spec)
    if design_cells is None:
        st.volume_constraint_status = UNVERIFIED
        volume_note = "design-lattice cell count not evaluated"
    else:
        st.volume_constraint_status = PASS if design_cells <= n_off else VIOLATED
        volume_note = (f"{design_cells} design cells vs {n_off} allowed "
                       f"({100.0 * (design_cells / n_off - 1):+.2f} %)")

    # -- connectivity ---------------------------------------------------
    try:
        sizes = np.asarray(grid.component_sizes())
        n_comp = int(sizes.size)
    except Exception:                                   # pragma: no cover
        n_comp = -1
    if n_comp == 1:
        st.connectivity_status = PASS
        conn_note = "one 6-connected body, no floating material"
    elif n_comp > 1:
        st.connectivity_status = VIOLATED
        conn_note = f"{n_comp} disconnected bodies"
    else:
        st.connectivity_status = UNVERIFIED
        conn_note = "component count unavailable"

    # -- electrode ------------------------------------------------------
    pads = _pad_report(grid, electrode_mask)
    if min(pads["per_face_cells"]) > 0:
        st.electrode_status = PASS
        elec_note = (f"{pads['per_face_cells'][0]} + {pads['per_face_cells'][1]} "
                     f"contact cells on faces z={pads['faces'][0]} / "
                     f"z={pads['faces'][-1]}")
    else:
        st.electrode_status = VIOLATED
        elec_note = (f"contact cells per terminal face {pads['per_face_cells']}; "
                     f"a zero means the current has no path from that clamp")

    # -- radiation (an objective property, never a feasibility gate) ------
    st.radiation_validation_status = radiation_status

    # -- overall --------------------------------------------------------
    gates = [getattr(st, g) for g in Status.GATES]
    if VIOLATED in gates:
        st.overall_feasibility = INFEASIBLE
    elif UNVERIFIED in gates:
        st.overall_feasibility = UNDETERMINED
    else:
        st.overall_feasibility = FEASIBLE

    st.detail = {
        "T_limit_K": lim,
        # a diverged iterate's peak is not a temperature: it is the last value
        # before the 8000 K abort and can be 2e7 K.  Reporting it in a column
        # headed "T_max" would be a fabricated number, so it goes elsewhere.
        "T_max_K": (t_max if st.solver_status == CONVERGED else None),
        "T_margin_K": (None if t_max is None or st.solver_status != CONVERGED
                       else t_max - lim),
        "last_iterate_T_K": (t_max if st.solver_status != CONVERGED else None),
        "thermal": thermal_note,
        "solver": solver_note,
        "volume_design_cells": design_cells,
        "volume_allowed_cells": n_off,
        "volume_design_mm3": (None if design_cells is None
                              else design_cells * (spec.design_resolution_m * 1e3) ** 3),
        "volume_solve_mm3": vol_solve_mm3,
        "volume_source": design_source,
        "volume": volume_note,
        "n_components": n_comp,
        "connectivity": conn_note,
        "electrode_cells": pads["cells"],
        "electrode_faces": pads["faces"],
        "electrode_per_face_cells": pads["per_face_cells"],
        "electrode": elec_note,
        "radiation": radiation_reason,
        "rho_e_at_T_limit_Ohm_m": float(materials.rho_e(lim)),
        "gating_checks": list(Status.GATES),
    }
    return st


def radiation_status_from_phase9b(root: Path | str = "runs",
                                  curve_spread: float = 0.0) -> tuple[str, str]:
    """Read the phase-9b radiation verdict instead of inventing one.

    ``runs/phase9b/radiation_audit.json`` carries ``verdict`` and
    ``verdict_reason``; the reason is quoted verbatim so a reader can go and
    check the claim.  If the file is absent the answer is ``UNVERIFIED`` -- an
    unknown validation state is never upgraded by default.
    """
    p = Path(root) / "phase9b" / "radiation_audit.json"
    if not p.exists():
        return UNVERIFIED, "runs/phase9b/radiation_audit.json not found"
    try:
        import json
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:                            # pragma: no cover
        return UNVERIFIED, f"radiation_audit.json unreadable: {exc}"
    verdict = str(d.get("verdict") or UNVERIFIED)
    reason = str(d.get("verdict_reason") or "")
    return verdict, reason
