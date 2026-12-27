"""v11 real engineering evaluation of v9_sac_s2 (task correction item 2).

Replaces the thermal-mismatch proxy with a REAL 3-D voxel FE solve
(mechanics3d_fe), adds gravity deformation, min wall / gap / key connection
region, and separates the emissive surface vs electrode-region temperature
uniformity.  Runs the 0.1 mm (k=1) fine-mesh steady + cold-start transient.

The heavy solves are done here; the results land in reports/v11_engineering.json.
"""
from __future__ import annotations

import json
from hashlib import sha256
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official3d import electric as EL          # noqa: E402
from naura_topopt.official3d import fixed_electrodes as FE   # noqa: E402
from naura_topopt.official3d import high_fidelity as HF      # noqa: E402
from naura_topopt.official3d import materials as MT          # noqa: E402
from naura_topopt.official3d import mechanics3d as M3        # noqa: E402
from naura_topopt.official3d import mechanics3d_fe as MFE    # noqa: E402
from naura_topopt.official3d import multires3d as MR         # noqa: E402
from naura_topopt.official3d import radiation as RA          # noqa: E402
from naura_topopt.official3d import thermal as TH            # noqa: E402
from naura_topopt.official3d.voxel import VoxelGrid          # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402

MASK = (ROOT / "runs" / "official_rl_train" / "v9_sac_fixed_s2"
        / "best_feasible_mask.npy")
OUT = Path(os.environ.get("V11_OUTPUT", str(ROOT / "reports" / "v11_engineering.json")))
STEADY_CACHE = ROOT / "reports" / "v11_fine_steady.json"
STEADY_T_CACHE = ROOT / "reports" / "v11_fine_T.npy"


def _grid(mask):
    return VoxelGrid(np.ascontiguousarray(mask, bool), FE.H_DESIGN_M,
                     FE.CANONICAL_ORIGIN_M,
                     {"designable": np.ones(mask.shape, bool),
                      "envelope": np.ones(mask.shape, bool)})


def fine_mesh_steady(grid, spec):
    """0.1 mm (k=1) coupled electro-thermal-radiation steady solve."""
    g = FE.install_fixed_electrode(grid)
    phs = spec.spec
    t0 = time.time()
    coarse, guard = MR.coarsen_guard(g, 1, spec=phs, gap_diagnostics=False)
    try:
        rad = RA.RadiationModel(coarse, n_rays=4, far_field_cells=4)
    except ValueError:
        rad = RA.RadiationModel(coarse, n_rays=4)
    T_env = phs.T_env_K
    T = np.full(coarse.shape, T_env)
    es = ts = sol = None
    for it in range(1, 10):
        es = EL.solve_electric(coarse, phs.voltage_V, T=T)
        ts = TH.solve_steady(coarse, es.q_volumetric(coarse), rad, T_env=T_env,
                             T_init=T, tol_K=0.5, max_iter=40, T_abort_K=8000.0,
                             q_unit=EL.W_PER_M3)
        sol = rad.solve(ts.T, T_env, with_reference=True)
        if ts.status != "OK":
            break
        dT = float(np.max(np.abs(ts.T - T)))
        T = ts.T
        if dT < 0.5:
            break
    cm = np.asarray(coarse.mask, bool)
    T_arr = np.asarray(ts.T)
    return {
        "solve_h_m": float(coarse.h),
        "n_solve_cells": int(cm.sum()),
        "R_Ohm": float(es.resistance_Ohm),
        "P_in_W": float(es.power_W),
        "T_max_K": float(T_arr[cm].max()),
        "band1_W": float(sol.P_net_band1_W),
        "P_rad_all_W": float(sol.P_net_W),
        "status": str(ts.status),
        "outer_iterations": it,
        "wall_seconds": round(time.time() - t0, 1),
        "T": T_arr, "coarse": coarse,
    }


def fine_mesh_transient(grid, spec, *, k=1, dt=2e-3,
                        t_end=0.1, max_steps=50,
                        linear_solver="splu", cg_tol=1e-7, cg_maxiter=800,
                        resume_T_path=None, resume_history_path=None,
                        resume_summary_path=None,
                        save_T_path=None, save_history_path=None):
    """Cold-start coupled transient on an integer coarsening of the design grid.

    ``k=1`` is the same 0.1 mm lattice as the steady solve.  A full 1-3 s
    horizon at that resolution costs many hours (the coupled solve does an
    electric PDE + radiation solve + sparse LU Newton update every 2 ms), so
    the default is a REAL 0.1 s cold-start segment with the same dt.  The
    horizon and lattice are written into the artefact and must be reported
    honestly; it is never relabelled as a converged steady state.
    """
    g = FE.install_fixed_electrode(grid)
    phs = spec.spec
    t0 = time.time()
    coarse, guard = MR.coarsen_guard(g, k, spec=phs, gap_diagnostics=False)
    T_init = phs.T_env_K
    history_init = None
    t_start, prior_steps = 0.0, 0
    peak_init = None
    peak_basis = "EVERY_STEP"
    if bool(resume_T_path) != bool(resume_history_path):
        raise ValueError("resume requires both temperature and history")
    if bool(save_T_path) != bool(save_history_path):
        raise ValueError("save requires both temperature and history")
    mesh_sha256 = sha256(coarse.mask.tobytes()).hexdigest()
    if resume_T_path:
        loaded_T = np.asarray(np.load(resume_T_path, allow_pickle=False), float)
        if loaded_T.shape != coarse.shape:
            raise ValueError(
                f"resume temperature shape {loaded_T.shape} != grid {coarse.shape}")
        T_init = loaded_T[coarse.mask]
        if not np.all(np.isfinite(T_init)):
            raise ValueError("resume temperature is not finite")
        saved = json.loads(Path(resume_history_path).read_text(encoding="utf-8"))
        history_init = saved.get("history", saved)
        checkpoint = saved.get("checkpoint")
        if checkpoint is None:
            if not resume_summary_path:
                raise ValueError("legacy history requires V11_RESUME_SUMMARY for the final snapshot time")
            legacy = json.loads(Path(resume_summary_path).read_text(encoding="utf-8"))
            if legacy.get("candidate") != "v9_sac_s2":
                raise ValueError("legacy resume summary has the wrong candidate")
            checkpoint = legacy["fine_transient"]
            peak_basis = "SAMPLED_LEGACY_PREFIX"
        elif (checkpoint["mesh_sha256"] != mesh_sha256
              or checkpoint["temperature_sha256"] != sha256(loaded_T.tobytes()).hexdigest()):
            raise ValueError("resume geometry or temperature digest does not match the checkpoint")
        else:
            peak_basis = checkpoint["peak_basis"]
        t_start = float(checkpoint["final_t_s"])
        prior_steps = int(checkpoint["n_steps"])
        peak_init = float(checkpoint["peak_T_K"]), float(checkpoint["t_at_peak_s"])
        times = np.asarray(history_init["t"], dtype=float)
        if (not times.size or not np.all(np.diff(times) > 0)
                or not np.isclose(checkpoint["solve_h_m"], coarse.h)
                or not np.isclose(checkpoint["dt_s"], dt)
                or not np.isclose(checkpoint["final_T_max_K"], T_init.max(), rtol=0, atol=1e-6)
                or not -1e-9 <= t_start - times[-1] <= dt + 1e-9
                or not 0 <= peak_init[1] <= t_start
                or peak_init[0] < max(history_init["T_max"])):
            raise ValueError("resume snapshot, history and transient settings disagree")
    try:
        rad = RA.RadiationModel(coarse, n_rays=4, far_field_cells=4)
    except ValueError:
        rad = RA.RadiationModel(coarse, n_rays=4)
    tr = HF.solve_coupled_transient(
        coarse, spec, phs.voltage_V, rad, dt=dt, t_end=t_end,
        T_env=phs.T_env_K, h_c=0.0, T_init=T_init,
        max_steps=max_steps, record_every=4, T_cap_K=None,
        linear_solver=linear_solver, cg_tol=cg_tol, cg_maxiter=cg_maxiter,
        t_start=t_start, history_init=history_init, peak_init=peak_init)
    hist = tr["history"]
    peak = float(tr.get("temperature_peak_over_time_K"))
    tail = hist["T_max"][-5:] if len(hist["T_max"]) >= 5 else hist["T_max"]
    summary = {
        "solve_h_m": float(coarse.h),
        "design_h_m": float(grid.h),
        "coarsen_k": int(k),
        "dt_s": float(dt),
        "horizon_s": float(t_end),
        "t_start_s": float(tr.get("t_start_s", 0.0)),
        "segment_steps": int(tr.get("steps", 0)),
        "n_steps": prior_steps + int(tr.get("steps", 0)),
        "n_recorded_points": len(hist["t"]),
        "peak_T_K": peak,
        "peak_basis": peak_basis,
        "t_at_peak_s": tr["t_at_peak_s"],
        "final_T_max_K": float(tr.get("T_max_K")),
        "final_t_s": float(tr.get("t_end_s")),
        "steady_reached": bool(tr.get("steady_reached", False)),
        "energy_imbalance_all_bands": tr.get("energy_imbalance_all_bands"),
        "dU_dt_W": tr["dU_dt_W"],
        "energy_residual_with_storage": tr["energy_residual_with_storage"],
        "inner_unconverged_steps_in_segment": tr["inner_unconverged_steps"],
        "tail_T_max_spread_K": (max(tail) - min(tail)) if tail else None,
        "P_in_W": tr.get("P_in_W"),
        "P_rad_all_W": tr.get("P_rad_all_W"),
        "P_electrode_W": tr.get("P_electrode_W"),
        "linear_solver": tr.get("linear_solver"),
        "cg_fallbacks": tr.get("cg_fallbacks"),
        "wall_seconds": round(time.time() - t0, 1),
    }
    if save_T_path:
        final_T = np.asarray(tr["T"], float)
        np.save(save_T_path, final_T)
        checkpoint = {**summary, "mesh_sha256": mesh_sha256,
                      "temperature_sha256": sha256(final_T.tobytes()).hexdigest()}
        Path(save_history_path).write_text(json.dumps({
            "checkpoint": checkpoint, "history": hist,
        }), encoding="utf-8")
    return summary


def split_uniformity(T, grid):
    """Temperature uniformity over the EMISSIVE surface vs the ELECTRODE region.

    Surface statistics count each cell owning a radiating facet once.
    """
    out = {}
    T = np.asarray(T, float)
    mask = np.asarray(grid.mask, bool)
    fixed = mask & np.asarray(grid.meta.get("fixed", np.zeros_like(mask)), bool)
    facets, radiates = RA.radiating_facets(grid, area_model="raw")
    surface = np.zeros_like(mask)
    surface[tuple(facets.cells[radiates].T)] = True
    for name, sel in (("emissive_surface", surface),
                      ("electrode_region", mask & fixed)):
        Ts = T[sel]
        if not Ts.size:
            continue
        out[name] = {
            "n_cells": int(sel.sum()),
            "selection": ("radiating_facet_owner_cells" if name == "emissive_surface"
                          else "fixed_electrode_cells"),
            "T_mean_K": float(Ts.mean()),
            "T_std_K": float(Ts.std()),
            "CV_T": float(Ts.std() / Ts.mean()) if Ts.mean() > 0 else float("nan"),
            "T_P95_K": float(np.percentile(Ts, 95)),
            "T_P99_K": float(np.percentile(Ts, 99)),
            "T_max_K": float(Ts.max()),
            "T_min_K": float(Ts.min()),
        }
    return out


def main() -> int:
    mask = np.load(MASK)
    if mask.dtype != bool:
        mask = mask > 0.5
    grid = _grid(mask)
    spec = official_problem_spec()
    out = {"schema": "v11.engineering/1", "candidate": "v9_sac_s2"}

    # Transient-only mode lets a long or dt-sensitivity run avoid re-doing the
    # cached steady, thermoelastic and geometry passes.  It writes the same
    # schema and never pretends that a short horizon is a full horizon.
    if os.environ.get("V11_TRANSIENT_ONLY") == "1":
        base = json.loads(OUT.read_text()) if OUT.exists() else out
        tr_k = int(os.environ.get("V11_TRANSIENT_K", "1"))
        tr_dt = float(os.environ.get("V11_TRANSIENT_DT", "0.002"))
        tr_end = float(os.environ.get("V11_TRANSIENT_T_END", "0.1"))
        tr_solver = os.environ.get("V11_TRANSIENT_SOLVER", "splu")
        tr_cg_tol = float(os.environ.get("V11_CG_TOL", "1e-7"))
        tr_cg_maxiter = int(os.environ.get("V11_CG_MAXITER", "800"))
        resume_T = os.environ.get("V11_RESUME_T")
        resume_hist = os.environ.get("V11_RESUME_HISTORY")
        save_T = os.environ.get("V11_SAVE_T")
        save_hist = os.environ.get("V11_SAVE_HISTORY")
        print("=== transient-only solve ===", flush=True)
        tr = fine_mesh_transient(grid, spec, k=tr_k, dt=tr_dt,
                                 t_end=tr_end,
                                 max_steps=max(1,
                                     int(round(tr_end / tr_dt)) + 2),
                                 linear_solver=tr_solver,
                                 cg_tol=tr_cg_tol,
                                 cg_maxiter=tr_cg_maxiter,
                                 resume_T_path=resume_T,
                                 resume_history_path=resume_hist,
                                 resume_summary_path=os.environ.get("V11_RESUME_SUMMARY"),
                                 save_T_path=save_T,
                                 save_history_path=save_hist)
        base["fine_transient"] = tr
        OUT.write_text(json.dumps(base, indent=2, default=float))
        print(f"  k={tr_k} dt={tr_dt} horizon={tr_end} "
              f"peak_T={tr['peak_T_K']:.1f} @t={tr['t_at_peak_s']:.3f}s "
              f"({tr['wall_seconds']}s) -> {OUT}", flush=True)
        return 0

    # 1. 0.1 mm fine-mesh steady (cached so a transient retry never re-solves)
    print("=== 0.1mm fine-mesh steady solve ===", flush=True)
    if STEADY_CACHE.exists() and STEADY_T_CACHE.exists():
        st_meta = json.loads(STEADY_CACHE.read_text())
        T_fine = np.load(STEADY_T_CACHE)
        g1 = FE.install_fixed_electrode(grid)
        coarse, _guard = MR.coarsen_guard(
            g1, 1, spec=spec.spec, gap_diagnostics=False)
        st = dict(st_meta)
        print(f"  cached steady: R={st['R_Ohm']:.3f} "
              f"band1={st['band1_W']:.2f}", flush=True)
    else:
        st = fine_mesh_steady(grid, spec)
        st_meta = {k: v for k, v in st.items() if k not in ("T", "coarse")}
        STEADY_CACHE.write_text(json.dumps(st_meta, indent=2, default=float))
        np.save(STEADY_T_CACHE, np.asarray(st["T"], float))
        T_fine = st["T"]
        coarse = st["coarse"]
        print(f"  R={st['R_Ohm']:.3f} P_in={st['P_in_W']:.1f} "
              f"T_max={st['T_max_K']:.1f} band1={st['band1_W']:.2f} "
              f"({st['wall_seconds']}s)", flush=True)
    out["fine_steady"] = st_meta
    # 2. 0.1 mm fine-mesh transient
    print("=== 0.1mm fine-mesh cold-start transient ===", flush=True)
    tr_k = int(os.environ.get("V11_TRANSIENT_K", "1"))
    tr_dt = float(os.environ.get("V11_TRANSIENT_DT", "0.002"))
    tr_end = float(os.environ.get("V11_TRANSIENT_T_END", "0.1"))
    tr = fine_mesh_transient(grid, spec, k=tr_k, dt=tr_dt,
                             t_end=tr_end, max_steps=max(1,
                                 int(round(tr_end / tr_dt)) + 2))
    out["fine_transient"] = tr
    print(f"  peak_T={tr['peak_T_K']:.1f} @t={tr['t_at_peak_s']:.3f}s "
          f"({tr['wall_seconds']}s)", flush=True)

    # 3. split uniformity (emissive vs electrode) on the fine-mesh T
    out["temperature_uniformity_split"] = split_uniformity(T_fine, coarse)

    # 4. real FE thermoelastic + gravity on a coarsened grid (FE is heavy)
    print("=== real FE thermoelastic + gravity ===", flush=True)
    # FE on the 0.2 mm coarse grid (k=2) to keep the matrix tractable
    g2 = FE.install_fixed_electrode(grid)
    coarse2, guard2 = MR.coarsen_guard(g2, 2, spec=spec.spec, gap_diagnostics=False)
    # sample T onto the k=2 grid by averaging 2x2x2 blocks
    T2 = _downsample_field(T_fine, 2)
    if T2.shape != coarse2.shape:
        T2 = T2[:coarse2.shape[0], :coarse2.shape[1], :coarse2.shape[2]]
    cm2 = np.asarray(coarse2.mask, bool)
    # FE needs temperature on ALL grid cells (fill void with env)
    T_full = np.full(coarse2.shape, 300.0)
    T_full[cm2] = T2[cm2]
    try:
        fe = MFE.solve_thermoelastic(coarse2, T_full, T_ref=300.0,
                                     gravity=True, fix_both_ends=True)
        fe_out = {k: v for k, v in fe.items() if k not in ("u", "von_mises_Pa")}
        out["real_thermoelastic"] = fe_out
        print(f"  max_disp={fe['max_displacement_m']*1e3:.3f}mm "
              f"max_stress={fe['max_stress_Pa']/1e9:.2f}GPa", flush=True)
    except Exception as e:
        out["real_thermoelastic"] = {"status": f"FE_FAILED: {type(e).__name__}: {e}"}
        print(f"  FE failed: {e}", flush=True)

    # 5. min wall / gap / key connection region (on the k=2 grid, geometry metrics)
    print("=== geometry features ===", flush=True)
    try:
        geo = MFE.min_wall_thickness(coarse2)
        conn = MFE.connection_region(coarse2, T_full)
        out["geometry_features"] = {**geo, **conn}
        print(f"  min_wall={geo['min_wall_thickness_m']*1e3:.3f}mm "
              f"min_gap={geo['min_gap_m']*1e3:.3f}mm "
              f"bottom_neck={conn['bottom_neck_cells']} cells", flush=True)
    except Exception as e:
        out["geometry_features"] = {"status": f"ERR: {e}"}
        print(f"  geometry err: {e}", flush=True)

    # 6. evaporation + creep relative risk (on the fine-mesh T, relative only)
    out["evaporation_risk"] = M3.evaporation_risk(coarse, T_fine)
    out["creep_risk"] = M3.creep_risk(T_fine, coarse)

    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nwrote {OUT}")
    return 0


def _downsample_field(T, k):
    """Average kxk blocks to downsample a field by integer factor k."""
    T = np.asarray(T, float)
    s = T.shape
    new = tuple(x // k for x in s)
    out = np.zeros(new)
    for i in range(new[0]):
        for j in range(new[1]):
            for l in range(new[2]):
                out[i, j, l] = T[i*k:(i+1)*k, j*k:(j+1)*k, l*k:(l+1)*k].mean()
    return out


if __name__ == "__main__":
    raise SystemExit(main())
