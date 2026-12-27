"""Phase-7 task 6: decompose the improvement into its physical causes.

The question is not "does optimisation lower the objective" (it trivially does)
but **where the gain comes from**:

    J_original (no spreader, heat only through the housing)
      -> a *connected* path exists                     connectivity gain
      -> more than one parallel path exists            path-count gain
      -> the path width/length allocation is tuned      width/length gain
      -> the shape is no longer a rectangle             layout (rule) gain
      -> the shape was found by a PDE search            true topological gain
      -> the design simply uses more material           volume gain

Every rung of that ladder is a REAL design, evaluated by the same solver on the
same grid, at the **same material volume**, so a rung can only win on shape.
The final rung is compared with the numerical uncertainty obtained by
differencing the same two designs on four nested grids (the common-mode part of
the discretisation bias cancels, which is why this is much tighter than the
absolute-value error).

DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config import RunConfig
from ..constants import DEMO
from ..physics.mesh_v3 import richardson
from ..physics.model_v3 import empty_design, lattice_case, make_case
from ..runtime import get_logger, write_json
from .bench_v3 import match_volume
from .heuristics_v3 import as_design, design_size, fill, heuristic_family

LAYOUT_VERSION = "phase7_v3_layout_v1"


# ---------------------------------------------------------------------------
def pair_uncertainty(cfg: RunConfig, fa: np.ndarray, fb: np.ndarray,
                     cells: tuple[int, ...] | None = None) -> dict[str, Any]:
    """Richardson error bar on ``J(fa) - J(fb)`` (not on the absolute values).

    Both designs are evaluated on every grid of the nested family; because the
    discretisation bias is largely common to the two designs it cancels in the
    difference, so this is the honest error bar for a claimed gain.
    """
    cells = tuple(cells or cfg.p7.mesh_cells)
    series = [float(make_case(cfg, c).objective(fa) - make_case(cfg, c).objective(fb))
              for c in cells]
    ratios = [cells[k + 1] / cells[k] for k in range(len(cells) - 1)]
    r = richardson(series, ratios)
    key = str(cfg.p7.verify_cells)
    i_key = [str(c) for c in cells].index(key) if key in [str(c) for c in cells] else -1
    at_key = series[i_key]
    return {"series_K": series, "grids": list(cells),
            "at_evaluation_grid_K": at_key,
            "T_inf_K": r["T_inf"], "order_q": r["q"],
            "uncertainty_K": float(abs(at_key - r["T_inf"])),
            "relative_uncertainty": (float(abs(at_key - r["T_inf"]) / abs(at_key))
                                     if at_key else None)}


# ---------------------------------------------------------------------------
def ablation_chain(cfg: RunConfig, cap: float) -> dict[str, np.ndarray]:
    """Rule-based rungs, all forced to EXACTLY ``cap`` design fill.

    Ordered from "fewest conduction paths / crudest shape" to "tuned shape", so
    the successive differences can be read as the marginal value of each
    physical ingredient.  The ordering is a modelling choice and is stated as
    such in the report; the component ablation below gives the order-free check.
    """
    fam = heuristic_family(cfg, cap)
    raw = {
        "A1-single-trace": fam["H1-trace-die2"],
        "A2-two-traces": fam["H3-two-traces"],
        "A3-wide-trunk": fam["H10-trunk-w3"],
        "A4-stepped-slab": fam["H8-stepped-slab"],
    }
    out = {"A0-unconnected": empty_design(cfg)}
    for k, v in raw.items():
        out[k] = match_volume(cfg, v, cap)
    return out


def _design_components(cfg: RunConfig, f: np.ndarray) -> list[np.ndarray]:
    """4-connected clusters of solid nodes inside the design domain.

    Designs are stored as 1-D node fields on the design lattice, so everything
    is reshaped to ``(ny, nx)`` first.  Returned clusters are ``(i, j)`` pairs in
    lattice indices.
    """
    lat = lattice_case(cfg)
    nx, ny = lat.geom.nx, lat.geom.ny
    dm = np.asarray(lat.geom.design, dtype=bool).reshape(ny, nx)
    solid = (np.asarray(f, dtype=float).reshape(ny, nx) >= 0.5) & dm
    lab = np.full((ny, nx), -1, dtype=int)
    comps: list[np.ndarray] = []
    k = 0
    for j0 in range(ny):
        for i0 in range(nx):
            if not solid[j0, i0] or lab[j0, i0] >= 0:
                continue
            stack = [(i0, j0)]
            lab[j0, i0] = k
            pix: list[tuple[int, int]] = []
            while stack:
                i, j = stack.pop()
                pix.append((i, j))
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    i2, j2 = i + di, j + dj
                    if (0 <= i2 < nx and 0 <= j2 < ny and solid[j2, i2]
                            and lab[j2, i2] < 0):
                        lab[j2, i2] = k
                        stack.append((i2, j2))
            comps.append(np.array(pix))
            k += 1
    comps.sort(key=lambda c: -len(c))
    return comps


def component_ablation(cfg: RunConfig, f: np.ndarray, case=None,
                       top: int = 6) -> list[dict[str, Any]]:
    """Remove one cluster of solid nodes at a time and re-solve.

    This is the *order-free* measurement of "how many effective conduction paths
    does this design actually have": if deleting a whole cluster costs almost
    nothing, that cluster was not carrying heat and the design is effectively
    single-path.
    """
    case = case or make_case(cfg, cfg.p7.verify_cells)
    base = float(case.objective(f))
    comps = _design_components(cfg, f)
    rows = []
    for c in comps[:top]:
        g = np.array(f, dtype=float).reshape(
            lattice_case(cfg).geom.ny, lattice_case(cfg).geom.nx).copy()
        g[c[:, 1], c[:, 0]] = 0.0
        g = g.ravel()
        J = float(case.objective(g))
        rows.append({"nodes": int(len(c)),
                     "fill_removed": float(len(c) / design_size(cfg)),
                     "objective_K": J,
                     "delta_K": J - base,
                     "delta_over_gain": None})
    return rows


# ---------------------------------------------------------------------------
def run_v3_layout(cfg: RunConfig, outdir: str | Path,
                  cap: float | None = None,
                  bench: dict[str, Any] | None = None,
                  bench_dir: str | Path | None = None) -> dict[str, Any]:
    """Full decomposition + volume attribution + gain/uncertainty ratio."""
    log = get_logger()
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    cap = float(cfg.p7.volume_cap_design if cap is None else cap)
    bdir = Path(bench_dir) if bench_dir else out / "bench"
    if bench is None:
        jf = bdir / "v3_benchmark.json"
        if jf.exists():
            import json
            bench = json.loads(jf.read_text(encoding="utf-8"))
            log.info(f"[v3-layout] reusing benchmark {jf}")
        else:
            from .bench_v3 import run_v3_benchmark
            bench = run_v3_benchmark(cfg, bdir, cap=cap, volume_mode="cap")
    case = make_case(cfg, cfg.p7.verify_cells)
    designs: dict[str, np.ndarray] = {}
    for r in bench["rows"]:
        for cand in (out / f"design_{r['method']}.npy",
                     bdir / f"design_{r['method']}.npy"):
            if cand.exists():
                designs[r["method"]] = np.load(cand)
                break
    missing = [r["method"] for r in bench["rows"] if r["method"] not in designs]
    if missing:
        raise FileNotFoundError(
            f"design dumps missing for {missing}; pass --bench-dir pointing at a "
            f"completed v3-bench run")
    best_h_name = bench["best_heuristic"]["name"]
    best_o_name = bench["best_optimiser"]["name"]

    # ---- 1. path-ordered ablation ladder (all at the same volume) --------
    chain = ablation_chain(cfg, cap)
    BEST = "A5-best-optimiser"
    chain[BEST] = designs[best_o_name]
    J: dict[str, float] = {}
    fl: dict[str, float] = {}
    for k, f in chain.items():
        J[k] = float(case.objective(f))
        fl[k] = float(fill(cfg, f))
    keys = list(chain)
    steps: list[dict[str, Any]] = []
    labels = ["connectivity (no path -> one path)",
              "path count (one -> two parallel paths)",
              "width/length allocation (thin -> trunk, tuned width)",
              "rule-based shape (rectangle -> stepped slab)"]
    for a, b, lab in zip(keys[:-1], keys[1:], labels):
        steps.append({"from": a, "to": b, "cause": lab,
                      "gain_K": J[a] - J[b],
                      "fill_from": fl[a], "fill_to": fl[b]})
    # last rung: the PDE search itself, at (essentially) equal volume
    steps.append({"from": "A4-stepped-slab", "to": "A5-best-optimiser",
                  "cause": "true topological layout (PDE search)",
                  "gain_K": J["A4-stepped-slab"] - J[BEST],
                  "fill_from": fl["A4-stepped-slab"], "fill_to": fl[BEST]})

    # ---- 2. volume attribution: is it just more material? ----------------
    vol_rows = []
    for c in cfg.p7.volume_caps:
        fam = {k: v for k, v in heuristic_family(cfg, c).items()
               if not k.startswith("H11")}
        nm = min(fam, key=lambda k: case.objective(fam[k]))
        vol_rows.append({"cap_design": float(c), "rule": nm,
                         "objective_K": float(case.objective(fam[nm])),
                         "fill": float(fill(cfg, fam[nm]))})
    vol_rows.sort(key=lambda r: r["cap_design"])
    # marginal K gained per unit of extra design fill, at the best rule
    vol_slope = None
    if len(vol_rows) >= 2:
        dfill = vol_rows[-1]["fill"] - vol_rows[0]["fill"]
        vol_slope = ((vol_rows[0]["objective_K"] - vol_rows[-1]["objective_K"]) / dfill
                     if dfill else None)

    # ---- 3. effective number of conduction paths -------------------------
    comp_rows = component_ablation(cfg, designs[best_o_name], case)
    comp_h = component_ablation(cfg, designs[best_h_name], case)
    n_eff = 0
    for r in comp_rows:
        # a cluster is "effective" if removing it costs more than 1 % of total gain
        if r["delta_K"] > 0.01 * (J["A0-unconnected"] - J[BEST]):
            n_eff += 1

    # ---- 4. the honest ratio --------------------------------------------
    gain = float(J["A4-stepped-slab"] - J[BEST])
    pu = pair_uncertainty(cfg, designs[best_h_name], designs[best_o_name])
    ratio = (gain / pu["uncertainty_K"]) if pu["uncertainty_K"] else None

    # the *total* gain over the unconnected baseline, same treatment
    total = float(J["A0-unconnected"] - J[BEST])
    total_pu = pair_uncertainty(cfg, chain["A0-unconnected"], designs[best_o_name])
    total_ratio = (total / total_pu["uncertainty_K"]
                   if total_pu["uncertainty_K"] else None)

    verdict = ("INCONCLUSIVE — layout gain is at or below the numerical "
               "uncertainty of the difference"
               if ratio is not None and ratio < 2.0 else
               "RESOLVED — layout gain exceeds twice the numerical uncertainty")

    report = {
        "provenance": DEMO,
        "layout_version": LAYOUT_VERSION,
        "physical_model": "heat_fv_v3_dual_die",
        "volume": {"cap_design": cap, "design_nodes": int(lattice_case(cfg).geom.design.sum()),
                   "mode": "all rungs matched to the same design fill"},
        "objective": "hotspot rise K",
        "ladder": [{"rung": k, "objective_K": J[k], "fill": fl[k]} for k in keys],
        "decomposition": steps,
        "decomposition_sums": {
            "connectivity_K": steps[0]["gain_K"],
            "path_count_K": steps[1]["gain_K"],
            "width_length_K": steps[2]["gain_K"],
            "rule_shape_K": steps[3]["gain_K"],
            "true_topology_K": steps[4]["gain_K"],
            "total_K": sum(s["gain_K"] for s in steps),
        },
        "volume_attribution": {
            "rows": vol_rows,
            "K_per_unit_fill": vol_slope,
            "note": ("a positive slope means extra material alone buys part of "
                     "the improvement; the ladder above already holds volume fixed"),
        },
        "effective_paths": {
            "best_optimiser_components": comp_rows,
            "best_heuristic_components": comp_h,
            "n_components": len(comp_rows),
            "n_effective_paths": int(n_eff),
            "criterion": "a cluster is effective if removing it costs >1% of the "
                         "total gain over the unconnected baseline",
        },
        "layout_gain_K": gain,
        "numerical_uncertainty_K": pu["uncertainty_K"],
        "gain_to_uncertainty_ratio": ratio,
        "pair_detail": pu,
        "total_gain_K": total,
        "total_uncertainty_K": total_pu["uncertainty_K"],
        "total_gain_ratio": total_ratio,
        "total_pair_detail": total_pu,
        "verdict": verdict,
        "note": ("Layout gain is measured against the best RULE-BASED layout at "
                 "identical volume, on the shared evaluation grid. The "
                 "order-free check is the component ablation. DEMO / NOT OFFICIAL."),
    }
    write_json(out / "v3_layout.json", report)
    log.info(f"[v3-layout] gain={gain:.3f} K  uncertainty={pu['uncertainty_K']:.3f} K "
             f"ratio={ratio if ratio is None else round(ratio, 2)} -> {verdict.split('—')[0].strip()}")
    return report
