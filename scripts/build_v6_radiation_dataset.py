"""v6 step 3: build a REAL radiation-response dataset.

The v5 lesson was that a legal geometry change is not automatically a radiation
change.  v6 therefore needs labelled examples -- geometry -> measured 0-3 um net
power -- before it can train anything that reacts to radiation.

Every sample is a genuine structure on the 0.1 mm design lattice, evaluated with
the same real 100 V coupled solve used by the official re-check.  For each
sample the script records the parent geometry hash, the action that produced it,
the geometric magnitude of that action, and the measured changes in band1, R,
input power, surface temperature, area and self-occlusion.

Sampling is LINEAGE based, so the train/validation/test split can be made by
structure family instead of by random row: a random split would put two nearly
identical siblings on both sides and flatter any predictor.

Usage::

    # 3 shards in parallel, then merge
    python scripts/build_v6_radiation_dataset.py --shard 0 --of 3
    python scripts/build_v6_radiation_dataset.py --shard 1 --of 3
    python scripts/build_v6_radiation_dataset.py --shard 2 --of 3
    python scripts/build_v6_radiation_dataset.py --merge

``--noise`` runs the numerical-noise study (same structure, different radiation
seed) that defines what counts as a real change instead of a solver wobble.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from naura_topopt.official3d.feasible_library import FeasibleLibrary  # noqa: E402
from naura_topopt.official_rl import radiation_actions as RDA            # noqa: E402
from naura_topopt.official_rl import topology_actions as TS             # noqa: E402
from naura_topopt.official_rl.contracts import mesh_hash                # noqa: E402
from naura_topopt.official_rl.problem_spec import official_problem_spec  # noqa: E402
from naura_topopt.official_rl.radiation_eval import measure_100v        # noqa: E402

LIB = ROOT / "data" / "feasible_library"
OUT = ROOT / "data" / "radiation_dataset"
MASKS = OUT / "masks"
SPEC = official_problem_spec()

#: which (start, action mode, style) families this dataset covers.  Styles are
#: selected by the action vector in training; here they are forced so that each
#: family is a recognisable mechanism, not a random mix.
FAMILIES = [
    ("s1_series_box", "radiation_sensitive", "fin"),
    ("s1_series_box", "radiation_sensitive", "open"),
    ("s1_series_box", "radiation_sensitive", "reroute"),
    ("s1_series_box", "topology_safe", "swap"),
    ("branch_stubs", "radiation_sensitive", "fin"),
    ("branch_stubs", "radiation_sensitive", "open"),
    ("branch_stubs", "topology_safe", "swap"),
]


def _force_style(a: np.ndarray, style: str) -> np.ndarray:
    """Map a continuous action onto a requested style bucket."""
    a = np.array(a, float)
    idx = {"swap": 0, "fin": 0, "path": 1, "open": 1, "surface": 2,
           "reroute": 2}.get(style, 0)
    a[0] = -1.0 + (idx + 0.5) * (2.0 / 3.0)
    return a


def _upsample(T: np.ndarray, shape: tuple[int, ...]) -> np.ndarray | None:
    """Nearest-neighbour upsample of the coarse T field onto the design grid."""
    if T is None:
        return None
    rep = np.repeat(np.repeat(np.repeat(T, 2, 0), 2, 1), 2, 2)
    out = np.zeros(shape, float)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(rep.shape, shape))
    out[sl] = rep[sl]
    return out


def _safe_name(geometry_hash: str) -> str:
    """Filesystem-safe name: the contract hash carries a ``sha256:`` prefix."""
    return str(geometry_hash).split(":")[-1][:24]


_BASE_CACHE: dict[str, dict] = {}


def _base_measure(start_id: str) -> dict:
    """One real 100 V solve per starting structure, reused across lineages."""
    if start_id not in _BASE_CACHE:
        g = FeasibleLibrary(LIB).load_grid(start_id)
        _BASE_CACHE[start_id] = measure_100v(g, SPEC, keep_fields=True,
                                             label="LINEAGE_START")
    return _BASE_CACHE[start_id]


def build_lineage(start_id: str, style: str, mode: str, rng: np.random.Generator,
                  n_moves: int = 2):
    """Apply a short sequence of real moves; yield (grid, action_info) pairs."""
    lib = FeasibleLibrary(LIB)
    g = lib.load_grid(start_id)
    base = dict(_base_measure(start_id))
    heat = _upsample(base.get("_T"), g.shape)
    rows = []
    for i in range(n_moves):
        from naura_topopt.official_rl.actions import HierarchicalActionSpace
        sp = HierarchicalActionSpace(SPEC, design_grid=g, seed=int(rng.integers(1e6)),
                                     action_mode=mode)
        # the RL runs use the 0.2 mm re-check lattice; the default action-space
        # spec is the 0.5 mm screening lattice.  Without this override a whole
        # q=5 solver block cannot fit inside a 2-cell wall and every proposal
        # is NO_CANDIDATE (which would make the dataset unrepresentative).
        from dataclasses import replace
        sp.cfg.spec = replace(sp.cfg.spec, solve_resolution_m=0.0002)
        sp.heat_field = heat
        a = sp.sample()
        a = _force_style(a, style)
        a[3] = -0.2 + 0.55 * i           # increasing move size along the lineage
        ng, rec = sp.act(g, a, step=i)
        if ng is None:
            break
        g = ng
        # the heat prior stays the lineage START's real field; moves are never
        # re-labelled with a field they were not proposed from
        rows.append({"grid": g, "action": rec.to_dict(),
                     "parent_hash": rec.hash_before,
                     "action_mode": mode, "style": style,
                     "move_index": i})
    return base, rows


def _delta(child: dict, parent: dict) -> dict[str, Any]:
    def d(key, pct=False):
        a, b = parent.get(key), child.get(key)
        if a is None or b is None:
            return None
        if pct:
            return float(100.0 * (b - a) / a) if a else None
        return float(b - a)
    return {
        "d_band1_W": d("P_band1_W"),
        "d_band1_pct": d("P_band1_W", pct=True),
        "d_R_Ohm": d("R_Ohm"),
        "d_P_in_W": d("P_in_W"),
        "d_eta_band1": d("eta_band1"),
        "d_area_cm2": d("area_cm2"),
        "d_T_max_K": d("T_max_K"),
        "d_T_eff_K": d("T_eff_K"),
        "d_occlusion_fraction": d("occlusion_fraction"),
        "d_safety_margin_K": d("safety_margin_K"),
    }


def run_shard(idx: int, of: int, per_family: int = 1) -> Path:
    rng = np.random.default_rng(20260 + idx)
    fams = FAMILIES[idx::of]
    OUT.mkdir(parents=True, exist_ok=True)
    MASKS.mkdir(parents=True, exist_ok=True)
    out = OUT / f"shard_{idx}.jsonl"
    seen: set[str] = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(json.loads(line)["geometry_hash"])
    t0 = time.perf_counter()
    n = 0
    with out.open("a", encoding="utf-8") as fh:
        for start_id, mode, style in fams:
            for k in range(per_family):
                fam = f"{start_id}:{mode}:{style}"
                base, rows = build_lineage(start_id, style, mode, rng,
                                           n_moves=2)
                parent = base
                for r in rows:
                    g = r["grid"]
                    gh = mesh_hash(g)
                    if gh in seen:
                        parent = None
                        continue
                    seen.add(gh)
                    t = time.perf_counter()
                    meas = measure_100v(g, SPEC, label=f"{fam}:step{r['move_index']}",
                                        keep_fields=True)
                    for _k in ("_sol", "_T", "_q", "_coarse"):
                        meas.pop(_k, None)
                    np.save(MASKS / f"{_safe_name(gh)}.npy",
                            np.ascontiguousarray(g.mask, bool))
                    rr = {
                        "geometry_hash": gh,
                        "family": fam,
                        "parent_hash": r["parent_hash"],
                        "start": start_id,
                        "action_mode": mode,
                        "style": style,
                        "move_index": int(r["move_index"]),
                        "action": r["action"],
                        "magnitude": {
                            "cells_moved": int(r["action"].get("cells_moved") or 0),
                            "n_pairs": (r["action"].get("action_params") or {}).get("n_pairs"),
                            "d_exposed_area_mm2": (r["action"].get("action_params")
                                                   or {}).get("d_exposed_area_mm2"),
                        },
                        "measurement": meas,
                        "delta_vs_parent": _delta(meas, parent) if parent else None,
                        "delta_vs_start": _delta(meas, base),
                        "seconds": round(time.perf_counter() - t, 2),
                        "mask_file": str((MASKS / f"{_safe_name(gh)}.npy")
                                         .relative_to(ROOT)),
                    }
                    fh.write(json.dumps(rr, ensure_ascii=False) + "\n")
                    fh.flush()
                    n += 1
                    parent = meas
                    print(f"[shard {idx}] {fam} step{r['move_index']} "
                          f"band1={meas.get('P_band1_W'):.2f} "
                          f"feasible={meas.get('feasible')} "
                          f"({rr['seconds']}s)", flush=True)
    print(f"[shard {idx}] wrote {n} samples to {out} in "
          f"{time.perf_counter()-t0:.0f}s", flush=True)
    return out


def run_noise() -> Path:
    """Same structures, different radiation seeds -> numerical noise floor."""
    lib = FeasibleLibrary(LIB)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "noise_study.json"
    rows = []
    for cid in ("s1_series_box", "branch_stubs"):
        g = lib.load_grid(cid)
        vals = []
        for seed in (0, 1, 2):
            m = measure_100v(g, SPEC, rad_seed=seed, label=f"NOISE_{cid}")
            vals.append({"rad_seed": seed, "P_band1_W": m["P_band1_W"],
                         "T_max_K": m["T_max_K"], "R_Ohm": m["R_Ohm"],
                         "seconds": m["seconds"]})
            print(f"[noise] {cid} seed={seed} band1={m['P_band1_W']:.3f}", flush=True)
        b = np.array([v["P_band1_W"] for v in vals])
        rows.append({"candidate": cid, "runs": vals,
                     "band1_mean_W": float(b.mean()),
                     "band1_std_W": float(b.std(ddof=1)),
                     "band1_range_pct": float(100 * (b.max() - b.min()) / b.mean()),
                     "band1_rel_std_pct": float(100 * b.std(ddof=1) / b.mean())})
    out.write_text(json.dumps({"schema": "official_rl.v6_noise_study/1",
                               "note": ("same geometry, same PDE settings, only "
                                        "the Monte-Carlo view-factor seed differs; "
                                        "this bounds what a real change is"),
                               "rows": rows}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    return out


def merge() -> Path:
    files = sorted(OUT.glob("shard_*.jsonl"))
    rows: list[dict] = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    # family-level split: no sibling appears on two sides
    fams = sorted({r["family"] for r in rows})
    test = {f for f in fams if f.startswith("branch_stubs")}
    val = {f for f in fams if f.endswith(":open") and f not in test}
    split = {}
    for r in rows:
        r["split"] = ("test" if r["family"] in test
                      else "val" if r["family"] in val else "train")
        split.setdefault(r["family"], r["split"])

    noise = {}
    nf = OUT / "noise_study.json"
    if nf.exists():
        nd = json.loads(nf.read_text(encoding="utf-8"))
        noise = {"band1_rel_std_pct_max": max(r["band1_rel_std_pct"]
                                              for r in nd["rows"]),
                 "band1_range_pct_max": max(r["band1_range_pct"]
                                            for r in nd["rows"]),
                 "rows": nd["rows"]}
    floor = float(noise.get("band1_range_pct_max") or 0.0)
    # Audit: a move that does not change the k=2 coarse occupancy is INVISIBLE
    # to the PDE.  Such a sample is a real solve of an unchanged solved shape,
    # and must never be used to teach a radiation direction.
    from naura_topopt.official3d.feasible_library import FeasibleLibrary
    from naura_topopt.official_rl import radiation_actions as RDA
    lib = FeasibleLibrary(LIB)
    by_hash = {r["geometry_hash"]: ROOT / r["mask_file"] for r in rows
               if r.get("mask_file")}

    def _parent_mask(r: dict):
        if int(r.get("move_index") or 0) == 0:
            return np.asarray(lib.load_grid(r["start"]).mask, bool)
        p = by_hash.get(r.get("parent_hash"))
        return np.load(p) if p else None

    for r in rows:
        cm1 = np.load(ROOT / r["mask_file"])
        cm0 = _parent_mask(r)
        changed = None
        if cm0 is not None and cm0.shape == cm1.shape:
            k = 2
            changed = bool(np.any(RDA._block_solid(cm1, k)
                                  ^ RDA._block_solid(cm0, k)))
        r["coarse_changed"] = changed
        dv = (r.get("delta_vs_parent") or {}).get("d_band1_pct")
        if changed is False:
            r["label"] = "SUBGRID_INVISIBLE"
        elif dv is None or abs(dv) <= floor:
            r["label"] = "AMBIGUOUS_WITHIN_NUMERICAL_FLOOR"
        else:
            r["label"] = "GAIN" if dv > 0 else "LOSS"
    payload_subgrid = sum(1 for r in rows if r["label"] == "SUBGRID_INVISIBLE")
    payload = {
        "schema": "official_rl.v6_radiation_dataset/1",
        "n_samples": len(rows),
        "noise_floor_band1_pct": floor,
        "noise_study": noise,
        "family_split": split,
        "n_by_split": {s: sum(1 for r in rows if r["split"] == s)
                       for s in ("train", "val", "test")},
        "n_by_family": {f: sum(1 for r in rows if r["family"] == f) for f in fams},
        "n_by_label": {lab: sum(1 for r in rows if r["label"] == lab)
                       for lab in ("GAIN", "LOSS",
                                   "AMBIGUOUS_WITHIN_NUMERICAL_FLOOR",
                                   "SUBGRID_INVISIBLE")},
        "n_subgrid_invisible": payload_subgrid,
        "samples": rows,
        "note": ("every sample is a real structure evaluated with a real 100 V "
                 "coupled solve; a band1 change inside the noise floor is "
                 "labelled AMBIGUOUS and is never used as a clear win."),
    }
    p = OUT / "v6_dataset.json"
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                 encoding="utf-8")
    print(f"[merge] {len(rows)} samples, floor={floor:.2f}%, "
          f"splits={payload['n_by_split']}, labels={payload['n_by_label']}")
    return p


def fit_direction() -> Path:
    """Fit the bounded 0-3 um direction model on the merged dataset."""
    from naura_topopt.official_rl.direction_model import fit as dm_fit
    p = OUT / "v6_dataset.json"
    if not p.exists():
        raise SystemExit(f"{p} missing -- run --merge first")
    ds = json.loads(p.read_text(encoding="utf-8"))
    model = dm_fit(ds)
    out = OUT / "direction_model.json"
    model.save(out)
    rep = model.report or {}
    print(f"[direction] {out}")
    print(f"[direction] verdict={rep.get('verdict')}")
    for s, v in (rep.get("per_split") or {}).items():
        print(f"[direction] {s}: n={v.get('n')} sign_acc={v.get('sign_accuracy')} "
              f"mae_pct={v.get('mae_pct')}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--of", type=int, default=3)
    ap.add_argument("--per-family", type=int, default=1)
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--fit-direction", action="store_true")
    a = ap.parse_args()
    if a.noise:
        print(run_noise())
    elif a.fit_direction:
        print(fit_direction())
    elif a.merge:
        print(merge())
    elif a.shard is not None:
        print(run_shard(a.shard, a.of, a.per_family))
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
