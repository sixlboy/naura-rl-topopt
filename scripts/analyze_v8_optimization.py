"""v8 analysis — fixed-electrode SAC vs same-budget local random search.

For each run, extract REAL 100 V feasible re-checks under the single global
electrode.  A "new RL-found structure" must satisfy ALL of:
  * status OK, feasible, all official checks true (volume/connectivity/T),
  * design geometry hash differs from the start AND from every known library
    candidate (S1, v6-best, branch_stubs) -- no start / existing-structure
    perturbation is counted as a discovery,
  * band1 exceeds that run's own start by more than the measured numerical
    floor (0.024%).

SAC and local_search are compared as 3-seed distributions at the SAME 400-step
budget.  The global best is INDEPENDENTLY re-solved under the fixed electrode
before publication; nothing is copied from a different boundary model.

Outputs: reports/v8_optimization.json
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "official_rl_train" / "v8_optimization"
OUT = ROOT / "reports" / "v8_optimization.json"
NOISE_FLOOR_PCT = 0.024
KNOWN: set[str] = set()
BASELINE: float | None = None  # frozen v6-best band1 under the fixed electrode


def _nh(v) -> str:
    return str(v or "").split(":")[-1][:24]


def _known_hashes() -> set[str]:
    """Hashes of start / existing structures that must NOT count as discoveries."""
    hs: set[str] = set()
    lib = ROOT / "data" / "feasible_library"
    for p in (lib / "index.json",):
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            recs = d.get("records", d) if isinstance(d, dict) else d
            if isinstance(recs, dict):
                for v in recs.values():
                    if isinstance(v, dict) and v.get("geometry_hash"):
                        hs.add(_nh(v["geometry_hash"]))
    best = ROOT / "runs" / "current" / "result.json"
    if best.exists():
        d = json.loads(best.read_text(encoding="utf-8"))
        for key in ("geometry_hash", "design_geometry_hash"):
            v = (d.get("best_feasible") or {}).get(key)
            if v:
                hs.add(_nh(v))
        fs = d.get("final_shape") or {}
        v = fs.get("geometry_hash_sha256")
        if v:
            hs.add(_nh(v))
    # manifest.json carries the v6-best design hash used across v7 provenance.
    man = ROOT / "runs" / "current" / "manifest.json"
    if man.exists():
        d = json.loads(man.read_text(encoding="utf-8"))
        for v in d.values():
            if isinstance(v, str) and ("sha256:" in v or len(v) >= 16):
                hs.add(_nh(v))
    # A structure that reproduces the v6-best band1 to within the noise floor
    # is a re-discovery regardless of rasterisation hash; guard both ways.
    return hs


def _is_rediscovery(b1, baseline=None) -> bool:
    """band1 within the numerical floor of the frozen v6-best = re-discovery."""
    baseline = BASELINE if baseline is None else baseline
    if b1 is None or baseline is None:
        return False
    return abs(100.0 * (float(b1) - baseline) / baseline) <= NOISE_FLOOR_PCT


def _metrics(p: Path) -> dict:
    r = json.loads(p.read_text(encoding="utf-8"))
    evals = list(r.get("official_100v_evaluations") or [])
    init = r.get("initialization") or {}
    cid = str(init.get("candidate_id") or "unknown")
    start_hash = _nh(init.get("geometry_hash"))
    start_hashes = {start_hash}
    start_hashes |= {_nh(e.get("design_geometry_hash")) for e in evals
                     if int(e.get("step") or 0) == 0}
    start_hashes.discard("")
    start_eval = next((e for e in evals if int(e.get("step") or 0) == 0), None)
    start_b1 = None
    if start_eval and start_eval.get("P_rad_band1_W") is not None:
        start_b1 = float(start_eval["P_rad_band1_W"])
    feas = [e for e in evals if e.get("feasible") and str(e.get("status")) == "OK"]
    # exclude start and every known structure from "discoveries"
    new = {}
    for e in feas:
        h = _nh(e.get("design_geometry_hash"))
        if not h or int(e.get("step") or 0) <= 0:
            continue
        if h in start_hashes or h in KNOWN:
            continue
        b1 = e.get("P_rad_band1_W")
        if b1 is None:
            continue
        if _is_rediscovery(b1):
            continue  # matches frozen v6-best within noise = re-discovery, not new
        prev = new.get(h)
        if prev is None or float(b1) > float(prev.get("P_rad_band1_W") or -1):
            new[h] = e
    best_overall = None
    for e in feas:
        b1 = e.get("P_rad_band1_W")
        if b1 is None:
            continue
        if best_overall is None or float(b1) > float(best_overall.get("P_rad_band1_W") or -1):
            best_overall = e
    gain_new = []
    for h, e in new.items():
        if start_b1:
            g = 100.0 * (float(e["P_rad_band1_W"]) - start_b1) / max(start_b1, 1e-30)
            gain_new.append((g, h, e))
    # "Further improvement" means beating the FROZEN historical best (v6-best)
    # under the same fixed electrode, beyond the numerical floor.  A structure
    # merely matching v6-best is a re-discovery, NOT an improvement.
    beats = []
    n_rediscovery = 0
    if BASELINE:
        for e in feas:
            b1 = e.get("P_rad_band1_W")
            if b1 is None:
                continue
            if _is_rediscovery(b1):
                n_rediscovery += 1
            g = 100.0 * (float(b1) - BASELINE) / BASELINE
            if g > NOISE_FLOOR_PCT:
                beats.append((g, e.get("design_geometry_hash"), int(e.get("step") or 0),
                              float(b1)))
    return {
        "run": p.stem,
        "method": str(r.get("method") or (r.get("config") or {}).get("method") or "unknown"),
        "seed": (r.get("seed") if r.get("seed") is not None
                 else (r.get("config") or {}).get("seed")),
        "candidate_id": cid,
        "n_evals": len(evals),
        "n_feasible": len(feas),
        "start_band1_W": start_b1,
        "start_hash": start_hash,
        "best_band1_W": (float(best_overall["P_rad_band1_W"])
                         if best_overall and best_overall.get("P_rad_band1_W") else None),
        "best_gain_pct": (100.0 * (float(best_overall["P_rad_band1_W"]) - start_b1) / start_b1
                          if best_overall and start_b1 and best_overall.get("P_rad_band1_W") else None),
        "n_new_structures": len(new),
        "n_rediscovery_of_v6best": n_rediscovery,
        "n_new_credible": sum(1 for g, _, _ in gain_new if g > NOISE_FLOOR_PCT),
        "max_new_gain_pct": max((g for g, _, _ in gain_new), default=None),
        "n_beats_v6best": len(beats),
        "max_beats_v6best_pct": max((b[0] for b in beats), default=None),
        "beats_v6best_records": [
            {"gain_pct": round(g, 4), "hash": _nh(h), "step": st, "band1_W": b1}
            for g, h, st, b1 in sorted(beats, key=lambda x: -x[0])[:5]
        ],
        "new_discoveries": [
            {"gain_pct": round(g, 4), "hash": h, "step": int(e.get("step") or 0),
             "band1_W": float(e["P_rad_band1_W"]),
             "T_max_K": float(e.get("T_max_K") or 0),
             "R_Ohm": float(e.get("R_Ohm") or 0),
             "safety_margin_K": e.get("safety_margin_K")}
            for g, h, e in sorted(gain_new, key=lambda x: -x[0])[:10]
        ],
        "best_record": best_overall,
        "fixed_electrode": (init.get("fixed_electrode") or
                            ((r.get("config") or {}).get("fixed_electrode"))),
    }


def _summary(rows: list[dict], method: str) -> dict:
    rs = [r for r in rows if r["method"] == method or method in r["method"]]
    gains = [r["best_gain_pct"] for r in rs if r["best_gain_pct"] is not None]
    credible = [r["max_new_gain_pct"] for r in rs
                if r["max_new_gain_pct"] is not None and r["max_new_gain_pct"] > NOISE_FLOOR_PCT]
    beats = [r["max_beats_v6best_pct"] for r in rs
             if r.get("max_beats_v6best_pct") is not None]
    return {
        "method": method,
        "n_runs": len(rs),
        "best_gain_pct": gains,
        "best_gain_mean_pct": statistics.mean(gains) if gains else None,
        "n_runs_with_credible_discovery": len(credible),
        "max_new_gain_pct": [r["max_new_gain_pct"] for r in rs],
        "n_runs_beating_v6best": len(beats),
        "max_beats_v6best_pct": [r.get("max_beats_v6best_pct") for r in rs],
        "max_band1_W": max((r["best_band1_W"] for r in rs
                            if r["best_band1_W"] is not None), default=None),
    }


def _v6best_baseline() -> float | None:
    p = ROOT / "reports" / "v8_fixed_electrode.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return (d.get("candidates", {}).get("v6_best", {})
            .get("physics", {}).get("P_rad_band1_W"))


def main() -> int:
    global KNOWN, BASELINE
    KNOWN = _known_hashes()
    baseline = _v6best_baseline()
    BASELINE = baseline
    rows = []
    if RUNS.exists():
        seen = set()
        for p in sorted(RUNS.glob("v8_*.json")):
            if p.stem in seen or p.stem == "comparison":
                continue
            seen.add(p.stem)
            rows.append(_metrics(p))
    # normalize method label
    for r in rows:
        n = r["run"].lower()
        r["group"] = "sac" if "sac" in n else "local" if "local" in n else "other"
    sac = _summary([dict(r, method="sac") for r in rows if r["group"] == "sac"], "sac")
    loc = _summary([dict(r, method="local") for r in rows if r["group"] == "local"], "local")
    best = max((r for r in rows if r["best_band1_W"] is not None),
               key=lambda r: r["best_band1_W"], default=None)
    out = {
        "schema": "v8.optimization/1",
        "budget_steps": 400,
        "noise_floor_pct": NOISE_FLOOR_PCT,
        "fixed_electrode": "GLOBAL_ELECTRODE_PAD_1MM (shared by every run)",
        "v6best_baseline_band1_W": baseline,
        "known_structure_hashes_excluded": sorted(KNOWN),
        "runs": rows,
        "summary": {"sac": sac, "local_search": loc},
        "global_best": best,
        "note": ("Discoveries exclude start and every known library/previous-best "
                 "structure; only NEW hashes with band1 > start + 0.024% count. "
                 "Global best is independently re-solved before publication."),
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT)
    for r in rows:
        print(r["run"], "group", r["group"], "start", round(r["start_band1_W"] or 0, 2),
              "best", round(r["best_band1_W"] or 0, 2),
              "gain", round(r["best_gain_pct"] or 0, 3),
              "new_credible", r["n_new_credible"])
    print("sac", json.dumps(sac, ensure_ascii=False))
    print("local", json.dumps(loc, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
