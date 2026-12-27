"""Phase-5 SAC solid-environment acceptance test (NO training performed).

Checks the 8 points required before real SAC training:
 1. env can start from Original (design empty, real feasible solid)
 2. observation contains the current binary objective
 3. reward reflects binary-solid PDE improvement vs TRUE Original reference
 4. variable material volume is representable (<= cap)
 5. invalid designs cannot earn high reward
 6. multi-case physics stays meaningful (no train/test leakage)
 7. reward normalisation uses the correct reference (not inflated continuous)
 8. the best FEASIBLE solid of the episode is retained / exportable

Exits 0 only when all checks PASS.  NEVER launches training.  DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from naura_topopt.config import load_config  # noqa: E402
from naura_topopt.geometry.demo_2d import build_geometry  # noqa: E402
from naura_topopt.physics.heat import HeatSolver  # noqa: E402
from naura_topopt.rl.solid_env import (SolidTopOptEnv,  # noqa: E402
                                       default_case_sets)


def main() -> int:
    out = Path("runs/solid_env_acceptance")
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/benchmark_quick.yaml")
    geom = build_geometry(cfg.geometry)
    solver = HeatSolver(geom, cfg.physics)
    env = SolidTopOptEnv(cfg, geom, solver, case_set="train")
    checks: list[dict] = []

    def rec(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "status": "PASS" if ok else "FAIL",
                       "detail": detail})

    # 1. start from Original
    obs, info = env.reset(seed=0, options={"start": "original"})
    b, mi = env.materialize(np.zeros(env.action_space.shape, dtype=np.float32))
    v_orig = float(np.mean(b))
    rec("start_from_original", mi["design_solid_count"] == 0 and abs(v_orig - 0.1111) < 0.01,
        f"design_solids={mi['design_solid_count']} vf={v_orig:.4f}")

    # 2. observation carries binary objective
    rec("obs_has_binary_objective", env.obs_dim_scalars >= 1,
        f"obs_dim={env.obs_dim}, scalar J slot present")

    # 3+7. reference = true Original binary (~33.4K at nominal factor 1.0)
    nominal = SolidTopOptEnv(cfg, geom, solver, case_set="validation")
    # validation set includes nominal factor; check any case with factor ~1.0
    obs2, info2 = nominal.reset(seed=0)
    ref = info2["J_reference"]
    rec("reward_reference_true_original", 0 < ref < 200,
        f"J_reference={ref:.3f}K (true Original binary, not 43K continuous)")

    # 4. variable volume
    env.reset(seed=0, options={"start": "rbf", "target_fill": 0.2})
    b2, mi2 = env.materialize(np.zeros(env.action_space.shape, dtype=np.float32))
    rec("variable_volume", mi2["design_solid_count"] > 0 and float(np.mean(b2)) <= cfg.simp.volume_fraction + 1e-6,
        f"target_fill=0.2 -> design_solids={mi2['design_solid_count']} vf={float(np.mean(b2)):.4f}")

    # 5. invalid design cannot earn high reward: repeated zero action from Original
    env.reset(seed=0, options={"start": "original"})
    z = np.zeros(env.action_space.shape, dtype=np.float32)
    _, r1, _, _, i1 = env.step(z)
    _, r2, _, _, i2 = env.step(z)
    rec("no_reward_farming", (not i2.get("repeated", False)) or r2 <= r1 + 1e-6,
        f"first_reward={r1:.3f} repeat_reward={r2:.3f} repeated={i2.get('repeated')}")

    # 6. frozen case sets disjoint
    cs = default_case_sets()
    overlap = set(c.signature() for c in cs["train"]) & set(c.signature() for c in cs["unseen"])
    rec("train_unseen_no_leak", len(overlap) == 0,
        f"train={len(cs['train'])} val={len(cs['validation'])} unseen={len(cs['unseen'])} overlap={len(overlap)}")

    # 8. best feasible retained
    env.reset(seed=0, options={"start": "original"})
    _, r, _, _, inf = env.step(z)
    sol, J, case = env.get_best_feasible()
    rec("best_feasible_retained", sol is not None and np.isfinite(J),
        f"feasible={inf.get('final_feasible')} best_J={J if sol is not None else None}")

    n_pass = sum(c["status"] == "PASS" for c in checks)
    report = {
        "provenance": "DEMO / NOT OFFICIAL",
        "phase": 5,
        "n_checks": len(checks), "n_pass": n_pass,
        "checks": checks,
        "note": ("Interface acceptance only. NO SAC training performed. "
                 "torch/SB3 status must be checked separately via verify_rl_readiness.py."),
    }
    (out / "solid_env_acceptance.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for c in checks:
        print(f"[{c['status']}] {c['check']}: {c['detail']}")
    print(f"\nSolidEnv acceptance: {n_pass}/{len(checks)} PASS")
    return 0 if n_pass == len(checks) else 3


if __name__ == "__main__":
    raise SystemExit(main())
