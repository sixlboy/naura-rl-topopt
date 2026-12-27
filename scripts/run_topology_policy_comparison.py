"""Paired research pilot with a shared screened action generator and 100 V budget."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from naura_topopt.official3d import design_eval, fixed_electrodes, multires3d
from naura_topopt.official3d.voxel import VoxelGrid
from naura_topopt.official_rl.actions import HierarchicalActionSpace
from naura_topopt.official_rl.train_runner import TrainConfig, TrainingRunner
from naura_topopt.visualization.constraint_status import geometry_hash
from naura_topopt.visualization.history import DesignHistoryRecorder


@dataclass
class Candidate:
    grid: VoxelGrid
    hash: str
    group: int
    resistance: float
    features: np.ndarray
    action: dict


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def draw_categorical(rng, X, weights):
    logits = X @ weights
    scores = np.exp(logits - logits.max())
    probabilities = scores / scores.sum()
    i = int(rng.choice(len(X), p=probabilities))
    return i, X[i] - probabilities @ X


class HierarchicalPolicy:
    """Two categorical policy heads trained with measured rollout returns."""

    def __init__(self, rng, rate):
        self.rng, self.rate = rng, rate
        self.group_weights = np.zeros(9)
        self.move_weights = np.zeros(5)
        self.baseline = 0.0
        self.rollout = []
        self.updates = 0

    def select(self, pool):
        groups = sorted({c.group for c in pool})
        subsets = [[c for c in pool if c.group == g] for g in groups]
        features = np.stack([np.r_[np.eye(4)[g], np.mean([c.features for c in subset], axis=0)]
                             for g, subset in zip(groups, subsets, strict=True)])
        group_i, group_gradient = draw_categorical(self.rng, features, self.group_weights)
        subset = subsets[group_i]
        move_i, move_gradient = draw_categorical(
            self.rng, np.stack([c.features for c in subset]), self.move_weights)
        self.rollout.append((group_gradient, move_gradient))
        return subset[move_i]

    def update(self, chosen, row, advantage_signal, initial_power):
        if not self.rollout:
            return
        group, move = (np.mean(grad, axis=0) for grad in zip(*self.rollout, strict=True))
        advantage = np.clip(advantage_signal - self.baseline, -2.0, 2.0)
        self.group_weights += self.rate * advantage * group
        self.move_weights += self.rate * advantage * move
        self.baseline = 0.8 * self.baseline + 0.2 * advantage_signal
        self.updates += 1
        self.rollout.clear()

    def snapshot(self):
        return {"group_weights": self.group_weights.tolist(), "move_weights": self.move_weights.tolist(),
                "baseline": self.baseline, "updates": self.updates,
                "rng": self.rng.bit_generator.state}


class ActiveSearch:
    """Ridge estimates of the measured objectives and exploration by design leverage."""

    def __init__(self, exploration, risk_budget):
        self.exploration = exploration
        self.risk_budget = risk_budget
        self.precision = np.eye(5)
        self.rhs = np.zeros((5, 2))
        self.observations = 0

    def select(self, pool):
        features = np.stack([c.features for c in pool])
        variance = np.sum(features * np.linalg.solve(self.precision, features.T).T, axis=1)
        power, risk = (features @ np.linalg.solve(self.precision, self.rhs)).T
        score = (power + 0.25 * features[:, 1] + self.exploration * np.sqrt(variance)
                 - 2 * np.maximum(0.0, risk - self.risk_budget))
        return pool[int(np.argmax(score))]

    def update(self, chosen, row, advantage_signal, initial_power):
        lifetime = row.get("lifetime_risk", {}).get("cost", {})
        if row.get("feasible") and lifetime.get("valid") and row["P_rad_band1_W"] is not None:
            x = chosen.features
            value = np.array([row["P_rad_band1_W"] / initial_power - 1, lifetime["value"]])
            self.precision += np.outer(x, x)
            self.rhs += np.outer(x, value)
            self.observations += 1

    def snapshot(self):
        return {"observations": self.observations, "precision": self.precision.tolist(),
                "rhs": self.rhs.tolist()}


def screened_resistance(grid, spec):
    k = round(spec.solve_resolution_m / spec.design_resolution_m)
    coarse, guard = multires3d.coarsen_guard(grid, k, spec=spec, gap_diagnostics=False)
    if not guard["rankable_by_coarse_resistance"]:
        return None, 0
    result = design_eval.cold_screen(coarse, spec)
    value = result["R_cold_Ohm"]
    resistance = float(value) if np.isfinite(value) and value > 0 else None
    return resistance, 1


def candidate_pool(parent, initial, initial_R, runner, seed, round_id, move, excluded, attempts):
    """Same keyed proposal stream for either selector at the same parent geometry."""
    pool, rejected = [], {}
    screened = 0
    fixed_pad = fixed_electrodes.ELECTRODE_PAD_1MM
    hashes = set(excluded)
    for i in range(attempts):
        rng = np.random.default_rng(np.random.SeedSequence([seed, round_id, move, i]))
        group = i % 4
        action = rng.uniform(-1, 1, 12)
        action[0] = -0.8 if group < 2 else 0.8
        action[3] = -0.82 if group % 2 == 0 else -0.30
        space = HierarchicalActionSpace(
            runner.spec, parent, seed=int(rng.integers(2**31)), action_mode="v9",
            allow_topology_change=True, bridge_thresh=runner.cfg.bridge_thresh,
            edit_voxel_cells=runner.cfg.edit_voxel_cells)
        grid, rec = space.act(parent, action)
        status = rec.status
        if grid is not None:
            h = geometry_hash(grid)
            if h in hashes:
                status = "DUPLICATE"
            elif (grid.mask[fixed_pad] != initial.mask[fixed_pad]).any():
                status = "ELECTRODE_CONTACT_CHANGED"
            else:
                R, calls = screened_resistance(grid, runner.spec.spec)
                screened += calls
                if R is not None:
                    hashes.add(h)
                    changed = np.count_nonzero(grid.mask ^ initial.mask)
                    params = rec.action_params
                    path_delta = ((params["new_path_hops"] - params["old_path_hops"])
                                  / max(params["old_path_hops"], 1))
                    features = np.array([1.0, 4.0 * np.log(initial_R / R),
                                         np.log1p(changed) / 8.0, path_delta * 4.0,
                                         float(group >= 2)])
                    pool.append(Candidate(grid, h, group, R, features, rec.to_dict()))
                    continue
                status = "COARSE_GUARD_OR_ELECTRIC_VETO"
        rejected[status] = rejected.get(status, 0) + 1
    return pool, rejected, screened


def physical_screen(runner, grid, step):
    env = SimpleNamespace(_grid=grid, _evaluation=SimpleNamespace(geometry_hash=geometry_hash(grid)))
    row = runner._official_eval(env, step, f"candidate_round_{step:03d}")
    if row["status"] != "OK":
        row.update(R_Ohm=None, P_W=None, P_rad_band1_W=None)
    return row


def learning_value(row, incumbent, initial_power, risk_budget):
    signal = row["lifetime_risk"]["cost"]
    if not row.get("feasible") or not signal["valid"] or row["P_rad_band1_W"] is None:
        return -1.0
    if not row["lifetime_risk"]["screen_pass"]:
        return -min(1.0, 0.25 + (signal["value"] - risk_budget) / (1.0 - risk_budget))
    improvement = (row["P_rad_band1_W"] - incumbent["P_rad_band1_W"]) / initial_power
    risk_change = signal["value"] - incumbent["lifetime_risk"]["cost"]["value"]
    return float(np.clip(4.0 * improvement - 0.25 * risk_change, -1.0, 1.0))


def run(settings, method, seed, *, preflight=False):
    name = f"{settings['study']}_{method}_s{seed}" + ("_preflight" if preflight else "")
    root = ROOT / settings["root"]
    out = root / "official_rl_train" / name
    if (out / "result.json").exists() and not preflight:
        return
    if out.exists() and not preflight:
        raise ValueError(f"Run directory already exists without a final result: {out}")
    spec = TrainConfig(
        root=str(root), run_id=name, method=method, seed=seed,
        init_strategy="feasible", init_candidate_ids=(settings["initial_candidate"],),
        feasible_library=str(ROOT / "data" / "feasible_library"),
        band1_objective_verified=True, objective_mode="constraint_first",
        action_mode="v9", edit_voxel_cells=settings["edit_voxel_cells"],
        bridge_thresh=settings["bridge_thresh"], fixed_electrode=True,
        lifetime_reward_enabled=True, lifetime_critic_feedback=False,
        lifetime_cost_budget=settings["lifetime_cost_budget"], monitor_enabled=False,
        solve_resolution_m=settings["solve_resolution_m"],
        official_eval_n_rays=settings["official_eval_n_rays"],
        official_eval_n_outer=settings["official_eval_n_outer"],
        official_eval_tol_K=settings["official_eval_tol_K"])
    runner = TrainingRunner(spec)
    options = runner._resolve_init_options()["options"]
    initial = VoxelGrid(options["initial_mask"], fixed_electrodes.H_DESIGN_M,
                        fixed_electrodes.CANONICAL_ORIGIN_M, {"fixed": options["initial_fixed"]})
    initial_R, isothermal_calls = screened_resistance(initial, runner.spec.spec)
    if initial_R is None:
        raise ValueError("Starting geometry failed the shared cold screen")
    print(name, f"start R_cold={initial_R:.5f} ohm", flush=True)
    if preflight:
        pool, rejected, count = candidate_pool(initial, initial, initial_R, runner,
                                               seed, 1, 0, {geometry_hash(initial)},
                                               settings["candidate_attempts"])
        if not pool:
            raise ValueError("No legal options in preflight")
        active = ActiveSearch(settings["exploration_weight"], spec.lifetime_cost_budget)
        rl = HierarchicalPolicy(np.random.default_rng(seed), settings["policy_rate"])
        print(f"preflight: {count} legal screened actions, groups {[c.group for c in pool]}, "
              f"rejected={rejected}; selected active={active.select(pool).hash}, RL={rl.select(pool).hash}",
              flush=True)
        return
    write_json(out / "protocol.json", settings)
    policy = (HierarchicalPolicy(np.random.default_rng(seed), settings["policy_rate"])
              if method == "hierarchical_rl"
              else ActiveSearch(settings["exploration_weight"], spec.lifetime_cost_budget))
    history = DesignHistoryRecorder(out / "history.json", method, name, 0.1,
                                    note="Actual candidate screening. Formal reward unavailable.")
    started = time.perf_counter()
    current = initial
    incumbent = physical_screen(runner, initial, 0)
    if (not incumbent["lifetime_risk"]["screen_pass"]
            or not (incumbent["P_rad_band1_W"] and incumbent["P_rad_band1_W"] > 0)):
        raise ValueError("Starting geometry did not pass the 100 V engineering screen")
    initial_power = incumbent["P_rad_band1_W"]
    measured = {geometry_hash(initial)}
    history_index = 0
    rounds = []
    with (out / "telemetry.jsonl").open("x", encoding="utf-8") as log:
        for round_id in range(1, settings["rechecks"]):
            parent = current
            selected = None
            excluded = set(measured)
            for move in range(settings["moves_per_round"]):
                pool, rejected, calls = candidate_pool(
                    parent, initial, initial_R, runner, seed, round_id, move,
                    excluded, settings["candidate_attempts"])
                start_calls = isothermal_calls
                isothermal_calls += calls
                choice = policy.select(pool) if pool else None
                for j, cand in enumerate(pool, start=1):
                    history_index += 1
                    history.record(
                        step=history_index, mask=cand.grid.mask, mask_before=parent.mask,
                        reward=None, accepted=cand is choice, solver_status="SCREEN_ONLY_ISOTHERMAL",
                        origin=cand.grid.origin, metrics={"R_Ohm": cand.resistance,
                            "R_basis": "ISOTHERMAL_300_K", "action": cand.action,
                            "n_pde": start_calls + j + runner._n_official_solves,
                            "cumulative_cost_s": time.perf_counter() - started})
                log.write(json.dumps({"round": round_id, "move": move, "parent_hash": geometry_hash(parent),
                                      "options": [c.hash for c in pool], "rejected": rejected,
                                      "choice": choice.hash if choice else None, "formal_reward": None}) + "\n")
                log.flush()
                if choice is not None:
                    selected, parent = choice, choice.grid
                    excluded.add(choice.hash)
            if selected is None:
                raise RuntimeError(f"Round {round_id} exhausted shared legal candidate proposals")
            row = physical_screen(runner, selected.grid, round_id)
            measured.add(selected.hash)
            utility = learning_value(row, incumbent, initial_power, spec.lifetime_cost_budget)
            policy.update(selected, row, utility, initial_power)
            promoted = (row["lifetime_risk"]["screen_pass"] is True
                        and row["P_rad_band1_W"] is not None
                        and row["P_rad_band1_W"] > incumbent["P_rad_band1_W"])
            history_index += 1
            history.record(
                step=history_index, mask=selected.grid.mask, mask_before=current.mask,
                reward=None, accepted=promoted, solver_status=row["status"], origin=selected.grid.origin,
                metrics={"R_Ohm": row.get("R_Ohm"), "P_W": row.get("P_W"),
                         "T_max_K": row.get("T_max_K"), "official_status": row["status"],
                         "overall_feasibility": "UNVERIFIED",
                         "training_reward": utility if method == "hierarchical_rl" else None,
                         "n_pde": isothermal_calls + runner._n_official_solves,
                         "cumulative_cost_s": time.perf_counter() - started})
            if promoted:
                current, incumbent = selected.grid, row
            progress = {"round": round_id, "measured": row, "accepted_as_incumbent": promoted,
                        "training_return": utility if method == "hierarchical_rl" else None}
            rounds.append(progress)
            log.write(json.dumps(progress, allow_nan=False) + "\n")
            log.flush()
            history.save()
            write_json(out / "checkpoint.json", {"rounds": rounds, "initial_band1_W": initial_power,
                       "policy": policy.snapshot(), "isothermal_evaluations": isothermal_calls})
            print(name, f"100 V {round_id+1}/{settings['rechecks']}: band1={row['P_rad_band1_W']} "
                  f"risk={row['lifetime_risk']['cost']['value']} promoted={promoted}", flush=True)
    result = {"method": method, "seed": seed, "status": "COMPLETE_RESEARCH_PILOT",
              "formal_reward": None, "official_lifetime": "UNVERIFIED", "best_feasible": runner._best_feasible_record(),
              "initial_band1_W": initial_power, "isothermal_evaluations": isothermal_calls,
              "coupled_evaluations": runner._n_official_solves,
              "rechecks": runner.official_evals, "policy": policy.snapshot(),
              "wall_seconds": time.perf_counter() - started}
    result["final_shape"] = runner._render_final_shape(result)
    write_json(out / "result.json", result)
    print(name, "COMPLETE", out / "result.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/topology_policy_comparison.yaml")
    parser.add_argument("--method", choices=("active_search", "hierarchical_rl"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run(yaml.safe_load(args.config.read_text(encoding="utf-8")), args.method, args.seed, preflight=args.preflight)
