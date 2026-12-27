"""Reward design.  Reward is NEVER used as a feasibility certificate."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardConfig:
    w_improvement: float = 10.0
    w_volume: float = 5.0
    w_stress: float = 5.0
    eval_cost: float = 0.01
    terminal_bonus: float = 2.0
    stress_limit: float = 200e6
    volume_tol: float = 0.02


def compute_reward(prev_best: float, current: float, volume: float,
                   volume_max: float, stress: float | None, cfg: RewardConfig,
                   solver_ok: bool, terminated: bool, repeated: bool) -> float:
    """normalized_improvement - constraint_penalties - evaluation_cost.

    Anti-gaming: improvement is measured against the running best (negative
    deltas give no reward), and revisiting a previously-seen design gets zero
    improvement.  Hard feasibility is judged separately by SimulationResult.
    """
    if not solver_ok:
        return -5.0
    improvement = max(0.0, prev_best - current)
    if repeated:
        improvement = 0.0
    norm_improvement = cfg.w_improvement * improvement / max(abs(prev_best), 1.0)
    vol_pen = cfg.w_volume * max(0.0, volume - volume_max - cfg.volume_tol)
    stress_pen = 0.0
    if stress is not None and cfg.stress_limit > 0:
        stress_pen = cfg.w_stress * max(0.0, stress - cfg.stress_limit) / cfg.stress_limit
    reward = norm_improvement - vol_pen - stress_pen - cfg.eval_cost
    # Terminal bonus is granted ONLY when the final design respects hard
    # constraints; an over-stress or over-volume terminal state forfeits it.
    hard_ok = (vol_pen <= 0.0 and stress_pen <= 0.0)
    if terminated and hard_ok:
        reward += cfg.terminal_bonus
    return float(reward)
