"""Gymnasium topology-design environment compatible with Stable-Baselines3.

State includes only information available at the current design (no test-set
answers, no future results).  All entries are normalised to roughly [-1, 1].
"""
from __future__ import annotations

from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYM = True
except Exception:  # pragma: no cover
    gym = None  # type: ignore
    spaces = None  # type: ignore
    _GYM = False

from ..config import RunConfig
from ..constants import DEMO
from ..geometry.demo_2d import DemoGeometry
from ..physics.heat import HeatSolver
from .basis import RBFField
from .rewards import RewardConfig, compute_reward


class TopOptEnv(gym.Env if _GYM else object):  # type: ignore[misc]
    """Continuous low-dimensional design environment."""

    metadata = {"render_modes": []}

    def __init__(self, geom: DemoGeometry, solver: HeatSolver, cfg: RunConfig,
                 heat_load_factor: float = 1.0, uncertainty_enabled: bool = False,
                 mech=None):
        if not _GYM:
            raise RuntimeError("gymnasium not installed. Fix: pip install gymnasium")
        super().__init__()
        self.geom, self.solver, self.cfg = geom, solver, cfg
        self.mech = mech               # optional validated ThermoElasticSolver
        self.r = cfg.rl
        self.basis = RBFField(geom, self.r.n_basis, self.r.basis_kind)
        self.reward_cfg = RewardConfig(
            w_improvement=self.r.w_improvement, w_volume=self.r.w_volume,
            w_stress=self.r.w_stress, eval_cost=self.r.eval_cost,
            terminal_bonus=self.r.terminal_bonus,
            stress_limit=self.r.stress_limit, volume_tol=self.r.volume_tol)
        self.base_source_q = solver.source_q.copy()
        self.heat_load_factor = heat_load_factor
        self.uncertainty_enabled = uncertainty_enabled
        n = self.r.n_basis
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)
        # 9 base scalars + 1 optional uncertainty placeholder.
        self._n_scalars = 10 if uncertainty_enabled else 9
        obs_dim = n + self._n_scalars
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(obs_dim,),
                                             dtype=np.float32)
        self.n_calls = 0
        self._rng = np.random.default_rng(self.r.seed)
        self.z = np.zeros(n)
        self.best_J = float("inf")
        self.seen: set[bytes] = set()

    def _set_load(self) -> None:
        self.solver.source_q = self.base_source_q * self.heat_load_factor

    def _stress(self, rho: np.ndarray, sol) -> float | None:
        """Max von Mises stress from the validated FEM, or None if unavailable.

        A None is surfaced in the state as an explicit validity flag and in the
        reward as NO stress penalty — never a fabricated stress number.
        """
        if self.mech is None:
            return None
        try:
            m = self.mech.solve(rho, sol.T, p_e=self.cfg.simp.p_e)
            return m.max_stress if m.converged else None
        except Exception:  # noqa: BLE001
            return None

    def _observe(self, J: float, mean: float, std: float, stress: float | None,
                 volume: float, violation: float) -> np.ndarray:
        parts = [np.asarray(self.z, dtype=np.float32)]
        scalars = [
            np.clip(J / 50.0, -5, 5),
            np.clip((mean - 300.0) / 100.0, -5, 5),
            np.clip(std / 50.0, -5, 5),
            1.0 if stress is not None else 0.0,
            np.clip((stress or 0.0) / 1e9, -5, 5),
            np.clip(volume * 2 - 1, -5, 5),
            1.0 - self.n_calls / max(self.r.episode_length, 1),
            np.clip(self.heat_load_factor - 1.0, -5, 5),
            np.clip(violation, -5, 5),
        ]
        if self.uncertainty_enabled:
            scalars.append(0.0)
        parts.append(np.asarray(scalars, dtype=np.float32))
        return np.concatenate(parts).astype(np.float32)

    def reset(self, *, seed: int | None = None,
              options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._set_load()
        self.z = self._rng.normal(0, 0.1, self.r.n_basis).clip(
            self.r.z_min, self.r.z_max)
        self.n_calls = 0
        self.best_J = float("inf")
        self.seen.clear()
        rho = self.basis.field(self.z, self.cfg.simp.volume_fraction)
        sol = self.solver.solve(rho, self.cfg.simp.p_k)
        met = self.solver.metrics(sol)
        J = met["temperature_rmse_K"]
        self.best_J = J
        v = self.solver.to_result(sol, rho)
        stress = self._stress(rho, sol)
        violation = max(0.0, v.volume_fraction - self.cfg.simp.volume_fraction
                        - self.r.volume_tol)
        return self._observe(J, met["temperature_mean_K"],
                             met["temperature_std_K"], stress,
                             v.volume_fraction, violation), {"J": J}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        self._set_load()
        self.z = np.clip(self.z + np.asarray(action, dtype=float)
                         * self.r.action_scale, self.r.z_min, self.r.z_max)
        self.n_calls += 1
        rho = self.basis.field(self.z, self.cfg.simp.volume_fraction)
        sol = self.solver.solve(rho, self.cfg.simp.p_k)
        met = self.solver.metrics(sol)
        J = met["temperature_rmse_K"]
        v = self.solver.to_result(sol, rho)
        stress = self._stress(rho, sol)
        key = np.round(self.z, 4).tobytes()
        repeated = key in self.seen
        self.seen.add(key)
        violation = max(0.0, v.volume_fraction - self.cfg.simp.volume_fraction
                        - self.r.volume_tol)
        terminated = self.n_calls >= self.r.episode_length
        # Hard-constraint failure (stress over limit) terminates the episode
        # explicitly; it is NEVER compensated by a high reward.
        stress_fail = (stress is not None and stress > self.r.stress_limit)
        reward = compute_reward(
            prev_best=self.best_J, current=J, volume=v.volume_fraction,
            volume_max=self.cfg.simp.volume_fraction, stress=stress,
            cfg=self.reward_cfg, solver_ok=sol.converged,
            terminated=terminated, repeated=repeated)
        self.best_J = min(self.best_J, J)
        info = {
            "objective": J, "volume_fraction": v.volume_fraction,
            "temperature_std_K": met["temperature_std_K"],
            "temperature_mean_K": met["temperature_mean_K"],
            "max_stress_Pa": stress,
            "constraint_violation": violation,
            "stress_violation": bool(stress_fail),
            "solver_status": v.solver_status, "repeat": repeated,
            "provenance": DEMO,
        }
        obs = self._observe(J, met["temperature_mean_K"],
                            met["temperature_std_K"], stress,
                            v.volume_fraction, violation)
        return obs, float(reward), (terminated or stress_fail), False, info
