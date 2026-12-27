"""Phase 4 P3: solid (binary-实体) reinforcement-learning environment.

Unlike the legacy :class:`TopOptEnv` (whose reward used the continuous density
field), this environment makes the **manufacturable 0/1 solid** the primary
training signal.  Action -> candidate density -> filter -> projection -> fixed
region repair -> volume repair -> binarisation -> connectivity repair -> REAL
heat PDE solve -> reward from the binary solid's unified objective.

State (all normalised, statistics frozen at construction / restorable):
    z (n_basis), binary_J, binary_std, volume, heat_load, ambient, target,
    objective_bias, constraint_violation, feasibility_flags(thermal/mech/geom),
    steps_remaining, stress (or explicit UNKNOWN flag).

Reward:
    (J_reference - J_new_binary) / J_reference - penalties
where ``J_reference`` is the original solid's objective for the current case
(fixed per case, no leakage from test cases).  Penalties cover volume,
connectivity, min-feature, stress, displacement and solver failure.  Mechanical
metrics absent => UNKNOWN (0 penalty but explicit flag), never auto-PASS.
Revisiting a design yields no improvement reward (anti reward-farming).

Multi-case randomisation is physical and bounded; case sets train/val/unseen
are frozen and recorded, never leaked.  All results DEMO / NOT OFFICIAL.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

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
from ..physics.metrics import objective_from_metrics
from .basis import RBFField
from .simp_normalize import ObservationNormalizer
from ..topology.simp import DensityFilter, heaviside

UNKNOWN = "UNKNOWN"
PASS = "PASS"
FAIL = "FAIL"


@dataclass(frozen=True)
class HeatCase:
    """One physically-bounded heat-load configuration."""
    name: str
    heat_factor: float = 1.0
    ambient_T: float = 300.0
    target_T: float = 320.0
    convection_factor: float = 1.0

    def signature(self) -> str:
        raw = json.dumps([self.name, self.heat_factor, self.ambient_T,
                          self.target_T, self.convection_factor], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:12]


def default_case_sets() -> dict[str, list[HeatCase]]:
    """Frozen train / validation / unseen test heat cases (DEMO bounded)."""
    return {
        "train": [
            HeatCase("train_center_0.8", 0.8, 300.0, 320.0, 1.0),
            HeatCase("train_center_1.0", 1.0, 300.0, 320.0, 1.0),
            HeatCase("train_center_1.2", 1.2, 300.0, 320.0, 1.0),
            HeatCase("train_cool_1.0", 1.0, 295.0, 315.0, 1.1),
        ],
        "validation": [
            HeatCase("val_mid_0.9", 0.9, 300.0, 320.0, 1.0),
            HeatCase("val_mid_1.1", 1.1, 302.0, 320.0, 0.95),
        ],
        "unseen": [
            HeatCase("unseen_high_1.4", 1.4, 300.0, 320.0, 1.0),
            HeatCase("unseen_hotamb_1.0", 1.0, 310.0, 325.0, 0.85),
        ],
    }


class SolidTopOptEnv(gym.Env if _GYM else object):  # type: ignore[misc]
    """Gymnasium env whose reward is driven by the binary solid's real PDE."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: RunConfig, geom: DemoGeometry, solver: HeatSolver,
                 case_set: str = "train", mech=None,
                 normalizer: ObservationNormalizer | None = None,
                 case_sets: dict[str, list[HeatCase]] | None = None):
        if not _GYM:
            raise RuntimeError("gymnasium not installed. Fix: pip install gymnasium")
        super().__init__()
        self.cfg = cfg
        self.geom = geom
        self.solver = solver
        self.mech = mech
        self.r = cfg.rl
        self.case_set_name = case_set
        self.case_sets = case_sets or default_case_sets()
        self.cases = self.case_sets[case_set]
        self.basis = RBFField(geom, self.r.n_basis, self.r.basis_kind)
        self.filter = DensityFilter(geom, cfg.simp.filter_radius)
        self.normalizer = normalizer or ObservationNormalizer(self.obs_dim_scalars)
        # action: n_basis RBF coefficients + optional local add/remove tendency
        n = self.r.n_basis
        self.use_local_action = bool(getattr(self.r, "solid_local_action", True))
        a_dim = n + (1 if self.use_local_action else 0)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(a_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(-5.0, 5.0,
                                            shape=(self.obs_dim,), dtype=np.float32)
        self.base_source_q = solver.source_q.copy()
        self.base_conv_g = solver.conv_g
        self.base_ambient = float(cfg.physics.ambient_T)
        self.base_target = float(cfg.physics.target_T)
        self.current_case = self.cases[0]
        self.n_calls = 0
        self.best_binary_J = float("inf")
        self.J_reference = 1.0
        self.seen: set[bytes] = set()
        self._rng = np.random.default_rng(self.r.seed)
        self.pde_calls = 0
        self._episode_history: list[dict[str, Any]] = []
        # phase-5: keep the BEST FEASIBLE binary design of the whole episode,
        # not just the last step.  Restored on reset.
        self.best_feasible_binary: np.ndarray | None = None
        self.best_feasible_J = float("inf")
        self.best_feasible_case = ""

    @property
    def obs_dim_scalars(self) -> int:
        # binary_J, binary_std, volume, heat_load, ambient, target, bias,
        # violation, thermal_ok, mech_ok, geom_ok, steps_remaining, stress,
        # stress_known
        return 14

    @property
    def obs_dim(self) -> int:
        return self.r.n_basis + self.obs_dim_scalars

    # -- case / physics application ----------------------------------------
    def _apply_case(self, case: HeatCase) -> None:
        self.current_case = case
        self.solver.source_q = self.base_source_q * case.heat_factor
        self.solver.conv_g = self.base_conv_g * case.convection_factor
        self.solver.cfg.ambient_T = case.ambient_T
        self.solver.cfg.target_T = case.target_T

    # -- action -> manufacturable solid ------------------------------------
    def materialize(self, action: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Full pipeline: RBF -> filter -> projection -> masks -> volume
        repair -> binary -> connectivity repair.  Returns (binary_field, info).
        """
        action = np.asarray(action, dtype=float).ravel()
        z = action[:self.r.n_basis]
        rho_raw = self.basis.field(z, self.cfg.simp.volume_fraction)
        rf = self.filter.apply(rho_raw)
        phys = heaviside(rf, self.cfg.simp.projection_beta,
                         self.cfg.simp.projection_eta)
        phys[self.geom.fixed_solid] = 1.0
        phys[self.geom.fixed_void] = 0.0
        # volume repair: threshold to keep design-domain target solid count.
        # phase-5 fix: target fill is instance-configurable so the env CAN
        # represent the Original (design-domain empty) optimum and any volume
        # under the cap — the old hard-coded 0.45 made Original unreachable.
        free = self.geom.free_design_idx
        fill = float(getattr(self, "_target_fill", self.cfg.simp.volume_fraction))
        target_count = int(round(fill * free.size))
        target_count = int(np.clip(target_count, 0, free.size))
        order = np.argsort(-phys[free])
        cut = np.zeros(self.geom.n_nodes, dtype=float)
        cut[free[order[:target_count]]] = 1.0
        cut[self.geom.fixed_solid] = 1.0
        cut[self.geom.fixed_void] = 0.0
        # optional local add/remove bias: nudge cells near high/low signal
        if self.use_local_action and action.size > self.r.n_basis:
            bias = float(action[self.r.n_basis])
            if abs(bias) > 1e-6:
                sig = self.basis.signal(z)
                if bias > 0:
                    cand = free[(cut[free] < 0.5) & (sig[free] > np.median(sig[free]))]
                else:
                    cand = free[(cut[free] > 0.5) & (sig[free] < np.median(sig[free]))]
                if cand.size:
                    k = max(1, int(0.05 * cand.size))
                    pick = cand[np.argsort(np.abs(sig[cand]))[:k]]
                    cut[pick] = 1.0 - cut[pick]
        # connectivity: keep largest 8-connected component, relocate removed
        # phase-5 fix: fixed_solid nodes are NEVER relocated.  The DEMO fixed
        # ring can be intrinsically disconnected; treating it as "islands"
        # injected spurious design-domain material and made Original
        # unreachable.  Only design-domain islands are relocated.
        grid = cut.reshape(self.geom.ny, self.geom.nx) >= 0.5
        fixed2d = self.geom.fixed_solid.reshape(self.geom.ny, self.geom.nx)
        lab, ncomp = ndimage.label(grid & ~fixed2d,
                                   structure=np.ones((3, 3), dtype=int))
        removed = 0
        if ncomp > 1:
            sizes = np.bincount(lab.ravel()); sizes[0] = 0
            main = int(np.argmax(sizes))
            small = (lab > 0) & (lab != main)
            removed = int(small.sum())
            grid[small] = False
            # relocate to free cells adjacent to main
            boundary = ndimage.binary_dilation(lab == main,
                                               structure=np.ones((3, 3))) & ~grid
            spots = np.flatnonzero(boundary.ravel() & np.isin(
                np.arange(self.geom.n_nodes), free))
            if spots.size < removed:
                extra = free[cut[free] < 0.5]
                spots = np.unique(np.concatenate([spots, extra]))
            for s in spots[:removed]:
                grid.ravel()[s] = True
        grid |= fixed2d
        binary = grid.ravel().astype(float)
        binary[self.geom.fixed_solid] = 1.0
        binary[self.geom.fixed_void] = 0.0
        info = {
            "n_components_before": int(ncomp), "islands_relocated": removed,
            "design_solid_count": int(np.sum(binary[free] >= 0.5)),
        }
        return binary, info

    def _evaluate_solid(self, binary: np.ndarray) -> tuple[float, dict[str, Any]]:
        self.pde_calls += 1
        try:
            sol = self.solver.solve(binary, float(self.cfg.simp.p_k))
        except Exception as exc:  # noqa: BLE001
            return float("inf"), {"solver_ok": False,
                                  "reason": f"solve_failed:{type(exc).__name__}"}
        met = self.solver.metrics(sol)
        J = objective_from_metrics(met, self.cfg.simp.objective)
        stress = None
        if self.mech is not None:
            try:
                stress = float(self.mech.solve(binary, sol.T,
                                               p_e=self.cfg.simp.p_e).max_stress)
            except Exception:  # noqa: BLE001
                stress = None
        return J, {
            "solver_ok": bool(sol.converged), "J": J,
            "temperature_std": float(met["temperature_std_K"]),
            "temperature_mean": float(met["temperature_mean_K"]),
            "target_T": self.current_case.target_T,
            "stress": stress, "stress_known": stress is not None,
            "volume": float(np.mean(binary)),
        }

    # -- observation --------------------------------------------------------
    def _observe(self, J: float, m: dict[str, Any], violation: float,
                 thermal_ok: bool, geom_ok: bool, mech_ok: bool) -> np.ndarray:
        stress = m.get("stress")
        stress_known = bool(m.get("stress_known", False))
        scalars = np.array([
            J, m.get("temperature_std", 0.0), m.get("volume", 0.0),
            self.current_case.heat_factor, self.current_case.ambient_T,
            self.current_case.target_T,
            (m.get("temperature_mean", self.current_case.target_T)
             - self.current_case.target_T),
            violation, 1.0 if thermal_ok else 0.0, 1.0 if mech_ok else 0.0,
            1.0 if geom_ok else 0.0,
            1.0 - self.n_calls / max(self.r.episode_length, 1),
            0.0 if stress is None else stress, 1.0 if stress_known else 0.0,
        ], dtype=np.float64)
        norm = self.normalizer.transform(scalars)
        parts = [np.asarray(self._last_z, dtype=np.float32), norm.astype(np.float32)]
        return np.concatenate(parts).astype(np.float32)

    # -- gym API ------------------------------------------------------------
    def reset(self, *, seed: int | None = None,
              options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        case = self.cases[int(self._rng.integers(len(self.cases)))]
        self._apply_case(case)
        # phase-5: allow starting from a high-quality feasible solid (Original,
        # design domain empty) OR any volume under the cap.  Default keeps the
        # phase-4 random-RBF behaviour.  options keys: start, target_fill.
        opts = options or {}
        start = str(opts.get("start", "rbf"))
        self._target_fill = float(opts.get(
            "target_fill", getattr(self, "_target_fill", self.cfg.simp.volume_fraction)))
        self._target_fill = float(np.clip(self._target_fill, 0.0, self.cfg.simp.volume_fraction))
        if start == "original":
            # design domain empty -> materialize produces the real Original
            self._target_fill = 0.0
            self._last_z = np.zeros(self.r.n_basis, dtype=float)
        else:
            self._last_z = self._rng.normal(0, 0.1, self.r.n_basis).clip(
                self.r.z_min, self.r.z_max)
        self.n_calls = 0
        self.best_binary_J = float("inf")
        self.seen.clear()
        self.pde_calls = 0
        self._episode_history = []
        self.best_feasible_binary = None
        self.best_feasible_J = float("inf")
        self.best_feasible_case = ""
        # reference = TRUE Original BINARY solid (design domain empty, real
        # 0/1 PDE solve).  Phase-5 fix: the old code used the continuous
        # rho=0.45 field fed directly to the solver (RMSE 43.16 K), which is
        # NOT the best-known feasible design (33.40 K) and inflated rewards.
        ref_binary = np.zeros(self.geom.n_nodes, dtype=float)
        ref_binary[self.geom.fixed_solid] = 1.0
        ref_binary[self.geom.fixed_void] = 0.0
        self.J_reference, _ = self._evaluate_solid(ref_binary)
        self.J_reference = max(self.J_reference, 1e-6)
        binary, info = self.materialize(np.concatenate([
            self._last_z, np.zeros(1 if self.use_local_action else 0)]))
        J, m = self._evaluate_solid(binary)
        viol = max(0.0, m.get("volume", 0.0) - self.cfg.simp.volume_fraction
                   - self.r.volume_tol)
        obs = self._observe(J, m, viol, m.get("solver_ok", False),
                            info["n_components_before"] <= 1, m.get("stress_known", False))
        return obs, {"J": J, "case": case.signature(),
                     "J_reference": self.J_reference,
                     "case_set": self.case_set_name}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        act = np.asarray(action, dtype=float).ravel()
        # action is a small-step delta on the RBF coefficients
        self._last_z = np.clip(self._last_z + act[:self.r.n_basis]
                               * self.r.action_scale,
                               self.r.z_min, self.r.z_max)
        self.n_calls += 1
        full_action = np.concatenate([self._last_z, act[self.r.n_basis:]])
        binary, info = self.materialize(full_action)
        J, m = self._evaluate_solid(binary)
        key = np.round(binary[self.geom.free_design_idx], 3).tobytes()
        repeated = key in self.seen
        self.seen.add(key)
        viol = max(0.0, m.get("volume", 0.0) - self.cfg.simp.volume_fraction
                   - self.r.volume_tol)
        solver_ok = bool(m.get("solver_ok", False)) and np.isfinite(J)
        geom_ok = info["n_components_before"] <= 1 and info["islands_relocated"] == 0
        mech_ok = bool(m.get("stress_known", False))
        stress = m.get("stress")
        # reward: normalized binary improvement - penalties
        improvement = 0.0 if repeated else (self.J_reference - J) / self.J_reference
        reward = self.r.w_improvement * improvement
        reward -= self.r.w_volume * viol
        if not geom_ok:
            reward -= 1.0
        stress_pen = 0.0
        if stress is not None:
            stress_pen = self.r.w_stress * max(0.0, stress - self.r.stress_limit) \
                / max(self.r.stress_limit, 1.0)
        reward -= stress_pen
        if not solver_ok:
            reward -= 5.0
        reward -= self.r.eval_cost
        terminated = self.n_calls >= self.r.episode_length
        truncated = False
        if terminated and solver_ok and viol <= 0 and geom_ok:
            reward += self.r.terminal_bonus
        improved = J < self.best_binary_J - 1e-9
        if improved:
            self.best_binary_J = float(J)
        # phase-5: retain the best FEASIBLE solid seen in the episode.  A design
        # is feasible here only if the solver converged, volume is within cap,
        # geometry is connected and (when computed) stress is known & within
        # limit.  Weights mirror the unified evaluator's final_feasible gate.
        stress_ok = (stress is None) or (stress <= self.r.stress_limit)
        candidate_feasible = solver_ok and viol <= 0 and geom_ok and stress_ok
        if candidate_feasible and J < self.best_feasible_J - 1e-9:
            self.best_feasible_J = float(J)
            self.best_feasible_binary = binary.copy()
            self.best_feasible_case = self.current_case.signature()
        info_out = {
            "binary_J": J, "J_reference": self.J_reference,
            "binary_rmse": m.get("J"), "reward": float(reward),
            "volume": m.get("volume"), "constraint_violation": viol,
            "thermal_status": PASS if solver_ok else FAIL,
            "mechanical_status": PASS if mech_ok else UNKNOWN,
            "geometric_status": PASS if geom_ok else FAIL,
            "stress_known": mech_ok, "repeated": repeated,
            "case": self.current_case.signature(), "case_set": self.case_set_name,
            "pde_calls": self.pde_calls, "improved": improved,
            "best_feasible_J": (self.best_feasible_J
                                if np.isfinite(self.best_feasible_J) else None),
            "final_feasible": candidate_feasible,
            "provenance": DEMO,
        }
        self._episode_history.append(info_out)
        obs = self._observe(J, m, viol, solver_ok, geom_ok, mech_ok)
        return obs, float(reward), terminated, truncated, info_out

    def get_best_feasible(self) -> tuple[np.ndarray | None, float, str]:
        """Return the best FEASIBLE binary solid found in the current episode.

        This is the design that should be exported after training/inference —
        NOT the final step's (possibly infeasible) state.
        """
        return self.best_feasible_binary, self.best_feasible_J, self.best_feasible_case

    def save_normalizer(self, path: str | Path) -> Path:
        return self.normalizer.save(path)

    def load_normalizer(self, path: str | Path) -> None:
        self.normalizer = ObservationNormalizer.load(path)

    def freeze_cases(self, path: str | Path) -> Path:
        """Persist frozen case sets with hashes for reproducibility."""
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            name: [{"name": c.name, "heat_factor": c.heat_factor,
                    "ambient_T": c.ambient_T, "target_T": c.target_T,
                    "convection_factor": c.convection_factor,
                    "signature": c.signature()} for c in cases]
            for name, cases in self.case_sets.items()
        }
        payload["provenance"] = DEMO
        payload["case_set_used"] = self.case_set_name
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return p
