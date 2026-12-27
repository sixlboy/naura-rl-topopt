"""Centralised configuration (pydantic v2) + YAML loader.

Every run is fully described by one merged config.  No source-code edits are
needed to change parameters.  Unknown keys are rejected to catch typos.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class GeometryConfig(Strict):
    kind: Literal["rectangle", "disc"] = "rectangle"
    # domain extent in metres
    length: float = 0.12          # x
    width: float = 0.08           # y
    nx: int = 41                  # nodes in x (odd friendly)
    ny: int = 29                  # nodes in y
    thickness: float = 0.005      # out-of-plane thickness for CV area, m
    # design domain as fractions of the domain [x0,x1,y0,y1]
    design_window: tuple[float, float, float, float] = (0.20, 0.80, 0.15, 0.85)
    # fixed-solid border (fraction thickness around design window)
    fixed_solid_border: float = 0.04
    # evaluation surface: a strip at the top of the domain
    eval_window: tuple[float, float, float, float] = (0.25, 0.75, 0.90, 0.98)
    # heat source window (volumetric Q applied here)
    source_window: tuple[float, float, float, float] = (0.30, 0.70, 0.05, 0.20)
    # mechanically clamped window (fraction) -- used only in COMSOL / structural
    clamp_window: tuple[float, float, float, float] = (0.0, 0.05, 0.0, 1.0)

    @field_validator("nx", "ny")
    @classmethod
    def _min_grid(cls, v: int) -> int:
        if v < 5:
            raise ValueError("nx/ny must be >= 5 for a meaningful grid")
        return v


class PhysicsConfig(Strict):
    k_solid: float = 180.0        # W/(m*K)
    k_void: float = 0.2           # W/(m*K)
    volumetric_heat: float = 5.0e5   # W/m^3 inside source_window
    # Dirichlet cold sink on bottom edge (fraction band)
    dirichlet_T: float = 300.0    # K
    dirichlet_window: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)
    # convection on top boundary (ambient)
    convection_h: float = 250.0   # W/(m^2*K)
    ambient_T: float = 300.0      # K
    convection_enabled: bool = True
    # Phase-6 bug reproduction ONLY: before phase 6 the top-edge convection was
    # applied to the Dirichlet row (row 0) because of a slice-index bug, so the
    # BC was silently inactive.  Set True only to reproduce archived phase-1..5
    # numbers; it is NOT a physical option.
    legacy_convection_row0: bool = False
    # optional prescribed heat-flux boundary (DEMO default: disabled)
    flux_window: tuple[float, float, float, float] | None = None
    flux_value: float = 0.0       # W/m^2, positive INTO the domain
    target_T: float = 320.0       # K, temperature uniformity target
    # ---- thermo-structural (DEMO values, NOT OFFICIAL, unverified) --------
    E_solid: float = 200.0e9      # Pa, solid Young's modulus (DEMO placeholder)
    E_void: float = 2.0e8         # Pa, void modulus (small but non-singular)
    poisson: float = 0.3          # dimensionless
    alpha: float = 12.0e-6        # 1/K, isotropic thermal expansion coeff
    T_ref: float = 300.0          # K, thermal-expansion reference temperature
    structural_plane: Literal["stress", "strain"] = "stress"
    # solver
    solver: Literal["spsolve", "cg"] = "spsolve"
    rtol: float = 1e-10
    max_iter: int = 5000
    # ---- phase-6 correction options (default False == phase-1..5 physics) --
    # Area-weight the volumetric source by the exact sub-cell overlap with the
    # physical source rectangle.  Without this the injected power changes by up
    # to ~60 % when the grid is refined (node counting vs. true area).
    source_area_weighting: bool = False


class SimpConfig(Strict):
    p_k: float = 3.0              # SIMP penalty for conductivity
    p_e: float = 3.0              # SIMP penalty for elastic modulus (metadata)
    volume_fraction: float = 0.45
    filter_radius: float = 2.0    # in grid cells
    projection_beta: float = 4.0
    projection_eta: float = 0.5
    continuation: bool = True
    penalty_steps: tuple[float, ...] = (1.0, 2.0, 3.0)
    beta_steps: tuple[float, ...] = (1.0, 2.0, 4.0)
    max_iter: int = 40
    move_limit: float = 0.20
    mma_asymptote: float = 0.60
    objective: Literal["rmse", "std", "mean", "max", "hotspot"] = "rmse"
    min_feature_cells: int = 2


class RLConfig(Strict):
    n_basis: int = 24             # low-dimensional design parameters (16-32)
    basis_kind: Literal["gaussian_rbf", "bspline"] = "gaussian_rbf"
    episode_length: int = 20
    action_scale: float = 0.15
    z_min: float = -1.0
    z_max: float = 1.0
    # reward weights
    w_improvement: float = 10.0
    w_volume: float = 5.0
    w_stress: float = 5.0
    eval_cost: float = 0.01
    terminal_bonus: float = 2.0
    stress_limit: float = 200.0e6   # Pa (DEMO placeholder, unverified)
    volume_tol: float = 0.02
    # phase-4 solid-design RL environment
    solid_local_action: bool = True   # extra action dim: local add/remove tendency
    use_solid_env: bool = True        # train on binary-solid PDE reward
    # SAC training (user launches formally)
    total_timesteps: int = 20000
    batch_size: int = 128
    learning_rate: float = 3e-4
    buffer_size: int = 100000
    train_freq: int = 1
    gradient_steps: int = 1
    eval_freq: int = 2000
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = 0
    checkpoint_every: int = 2000
    tensorboard: bool = True


class SurrogateConfig(Strict):
    hidden: tuple[int, ...] = (128, 128)
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 20
    n_ensemble: int = 3
    group_fraction: tuple[float, float, float] = (0.7, 0.15, 0.15)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = 0


class ComsolConfig(Strict):
    backend: Literal["mph", "java_api", "batch", "none"] = "mph"
    comsol_root: str = ""         # autodetected if empty
    version_expected: str = "6.0"
    require_modules: list[str] = ["Heat Transfer", "Solid Mechanics"]
    timeout_s: int = 300
    workers: int = 1              # never default to unsafe multiprocessing
    cache_enabled: bool = True
    single_process: bool = True


class BenchmarkConfig(Strict):
    methods: tuple[str, ...] = (
        "Full Solid", "Volume-Matched Baseline", "Original", "SIMP-MMA",
        "MultiStart-MMA", "SIMP+Binary", "RobustSIMP", "BESO", "CMA-ES",
        "Random Search", "RandomSearch+Local", "SAC", "SAC+Local", "SAC+MMA"
    )
    n_seeds: int = 3
    cma_es_max_evals: int = 80
    rl_max_evals: int = 80
    mma_local_iter: int = 15
    backend: Literal["fast", "comsol"] = "fast"
    # Heat-load cases: 1.0 is the training/nominal case, others are UNSEEN.
    heat_load_cases: tuple[float, ...] = (1.0, 0.7, 1.4)
    train_case_factor: float = 1.0
    # Optional trained SAC checkpoint; without it, SAC rows are labelled
    # "SAC(DEMO-policy-search)" — never misrepresented as a trained policy.
    sac_checkpoint: str = ""
    # Binarised-solid unified re-evaluation for every final candidate.
    evaluate_binary: bool = True
    # Phase-4 solid-method budgets (kept small for --dry-run / quick tests).
    robust_delta: float = 0.10
    robust_iter: int = 8
    beso_iter: int = 6
    beso_exchanges: int = 3
    # Distribution-shift cases: unseen source position and convection.
    include_unseen_position: bool = True
    unseen_position_window: tuple[float, float, float, float] = (
        0.45, 0.85, 0.05, 0.20)
    include_unseen_convection: bool = True
    unseen_h_factor: float = 0.6
    amortization_tasks: tuple[int, ...] = (1, 5, 20)


class Phase6Config(Strict):
    """Phase-6 (objective reconstruction) study settings.

    Kept in its own section so that every phase-1..5 config keeps its exact
    previous behaviour.  All values are DEMO placeholders.
    """

    # -- model v2 (physically well-posed problem) -------------------------
    volume_cap_design: float = 0.35     # design-domain fill fraction UPPER BOUND
    cold_band: float = 0.0057143        # m, Dirichlet cold-plate thickness (top)
    source_rect: tuple[float, float, float, float] = (0.036, 0.084, 0.0114286, 0.0228571)
    design_x: tuple[float, float] = (0.018, 0.102)
    eval_objective: Literal["excess", "rmse", "std"] = "excess"
    # -- mesh study --------------------------------------------------------
    # Nested family: nx-1 must be a multiple of 20 and ny-1 a multiple of 14 so
    # that every coarse node is also a fine node (identical physical masks).
    mesh_nx: tuple[int, ...] = (21, 41, 61, 81, 121, 161)
    # -- sweeps ------------------------------------------------------------
    volume_sweep: tuple[float, ...] = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4,
                                       0.5, 0.65, 0.8, 1.0)
    target_sweep: tuple[float, ...] = (300.0, 305.0, 310.0, 315.0, 320.0,
                                       330.0, 340.0, 350.0, 360.0, 380.0)
    insulation_factors: tuple[float, ...] = (1.0, 0.1, 1e-2, 1e-4, 1e-6)
    volume_matched_seeds: int = 3
    # -- v2 benchmark budgets (identical for every method) -----------------
    n_iter: int = 8
    per_iter: int = 4
    simp_iter: int = 10
    seed: int = 0


class Phase7Config(Strict):
    """Phase-7 model v3: two dies, side cold wall, obstacles, real layout space.

    Every region is given as NODE index ranges on the COARSE LATTICE
    (``lattice_cells`` cells -> ``lattice_cells+1`` nodes).  The lattice is a
    subset of every evaluation grid in the nested family, so the same region
    description yields an exactly nested mask on every grid: the physical
    geometry never changes when the grid is refined (phase-6 requirement).

    Engineering reading of the layout (all DEMO, see
    ``reports/phase7_physical_definition.md``):

    ``j = 0``            housing base plate (must-keep mechanical link)
    ``j = 1..2``         device band: two power dies on a common carrier
                         (sources, isolation trench, clearance gap to the wall)
    ``j = 3..18``        design domain: additively manufactured / brazed
                         heat-spreader volume
    ``boss``             M6 clamping boss + sensor well: cannot be filled
    ``duct``             cable / optical lead-through: cannot be filled
    ``j = 19..20``       clearance to the enclosure lid (still air)
    ``i = 28..30``       liquid-cooled side wall (Dirichlet)
    """

    lattice_cells: tuple[int, int] = (30, 20)     # 30 x 20 cells = 4 mm cells
    # -- fixed regions (node index ranges, inclusive) ---------------------
    cold_i: tuple[int, int] = (28, 30)            # right wall, all rows
    base_i: tuple[int, int] = (0, 27)             # housing base plate
    base_j: tuple[int, int] = (0, 1)              # plate rows (must touch the dies)
    device_j: tuple[int, int] = (2, 3)            # device band rows
    device_i: tuple[int, int] = (1, 25)           # device band columns
    clearance_i: tuple[int, int] = (26, 27)       # carrier -> wall air gap
    side_i: tuple[int, int] = (0, 0)              # left side clearance column
    side_j: tuple[int, int] = (2, 19)
    # -- heat sources (inside the device band) ----------------------------
    source1_i: tuple[int, int] = (2, 7)           # die 1, 20 mm wide
    source2_i: tuple[int, int] = (12, 17)         # die 2, 20 mm wide
    trench_i: tuple[int, int] = (8, 10)           # die-to-die isolation gap
    # The isolation barrier is the phase-to-phase creepage wall: it continues
    # the trench up through the spreader cavity, so die 1 cannot short-circuit
    # to the sink across die 2.  Fixed by the electrical clearance requirement.
    barrier_i: tuple[int, int] = (8, 10)
    barrier_j: tuple[int, int] = (4, 8)
    # -- design domain and obstacles --------------------------------------
    design_i: tuple[int, int] = (1, 27)
    design_j: tuple[int, int] = (4, 19)
    boss_i: tuple[int, int] = (17, 21)            # clamping boss (void)
    boss_j: tuple[int, int] = (8, 13)
    duct_i: tuple[int, int] = (24, 25)            # cable duct (void)
    duct_j: tuple[int, int] = (15, 19)
    # -- evaluation surface ----------------------------------------------
    # "working surface" = die-attach interface = top face of both dies.
    eval_on_device_top: bool = True
    # -- loads ------------------------------------------------------------
    # volumetric heat in each die, W/m^3 (DEMO: 1.5 W per 20x8 mm die at a
    # 5 mm out-of-plane thickness -> 0.94 W/cm^2, a plausible power-module
    # die-attach flux; NOT an official value)
    q_source1: float = 1.875e6
    q_source2: float = 1.875e6
    power_ratio_sweep: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
    power_scale_sweep: tuple[float, ...] = (0.5, 1.0, 2.0)
    # -- objectives -------------------------------------------------------
    objective: Literal["hotspot", "mean", "meanabs", "std"] = "hotspot"
    uniformity_limit_K: float = 15.0      # design requirement (DEMO)
    displacement_limit_m: float = 2.0e-4  # DEMO requirement
    # -- experiments ------------------------------------------------------
    volume_caps: tuple[float, ...] = (0.10, 0.15, 0.20, 0.30)
    volume_cap_design: float = 0.15
    fixed_volume_design: float = 0.15     # class-A (equal volume) experiments
    mesh_cells: tuple[int, ...] = (30, 60, 120, 240)   # nested design lattices
    working_cells: int = 60               # 2 mm working grid (61 x 41)
    verify_cells: int = 120               # 1 mm verification grid (121 x 81)
    finest_cells: int = 240               # 0.5 mm audit grid (241 x 161)
    n_iter: int = 10
    per_iter: int = 5
    simp_iter: int = 45           # MMA iterations (well-converged reference)
    beso_iter: int = 30           # discrete exchange iterations
    cmaes_evals: int = 240        # CMA-ES upper bound on the 24-D RBF space
    multistart_starts: int = 4
    seed: int = 0


# ---------------------------------------------------------------------------
# Phase 8 — model v4: three switchable dies, TWO liquid-cooled walls
# ---------------------------------------------------------------------------
class SinkSpec(Strict):
    """One liquid-cooled wall as a Robin (contact + convection) boundary.

    ``h_W_m2K`` is the *equivalent* coefficient of the whole chain
    ``1/h_eq = 1/h_fluid + R''_contact``; ``0`` means the wall is switched OFF
    and becomes adiabatic.  Cooling is therefore applied **through a real
    boundary parameter on a real cooling interface**, never by pinning a
    Dirichlet temperature on a surface that has no cold plate behind it
    (phase-8 task 4).
    """

    name: str
    h_W_m2K: float = 4000.0        # W/(m^2*K); 0 -> wall switched off
    area_m2: float = 4.0e-4        # effective contact area (80 mm x 5 mm)
    h_fluid_W_m2K: float = 6000.0  # informational: fluid side
    R_contact_m2K_W: float = 5.0e-5  # informational: TIM + flatness


class ConditionSpec(Strict):
    """One operating condition: per-slot power + per-wall cooling state.

    ``sources_W`` is the ABSOLUTE electrical power dissipated in each die slot
    (0 = die not energised).  Keeping the power vector absolute is what lets
    the condition family distinguish "the heat load moved" from "the heat load
    got bigger" — the two effects phase-8 task 3 forbids mixing.
    """

    id: str
    family: Literal["source_position", "total_power", "sink_switch",
                    "reference"] = "source_position"
    sources_W: tuple[float, ...] = (0.5, 0.5, 0.5)
    sink_left_h: float = 4000.0
    sink_right_h: float = 4000.0
    note: str = ""

    @field_validator("sources_W")
    @classmethod
    def _nonneg(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if any(x < 0 for x in v):
            raise ValueError("source power must be >= 0")
        if sum(v) <= 0:
            raise ValueError("at least one die must be energised")
        return v


class Phase8Config(Strict):
    """Phase-8 model v4: three dies on a plate cooled from BOTH ends.

    Lattice layout (30 x 20 cells = 4 mm cells -> 31 x 21 nodes), node ranges:

    ``i = 0..1``      left liquid-cooled wall   (Robin, switchable)
    ``i = 29..30``    right liquid-cooled wall  (Robin, switchable)
    ``i = 0..30, j = 0..1``   housing base plate (must-keep mechanical link)
    ``j = 2..3``      device band: three 16 x 4 mm die slots
    ``j = 4..19``     design domain (spreader volume), i = 2..28
    ``boss`` / ``duct``  M6 clamping boss and cable duct: cannot be filled

    The 3 dies sit at x = 20-36, 52-68, 84-100 mm (centres 28 / 60 / 92 mm) on
    a plate whose wall faces are at x = 8 mm and x = 112 mm — i.e. the die set
    is mirror-symmetric about x = 60 mm, so "left" and "right" conditions are
    geometrically equivalent by construction and any left/right asymmetry is a
    measured numerical artefact, not a modelling bias.
    """

    lattice_cells: tuple[int, int] = (30, 20)
    # -- walls (cooling interfaces) ---------------------------------------
    cold_left_i: tuple[int, int] = (0, 1)
    cold_right_i: tuple[int, int] = (29, 30)
    # -- fixed solid -------------------------------------------------------
    base_i: tuple[int, int] = (0, 30)
    base_j: tuple[int, int] = (0, 1)
    device_i: tuple[int, int] = (2, 27)
    device_j: tuple[int, int] = (2, 3)
    # -- heat sources: three identical 16 x 4 mm slots ---------------------
    source_slots: tuple[tuple[int, int], ...] = ((4, 9), (12, 17), (20, 25))
    # -- design domain + obstacles ----------------------------------------
    design_i: tuple[int, int] = (2, 28)
    design_j: tuple[int, int] = (4, 19)
    # `obstacles` are (i0, i1, j0, j1) node boxes the material cannot occupy.
    # The default set is MIRROR SYMMETRIC about the lattice centre (i -> 30-i):
    # two clamping bosses sitting above the two die-to-die isolation gaps, and
    # one central cable lead-through high above the centre die.  Symmetry is a
    # modelling requirement here: "left-dominant" and "right-dominant" loads
    # must be geometrically interchangeable, otherwise a difference between
    # their optima could be caused by the obstacle layout instead of the load.
    obstacles: tuple[tuple[int, int, int, int], ...] = (
        (10, 12, 8, 12), (18, 20, 8, 12), (14, 16, 15, 19))
    # -- thermal boundary parameters --------------------------------------
    T_coolant_K: float = 300.0
    total_power_W: float = 1.5            # nominal total load (3 x 0.5 W)
    wall_area_m2: float = 4.0e-4          # 80 mm x 5 mm outer face
    sink_nominal_h: float = 4000.0        # W/(m^2*K) equivalent
    sink_weak_h: float = 1200.0
    sink_strong_h: float = 8000.0
    # -- condition table (empty -> the documented default in cases_v4) -----
    conditions: tuple[ConditionSpec, ...] = ()
    split_train: tuple[str, ...] = ()
    split_validation: tuple[str, ...] = ()
    split_test_id: tuple[str, ...] = ()
    split_test_ood: tuple[str, ...] = ()
    # -- objectives / constraints ------------------------------------------
    objective: Literal["hotspot", "mean", "meanabs", "std"] = "hotspot"
    uniformity_limit_K: float = 12.0
    displacement_limit_m: float = 2.0e-4
    stress_limit_Pa: float = 250.0e6
    # -- experiments -------------------------------------------------------
    volume_cap_design: float = 0.15
    fixed_volume_design: float = 0.15
    mesh_cells: tuple[int, ...] = (30, 60, 120, 240)
    working_cells: int = 60
    verify_cells: int = 120
    finest_cells: int = 240
    simp_iter: int = 40
    beso_iter: int = 20
    per_iter: int = 4
    cmaes_evals: int = 160
    multistart_starts: int = 3
    seed: int = 0
    # -- admission thresholds (phase-8 revision, see rl/admission_v4) ------
    c1_ratio_min: float = 5.0        # layout gain / paired uncertainty
    c2_relative_gain_min: float = 0.05   # layout gain / best-rule objective
    c3_sensitive_fraction_min: float = 0.30  # share of nodes with >1 % of max
    c4_penalty_min_K: float = 2.0    # cross-case penalty floor (absolute)
    c4_relative_penalty_min: float = 0.02
    c5_seconds_min: float = 1.0
    c5_budget_min: float = 1000.0


class RunConfig(Strict):
    """Top-level config assembled from YAML files + CLI overrides.  """
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    physics: PhysicsConfig = Field(default_factory=PhysicsConfig)
    simp: SimpConfig = Field(default_factory=SimpConfig)
    rl: RLConfig = Field(default_factory=RLConfig)
    surrogate: SurrogateConfig = Field(default_factory=SurrogateConfig)
    comsol: ComsolConfig = Field(default_factory=ComsolConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    phase6: Phase6Config = Field(default_factory=Phase6Config)
    phase7: Phase7Config = Field(default_factory=Phase7Config)
    phase8: Phase8Config = Field(default_factory=Phase8Config)
    #: Phase-9 official-problem parameters.  Deliberately an open dict: it is
    #: consumed by ``official3d.spec.OfficialSpec.from_config`` and reviewed
    #: against the official statement, not by the DEMO run config.
    official3d: dict[str, Any] = Field(default_factory=dict)
    provenance: str = "DEMO / NOT OFFICIAL"

    @property
    def p7(self) -> Phase7Config:
        """Short alias used by the phase-7 modules."""
        return self.phase7

    @property
    def p8(self) -> Phase8Config:
        """Short alias used by the phase-8 modules."""
        return self.phase8


def _deep_update(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def load_config(*paths: str | Path, overrides: dict[str, Any] | None = None) -> RunConfig:
    """Load and merge YAML config files (later files win), then apply overrides.

    Raises
    ------
    FileNotFoundError
        If a requested path does not exist (message tells how to fix).
    ValueError
        On invalid keys/values (pydantic message included verbatim).
    """
    merged: dict[str, Any] = {}
    for p in paths:
        p = Path(p)
        if not p.exists():
            raise FileNotFoundError(
                f"Config file not found: {p}. Fix: pass an existing --config path "
                f"(see configs/ for shipped examples)."
            )
        with p.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Config {p} must be a YAML mapping at top level")
        _deep_update(merged, data)
    if overrides:
        _deep_update(merged, overrides)
    return RunConfig(**merged)


def load_config_for(command: str, config_path: str | Path | None = None) -> RunConfig:
    """Convenience loader: command-specific YAML + global comsol.yaml."""
    base = Path(__file__).resolve().parents[2] / "configs"
    files: list[Path] = []
    mapping = {
        "optimize": "simp_mma.yaml", "binary-study": "simp_mma.yaml",
        "baseline": "demo_2d.yaml", "audit": "demo_2d.yaml",
        "multistart": "demo_2d.yaml", "robust-simp": "simp_mma.yaml",
        "beso": "simp_mma.yaml", "validate": "demo_2d.yaml",
        "doctor": "demo_2d.yaml", "generate-data": "demo_2d.yaml",
        "train-surrogate": "surrogate.yaml", "train-rl": "sac.yaml",
        "hybrid": "sac.yaml", "verify": "demo_2d.yaml",
        "benchmark": "benchmark.yaml", "render": "demo_2d.yaml",
        "export": "demo_2d.yaml", "report": "demo_2d.yaml",
        "mesh-study": "demo_2d.yaml", "thermal-audit": "demo_2d.yaml",
        "objective-study": "demo_2d.yaml", "v2-bench": "demo_2d_v2.yaml",
        "freeze-v2": "demo_2d_v2.yaml", "v3-audit": "demo_2d_v3.yaml",
        "v3-mesh": "demo_2d_v3.yaml", "v3-bench": "demo_2d_v3.yaml",
        "v3-layout": "demo_2d_v3.yaml", "v3-conditions": "demo_2d_v3.yaml",
        "v3-admission": "demo_2d_v3.yaml",
        "freeze-v3": "demo_2d_v3.yaml",
        "v4-audit": "demo_2d_v4.yaml", "v4-cases": "demo_2d_v4.yaml",
        "v4-caseopt": "demo_2d_v4.yaml", "v4-cross": "demo_2d_v4.yaml",
        "v4-robust": "demo_2d_v4.yaml", "v4-mesh": "demo_2d_v4.yaml",
        "v4-admission": "demo_2d_v4.yaml",
        "p9-spec": "official3d.yaml", "p9-geom": "official3d.yaml",
        "p9-electric": "official3d.yaml", "p9-radiation": "official3d.yaml",
        "p9-thermal": "official3d.yaml", "p9-evaporation": "official3d.yaml",
        "p9-verify": "official3d.yaml", "p9-eval": "official3d.yaml",
        "p9-export": "official3d.yaml", "p9-render": "official3d.yaml",
        "p9-all": "official3d.yaml",
    }
    if config_path:
        p = Path(config_path)
        if not p.exists():
            raise FileNotFoundError(
                f"--config {p} does not exist. Fix: choose a file in configs/.")
        files.append(p)
    else:
        name = mapping.get(command, "demo_2d.yaml")
        if (base / name).exists():
            files.append(base / name)
    if (base / "comsol.yaml").exists() and command in {
        "doctor", "verify", "benchmark", "hybrid"
    }:
        files.append(base / "comsol.yaml")
    return load_config(*files)
