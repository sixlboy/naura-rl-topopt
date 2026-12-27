"""The ONE official problem definition.

Task 1 of the formal brief: freeze the official problem and require every
solver, reward, scorer and report to share this single configuration.  The
source of truth is ``research/official_problem/`` (actual read images +
transcription), never the earlier 2-D cold-plate project.

Three things are deliberately kept separate and auditable:

1. ``OfficialProblemSpec`` -- frozen geometry / operating point / constraints.
2. ``UNVERIFIED`` register -- the 8 questions that are still open.  No code
   here relaxes official physics to make anything converge.
3. ``VOLUME_LEDGER`` -- analytic (294.5243 mm3), 0.1 mm design lattice
   (296.400 mm3), 0.5 mm solve lattice (300.000 mm3).  These are NOT the
   same number and must not be mixed (task 2.1 of the brief).

All sources carry a provenance label (OFFICIAL / DERIVED / UNVERIFIED /
NOT_OBTAINED) and a ``status`` so a report can show exactly what is known.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..official3d import spec as OS

# ---------------------------------------------------------------------------
# provenance labels
# ---------------------------------------------------------------------------
OFFICIAL = "OFFICIAL"                    # verbatim official statement
DERIVED = "DERIVED"                      # math from official numbers
UNVERIFIED = "UNVERIFIED"                # assumed / not confirmed
NOT_OBTAINED = "NOT_OBTAINED"            # official doc not available
DEMO = "DEMO / NOT OFFICIAL"


@dataclass(frozen=True)
class Field:
    """A single frozen field with its provenance and trust status."""

    key: str
    value: Any
    unit: str
    source: str
    status: str = OFFICIAL
    note: str = ""
    locator: str = ""        # original-image locator from the transcription


@dataclass(frozen=True)
class OpenQuestion:
    """An official detail that is still pending confirmation."""

    key: str
    question: str
    impact: str
    handling: str
    status: str = UNVERIFIED


# ---------------------------------------------------------------------------
# the frozen official fields
# ---------------------------------------------------------------------------
def frozen_fields(spec: OS.OfficialSpec) -> tuple[Field, ...]:
    return (
        Field("object", "cylindrical pure-tungsten billet", "-", OFFICIAL,
              OFFICIAL, "初始圆柱形钨金属坯料", "part_003 y~2270-2700"),
        Field("diameter_m", spec.diameter_m, "m", OFFICIAL,
              OFFICIAL, "直径 5 mm（原文'建议参数'）", "part_007 y~6060-6250"),
        Field("height_m", spec.height_m, "m", OFFICIAL,
              OFFICIAL, "高度 15 mm（原文'建议参数'）", "part_007 y~6060-6250"),
        Field("design_resolution_m", spec.design_resolution_m, "m", OFFICIAL,
              OFFICIAL, "固定体系/网格分辨率为 0.1mm（官方'固定'）",
              "part_007 y~6060-6250"),
        Field("voltage_V", spec.voltage_V, "V", OFFICIAL,
              OFFICIAL, "规定直流电压 100V", "part_008 y~6890-7780"),
        Field("T_limit_C", spec.T_limit_C, "degC", OFFICIAL,
              OFFICIAL, "稳态和瞬态温度均应小于 3000°C（严格小于，双工况）",
              "part_008"),
        Field("T_env_K", spec.T_env_K, "K", OFFICIAL,
              UNVERIFIED, "室温黑体环境，具体温度未给数值",
              "part_006 y~4900-5120"),
        Field("volume_constraint", "equality", "-", OFFICIAL,
              OFFICIAL, "优化后材料体积应与原材料体积严格相等",
              "part_008 约束a"),
        Field("connectivity", "single_component", "-", OFFICIAL,
              OFFICIAL, "结构保持整体性，避免孤立碎片", "part_008 约束c"),
        Field("electrode", "connection points, relative position fixed", "-",
              OFFICIAL, OFFICIAL,
              "电极（与外部电路连接点）相对空间位置保持不变；接触面积/完整端面覆盖未给",
              "part_008 约束d"),
        Field("density_kg_m3", spec.density_kg_m3, "kg/m3", OFFICIAL,
              OFFICIAL, "密度为常数 19350 kg/m3", "part_004 y~3200-3450"),
        Field("emissivity_band1", 0.35, "-", OFFICIAL,
              OFFICIAL, "0-3 微米波段发射率 ε≈0.35", "part_004 y~3200-3450"),
        Field("emissivity_band2", 0.15, "-", OFFICIAL,
              OFFICIAL, "其余区间 ε≈0.15", "part_004 y~3200-3450"),
        Field("band_split_m", 3.0e-6, "m", OFFICIAL,
              OFFICIAL, "有效辐射波段 0-3 μm", "part_008 目标"),
        Field("radiation_target", "net power crossing the circumscribing "
              "sphere, 0-3 um band, self-occlusion considered", "-",
              OFFICIAL, OFFICIAL,
              "器件表面发出并能够通过包围该器件外接球的 0-3 微米净辐射功率",
              "part_008 目标 / 图4"),
        Field("lifetime_failure", "[L_i(t)-L_i(0)]/L_i(0) >= 20%", "-",
              OFFICIAL, OFFICIAL, "任意特征尺度变化达 20% 判失效",
              "part_008 目标"),
        Field("lifetime_hard_floor", 0.30, "fraction", OFFICIAL,
              OFFICIAL, "优化后寿命最低不得低于初始形状寿命的 30%",
              "四.1"),
        Field("evaporation_A", 3.9e8, "g/(cm2 s)", OFFICIAL, OFFICIAL,
              "A ≈ 3.9×10^8", "part_004 y~3550-3720"),
        Field("evaporation_B_printed", -1.023e5, "K", OFFICIAL, OFFICIAL,
              "B ≈ -1.023×10^5（印刷值，符号冲突未核准）",
              "part_004 y~3550-3720"),
        Field("surface_ripple_amplitude_m", 200e-6, "m", OFFICIAL, OFFICIAL,
              "进阶任务：初始起伏幅度 200 微米", "part_009-010"),
        Field("surface_ripple_period_m", 500e-6, "m", OFFICIAL, OFFICIAL,
              "进阶任务：空间周期 500 微米", "part_009-010"),
        # derived, not official numbers
        Field("analytic_volume_mm3", round(spec.volume_mm3, 6), "mm3",
              DERIVED, DERIVED, "πR²H from D5×H15", "derived"),
        Field("analytic_mass_g", round(spec.mass_kg * 1000, 6), "g",
              DERIVED, DERIVED, "volume × density", "derived"),
        Field("analytic_lateral_area_mm2",
              round(spec.lateral_area_m2 * 1e6, 6), "mm2", DERIVED, DERIVED,
              "πDH", "derived"),
        Field("T_limit_K", round(spec.T_limit_K, 4), "K", DERIVED, DERIVED,
              "3000°C + 273.15", "derived"),
        # explicitly unverified engineering assumptions
        Field("envelope_diameter_m", spec.envelope_diameter_m, "m",
              UNVERIFIED, UNVERIFIED,
              "project design envelope; official gives initial billet only, not a final bound",
              "ENVELOPE"),
        Field("electrode_radius_m", spec.electrode_radius_m, "m",
              UNVERIFIED, UNVERIFIED,
              "2.5 mm end-face pads, 0.1 mm thick; contact geometry unknown",
              "ELECTRODE_AREA"),
        Field("max_iterations", spec.max_iterations, "count", OFFICIAL,
              UNVERIFIED,
              "≤500 次迭代 scoring tier, but 'one iteration' is undefined",
              "part_014-016"),
    )


# ---------------------------------------------------------------------------
# open questions -- task 1.2 (must remain open, must not stop other modules)
# ---------------------------------------------------------------------------
OPEN_QUESTIONS: tuple[OpenQuestion, ...] = (
    OpenQuestion("V100_CIRCUIT",
                 "100 V 电源是否带外部限流条件 / 是否为器件端电压？",
                 "D5×H15 实心钨棒在 100 V 下 P≈1.5e7 W，而 3000°C 全表面辐射约 6e2 W，量级差约 2.5e4；所有 100 V 温度/寿命/辐射数字须挂 OPERATING_POINT_UNVERIFIED。",
                 "保留官方 100 V 不变；如实上报 OVER_TEMPERATURE；诊断工况另标，不冒充官方。"),
    OpenQuestion("ENVELOPE",
                 "最终结构允许扩展的空间包络？",
                 "官方未给最终设计域；沉默不等于禁止外扩。若强行把设计域等同初始圆柱，等体积下非平凡拓扑改变无解。",
                 "初始材料域、可设计空间域、电极固定域分开；项目包络标 PROJECT_ASSUMPTION，不冒充 CONFIRMED。"),
    OpenQuestion("EVAP_SIGN",
                 "蒸发公式 B 的指数符号冲突（印刷 -1.023e5，仅 +1.023e5 能复现官方图1）。",
                 "决定蒸发率 1e30 倍量级差与寿命结论。",
                 "保留 official_literal / physical_sign 两套接口对照；寿命正式评分保持 UNVERIFIED。"),
    OpenQuestion("LIFETIME_DEFINITION",
                 "寿命定义及失效阈值的外推方法（官方只给 20% 判据）。",
                 "L_i 集合与积分方法未给，绝对寿命不可宣布可信。",
                 "多候选 L_i 给区间，标 LIFETIME_DEFINITION_AMBIGUOUS。"),
    OpenQuestion("SCORING_2026_07_02",
                 "2026-07-02 评分细则修订原文（钉钉群内，NOT OBTAINED）。",
                 "评分表可能是修订前版本；不得声称评分器是最终官方版本。",
                 "评分器版本化并标 SCORING_VERSION_UNVERIFIED；报告不引用分值得出物理结论。",
                 NOT_OBTAINED),
    OpenQuestion("ITERATION_DEF",
                 "优化迭代次数的统计口径（'≤500 次'中'一次'的定义）。",
                 "直接决定 RL 可行性与评分；不得把梯度更新或 PDE 调用等同于官方迭代。",
                 "独立预算模块输出全部计数口径，等待官方规则再计分。"),
    OpenQuestion("ELECTRODE_CONTACT",
                 "电极接触几何与热边界细节（接触面积/形状/热阻）。",
                 "影响电流注入面与端面是否辐射。",
                 "默认端面电极盘并标 ELECTRODE_AREA_UNVERIFIED。"),
    OpenQuestion("UNIFORMITY_DEF",
                 "温度均匀性指标精确定义（<5% 的分母）。",
                 "std/mean 与 (Tmax-Tmin)/... 口径不同，评分不同。",
                 "同时输出 std、std/mean、span、体积加权版本，不选定唯一口径。"),
    OpenQuestion("RADIATION_BASELINE",
                 "有效辐射提升 30% 的基准是初始时刻还是生命周期平均？",
                 "分母口径未明确；初始 100 V 圆柱无有效稳态时基准必须 UNDEFINED_BASELINE。",
                 "两口径分别记录；无稳态基准不人为取 300 W 作官方分母。"),
)


# ---------------------------------------------------------------------------
# scoring version (task 2.3): versioned, never "final official"
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScoringVersion:
    name: str
    source: str
    status: str
    total_points: int
    weights: dict[str, int]
    performance_breakdown: dict[str, dict[str, int]]
    note: str


SCORING_VERSION = ScoringVersion(
    name="public_table_pre_2026_07_02",
    source="research/official_problem/scoring_analysis.md (transcribed public table)",
    status="SCORING_VERSION_UNVERIFIED",
    total_points=100,
    weights={"performance": 45, "engineering": 20, "physics_insight": 15,
             "innovation": 10, "presentation": 5, "teamwork": 5},
    performance_breakdown={
        "lifetime": {"ge_50pct": 15, "40_50pct": 10, "30_40pct": 8},
        "radiation_gain": {"ge_30pct": 15, "15_30pct": 10, "lt_15pct": 8},
        "iterations": {"le_500": 10, "500_1000": 8, "ge_1000": 5},
        "uniformity": {"lt_5pct": 5, "5_10pct": 3, "gt_10pct": 0},
    },
    note=("45 = 15+15+10+5. The 2026-07-02 revision was NOT obtained "
          "(DingTalk group). This evaluator is versioned, NOT the final "
          "official scorer."),
)


# ---------------------------------------------------------------------------
# volume ledger (task 2.1): three incompatible "equal volume" readings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VolumeLedger:
    analytic_cylinder_mm3: float
    design_lattice_cells: int
    design_cell_mm3: float
    design_raster_mm3: float
    solve_lattice_cells: int
    solve_cell_mm3: float
    solve_raster_mm3: float
    analytic_vs_design_pct: float
    note: str
    status: str = "THREE_BASIS_SEPARATED"


def volume_ledger(spec: OS.OfficialSpec | None = None) -> VolumeLedger:
    """Analytic vs 0.1 mm design lattice vs 0.5 mm solve lattice.

    296.400 mm3 is the *discrete* 0.1 mm raster volume; it is NOT the
    294.5243 mm3 analytic initial volume.  Using the same integer cell count
    as a strict analytic-volume equality is forbidden by the brief.
    """
    from ..official3d import multires3d as MR
    from ..official3d.design_eval import official_cell_count
    s = spec or OS.default_spec()
    n_design = int(official_cell_count(s))
    h_d = s.design_resolution_m
    h_s = s.solve_resolution_m
    cell_d = (h_d * 1e3) ** 3
    cell_s = (h_s * 1e3) ** 3
    # the 0.5 mm raster of the design billet (informational; not an equality)
    v_solve = 300.0
    return VolumeLedger(
        analytic_cylinder_mm3=round(s.volume_mm3, 6),
        design_lattice_cells=n_design,
        design_cell_mm3=round(cell_d, 9),
        design_raster_mm3=round(n_design * cell_d, 6),
        solve_lattice_cells=int(round(v_solve / cell_s)),
        solve_cell_mm3=round(cell_s, 9),
        solve_raster_mm3=v_solve,
        analytic_vs_design_pct=round(
            100.0 * (n_design * cell_d - s.volume_mm3) / s.volume_mm3, 4),
        note=("CAD/analytic equality requires partial boundary voxels or an "
              "exact geometric intersection / CAD-volume compensation.  "
              "Integer-cell equality is only a DISCRETE design-lattice "
              "invariant, not the official analytic equality."),
    )


# ---------------------------------------------------------------------------
# the single configuration object
# ---------------------------------------------------------------------------
@dataclass
class OfficialProblemSpec:
    """The one config shared by all solvers, rewards, scorers and reports."""

    spec: OS.OfficialSpec = field(default_factory=OS.default_spec)
    fields: tuple[Field, ...] = field(init=False)
    open_questions: tuple[OpenQuestion, ...] = field(
        default_factory=lambda: OPEN_QUESTIONS)
    scoring: ScoringVersion = field(default_factory=lambda: SCORING_VERSION)
    volumes: VolumeLedger = field(init=False)
    training_allowed: bool = False   # formal training is a USER launch
    config_version: str = "official_problem_spec/1"
    source_root: str = "research/official_problem"

    def __post_init__(self) -> None:
        self.fields = frozen_fields(self.spec)
        self.volumes = volume_ledger(self.spec)

    # -- lookups -----------------------------------------------------------
    def field(self, key: str) -> Field:
        for f in self.fields:
            if f.key == key:
                return f
        raise KeyError(key)

    def value(self, key: str) -> Any:
        return self.field(key).value

    def question(self, key: str) -> OpenQuestion:
        for q in self.open_questions:
            if q.key == key:
                return q
        raise KeyError(key)

    def unverified_keys(self) -> list[str]:
        return [q.key for q in self.open_questions
                if q.status in (UNVERIFIED, NOT_OBTAINED)]

    # -- hashes ------------------------------------------------------------
    def physics_hash(self) -> str:
        return self.spec.fingerprint()

    def _payload_dict(self) -> dict[str, Any]:
        return {
            "config_version": self.config_version,
            "source_root": self.source_root,
            "physics_hash": self.physics_hash(),
            "training_allowed": self.training_allowed,
            "spec": self.spec.to_dict(),
            "frozen_fields": [asdict(f) for f in self.fields],
            "open_questions": [asdict(q) for q in self.open_questions],
            "scoring": asdict(self.scoring),
            "volume_ledger": asdict(self.volumes),
            "deliverables": DELIVERABLES,
        }

    def config_hash(self) -> str:
        payload = json.dumps(self._payload_dict(), sort_keys=True,
                             ensure_ascii=False, default=str).encode()
        return "sha256:" + hashlib.sha256(payload).hexdigest()[:24]

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = self._payload_dict()
        d["config_hash"] = self.config_hash()
        return d

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2,
                                ensure_ascii=False, default=str),
                     encoding="utf-8")
        return p


DELIVERABLES: tuple[str, ...] = (
    "final optimized topology STEP", "final optimized topology STL",
    "topology evolution animation (MP4, <=5 min, 1080p)",
    "performance comparison report (initial vs optimized, same BCs)",
    "reproducible RL training code + simulation driver code",
    "key training logs + performance metric records",
    "transient & steady temperature at 100 V", "total emitted radiation",
    "total device lifetime", "effective-error estimation for arbitrary geometry",
)


_SINGLETON: OfficialProblemSpec | None = None


def official_problem_spec(refresh: bool = False) -> OfficialProblemSpec:
    """Process-wide singleton.  Everything must share THIS object."""
    global _SINGLETON
    if _SINGLETON is None or refresh:
        _SINGLETON = OfficialProblemSpec()
    return _SINGLETON
