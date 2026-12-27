"""P0 — frozen official problem definition and the UNVERIFIED register.

Everything in :class:`OfficialSpec` is traceable to a line of the official
statement (``research/official_problem/official_transcription.md``), quoted in
``source`` so a reviewer can check it without leaving the file.  Nothing here
may be changed to make a run converge: the phase-9 task forbids it explicitly
("不得自行更改官方100V条件").
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field

# ---------------------------------------------------------------------------
# official numbers
# ---------------------------------------------------------------------------
DIAMETER_M = 5.0e-3
HEIGHT_M = 15.0e-3
DESIGN_RESOLUTION_M = 0.1e-3
VOLTAGE_V = 100.0
T_LIMIT_C = 3000.0


@dataclass(frozen=True)
class FrozenValue:
    """One frozen quantity, with the verbatim official sentence behind it."""

    key: str
    value: object
    unit: str
    source: str
    status: str = "OFFICIAL"      # OFFICIAL | DERIVED | UNVERIFIED


@dataclass(frozen=True)
class UnverifiedItem:
    key: str
    question: str
    impact: str
    handling: str


UNVERIFIED: tuple[UnverifiedItem, ...] = (
    UnverifiedItem(
        key="V100_CIRCUIT",
        question="100 V 是否为器件端电压？是否有串联限流/母线条件？",
        impact=("按 D5×H15 实心钨棒读，100 V 对应 P = V^2/R 在 1e7 W 量级，"
                "而同温度全表面辐射容量只有约 5e2 W，差约 3e4 倍。"
                "任何在此条件下的温度/寿命/辐射数字都不可与官方口径比较。"
                "本条只给量级；精确值与所用发射率见 reports/phase9_electric_thermal.md §2。"),
        handling=("按官方原文保留 100 V 不变；把它作为 OVER_TEMPERATURE 如实上报；"
                  "另设 DIAGNOSTIC 低电压/给定功率工况做数值验证，绝不冒充官方工况。"),
    ),
    UnverifiedItem(
        key="ENVELOPE",
        question="优化后的外形允许扩展到多大空间范围？",
        impact=("官方写的是'初始圆柱坯料建议参数 D5xH15'且动作示例包含增材，"
                "但没有给出最终设计域或最大外扩尺寸。官方沉默不能推出禁止外扩，"
                "也不能推出某个具体包络已被许可。若把设计域强行等同初始圆柱，"
                "在等体积约束下只剩减材，非平凡拓扑优化在数学上无解。"),
        handling=("将初始材料域、可设计空间域、电极固定区域分开：初始域为 D5xH15；"
                  "项目可设计空间采用盒/圆柱包络并锚定电极轴心，标 PROJECT_ASSUMPTION；"
                  "confined 变体仅作数学不可能性对照，不冒充优化候选。"),
    ),
    UnverifiedItem(
        key="EVAP_SIGN",
        question="蒸发公式 B 的符号冲突：印刷为 B ~= -1.023e5，但只有 +1.023e5 能复现官方图 1。",
        impact="符号决定蒸发率 1e30 倍量级差，直接决定寿命结论。",
        handling=("保留 official_literal 与 physical_sign 两种来源并列出数值差异；"
                  "在官方确认前不宣布任何绝对寿命或寿命评分可信（见 evaporate.py）。"),
    ),
    UnverifiedItem(
        key="SCORING_2026_07_02",
        question="2026-07-02 对'性能达成度'的评分微调原文。",
        impact="分值权重与阈值可能已变，影响方案排序而非物理。",
        handling="评分表标 SCORING_VERSION_UNVERIFIED；本阶段报告不引用分值得出结论。",
    ),
    UnverifiedItem(
        key="LIFETIME_METHOD",
        question="寿命的完整判定方法：特征尺度 L_i 如何选取、如何从有限时长外推到失效。",
        impact="官方只给失效判据 [L_i(t)-L_i(0)]/L_i(0) >= 20 %，未给 L_i 的定义集合。",
        handling=("实现多个候选 L_i（直径、高度、最小截面、表面积当量直径）并给区间；"
                  "标 LIFETIME_DEFINITION_AMBIGUOUS。"),
    ),
    UnverifiedItem(
        key="ELECTRODE_AREA",
        question="电极接触面积与接触热阻。",
        impact="电极覆盖端面比例决定电流注入面与端面是否能辐射。",
        handling="默认电极盘 r <= 2.5 mm、厚度 1 个设计体素，端面视为被电极覆盖（绝热、不辐射）；标 ELECTRODE_AREA_UNVERIFIED。",
    ),
    UnverifiedItem(
        key="UNIFORMITY_DEF",
        question="'温度分布均匀性'的定义式（标准答案可能用 std/mean 或 (Tmax-Tmin)）。",
        impact="进阶任务 1 的度量口径。",
        handling="同时输出 std、std/mean、(Tmax-Tmin)、以及体积加权版本。",
    ),
    UnverifiedItem(
        key="ITERATION_DEF",
        question="'迭代次数 <= 500 次'中'一次'的定义（一次 PDE 求解？一次动作？）。",
        impact="直接决定 RL 与经典优化器的可行性边界。",
        handling="不假设；在 readiness 报告里给出两种口径下的预算表。",
    ),
)


@dataclass
class OfficialSpec:
    """The frozen official problem, in SI units, with the audit trail."""

    # --- geometry ---------------------------------------------------------
    diameter_m: float = DIAMETER_M
    height_m: float = HEIGHT_M
    design_resolution_m: float = DESIGN_RESOLUTION_M
    #: radial envelope for topology change.  NOT official -> see UNVERIFIED.
    envelope_diameter_m: float = 8.0e-3
    #: electrode pad radius on both end faces (UNVERIFIED, see register)
    electrode_radius_m: float = 2.5e-3
    # --- operating point --------------------------------------------------
    voltage_V: float = VOLTAGE_V
    T_limit_C: float = T_LIMIT_C
    T_env_K: float = 300.0
    # --- material ---------------------------------------------------------
    material: str = "pure tungsten (W)"
    density_kg_m3: float = 19350.0
    # --- discretisation split (official: design 0.1 mm; solver may be coarser)
    solve_resolution_m: float = 0.5e-3
    convergence_resolutions_m: tuple[float, ...] = (1.0e-3, 0.5e-3, 0.2e-3)
    # --- budget -----------------------------------------------------------
    max_iterations: int = 500

    # -- derived, asserted in __post_init__ -------------------------------
    def __post_init__(self) -> None:
        h = self.design_resolution_m
        # every grid must be an integer multiple of the official resolution
        for name in ("solve_resolution_m",):
            k = getattr(self, name) / h
            if abs(k - round(k)) > 1e-9:
                raise ValueError(
                    f"{name}={getattr(self, name)} is not an integer multiple of "
                    f"the official design resolution {h}. The official statement "
                    f"fixes the resolution at 0.1 mm; a non-integer ratio would "
                    f"make the design lattice and the solver mesh disagree.")
        for r in self.convergence_resolutions_m:
            k = r / h
            if abs(k - round(k)) > 1e-9:
                raise ValueError(f"convergence resolution {r} is not a multiple of {h}")

    # -- derived quantities ------------------------------------------------
    @property
    def T_limit_K(self) -> float:
        return self.T_limit_C + 273.15

    @property
    def volume_m3(self) -> float:
        """Initial billet volume, exact analytic value."""
        return math.pi * (0.5 * self.diameter_m) ** 2 * self.height_m

    @property
    def volume_mm3(self) -> float:
        return self.volume_m3 * 1e9

    @property
    def lateral_area_m2(self) -> float:
        return math.pi * self.diameter_m * self.height_m

    @property
    def end_area_m2(self) -> float:
        return math.pi * (0.5 * self.diameter_m) ** 2

    @property
    def free_area_m2(self) -> float:
        """Radiating area of the initial billet (ends covered by electrodes)."""
        return self.lateral_area_m2

    @property
    def area_m2(self) -> float:
        return self.lateral_area_m2 + 2.0 * self.end_area_m2

    @property
    def mass_kg(self) -> float:
        return self.volume_m3 * self.density_kg_m3

    @property
    def aspect_ratio(self) -> float:
        return self.height_m / self.diameter_m

    def frozen_values(self) -> list[FrozenValue]:
        return [
            FrozenValue("object", "圆柱形钨金属坯料", "-",
                        "给定一个初始的圆柱形钨金属坯料", "OFFICIAL"),
            FrozenValue("diameter", self.diameter_m, "m",
                        "初始圆柱坯料建议参数：直径 5 mm", "OFFICIAL"),
            FrozenValue("height", self.height_m, "m",
                        "初始圆柱坯料建议参数：...高度 15 mm", "OFFICIAL"),
            FrozenValue("resolution", self.design_resolution_m, "m",
                        "固定体系/网格分辨率为 0.1mm", "OFFICIAL"),
            FrozenValue("voltage", self.voltage_V, "V",
                        "在施加规定直流电压 100V 的工况下", "OFFICIAL"),
            FrozenValue("T_limit", self.T_limit_C, "degC",
                        "材料稳态和瞬态温度均应小于 3000°C", "OFFICIAL"),
            FrozenValue("volume_constraint", "equality", "-",
                        "优化后部件所用材料体积应与原材料体积严格相等", "OFFICIAL"),
            FrozenValue("connectivity", "single_component", "-",
                        "结构保持整体性，避免生成无法制造的孤立碎片", "OFFICIAL"),
            FrozenValue("electrode", "connection points, relative position fixed", "-",
                        "电极（与外部电路的连接点）的相对空间位置保持不变", "OFFICIAL"),
            FrozenValue("volume", round(self.volume_m3, 12), "m3",
                        "derived from D5xH15", "DERIVED"),
            FrozenValue("mass", round(self.mass_kg, 9), "kg",
                        "derived from volume and official density", "DERIVED"),
            FrozenValue("envelope_diameter", self.envelope_diameter_m, "m",
                        "no official statement on final design domain; this is a project assumption",
                        "UNVERIFIED"),
            FrozenValue("electrode_radius", self.electrode_radius_m, "m",
                        "electrode contact area is not specified", "UNVERIFIED"),
        ]

    # -- provenance --------------------------------------------------------
    def fingerprint(self) -> str:
        """Stable hash of every frozen number (for report headers)."""
        payload = repr(sorted(asdict(self).items())).encode()
        return hashlib.sha256(payload).hexdigest()[:16]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["T_limit_K"] = self.T_limit_K
        d["volume_m3"] = self.volume_m3
        d["mass_kg"] = self.mass_kg
        d["lateral_area_m2"] = self.lateral_area_m2
        d["free_area_m2"] = self.free_area_m2
        d["fingerprint"] = self.fingerprint()
        d["unverified"] = [asdict(u) for u in UNVERIFIED]
        d["frozen_values"] = [asdict(v) for v in self.frozen_values()]
        return d


def default_spec(**overrides) -> OfficialSpec:
    return OfficialSpec(**overrides)


#: config keys that may legitimately be overridden from ``configs/official3d.yaml``
CONFIGURABLE: tuple[str, ...] = (
    "diameter_m", "height_m", "design_resolution_m", "envelope_diameter_m",
    "electrode_radius_m", "voltage_V", "T_limit_C", "T_env_K", "material",
    "density_kg_m3", "solve_resolution_m", "convergence_resolutions_m",
    "max_iterations",
)

#: keys that are OFFICIAL and therefore refuse a silent override
OFFICIAL_KEYS = frozenset({"diameter_m", "height_m", "design_resolution_m",
                           "voltage_V", "T_limit_C"})


def from_config(cfg: dict | None) -> OfficialSpec:
    """Build a spec from the ``official3d:`` block of a run config.

    Changing an OFFICIAL number from a YAML file is allowed only if the file
    also sets ``allow_official_override: true``, and the returned spec records
    the deviation in ``meta``-free form via :attr:`OfficialSpec.overridden`.
    That gate exists so a run cannot quietly relax 100 V or 0.1 mm and then
    label its output as official.
    """
    cfg = dict(cfg or {})
    allow = bool(cfg.pop("allow_official_override", False))
    bad = sorted(k for k in cfg if k not in CONFIGURABLE)
    if bad:
        raise ValueError(
            f"unknown official3d config keys: {bad}. Allowed: {list(CONFIGURABLE)}")
    # restating an official value verbatim is fine; *changing* it is not
    base = OfficialSpec()
    changed = sorted(k for k in cfg
                     if k in OFFICIAL_KEYS and cfg[k] != getattr(base, k))
    if changed:
        detail = ", ".join(f"{k}: {getattr(base, k)} -> {cfg[k]}" for k in changed)
        if not allow:
            raise ValueError(
                f"official3d config changes OFFICIAL values [{detail}]. Phase-9 "
                f"forbids altering the official 100 V / 0.1 mm / D5xH15 set to "
                f"make a run converge. Set allow_official_override: true only for "
                f"a documented sensitivity study, and never label its output "
                f"official.")
    if "convergence_resolutions_m" in cfg:
        cfg["convergence_resolutions_m"] = tuple(float(v) for v in
                                                 cfg["convergence_resolutions_m"])
    spec = OfficialSpec(**cfg)
    object.__setattr__(spec, "_overridden", tuple(changed))
    return spec
