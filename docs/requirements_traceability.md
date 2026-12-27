# 赛题需求追踪矩阵

状态分类：
- **OFFICIAL**：具有原始赛题或附件依据
- **ENGINEERING_ASSUMPTION**：合理工程假设
- **DEMO**：用于打通算法的演示参数
- **UNVERIFIED**：尚未确认的赛题要求

> 工作区未发现官方赛题 PDF / DOCX / 附件 / 几何 / 材料参数 / 评分表。
> 2026-07-02 官方调整过性能评分要求；最新修订细则未取得 → `OFFICIAL_SCORING_UNVERIFIED`。

| 编号 | 需求项 | 取值/实现 | 状态 | 依据 |
|---|---|---|---|---|
| G-01 | 温控部件几何 | 0.12×0.08 m 矩形截面 | DEMO | 无官方几何 |
| G-02 | 设计域 | 域内 [0.20,0.80]×[0.15,0.85] 窗口 | DEMO | 假设 |
| G-03 | 固定实体/空洞 | 边框环+源区实体，角部空洞 | DEMO | 假设 |
| G-04 | 评价面 | 顶部条带 | DEMO | 假设 |
| G-05 | 机械夹持区 | 左边缘 | DEMO | 假设 |
| M-01 | 材料热导率 | 180 / 0.2 W/(m·K) | ENGINEERING_ASSUMPTION | 铝类/残留材料 |
| M-02 | 弹性模量、泊松比 | 未在快速求解器使用（COMSOL 需补） | UNVERIFIED | 无材料表 |
| M-03 | 热膨胀参考温度 | 293.15 K | ENGINEERING_ASSUMPTION | 室温参考 |
| B-01 | 体热源 | 5.0e5 W/m³ 源区 | DEMO | 假设 |
| B-02 | 固定温度边界 | 300 K 底边 | DEMO | 假设 |
| B-03 | 对流换热 | h=250 W/(m²K), Tamb=300 K | DEMO | 假设 |
| O-01 | 温度均匀性 | 评价面标准差 / 目标 RMSE | ENGINEERING_ASSUMPTION | 常规做法 |
| O-02 | 目标温度 | 320 K | DEMO | 假设 |
| O-03 | 最大应力约束 | 快速求解器不计算；COMSOL 待配 | UNVERIFIED | 无阈值 |
| O-04 | 最大变形约束 | 同上 | UNVERIFIED | 无阈值 |
| O-05 | 体积分数约束 | 0.45 | DEMO | 假设 |
| O-06 | 可制造性最小尺度 | 2 网格 | DEMO | 假设 |
| S-01 | 性能评分公式 | 未取得最新修订 | UNVERIFIED | 官方 2026-07-02 调整 |
| S-02 | 评分阈值 | 未取得 | UNVERIFIED | — |
| C-01 | 结构输出 | STL/NPZ/JSON；STEP BLOCKED | DEMO | 无 CAD 内核 |
| E-01 | COMSOL 安装 | 6.0 位于 E:\Apps\comsol\COMSOL60 | ENGINEERING_ASSUMPTION | 本机检测，版本号=6.0 |
| E-02 | COMSOL MPh 接口 | 未安装 → 接口 BLOCKED | UNVERIFIED | 需用户安装 MPh |
| E-03 | COMSOL 许可证合法性 | license.dat 存在但含非标准补丁痕迹 | UNVERIFIED | 需用户确认授权，Codex 不评判 |
| C-02 | 过程记录 | JSON/JSONL 日志、历史、checkpoint | 实现 | 工程约定 |

## 官方输入替换流程
1. 将官方 PDF/DOCX/附件放入 `docs/` 或 `data/raw/`。
2. 逐项核对上表，把有原文依据的项状态改为 OFFICIAL 并填写准确值。
3. 在 `configs/official_template.yaml` 填入官方数值，运行时 `--config configs/official_template.yaml`。
4. 评分公式/阈值取得后更新 S-01/S-02，去掉 `OFFICIAL_SCORING_UNVERIFIED`。
5. 核心算法无需修改。
