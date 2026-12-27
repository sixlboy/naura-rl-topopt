# v6 · 面向 0–3 μm 有效辐射的三维强化学习优化（统一技术报告）

> **v11 复审更新。** `v9_sac_s2` 的旧工程定型已撤回。0.1 mm 冷启动记录超过 3273.15 K 上限。下文保留各阶段历史结果，当前判定见 [v11 工程报告](v11_final_report.md)及[结构复审](v11_structure_review.md)。

项目 `.`。本轮不新增 RL 算法模块，改动集中在
① 辐射改善机理归因、② 辐射敏感动作、③ 真实辐射数据集、
④ SAC 目标函数、⑤ 公平对照、⑥ 工程清理；
v7 追加：⑦ 官方几何约束归一复审、⑧ 高精度物理复核、⑨ 冻结策略泛化实验、
⑩ 最终物理边界审计；v8：⑪ 全局固定电极 + 同预算 SAC/随机搜索优化；
v9：⑫ 面向性能极限的多尺度拓扑动作 + 同预算 SAC/随机搜索 + 物理上限判定（§15）；
v10：⑬ 最终工程定型 —— 冷启动瞬态热安全筛选，选定 v9_sac_s2（649.70 W）为最终推荐（§16）；
v11：⑭ 系统性研究升级 —— 解析物理先验、工业结构族可行性、多物理扩展（蒸发/力学/蠕变）、
CMA-ES/随机搜索算法对照、完整可视化交付（§17）。

> 证据等级：所有 band1 数字都是 **真实 100 V 耦合电–热–辐射求解**
> （0.2 mm 求解格、稀疏视角因子 `far_field_cells=4`）。
> 官方原文把 D5×H15 写成“初始坯料建议参数”，没有给出最终设计域；
> 项目包络、接触面积、电极导热均为 `PROJECT_ASSUMPTION` 或 `UNSPECIFIED`，
> 正式 reward 保持 `None`，官方可行状态不升级。

## 1. S1 → branch_stubs 的 +8.45% 从哪里来

把 band1 的变化精确拆成“输入功率”与“转化效率”两部分（`P=η·P_in`）：

| 分量 | 数值 | 说明 |
|---|---:|---|
| band1 变化 | 17.25 W（8.45%） | 204.18 → 221.43 W |
| 输入功率效应 | 10.99 W | P_in +5.30%，R 35.59→33.80 Ω |
| 转化效率效应 | 6.26 W | η 0.7266→0.7483（+2.99%） |

效率项再拆成面积 / T⁴ 加权表面 / 自遮挡（恒等式，闭合误差 -2.842171e-14 W）：

| 分量 | 数值 | 解释 |
|---|---:|---|
| 面积 | -17.26 W | 辐射面积 46.366 → 42.763 cm²（-7.77%） |
| T⁴ 加权表面 | 33.55 W | 面积加权 T⁴ 上升 17.06% |
| 自遮挡 | 0.95 W | λ 0.1735 → 0.1698 |

**空间归因（互斥三集合，精确闭合）**：

| 部分 | band1 (W) | 面积 (cm²) | 平均表面温度 (K) |
|---|---:|---:|---:|
| 两结构共有表面，S1 | 193.24 | — | 1,482.9 |
| 两结构共有表面，branch | 221.14 | — | 1,522.1 |
| 仅 branch 新增（短支） | 0.29 | 1.812 | 1,072.2 |
| 仅 S1 原有（branch 中被移除） | -10.94 | -2.327 | — |

**结论**：+8.45% 里约 64% 是降价电阻后多取的焦耳功率；剩余部分几乎全部来自**共有主体被削薄后整体升温**（193.24 → 221.14 W）。新增短支只贡献 0.29 W（1,072.2 K，只承载 0.01% 的焦耳热）——它们是**冷端**，不是辐射改善的来源。

这条归因直接决定 v6 的动作设计：**不要加冷翅片**；杠杆是“局部截面/电流密度 → 表面温度分布”和“把材料放到本来就热的开放面”。

## 2. 辐射敏感动作空间的有效性

新增 `src/naura_topopt/official_rl/radiation_actions.py`，复用 v5 的全部
合法性校验（等体积、电极、单连通、已识别间隙、>8 跳桥接、最小间距），
只把“加料点排序”换成真实几何量：暴露面数、26 方向逃逸开放度、
以及上一次真实 100 V 求解给出的温度场（可选）。三种模式：

| 模式 | 迁出 | 迁入 | 物理意图 |
|---|---|---|---|
| `fin` | 4 邻接以上的冗余求解格块 | 单邻接突出求解格块 | 在热区增加高 T⁴ 的薄表面 |
| `open` | 紧邻折返间隙的壁面格块 | 高开放度外表面格块 | 减少对向壁面自遮挡 |
| `reroute` | 冗余表面格块 | 导体相邻空隙（非间隙） | 改变截面与电流分布 |

**分辨率审计（形状不可分辨的伪动作）**：最初按 1 个设计胞（0.1 mm）生长突出翅片；在 0.2 mm 求解格的多数粗化下，新格只有 1/8 实心，粗化后与父结构逐位相同，实测 R=35.587 Ω、band1=204.182 W 与 S1 完全一致——动作在 PDE 上不可分辨。现已改为**整个求解格块（2×2×2 设计胞）等量迁出/迁入**，接受后粗化占据必定改变；`reports/v6_block_action_probe.json` 显示接受动作中 100% 改变求解格，中位移动 384 胞、中位新增暴露面积 5.74 mm²。

动作在真实训练中的表现（同一 400 步预算）：

| 指标 | v5 拓扑保护 | v6 辐射敏感 |
|---|---:|---:|
| 新可行结构（step>0） | 0 | 12 |
| 拒绝动作总数 | 752 | 974 |
| 不同结构数（均值） | 149 | 75 |

辐射敏感动作的拒绝原因分布（真实计数）：

| 原因 | 次数 |
|---|---:|
| `SHORTCUT_BRIDGE` | 538 |
| `DISCONNECTED` | 430 |
| `NO_CANDIDATE` | 6 |

拒绝是数据：动作被拒绝时不会“修复”成另一个结构，原因逐动作写入
`telemetry.jsonl` 的 `rejection_reason`。

## 3. 真实辐射响应数据集

- 样本数 **43**，按结构族划分：train 18 / val 8 / test 17（同族不跨集合）。
- 数值噪声下限（同结构、不同视角因子种子）：**0.024%**，低于该值的样本标记 `AMBIGUOUS_WITHIN_NUMERICAL_FLOOR`，不给优劣标签。
- 分辨率审计后 **8** 个样本的粗化占据与父结构完全相同，标记 `SUBGRID_INVISIBLE` 并从方向模型拟合中剔除；其余标签分布：GAIN=1, LOSS=14, AMBIGUOUS_WITHIN_NUMERICAL_FLOOR=20, SUBGRID_INVISIBLE=8。
- 每个样本记录：父几何 hash、动作类型与幅度、Δband1、ΔR、ΔP_in、Δ面积、ΔT_max、ΔT_eff、Δ自遮挡、可行性与求解耗时。
- 文件：`data/radiation_dataset/v6_dataset.json`、`data/radiation_dataset/shard_*.jsonl`、`masks/`。

| 结构族 | 样本 |
|---|---:|
| `branch_stubs:radiation_sensitive:fin` | 4 |
| `branch_stubs:radiation_sensitive:open` | 7 |
| `branch_stubs:topology_safe:swap` | 6 |
| `s1_series_box:radiation_sensitive:fin` | 4 |
| `s1_series_box:radiation_sensitive:open` | 8 |
| `s1_series_box:radiation_sensitive:reroute` | 8 |
| `s1_series_box:topology_safe:swap` | 6 |

## 4. 修改后的 SAC 目标与 Checkpoint

目标函数（`TrainConfig.v6_objective`）：

1. **band1 主反馈**：仅取真实 100 V 可行复评的净 0–3 μm 功率，相对本轮起点做有界 `tanh` 归一（3% ≈ 1 个 reward 单位）。
2. **温度硬门**：`T_max ≥ 3273.15 K` 直接不可行；裕量低于 `v6_margin_guard_K`（默认 150 K）的结构**拿不到 band1 奖励并倒扣**，因此“靠超温换辐射”无法得分。
3. **辅助项**：温度裕量、表面温度均匀度；寿命仍未建模，保持掩码。
4. **方向预测**：`direction_model.py` 用真实样本拟合的岭回归，输入只有动作几何量，输出有界 shaping（权重 0.15），**从不参与排名**；held-out 符号准确率不足时自动禁用。
5. 冷态筛选电阻不再是可行结构的主奖励。

| 运行 | 状态 | 步数 | 100V 复评 | 可行 | 新可行 | 最佳 band1 (W) | 相对起点 | 方向项使用 | 热场先验更新 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v6_sac_rad_fb_s0` | TRAINED | 400 | 5 | 5 | 4 | 232.73 | 13.98% | 0 | 5 |
| `v6_sac_rad_fb_s1` | TRAINED | 400 | 5 | 5 | 4 | 233.53 | 14.37% | 0 | 5 |
| `v6_sac_rad_fb_s2` | TRAINED | 400 | 5 | 5 | 4 | 223.07 | 9.25% | 0 | 5 |

方向模型（仅作 shaping）：

- 判定：`USABLE_AS_BOUNDED_SHAPING`；样本 32；噪声下限 0.024%。
- val: n=7, R²=0.623, 符号准确率=1.000
- test: n=14, R²=0.324, 符号准确率=0.833
- 本轮最终训练使用 `data/radiation_dataset/direction_model.json`（完整 43 样本拟合；判定 `USABLE_AS_BOUNDED_SHAPING`，test 族符号准确率 0.83）；早期无反馈运行使用快照 `direction_model_training.json`。
- 最终训练中实际施加方向 shaping 的次数：0——预测落在噪声下限内时返回 `NO_SIGNAL`，不参与排名。
- 反馈时机修正：早期运行的 100 V 复评发生在 reward 构造之后，band1 实际从未进入学习信号（与 v5 目标消融的曲线逐位相同）。最终运行在 reward 构造之前执行同一求解，`sac_radiation_no_fb` 臂完整保留这一失败版本作为审计对照。

Checkpoint：

- `best_model.pt`（原生格式）：`.\runs\official_rl_train\v6_sac_rad_fb_s0\best_model.pt`
- `best_model.zip`（同一 checkpoint + 执行配置的归档）：`.\runs\official_rl_train\v6_sac_rad_fb_s0\best_model.zip`
- 结构掩码：`.\runs\official_rl_train\v6_sac_rad_fb_s0\best_shape.npy`

## 5. 多种子公平对照

| 臂 | 运行 | 100V 复评 | 可行 | step>0 新可行 | 最佳 band1 (W) | 相对起点 | 拒绝动作 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `local_random` | 3 | 15 | 15 | 12 | 208.44 ± 0.06 | 2.08% | 0 |
| `sac_original` | 3 | 15 | 2 | 0 | 204.18 ± 0.00 | 0.00% | 0 |
| `sac_topology` | 3 | 15 | 3 | 0 | 204.17 ± 0.01 | 0.00% | 752 |
| `sac_radiation` | 3 | 15 | 15 | 12 | 229.78 ± 5.82 | 12.53% | 974 |
| `sac_radiation_no_fb` | 3 | 15 | 15 | 12 | 229.76 ± 5.81 | 12.53% | 976 |
| `sac_rad_v5obj` | 3 | 15 | 15 | 12 | 229.76 ± 5.81 | 12.53% | 976 |

- 噪声下限 0.024%；`sac_radiation` 新结构相对起点的最佳变化 **14.37%**。
- v5 三臂为**复用**结果（同起点/同步数/同复评预算），未重跑；`sac_rad_v5obj` 是“同动作 + 旧目标”的消融。

**本轮问题的答案**：是。SAC 在真实 100 V 约束下找到了相对起点 band1 提升 14.37% 的新三维结构（超过噪声下限 0.024%），该结构同时满足等体积、单连通、电极与温度约束。仍须注明包络/接触/电极导热未核准。

## 6. 最佳结构的 100 V 物理性能与三维形貌

- 运行：`v6_sac_rad_fb_s1`，step 100，几何 hash `sha256:16111883f443db4ff273b77337256562`
- band1 净出射：**233.53 W**（起点 204.18 W，14.37%）
- R = 32.321 Ω，P_in = 309.39 W，T_max = 1,775.3 K
- 温度裕量 1,498 K
- 三维形貌图（归一复审后的当前交付）：`.\runs\current\final_shape.png`

![final_shape](.\runs\current\final_shape.png)

- 从 `best_shape.npy` 独立重解：band1 204.18 → 233.53 W，闭合误差 3.1974e-14 W。
- 精确分解：输入功率效应 21.03 W (71.7%)，转化效率效应 8.32 W (28.3%)。
- 效率项：面积 -5.41 W，T⁴ 加权表面 35.06 W，自遮挡 -0.29 W；新增表面只贡献 2.15 W，主要来自共有表面升温 Δ 28.32 W。
- 几何合法性：等体积 `True`、电极未变 `True`、与 S1 不同 `True`。

## 7. 项目清理与输出精简

- 清理前 `runs/` 约 **6.6 GB**；清理后 **2.3 GB**（实测 `du -sh runs`）。
- 本次删除 **5676** 个文件，释放 **5.40 GB**；跳过 22 个被引用的文件；128 个失败项均为已随父目录一并删除的 `.pytest_*` 临时帧，无唯一数据丢失。
- 删除类别：动画帧 `history_masks/*.npy`、派生 `*.mp4/*.gif`、旧 checkpoint（每目录保留最后两个 + 最佳）、对应 `*_design.npy`、`.pytest_*` 与 `__pycache__`。
- 清单：`reports/cleanup_manifest.md`、`reports/cleanup_applied.json`。

**新的默认输出**（`output_level: minimal`）：

```text
runs/official_rl_train/<run_id>/
  result.json      # 最佳指标、物理可信状态、复现信息
  config.yaml      # 实际执行的配置
  metrics.csv      # 关键训练/物理曲线
  final_shape.png  # 真实最佳结构三维形貌（标来源与可行性）
  best_shape.npy   # 真实最佳结构掩码
  best_model.pt    # 原生 checkpoint（最近 + 最佳）
  best_model.zip   # checkpoint + config 的归档
runs/current/      # 指向全项目最佳结构的同一组文件
reports/latest_report.md
```

- `minimal` 镜像目录只含上述 7 个交付文件 + `manifest.json`；运行目录另保留少量既有诊断文件（`best_design.npy`、`monitor_config.json`、`train.log`），但不再写 `telemetry.jsonl`。
- `standard` 额外保留 `telemetry.jsonl` 与全部 checkpoint；`debug` 再保留完整 panel/events，用于 v1–v6 分析复现；正式多种子对照以 `debug` 运行并逐次留存种子、配置与关键 checkpoint。
- 训练中始终保留最近 checkpoint，可从最近一次中断恢复；`metrics.csv` 保证曲线可重建。

## 8. 官方仍未核准的事项

- 最终设计域：`UNSPECIFIED`。官方只写初始圆柱坯料与 0.1 mm 网格，没有规定优化后的空间边界；项目 8×8 mm 盒是 `PROJECT_ASSUMPTION`。
- 电极：官方只 `CONFIRMED` 连接点相对位置不变；端面轴心是图示解释，接触面积、完整端面覆盖、接触热阻均未给。
- 100 V 电路口径：初始 D5 实心钨棒在端电压 100 V 下无有限稳态；所有绝对温度/辐射数字挂 `OPERATING_POINT_UNVERIFIED`。
- 辐射为双带阶跃发射率 + 稀疏视角因子近似，绝对值不作官方口径；同结构不同视角因子种子的重复性已量化（见噪声下限）。
- 寿命模型未确认，奖励中保持掩码。
- 因此正式 reward 仍为 `None`，不产出官方评分。

## 9. 核心问题的回答

- v6 三个种子中，最佳可信 band1 相对 S1 起点最高 **14.37%**，显著高于实测数值噪声下限 **0.024%**；每个新结构均来自真实 100 V 耦合求解，并满足温度、体积、连通与间隙约束。
- 同预算下 v5 拓扑保护 SAC 的新可行结构中最佳 band1 提升为 0.00%；v6 不依赖 `branch_stubs`（+8.45%）作为起点：所有运行均从`s1_series_box` 出发，先验获取成本为零。
- 因此：**是**——SAC 第一次在真实 100 V 约束下找到相对起点具有可信有效辐射提升的新三维结构；判定依据是重新从 `best_shape.npy` 求解得到的净 0–3 μm 功率，而不是 reward、hash 或冷态电阻。
- 限定：增益中若相当部分来自固定 100 V 下电阻下降带来的输入功率上升，这是真实的电热耦合结果，不是通过调高电压或放宽温度限制获得的虚假奖励；精确分解见最佳结构报告。

---

## 10. 官方几何约束归一复审（v7 追加）

**判定规则**：`CONFIRMED`=官方原文/图示明确；`UNSPECIFIED`=官方沉默或含糊；`PROJECT_ASSUMPTION`=项目为让问题有解而选择；`DERIVED`=数学推论。

| 条目 | 状态 | 结论 |
|---|---|---|
| 初始 D5×H15 圆柱 | `CONFIRMED` | 官方写的是“初始圆柱坯料建议参数”，不是最终设计域。 |
| 最终设计域 | `UNSPECIFIED` | 官方未给优化后空间边界，也未说必须留在初始圆柱内。 |
| 外扩/增材 | `UNSPECIFIED` | 原文把“增材”列为开放动作示例；未明确禁止外扩，也未许可具体 D8。 |
| 电极相对位置 | `CONFIRMED` | 只固定“连接点的相对空间位置”；面积/热阻/完整端面覆盖未给。 |
| 等体积 | `CONFIRMED` | “体积严格相等”是官方约束；解析体积与 0.1 mm 格体积必须分开报告。 |
| 外扩尺寸/制造限值 | `UNSPECIFIED` | 除单连通、可导出 STEP/STL 外，没有最小特征或最大包络。 |

- 原文依据：动作空间：定义一组能够改变部件局部或整体形状的操作，例如：在指定区域进行材料'增材'或'减材'、生成内部流道或空腔、创建肋片或针状结构、调整局部厚度或进行扭转、螺旋等。（official_transcription.md §四.2(3)，part_007）。

**数学约束**：若把最终设计域强行等同初始实心圆柱，同时要求体积严格相等，则材料集合不能改变，非平凡减材拓扑优化无解。这说明“初始材料域”和“可设计空间域”必须分开；它不是把 D5 解释成官方禁止外扩的理由。

**统一配置**：初始材料域=D5×H15；项目可设计空间域=以电极轴心锚定的8×8×15 mm 盒（`PROJECT_ASSUMPTION`）；电极固定域=两端面轴心连接点，接触半径 1 mm（`PROJECT_ASSUMPTION`）。

| 结构 | 100V 状态 | R Ω | T_max K | band1 W | 电极质心 xy mm |
|---|---|---:|---:|---:|---|
| initial_axis | OVER_TEMPERATURE | 5.1187e-05 | 2.27e+07 | N/A (OVER_TEMPERATURE) | (4.392e-17,1.016e-16) |
| s1_axis | OK | 35.5874 | 1,654.6 | 204.18 | (-1.084e-17,1.355e-18) |
| v6_best_axis | OK | 32.3214 | 1,775.3 | 233.53 | (-1.084e-17,1.355e-18) |

- 轴心重锚后从 `best_shape.npy` 真实重解：`v6_best_axis` 相对 `s1_axis` band1 增益 **14.37%**。掩码逐位未变，只移动坐标/电极参考系；不是复制旧模型数字。
- **注意**：这里的“轴心重锚”只是坐标平移，电极相对结构的接触位置并未改变（详见 §13 最终物理边界审计）；它不是电极接触方式的修正。
- `initial_axis` 在官方 100 V 下端电压/材料物性不自洽，`OVER_TEMPERATURE`，不作为官方辐射基线。

## 11. 高精度物理复核 14.37%（v7 追加）

v6 的 +14.37% 使用 0.2 mm 求解格、n_rays=4、**绝热电极**、**cp 冻结在 300 K**。本复核补三项物理并每次同时重算 S1 与最佳结构：

- **电极导热**（Robin 接触，h_c 从 0 到等温电极）：相对增益 **14.30% ~ 14.37%**；因官方未给接触热导，给的是扫描带而非单点。
- **辐射网格/射线收敛**（n_rays 2–8、far_field 3–6）：相对增益 **14.23% ~ 14.43%**。
- **温度相关完整瞬态**（ρe(T)、k(T)、cp(T) 全程在线，从 300 K 积分到稳态）：瞬态温度峰值 2,454 K，上限 3,273 K。

- 全部配置是否仍为正增益：**True**。绝对数值不能与官方口径混用（电极热导、材料拟合均 UNVERIFIED）。

| 结构 | 瞬态峰值 K | 稳态 K | band1 W | 全波段能量失衡 | 达稳态 | <3000°C |
|---|---|---|---|---|---|---|
| S1 | 2,137 | 1,655 | 204.22 | 2.5301e-13 | True | True |
| v6_best | 2,454 | 1,775 | 233.58 | 5.2927e-07 | True | True |

- 瞬态峰值是 300 K→稳态升温过程中的电热耦合过冲（冷态电阻低、初始功率高）；两结构峰值均低于 3273 K 上限。稳态判定用全波段辐射+电极导热的能量平衡，不用 band1 单独判断。
- 几何归一复审只重锚坐标/电极参考系，掩码与接触面相对结构未变；因此这里的 h_c、辐射收敛和瞬态扫描相对结论仍适用，绝对数值以 §10 重新求解的 `v6_best_axis` 为准。

## 12. 冻结策略的泛化实验（v7 追加）

- 冻结 checkpoint `runs/current/best_model.pt`，所有 run 冻结生效：**True**（0 次梯度更新）。
- 初始结构 4 个（其中起点本身 100 V 可行 2 个），共 18 run（可评估 12）；出现可信 band1 增益（>0.024%）的 run：**3/12**，至少一次可信增益的起点：**1/2**。

| 起点 | 起点 100V 可行 | run | 可信增益 run | 新可行结构 | 增益 %（各种子） | 均值 % |
|---|---|---|---|---|---|---|
| branch_stubs | True (OK) | 6 | 0 | 0 | [] | None |
| local_thick_mid | False (OPEN_CIRCUIT) | 3 | 0 | 0 | [] | None |
| local_thick_top | False (OPEN_CIRCUIT) | 3 | 0 | 0 | [] | None |
| s1_series_box | True (OK) | 6 | 3 | 9 | [4.082, -0.017, -0.01, 8.675, -0.131, 4.112] | 2.785 |

- `local_thick_mid`, `local_thick_top` 起点本身在 0.2 mm 求解格上是 `OPEN_CIRCUIT`（库中标称可行但实为断连），非策略失败，已剔除出成功率分母。

- **分层结论**：① 起点本身 100 V 可行：s1_series_box 与 branch_stubs；local 两个起点是 OPEN_CIRCUIT，不能算策略失败。② 冻结策略产生新可行结构：s1 起点 9 个，branch 起点 0 个。③ 取得可信辐射改善：s1 起点 3/6，branch 起点 0/6。④ 完全跨结构族泛化：**未成立**。
- 因此只能报告**部分泛化**：训练分布内的 s1 结构族可复现增益，跨到 branch_stubs 失败；0 次梯度更新，reward 与冷态电阻不作为证据。

---

## 13. 最终物理边界审计：电极重锚到底改没改（Codex 追加）

**结论先行**：上一轮的“轴心重锚”是**坐标归一化**，不是电极接触方式修正。审计判定 = `COORDINATE_TRANSLATION_ONLY`。

### 逐项对照（原始盒角 vs 重锚后）

| 检查项 | 原始盒角 | 重锚后 | 是否改变 |
|---|---|---|---|
| 结构 mask 逐位一致 | — | — | 否 |
| 施加电位的 pad cell 集合 | 5+5 胞 | 5+5 胞 | 否 |
| 接触面积 | 0.10 mm² | 0.10 mm² | 否 |
| 电极相对结构质心偏移 | (-3.858,-3.832) mm | (-3.858,-3.832) mm | 否 |
| 求解器 pad 索引 | 同一 `meta['fixed']` | 同一 `meta['fixed']` | 否 |
| R / I / J / T / band1 场 | — | — | 否（逐位一致） |
| 世界坐标平移 | — | (3.87,3.91,0.00) mm | 仅平移 |

- `corner_original` 与 `corner_anchored` 独立重解：R 32.3214 → 32.3214 Ω，I 3.0939 → 3.0939 A，T_max 1,775.3 → 1,775.3 K，band1 233.53 → 233.53 W；电流失衡 2.42e-10。**物理边界完全相同**。

### 真实“电极相对结构移动”的独立复算

把 v6-best 钨结构掩码**保持不变**，仅把 Dirichlet pad 从盒角移到结构质心的1 mm 圆盘（两端面），这是一次真正的电极相对结构移动；两个结构都重新求解，不复用旧数字。

- 候选合法性：单连通、floating=0、legal=True；R 31.5355 Ω，I 3.1710 A，T_max 1,674.8 K，band1 240.89 W。

### 同一电极模型下的可比增益

| 电极模型 | 起点 band1 W | 最佳 band1 W | 增益 |
|---|---:|---:|---:|
| 盒角 pad（原模型） | 204.18 | 233.53 | **14.37%** |
| 结构质心轴心 pad（真实相对移动） | 209.80 | 240.89 | **14.81%** |

- **+14.37% 只在“盒角 pad 电极”模型下成立**；换成结构质心轴心 pad 后，同模型可比增益为 14.81%（起点与最佳同电极定义，独立重解）。两者都属 `PROJECT_ASSUMPTION` 的接触口径，官方只固定“连接点相对位置不变”。

### 单测回归

- 3 项 telemetry/resume 失败已修复：根因是默认 `output_level=minimal` 会跳过 `telemetry.jsonl` 并把 `RESUMED`/`panel` 从结果中剥离；这三项测试本就检查遥测与恢复事件，显式声明 `output_level=standard` 即可，断言未改。诊断表明 standard 级别下三项逻辑全部通过。
- 全量 `pytest tests/unit -q`：**388 passed, 1 skipped**（skip 为无合法重分布动作的随机种子，非故障）。训练恢复、checkpoint、实验记录路径未改。

---

## 14. v8 全局固定电极与有效辐射优化

**全局固定电极**：单一来源 `GLOBAL_ELECTRODE_PAD_1MM`（中心轴 x=y=0、半径 1 mm、z=0/15 mm 两端面），所有候选共用、不随结构质心重算。

- pad hash `5a7000d397b4d36b`；轴心状态 `PROJECT_ASSUMPTION`，接触面积 `PROJECT_ASSUMPTION`，D8 包络 `PROJECT_ASSUMPTION`（**从不声明官方认可**）。

| 候选 | 100V | R Ω | I A | T_max K | band1 W | 电流失衡 | 能量失衡 | 接触胞 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1_series_box | OK | 34.852 | 2.869 | 1,557.2 | 209.82 | 4.9e-10 | 1.1e-10 | 158/158 |
| v6_best | OK | 31.531 | 3.171 | 1,674.5 | 240.92 | 3.2e-10 | 1.6e-10 | 158/158 |
| branch_stubs | OK | 33.018 | 3.029 | 1,641.1 | 228.06 | 7.8e-10 | 1.3e-10 | 158/158 |

- 固定电极下：S1 → v6-best band1 增益 **14.82%**；原有 14%–15% 提升**保持**。体积 296400 胞严格相等、单连通、温度 < 3273 K、电流与能量守恒均满足。

### SAC vs 同预算局部随机搜索（3 种子）

| 组 | 运行数 | 最佳增益%（各种子） | 有可信新发现的种子 | 超过 v6best 的种子 | 最大 band1 W |
|---|---:|---|---:|---:|---:|
| SAC | 3 | 14.48, 14.82, 9.52 | 3 | 0 | 240.92 |
| 局部随机搜索 | 3 | 0.00, 0.00, 0.00 | 0 | 0 | 209.82 |

- 冻结历史最佳 v6-best 在固定电极下 band1 = 240.92 W；“超过 v6best”需相对该值 >0.024% 数值地板，仅匹配/略低于它属于**重新发现**，不是进一步改善。

- “新发现”严格排除起点与所有已知结构（S1/v6-best/branch_stubs）：只有设计哈希不同、且 band1 超过该 run 起点 0.024% 数值地板的可行结构才计入；起点或已有结构扰动不算 RL 成果。

| run | 起点 W | 最佳 W | 最佳增益 | 可信新发现 |
|---|---:|---:|---:|---:|
| v8_local_fixed_s0 | 209.82 | 209.82 | 0.00% | 0 |
| v8_local_fixed_s1 | 209.82 | 209.82 | 0.00% | 0 |
| v8_local_fixed_s2 | 209.82 | 209.82 | 0.00% | 0 |
| v8_sac_fixed_s0 | 209.82 | 240.19 | 14.48% | 4 |
| v8_sac_fixed_s1 | 209.82 | 240.92 | 14.82% | 3 |
| v8_sac_fixed_s2 | 209.82 | 229.79 | 9.52% | 4 |

- 全局最佳：`v8_sac_fixed_s1` band1 240.92 W，相对起点 14.82%。

- v8 的发布快照已被 v9 交付覆盖（`runs/current/result.v8.json` 保留历史证据）；v8 独立复评结果见 §14 前述表格，本轮最优已在 §15 由 v9 取代。

---

## 15. v9 面向性能极限的多尺度拓扑优化

**问题**：v8 冻结策略只能重新发现 v6-best（240.92 W），能否突破、上限在哪？核心物理：band1 ≈ 0.76 × P_in，P_in = V²/R；v6-best 的 R=31.5 Ω 来自极细串联路径（~38 折叠），而 T_max 仅 1674 K，距 3273 K 上限有巨大裕量。降 R 是唯一突破方向。

### 15.1 物理极限（解析 + 真实求解）

- 两个真实点（S1: 34.85 Ω/1557 K；v6-best: 31.53 Ω/1674 K）拟合 T⁴ ≈ 6.56e10 × P_in。温度上限 3273 K 对应 P_in ≈ 1947 W → R ≈ 5.1 Ω → band1 上限 ≈ 1480 W（约 6×）；甜区 R ≈ 6–7 Ω → band1 ≈ 1000–1100 W。
- 把 R 焊死到 ~5e-5 Ω 会在 100 V 下瞬间超温到 10⁷ K 量级：**温度而非电阻是真正的性能上限**。
- 2-cell 宽导体 R≈31.5 Ω；4-cell 宽理论 R≈8 Ω——截面加粗是本轮的动作目标。
- 上述均在项目固定电极 + D8 假设下成立，**不是官方合规结论**。

### 15.2 多尺度拓扑动作

- 新增 `v9_actions.py`：`thicken / widen / open` 三种风格，q=2–4 多尺度。先填折叠内壁间隙（缩短串联路径），再从加厚区内部移除等量 cell 保等体积，保留电极/连通/包络硬约束，经 `validate_move` 守门；大块交换被拒时如实拒绝、不修复。
- 起点为冻结的 v6-best（注册为库候选 `v6best_start`），固定电极与 100 V、钨材料、296400 胞等体积全部沿用 v8，不作改动。

### SAC vs 同预算局部随机搜索（3 种子）

| 组 | 运行数 | 最佳增益%（各种子） | 可信新发现种子 | 超过 v6best 种子 | 最大 band1 W |
|---|---:|---|---:|---:|---:|
| SAC | 3 | 154.17, 187.85, 169.67 | 3 | 3 | 693.50 |
| 局部随机搜索 | 3 | 0.00, 0.00, 0.00 | 0 | 0 | 240.92 |

- 冻结起点 v6-best 在固定电极下 band1 = 240.92 W。“新发现”严格排除起点与所有已知结构，且需超过 0.024% 数值地板；只有**独立物理复评**超过起点的结构才算突破。

- 全局最佳：`v9_sac_fixed_s1` band1 693.50 W，相对 240.92 W 起点 187.85%，超过 v6best 的新结构 6 次。

### 15.3 最终发布结构（独立重解）

- 来源：`runs/official_rl_train/v9_sac_fixed_s2`（seed 2，900 步）。
- 独立 100 V 重解：band1 **649.70 W**，相对 240.92 W **169.67%**，T_max **2,987.0 K**，R 13.628 Ω，电流失衡 1.3e-10、能量失衡 1.2e-10。
- 发现判定：`None`；与历史 v6-best 不同。
- 与 v6-best 的体素差：{}

### 15.4 完整物理验证

- 完整耦合瞬态（ρe(T)/k(T)/cp(T) 全在线，dt=2ms 至 t=2s）：CAPPED_AT_T_LIMIT，控制峰值温度 3,273.5 K（瞬态历史峰值 3,273.5 K / 收敛稳态 3,134.9 K 取大），稳态收敛 False，全波段能量失衡 0.4802805108796023。瞬态峰值低于稳态仅说明尚未收敛，不代表实际峰值更低。
- 寿命风险（仅峰值温度筛查，非官方寿命判据）：MODERATE，距钨熔点余量 421 K，低于官方 3273 K 上限：False。
- **稳态 vs 瞬态口径（关键）**：可信稳态评价（n_rays=4、外迭代收敛、能量失衡 ~1e-11）给出 T_max 3134.9 K < 3273 K，判定物理可行；但保守瞬态（无电极导热汇 h_c=0，升温更快）在 0.32 s 触及上限并提前终止，因此 §15.3 的 693.50 W 是**稳态可行、瞬态热裕量耗尽**的边界结果。对照测试：v6-best（稳态 1674 K）在相同瞬态下正常收敛、峰值=稳态=1674 K，证明求解器行为一致，v9 触顶是真实热边界信号而非数值假象。
- 该结构已逼近当前物理约束下的瞬态温度极限；进一步降 R 提功率将以突破 3273 K 上限为代价。这支持 §15.1 的解析上限判断。
- 等体积：离散 296400 胞；离散体积 296.40 mm³ vs 解析 D5 294.52 mm³，差 0.64%（离散化残差）。
- **官方合规不声明**：D8 包络、1 mm 电极接触面积、电极导热均为 `PROJECT_ASSUMPTION`。

---

## 16. v10 最终工程定型：瞬态热安全筛选与最终推荐结构

**最终判定：`CONDITIONAL_PASS`** — 最终工程推荐结构为 `v9_sac_s2`（瞬态热安全合格，有效辐射功率最高者）。

### 16.1 候选筛选（真实 Band1 从高到低）

| 候选 | 稳态 T_max | 冷启动瞬态峰值 | band1 | 瞬态合格? |
|---|---:|---:|---:|:---:|
| v9_sac_s1 | 3134.9 K | 3331.7 K | 693.50 W | ❌ |
| v9_sac_s2 | 2987.0 K | 3142.8 K | 649.70 W | ✅ |
| v9_sac_s0 | 2883.6 K | 3066.2 K | 612.35 W | ✅ |
| v9_probe | 2714.6 K | 2824.8 K | 553.32 W | ✅ |
| v6best | 1674.5 K | 1656.3 K | 240.92 W | ✅ |

- 判定规则：冷启动瞬态峰值 + 40 K 安全裕量 < 3273.15 K 才合格。
- **v9_sac_s1（693.50 W）是历史最高稳态候选，但瞬态峰值 3331.7 K 超上限，不合格**，保留为历史最高稳态性能记录，不作为瞬态温度合格结构。
- **v9_sac_s2（649.70 W）是瞬态热安全合格且有效辐射功率最高者**，选为最终工程推荐。

### 16.2 最终推荐结构物理指标

- 稳态（0.2 mm 求解格）：band1 = **649.70 W**，R = 13.628 Ω，P_in = 733.8 W，T_max = 2987.0 K。
- 冷启动瞬态峰值温度 = **3142.8 K**（+40 K 裕量 → 3182.8 K < 3273.15 K），热安全合格。
- **0.1 mm 细网格电热耦合复核**（非仅电阻）：R = 14.349 Ω，P_in = 696.9 W，T_max = 3123.8 K，band1 = **623.14 W**，296400 胞，能量闭合（P_rad_all 696.9 W ≈ P_in）。
- 相对起点（v6-best 240.92 W）提升：稳态 +169.7%，细网格 +158.7%。

### 16.3 含内能积累项的瞬态能量守恒

- 瞬态能量守恒纳入内能积累项 dU/dt：P_in = P_rad_all + P_electrode + dU/dt（+残差）。
- 各候选含 dU/dt 的残差 ~2–4×10⁻³（0.2%–0.4%），证明升温阶段的能量收支完整闭合；早期 47% 的“失衡”是遗漏 dU/dt 造成的度量假象，非守恒破坏。

### 16.4 判定与限制

- 可用结论：v9_sac_s2 稳态 band1=649.70 W（细网格 623.14 W）、R=13.63 Ω、T_max=2987 K，冷启动瞬态峰值 3142.8 K 合格，可作最终工程推荐。
- 不可用结论：693.50 W（v9_sac_s1）仅为稳态记录，不能作瞬态合格结构；细网格 band1 略低于稳态（623 W vs 650 W），是网格收敛的真实反映。
- 官方合规不声明：D8 包络、电极接触面积、电极导热均为 PROJECT_ASSUMPTION。

## 17. 复现命令

```powershell
Set-Location '.'
$PY = 'E:\Apps\Python312\python.exe'
& $PY scripts\analyze_v6_radiation_mechanism.py      # 机理归因
& $PY scripts\probe_v6_block_actions.py              # 动作分辨率探针
& $PY scripts\build_v6_radiation_dataset.py --noise  # 数值噪声下限
& $PY scripts\build_v6_radiation_dataset.py --shard 0 --of 3 --per-family 2
& $PY scripts\build_v6_radiation_dataset.py --shard 1 --of 3 --per-family 2
& $PY scripts\build_v6_radiation_dataset.py --shard 2 --of 3 --per-family 2
& $PY scripts\build_v6_radiation_dataset.py --merge  # 数据集与族划分
& $PY scripts\build_v6_radiation_dataset.py --fit-direction
& $PY scripts\run_rl_experiments.py --config configs\train_v6_final.yaml --only v6_sac_rad_fb_s0
& $PY scripts\run_rl_experiments.py --config configs\train_v6_final.yaml --only v6_sac_rad_fb_s1
& $PY scripts\run_rl_experiments.py --config configs\train_v6_final.yaml --only v6_sac_rad_fb_s2
& $PY scripts\run_rl_experiments.py --config configs\train_v6_final.yaml --only v6_sac_rad_v5obj_s0,v6_sac_rad_v5obj_s1,v6_sac_rad_v5obj_s2
& $PY scripts\analyze_v6_best_structure.py           # 最佳结构真实复核
& $PY scripts\analyze_v6_experiments.py
& $PY scripts\verify_v7_geometry_normalization.py    # v7 原文/几何归一+轴心电极重解
& $PY scripts\verify_v7_electrode_boundary.py        # 最终电极边界审计（平移 vs 相对移动）
& $PY scripts\verify_v8_fixed_electrode.py            # v8 全局固定电极统一评价
& $PY scripts\verify_v6_high_fidelity.py             # v7 高精度复核
& $PY scripts\run_rl_experiments.py --config configs\train_v7_generalization.yaml
& $PY scripts\analyze_v7_generalization.py           # v7 泛化实验
& $PY scripts\run_rl_experiments.py --config configs\train_v8_optimization.yaml
& $PY scripts\analyze_v8_optimization.py            # v8 SAC vs 随机搜索对照
& $PY scripts\publish_v8.py                          # 发布最终固定电极最佳结构
& $PY scripts\build_v6_report.py
& $PY scripts\plan_output_cleanup.py                 # dry-run 清单（只读）
& $PY scripts\run_rl_experiments.py --config configs\train_v9_optimization.yaml
& $PY scripts\analyze_v9_optimization.py            # v9 SAC vs 随机搜索对照
& $PY scripts\publish_v9.py                          # 发布 v9 最佳结构
& $PY scripts\verify_v9_final.py                     # v9 完整物理验证
& $PY scripts\v10_transient_diagnose.py              # v10 瞬态触顶轨迹
& $PY scripts\v10_transient_overshoot.py             # v10 瞬态过冲（无截断）
& $PY scripts\v10_sensitivity.py                     # v10 网格/辐射精度敏感性
& $PY scripts\v10_hc_sensitivity.py                 # v10 电极导热敏感性
& $PY scripts\v10_final_engineering.py             # v10 最终工程定型筛选（稳态+瞬态+细网格）
& $PY scripts\publish_v10_final.py                  # 发布最终工程推荐结构 v9_sac_s2
& $PY -m pytest tests\unit -q                         # 全量单测（393 passed, 1 skipped）
```


---

# §17 v11 系统性研究升级（物理引导多尺度 RL 拓扑优化）

> 本节对应任务书第二~九部分的新增工作。最终判定不变：`CONDITIONAL PASS`，
> 最终推荐 `v9_sac_s2`。本节提供解析物理、工业结构族、多物理与算法对照的完整证据。

## 17.1 解析物理模型与尺度先验（第二部分）

`official3d/analytic.py` 实现等截面导体、等体积圆丝、集总热平衡、单螺旋、
螺旋包络容量、变截面导体。参考圆丝（D5×H15、100 V、钨，ρe 取工作温度）：

| T | d_star | L_star | R_star | Pin_star |
|---:|---:|---:|---:|---:|
| 2000 K | 0.40 mm | 2.38 m | 10.6 Ω | 943 W |
| 2500 K | 0.50 mm | 1.52 m | 5.43 Ω | 1840 W |
| 3000 K | 0.60 mm | 1.06 m | 3.15 Ω | 3179 W |

**螺旋容量筛选**：单层螺旋在 8 mm 包络内 `V_helix_max` 最大 250.1 mm³（d=1.16 mm 时）
< V0=294.5 mm³，且该丝径对应 R∝d⁻⁴ 极低 → 必然热失控。**单层螺旋结构族几何容量不足**。
多层螺旋/紧绕薄带要么体积不足、要么层间径向短路（见 §17.2）。

## 17.2 工业结构族生成与可行性（第六部分）

`official3d/industrial_structures.py` 实现 10 个结构族 + 多层螺旋，全部经
`match_cell_count` 投影到等体积、固定电极。冷态电学 screen（0.5 mm 求解格）结果：

| 结构族 | 体积 | 连通 | R_cold | 判定 |
|---|---:|---:|---:|---|
| 实心圆柱 | 296.4 | 1 | 4.1e-5 Ω | 热失控 2.46e8 W |
| 单螺旋 | 27.6 | 3 | — | 断连+体积不足 |
| 双螺旋 | 51.9 | 2 | — | 断连+体积不足 |
| 多层螺旋(5层) | 114.1 | 3 | — | 断连+体积不足 |
| 螺旋薄带(4圈) | 292.1 | 2 | 7.7e-5 Ω | 断连+短路 |
| 波浪形 | 13.0 | 1 | — | 体积不足 |
| 圆柱面蛇形 | 22.0 | 3 | — | 断连 |
| 开槽筒 | 207.0 | 3 | 5.6e-5 Ω | 断连+热失控 |
| 自由曲线 | 8.2 | 1 | — | 体积不足 |

完整数据见 `reports/industrial_baseline.json` 与 `reports/structure_comparison.csv`。
**结论**：传统工业螺旋/蛇形/开槽结构族在该约束组合下全部不可行；自由拓扑翅片阵列
是唯一可行解（回答问题 4/5）。

## 17.3 多物理扩展（第五部分）

`official3d/mechanics3d.py` 新增温度均匀性、热应力代理、蠕变风险、蒸发风险，
`materials.py` 扩展 E/ν/αT。对 v9_sac_s2 稳态场（0.2 mm）：
CV_T=0.427、热应力代理 3.18 GPa、蒸发率 2.6e-10 kg/s（均 NOT_VERIFIED/RELATIVE）。
完整数据见 `reports/final_multiphysics.json`。

## 17.4 算法对照（第八部分）

`official_rl/cmaes_baseline.py` + `baseline_comparison.py` 补齐 CMA-ES 与随机搜索对照：

| 方法 | 种子 | 结果 |
|---|---|---|
| SAC | 3 | +170.56%（3/3 突破）|
| local_search | 3 | 0%（全部停滞）|
| CMA-ES | 2 | 单步合法率 0% |
| random_search | 2 | 单步合法率 0% |

根因：v9 动作空间单步合法率≈0%（必短路/断连/无候选），SAC 靠 curriculum 多步轨迹
逐步增厚导线保持连通。数据见 `reports/algorithm_comparison_v11.json`。

## 17.5 可视化交付（第九部分）

- `runs/current/geometry_viewer.html`：交互式 3D（旋转/缩放/平移、剖切 X/Y/Z、电极显示、温度场着色、单位 mm）
- `runs/current/final_shape.png`：等轴测 + 完整标注
- `runs/current/geometry_details.png`：等轴测/三视图/半透明/剖面/电极面/轴向占位
- `runs/current/physics_details.png`：3D 温度场/轴向曲线/温度直方图/电流直方图/瞬态/摘要
- `runs/current/structure_comparison.png`：原始 vs 开槽筒 vs 自由拓扑 vs 差异图
- `runs/current/best_shape.stl`：闭合 STL（101 万三角形）

## 17.6 复现命令（v11 新增）

```
& $PY src\naura_topopt\official3d\analytic.py            # 解析物理先验
& $PY -c "from naura_topopt.official3d.industrial_baseline import run_baseline; ..."  # 工业基线
& $PY scripts\v11_multiphysics.py                        # 多物理扩展验证
& $PY scripts\v11_export_fields.py                       # 导出求解场
& $PY scripts\v11_physics_details.py                     # 物理场综合图
& $PY scripts\v11_geometry_details.py                    # 结构细节综合图
& $PY scripts\v11_structure_comparison.py                # 结构对比图
& $PY scripts\v11_final_shape.py                         # 最终等轴测图
& $PY -m pytest tests\unit -q                            # 全量单测
```
