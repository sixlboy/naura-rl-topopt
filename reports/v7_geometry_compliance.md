# v7 几何约束归一复审

## 结论先行

- 官方**没有明确禁止**把材料重新分布到初始 D5 圆柱外；这一点的状态是 `UNSPECIFIED`，不是 `CONFIRMED`。原文只写“初始圆柱坯料建议参数”，动作示例还包含“增材”。
- 最终设计域也 `UNSPECIFIED`。把初始材料域、可设计空间域、电极固定区域分开后，项目 D8 类包络只能标 `PROJECT_ASSUMPTION`。
- 若强行令 `D_final = D_initial` 且体积严格相等，则非平凡拓扑改变在数学上无解；这是 `DERIVED` 约束结论，不是官方明文。
- 电极正文只 `CONFIRMED` “相对空间位置保持不变”；端面轴心来自图示解释，接触面积/热阻 `UNSPECIFIED`，项目采用的小圆 pad 是 `PROJECT_ASSUMPTION`。

## 官方原文逐项判定

| 条目 | 状态 | 原文 / 依据 | 解释 |
|---|---|---|---|
| initial_billet | `CONFIRMED` | 给定一个初始的圆柱形钨金属坯料；初始圆柱坯料建议参数：直径 5 mm，高度 15 mm。（official_transcription.md §四.1 / §四.2(2)，part_003、part_007） | D5×H15 是官方写出的初始/建议坯料；'建议参数'不是把 D5 定为最终设计域。 |
| grid_resolution | `CONFIRMED` | 固定体系/网格分辨率为 0.1mm。（official_transcription.md §四.2(2)，part_007） | 0.1 mm 是固定的设计/离散分辨率；求解网格可以是其整数粗化。 |
| final_design_domain | `UNSPECIFIED` | 几何模型应支持参数化驱动变形或基于体系/网格的直接变形；参赛团队需要自主选择体系/网格形状。（official_transcription.md §四.2(2)，part_007） | 官方没有写'最终结构必须留在初始圆柱内'，也没有给最终空间边界；把二者等同是额外解释。 |
| outer_envelope | `UNSPECIFIED` | 全文未出现外扩边界、D8、最大包络尺寸等表述。（official_transcription.md §四.2(2)–§四.2(4)，part_007–part_008） | 没有明确边界不等于明确禁止外扩；也不能从沉默推出某个具体包络是官方许可。 |
| additive_redistribution | `UNSPECIFIED` | 动作空间：定义一组能够改变部件局部或整体形状的操作，例如：在指定区域进行材料'增材'或'减材'、生成内部流道或空腔、创建肋片或针状结构、调整局部厚度或进行扭转、螺旋等。（official_transcription.md §四.2(3)，part_007） | 原文明确把'增材'列为开放示例，因此项目外扩方案不与文字直接冲突；但外扩到多大仍未核准。 |
| electrode_relative_position | `CONFIRMED` | 电极（与外部电路的连接点）的相对空间位置保持不变。（official_transcription.md §四.2(4) 约束 d，part_008） | CONFIRMED 的对象只有'相对空间位置不变'；电极面积、形状、热阻、是否覆盖完整端面均未给。 |
| electrode_axis_and_area | `UNSPECIFIED` | 图 2/图 4 在圆柱两端画出电极 A/B 连接块；正文未给接触面积或覆盖比例。（official_transcription.md §四.2 图 2/图 4，part_006、part_009） | 图示支持'端面轴心附近连接点'这一解释；'完整端面覆盖'和接触热边界都是项目假设。 |
| equal_volume | `CONFIRMED` | 优化后部件所用材料体积应与原材料体积严格相等。（official_transcription.md §四.2(4) 约束 a，part_008） | 严格相等是官方约束；工程上必须同时报告解析体积与 0.1 mm 离散格体积，二者不可混用。 |
| manufacturing_constraints | `UNSPECIFIED` | 结构保持整体性，避免生成无法制造的孤立碎片；输出 STEP 与 STL。（official_transcription.md §四.2(4) 约束 c / §四.2(5)，part_008–part_009） | 除单连通、可导出 CAD/STL 外，未给最小特征、壁厚、最大外接尺寸等制造限值。 |
| confined_impossibility | `DERIVED` | 数学推导：D_final=D_initial 且 V_final=V_initial、材料不可压缩时，体素集合必须等于初始集合（允许测度为零的边界差），因此没有非平凡拓扑自由度。（DERIVED from §四.2(2) + §四.2(4)a；不是官方原文） | 因此'留在初始圆柱内 + 等体积 + 非平凡拓扑优化'三者不能同时成立；外扩或换设计域不是由 D5 包络直接推翻，而是让约束组有解的必要建模选择。 |

## 统一几何域

- 初始材料域：`solid_cylinder`，D=5 mm，H=15 mm，`CONFIRMED`（建议初始坯料）。
- 可设计空间域：`box_corner_anchored_at_electrode_axis`，8×8×15 mm，`PROJECT_ASSUMPTION`。
- 电极固定区域：`axis_centered_end_pads`，轴心位置按图示解释，接触半径 1 mm 为 `PROJECT_ASSUMPTION`。

## 轴心电极后的真实 100 V 重解

| 结构 | 状态 | R Ω | P_in W | T_max K | band1 W | 电极质心 xy mm | D5 外 % |
|---|---|---:|---:|---:|---:|---|---:|
| initial_axis | OVER_TEMPERATURE | 5.119e-05 | 195360261.13 | 22745059.7 | N/A (OVER_TEMPERATURE) | (0.000,0.000) | 0.0 |
| s1_axis | OK | 35.59 | 281.00 | 1654.6 | 204.18 | (-0.000,0.000) | 89.6 |
| v6_best_axis | OK | 32.32 | 309.39 | 1775.3 | 233.53 | (-0.000,0.000) | 89.7 |

- `v6_best_axis` 相对 `s1_axis` 的 band1 增益：**14.37%**。旧 v6 体素掩码逐位未变，只把电极坐标系重锚到轴心；数值是重新求解得到，不是复制旧结果。
- `initial_axis` 在官方 100 V 下端电压/材料物性不自洽，`OVER_TEMPERATURE`，其巨大 band1 只是数值诊断，不作为官方基线。

## 最终回答

1. 官方是否明确禁止外扩：**否，状态为 UNSPECIFIED**。不能由沉默推导禁止。
2. 最终可设计空间：官方未定义；必须与初始材料域分离，项目包络只能作为 `PROJECT_ASSUMPTION`，否则等体积下无非平凡解。
3. D8 方案未核准条件：最终包络、电极接触面积/热阻、电极导热、完整端面覆盖、100 V 电路口径、寿命定义。
4. 修正电极位置后：轴心重锚后的真实 100 V 重解仍给出约 14.37% 相对增益；成立范围限于项目包络与接触假设。
5. 冻结 SAC 策略：不需要因本次几何解释修正而重新训练；但跨结构族泛化仍只能报告部分泛化。
