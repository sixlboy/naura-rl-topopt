# S1 附近真实物理响应面

数据源：`reports/s1_response_surface.json`；真实 100 V 稀疏辐射耦合，sparse view factors n_rays=4 far_field_cells=4。

所有几何均为 0.1 mm 设计格上严格 296400 整数格，并经过连通/电极斑块/粗化拓扑守护；未通过者不进入 PDE 排名。

| 候选 | 格数 | 连通 | 斑块 | D8 外格 | 粗化守护 | R (Ω) | P (W) | T_max (K) | 裕量 (K) | band1 (W) | 遮挡 | 物理标记 | 结果 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| s1_base | 296400 | 1 | {'bottom': 1, 'top': 1} | 74556 | NONE | 35.57803053217854 | 281.07233173501584 | 1654.709548070526 | 1618.4404519294742 | 204.2299222217036 | 0.17352878082479603 | — | OK |
| pitch_0p6 | 296400 | 1 | {'bottom': 1, 'top': 1} | 58712 | NONE | 0.02039254503632107 | 490375.2808826404 | None | — | 25294148960.078392 | 0.060313979692143464 | R_BELOW_1_OHM_LIKELY_PARALLEL_SHORT,RADIATED_ABOVE_ELECTRICAL_INPUT | OVER_TEMPERATURE |
| pitch_0p8 | 296400 | 1 | {'bottom': 1, 'top': 1} | 36540 | NONE | 0.009534008148656407 | 1048876.8043944724 | None | — | 4060089024750.403 | 0.03358497781270272 | R_BELOW_1_OHM_LIKELY_PARALLEL_SHORT,RADIATED_ABOVE_ELECTRICAL_INPUT | OVER_TEMPERATURE |
| wire_0p3_pitch_0p6 | 296400 | 1 | {'bottom': 1, 'top': 1} | 81102 | NONE | 9.595793399981625 | 1042.1233122476388 | 3977.513030267828 | -704.363030267828 | 920.1045589751905 | 0.164974929775592 | ABOVE_TEMPERATURE_LIMIT | OK |
| wire_0p3_pitch_0p8 | 296400 | 1 | {'bottom': 1, 'top': 1} | 48370 | NONE | 0.011536115783606415 | 866842.894765451 | None | — | 1561637949723.1782 | 0.054944956750279744 | R_BELOW_1_OHM_LIKELY_PARALLEL_SHORT,RADIATED_ABOVE_ELECTRICAL_INPUT | OVER_TEMPERATURE |
| wire_0p6_pitch_0p8 | 296400 | 194 | {'bottom': 12, 'top': 12} | 11607 | TOPOLOGY_CHANGED | — | — | — | — | — | — | — | GEOMETRY_NOT_RANKABLE |
| local_thick_mid | 296400 | 3 | {'bottom': 2, 'top': 2} | 237254 | TOPOLOGY_CHANGED | — | — | — | — | — | — | — | GEOMETRY_NOT_RANKABLE |
| local_thick_top | 296400 | 3 | {'bottom': 2, 'top': 2} | 236668 | TOPOLOGY_CHANGED | — | — | — | — | — | — | — | GEOMETRY_NOT_RANKABLE |
| branch_stubs | 296400 | 1 | {'bottom': 1, 'top': 1} | 234272 | NONE | 33.785142142912086 | 295.9880991197497 | 1735.952541050395 | 1537.197458949605 | 221.48729152825877 | 0.1698124960322524 | — | OK |

共 9 个候选，3 个完成真实 100 V 耦合求解，耗时 102.6 s。

## 解释边界

- D8 盒包络与端点接触斑块仍是未验证假设；本表**不是**官方可行排名。
- band1 净出射为稀疏视因子近似，其正式奖励资格另见 `reports/band1_radiation_validation.md`；在验证前只能作研究性代理。
- 电极导热 `NOT_MODELED`，能量账为 `INCOMPLETE_RADIATION_ONLY`。
- 蛇形只用于生成扰动；响应面物理量对任何可验证拓扑开放。
