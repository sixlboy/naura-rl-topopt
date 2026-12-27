# 带寿命风险项的编辑体素 SAC 对照

状态 `COMPLETE`，完成 3 / 3 对。

设计与计数格固定 0.1 mm。两组共用 0.2 mm 求解格和 8×8 mm 方形包络。每步允许搬移的材料体积上限相同。Band1 与温度来自 100 V 稳态筛选，冷启动待验证。

形貌列链接到按相同规则选出的结构。末轮保留结构的改动格数分别在设计格及求解格上与起点异或计数。未复评的掩码无对应的稳态功率。

| 运行 | 编辑体素 mm | 状态 | 接受动作数 | 合法率 | 选中结构改动格数 | 末轮改动格数（设计格 / 求解格） | 选中结构电极间最短格步数 | Band1 W | 稳态峰值 K | 形貌及选择依据 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| voxel_lifetime_01_s0 | 0.1 | COMPLETE | 65 | 0.3611 | 0 | 2508 / 4 | 30619 | 240.9 | 1674 | [final_shape.png](./runs/official_rl_train/voxel_lifetime_01_s0/final_shape.png) · `BEST_100V_LIFETIME_RISK_SCREEN` |
| voxel_lifetime_02_s0 | 0.2 | COMPLETE | 10 | 0.0556 | 192 | 192 / 24 | 26333 | 271.3 | 1782 | [final_shape.png](./runs/official_rl_train/voxel_lifetime_02_s0/final_shape.png) · `BEST_100V_LIFETIME_RISK_SCREEN` |
| voxel_lifetime_01_s1 | 0.1 | COMPLETE | 69 | 0.3833 | 0 | 2638 / 8 | 30619 | 240.9 | 1674 | [final_shape.png](./runs/official_rl_train/voxel_lifetime_01_s1/final_shape.png) · `BEST_100V_LIFETIME_RISK_SCREEN` |
| voxel_lifetime_02_s1 | 0.2 | COMPLETE | 18 | 0.1 | 272 | 688 / 86 | 21291 | 319.6 | 1960 | [final_shape.png](./runs/official_rl_train/voxel_lifetime_02_s1/final_shape.png) · `BEST_100V_LIFETIME_RISK_SCREEN` |
| voxel_lifetime_01_s2 | 0.1 | COMPLETE | 62 | 0.3444 | 0 | 2112 / 10 | 30619 | 240.9 | 1674 | [final_shape.png](./runs/official_rl_train/voxel_lifetime_01_s2/final_shape.png) · `BEST_100V_LIFETIME_RISK_SCREEN` |
| voxel_lifetime_02_s2 | 0.2 | COMPLETE | 14 | 0.0778 | 240 | 256 / 32 | 23733 | 297.5 | 1872 | [final_shape.png](./runs/official_rl_train/voxel_lifetime_02_s2/final_shape.png) · `BEST_100V_LIFETIME_RISK_SCREEN` |

| 种子 | 两组选中结构异或格数 | 选中结构 IoU | 两组末轮保留结构异或格数 | ΔBand1（0.1 − 0.2 mm），W |
|---:|---:|---:|---:|---:|
| 0 | 192 | 0.999352 | 2700 | -30.41 |
| 1 | 272 | 0.999083 | 3318 | -78.69 |
| 2 | 240 | 0.999191 | 2368 | -56.58 |

## 寿命风险筛查

本次采用工程风险预算 0.50，以候选自身已收敛的 100 V 稳态温度场计算局部退蚀风险。赛题寿命与相对初始圆柱的寿命比仍待验证。

| 运行 | 寿命风险标签数（复评 / 去重几何 / 学习步） | 风险筛查通过复评数 | 入选风险值 | 已测最高 Band1 W | 最高 Band1 候选风险值 |
|---|---:|---:|---:|---:|---:|
| voxel_lifetime_01_s0 | 7 / 7 / 10 | 7 | 4.798e-05 | 240.9 | 4.798e-05 |
| voxel_lifetime_02_s0 | 7 / 7 / 57 | 7 | 0.001933 | 271.3 | 0.001933 |
| voxel_lifetime_01_s1 | 7 / 7 / 16 | 7 | 4.798e-05 | 240.9 | 4.798e-05 |
| voxel_lifetime_02_s1 | 7 / 6 / 67 | 3 | 0.232 | 423.7 | 0.8695 |
| voxel_lifetime_01_s2 | 7 / 7 / 12 | 7 | 4.798e-05 | 240.9 | 4.798e-05 |
| voxel_lifetime_02_s2 | 7 / 7 / 64 | 7 | 0.02867 | 297.5 | 0.02867 |
