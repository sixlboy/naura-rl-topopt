# 编辑体素尺度的 SAC 配对对照

状态 `COMPLETE`，完成 3 / 3 对。

设计与计数格固定 0.1 mm。两组共用 0.2 mm 求解格和 8×8 mm 方形包络。每步允许搬移的材料体积上限相同。Band1 与温度来自 100 V 稳态筛选，冷启动待验证。

形貌列链接到按相同规则选出的结构。末轮保留结构的改动格数分别在设计格及求解格上与起点异或计数。未复评的掩码无对应的稳态功率。

| 运行 | 编辑体素 mm | 状态 | 接受动作数 | 合法率 | 选中结构改动格数 | 末轮改动格数（设计格 / 求解格） | 选中结构电极间最短格步数 | Band1 W | 稳态峰值 K | 形貌及选择依据 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| voxel_edit_01_s0 | 0.1 | COMPLETE | 65 | 0.3611 | 0 | 2508 / 4 | 30619 | 240.9 | 1674 | [final_shape.png](./runs/official_rl_train/voxel_edit_01_s0/final_shape.png) · `BEST_100V_STEADY_SCREEN` |
| voxel_edit_02_s0 | 0.2 | COMPLETE | 10 | 0.0556 | 192 | 192 / 24 | 26333 | 271.3 | 1782 | [final_shape.png](./runs/official_rl_train/voxel_edit_02_s0/final_shape.png) · `BEST_100V_STEADY_SCREEN` |
| voxel_edit_01_s1 | 0.1 | COMPLETE | 69 | 0.3833 | 0 | 2638 / 8 | 30619 | 240.9 | 1674 | [final_shape.png](./runs/official_rl_train/voxel_edit_01_s1/final_shape.png) · `BEST_100V_STEADY_SCREEN` |
| voxel_edit_02_s1 | 0.2 | COMPLETE | 20 | 0.1111 | 752 | 752 / 94 | 14970 | 440.4 | 2360 | [final_shape.png](./runs/official_rl_train/voxel_edit_02_s1/final_shape.png) · `BEST_100V_STEADY_SCREEN` |
| voxel_edit_01_s2 | 0.1 | COMPLETE | 62 | 0.3444 | 0 | 2112 / 10 | 30619 | 240.9 | 1674 | [final_shape.png](./runs/official_rl_train/voxel_edit_01_s2/final_shape.png) · `BEST_100V_STEADY_SCREEN` |
| voxel_edit_02_s2 | 0.2 | COMPLETE | 15 | 0.0833 | 384 | 384 / 48 | 21513 | 316.5 | 1940 | [final_shape.png](./runs/official_rl_train/voxel_edit_02_s2/final_shape.png) · `BEST_100V_STEADY_SCREEN` |

| 种子 | 两组选中结构异或格数 | 选中结构 IoU | 两组末轮保留结构异或格数 | ΔBand1（0.1 − 0.2 mm），W |
|---:|---:|---:|---:|---:|
| 0 | 192 | 0.999352 | 2700 | -30.41 |
| 1 | 752 | 0.997466 | 3382 | -199.5 |
| 2 | 384 | 0.998705 | 2496 | -75.56 |
