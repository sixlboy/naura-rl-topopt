# v6 文件清理清单（dry-run）

扫描 `.`，共 8286 个文件，6.85 GB。

| 分类 | 文件数 | 占用 |
|---|---:|---:|
| KEEP | 1110 | 0.61 GB |
| SUGGEST | 1350 | 0.57 GB |
| DELETE | 5826 | 5.67 GB |

## 删除规则

- `history_masks/*.npy`：动画帧，曲线在 `telemetry.jsonl`、最终几何在 `final_shape.png`，均可重建。
- `*.mp4` / `*.gif`：由上述帧派生的动画。
- 每个 checkpoint 目录只保留最后两个 `.pt`，以及与之对应的 `*_design.npy`；训练仍可从最近 checkpoint 恢复。
- `.pytest_*` / `__pycache__` / `*.pyc`：构建缓存与旧测试临时目录。
- 任何被 `src/`、`scripts/`、`configs/`、`reports/`、`docs/` 文本引用到的文件都不会被删除（`referenced=true` 直接跳过）。

## 占用最大的 20 个待删文件

| 文件 | 大小 | 原因 |
|---|---:|---|
| `runs/official_rl_train/sac_physics_v2_s0_2000/checkpoints/step_01250.pt` | 11.1 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_v2_s1_2000/checkpoints/step_01250.pt` | 11.1 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_v2_s2_2000/checkpoints/step_01250.pt` | 11.1 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_s0_2000/checkpoints/step_01250.pt` | 11.1 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_s1_2000/checkpoints/step_01250.pt` | 11.1 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_s2_2000/checkpoints/step_01250.pt` | 11.0 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_v2_s0_2000/checkpoints/step_01000.pt` | 10.9 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_v2_s1_2000/checkpoints/step_01000.pt` | 10.9 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_v2_s2_2000/checkpoints/step_01000.pt` | 10.9 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_s0_2000/checkpoints/step_01000.pt` | 10.9 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_s1_2000/checkpoints/step_01000.pt` | 10.9 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_s2_2000/checkpoints/step_01000.pt` | 10.9 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_v2_s0_2000/checkpoints/step_00750.pt` | 10.8 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_v2_s1_2000/checkpoints/step_00750.pt` | 10.8 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_v2_s2_2000/checkpoints/step_00750.pt` | 10.8 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_s0_2000/checkpoints/step_00750.pt` | 10.8 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_s1_2000/checkpoints/step_00750.pt` | 10.8 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_s2_2000/checkpoints/step_00750.pt` | 10.8 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_v2_s0_2000/checkpoints/step_00500.pt` | 10.7 MB | checkpoint older than the last two; the newest two keep the run resumable |
| `runs/official_rl_train/sac_physics_v2_s2_2000/checkpoints/step_00500.pt` | 10.7 MB | checkpoint older than the last two; the newest two keep the run resumable |
