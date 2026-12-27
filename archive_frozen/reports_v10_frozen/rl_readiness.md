# SAC 训练准备检查（第三阶段）

- 日期：2026-11-20
- 状态：**ENV PENDING**（torch/SB3 未安装）；readiness 脚本增强 **DONE**；无 torch 降级路径 **实测 DONE**
- 标记：所有数据 `DEMO / NOT OFFICIAL`；**本阶段未下载 wheel、未启动正式训练**

## 1. 环境实测（本轮真实探测）

| 项 | 实测值 | 探测方式 |
|---|---|---|
| Python | `3.12.10`（`E:\Apps\Python312\python.exe`） | `python --version` |
| GPU | NVIDIA GeForce RTX 5070 Ti，16303 MiB | `nvidia-smi --query-gpu=...` |
| 驱动 | `591.86` | 同上 |
| torch | **未安装**（`find_spec('torch') = None`） | Python `importlib.util` |
| stable-baselines3 | **未安装**（`find_spec('stable_baselines3') = None`） | 同上 |

RTX 5070 Ti 为 Blackwell `sm_120`，正式训练需 CUDA ≥12.8 的 `cu128` wheel。
`docs/RL_SETUP.md` 已更新驱动版本、单次限时安装、离线 wheel + 哈希校验方案。
**慢速网络下只允许一次 `--timeout 60 --retries 2` 尝试，失败即转离线方案，不循环重试。**

## 2. readiness 脚本增强（`scripts/verify_rl_readiness.py`）

对应用户要求的五项检查：

| 要求 | 检查项 | 实现与判据 |
|---|---|---|
| CUDA 是否可用 | `cuda_detect` | 原实现无论结果都报 `PASS`；现改为可用=`PASS`、不可用=`PARTIAL`，并记录 GPU 名/显存/compute capability |
| SAC 策略网络 GPU 计算 | `sac_model_create` / `actor_critic_forward` | 校验 actor 参数实际 device 与请求 device 一致，不一致=`FAIL` |
| Gymnasium 接口 | `gym_checker` | SB3 `check_env(env, warn=True)` |
| checkpoint 保存/恢复 | `checkpoint_save_load` | 保存 `readiness_model.zip` 后 `SAC.load` 成功 |
| 日志与损失曲线 | `tensorboard_csv` | 用真实回调采集 `train/actor_loss`、`train/critic_loss` → `loss_log.csv` + `loss_curves.png`，并统计 TensorBoard events |

脚本不联网、不下载、不训练；`--steps` 默认 64，仅接口冒烟。

## 3. 本轮实际执行结果（无 torch）

```powershell
python scripts\verify_rl_readiness.py --output runs\rl_readiness --device auto
```

实测输出：`[BLOCKED] torch_import: ModuleNotFoundError: No module named 'torch'`，退出码 3；
报告 `runs/rl_readiness/rl_readiness_report.json` 含
`torch_ok=false, n_pass=0, n_blocked=1, compute_capability=N/A, loss_log_rows=0`。
**没有把缺失依赖伪装成通过。**

低成本单元测试：`tests/unit/test_rl_readiness.py` → **5 PASS + 1 SKIP**（缺 SB3，`check_env` 自动跳过）。
新增 `test_readiness_report_schema_includes_gpu_and_loss_fields` 验证报告字段完整。

## 4. 用户安装后手动执行（本阶段不代执行）

```powershell
# A. GPU 版（推荐，单次限时；失败转离线 wheelhouse）
python -m pip install --timeout 60 --retries 2 torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install --timeout 60 --retries 2 stable-baselines3 tensorboard

# B. 链路验证（非训练，用户手动）
python scripts\verify_rl_readiness.py --output runs\rl_readiness --device auto
python -m pytest tests/unit/test_rl_readiness.py -q

# C. 正式训练（用户手动，Codex 不启动）
python -m naura_topopt train-rl --config configs\sac_real_train.yaml --timesteps 20000 --seed 0 --device cuda
```

若 `cuda_detect=PARTIAL`，先按 `docs/RL_SETUP.md` 排查驱动/wheel，不要直接启动正式训练。

## 5. 结论

环境层面唯一阻塞仍是 **torch/SB3 未安装**，由用户按文档手动安装。
本阶段已把 readiness 从"只报告是否导入成功"升级为可验证 CUDA、GPU 策略计算、
Gymnasium、checkpoint、日志与损失曲线的完整手动测试，并在无 torch 环境下实测其诚实降级行为。
**未启动任何正式训练；所有训练相关数值均不存在，未伪造。**
