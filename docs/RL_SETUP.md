# PyTorch / SAC 训练环境安装（Windows + Python 3.12 + RTX 5070 Ti）

> 状态：**ENV PENDING（torch/SB3 未安装）**。第三阶段仅做环境实测与可手动执行的
> readiness 链路增强；**未下载任何 wheel、未启动训练**。正式训练必须由用户在 PowerShell 手动执行。
> 本项目 core 模块不强制导入 torch；无 torch 时 Python-only DEMO、SIMP+MMA、验证套件仍可运行。

## 关键事实（本机实测）

| 项 | 值 |
|---|---|
| PowerShell 的 `python` | 系统 Python 3.12.10（`E:\Apps\Python312\python.exe`） |
| GPU | NVIDIA RTX 5070 Ti 16 GB |
| 驱动 | NVIDIA 591.86（`nvidia-smi` 2026-11-20 实测；向后兼容 CUDA 12.x runtime） |
| GPU 架构 | Blackwell `sm_120`（需 CUDA ≥12.8 的 PyTorch wheel） |
| torch / SB3 | **未安装**（`importlib.util.find_spec` 实测均为 `None`） |

> 环境判定：`CUDA 可用` 与 `GPU 版训练就绪` 是两件事。readiness 脚本在
> `torch.cuda.is_available()=False` 时报告 `PARTIAL`，不会伪装成 GPU PASS。

## 方案 A —— CUDA GPU 版（推荐，用于正式训练）

RTX 5070 Ti 是 Blackwell 架构，必须使用带 CUDA 12.8+ 的 PyTorch wheel。
在 **PowerShell** 中手动执行：

```powershell
cd .
# 1) 安装 CUDA 12.8 版 PyTorch（约 2-3 GB，需稳定网络）
#    限时、限重试：失败即停止，禁止无限重试（见下节）
python -m pip install --timeout 60 --retries 2 torch torchvision --index-url https://download.pytorch.org/whl/cu128
# 2) 安装 SB3 与日志
python -m pip install --timeout 60 --retries 2 stable-baselines3 tensorboard
# 3) 验证 CUDA 是否正确识别 GPU
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

预期输出：`... True NVIDIA GeForce RTX 5070 Ti`。若为 `False`，见下方「故障排查」。

## 下载策略：不得无限重试

本工程在慢速代理下曾出现 wheel 下载 SSL 超时。**只允许一次带明确超时的安装尝试**：

```powershell
# 单次尝试，60s socket 超时、最多 2 次重试；失败后停止，不循环、不后台挂着
python -m pip install --timeout 60 --retries 2 torch torchvision --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { Write-Host "INSTALL FAILED — switch to OFFLINE wheelhouse (do NOT retry in a loop)" }
```

失败后直接转「离线 / 受限网络方案」，不要在会话里反复 `pip install` 消耗时间或留下半损坏缓存。
遇到代理错误请由用户检查组织网络策略；本工程不绕过、不修改任何网络/许可证配置。

## 方案 B —— CPU 版（仅接口验证，不用于正式训练）

网络受限时先装 CPU 版跑通链路：

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install stable-baselines3 tensorboard
python scripts/verify_rl_readiness.py --output runs\rl_readiness --device cpu
```

CPU 版**不能**用于大规模 SAC 训练，仅验证接口正确性。

## 离线 / 受限网络方案

不得绕过组织网络策略。若无法联网：

```powershell
# 在可联网的同构机器（Win64 + Py3.12 + 同 CUDA）上下载 wheel
python -m pip download --timeout 60 --retries 2 torch torchvision -d E:\wheelhouse --index-url https://download.pytorch.org/whl/cu128
python -m pip download --timeout 60 --retries 2 stable-baselines3 tensorboard -d E:\wheelhouse
# 记录哈希，拷贝到本机后核对（防止传输损坏 / 来源不一致）
python -m pip hash E:\wheelhouse\torch-*.whl
# 将 wheelhouse 目录整体拷贝到本机后离线安装
python -m pip install --no-index --find-links E:\wheelhouse torch torchvision stable-baselines3 tensorboard
```

## 链路验证（低成本，非训练）

```powershell
python scripts/verify_rl_readiness.py --output runs\rl_readiness --device auto
python -m pytest tests/unit/test_rl_readiness.py -q
```

脚本验证（**安装后用户手动运行，非训练、不联网**），检查项与本阶段要求一一对应：

| 要求 | 检查项 | 判据 |
|---|---|---|
| CUDA 是否可用 | `cuda_detect` | 可用=`PASS`；不可用=`PARTIAL`（CPU 回退不算 GPU 就绪）；报告含 GPU 名、显存、compute capability |
| SAC 策略网络 GPU 计算 | `sac_model_create` + `actor_critic_forward` | 请求 `cuda` 时 actor 参数必须实际位于 CUDA，否则 `FAIL` |
| Gymnasium 接口 | `gym_checker` | SB3 `check_env` 通过 |
| checkpoint 保存/恢复 | `checkpoint_save_load` | 保存后 `SAC.load` 成功 |
| 日志与损失曲线 | `tensorboard_csv` | real logger 的 actor/critic loss 写入 `loss_log.csv`，并生成 `loss_curves.png`；TensorBoard events 存在 |

报告落在 `runs/rl_readiness/rl_readiness_report.json`。无 torch 时脚本立即 `BLOCKED` 退出（退出码 3）
并写出结构化报告，**不会伪称检查通过**。

## 正式训练（用户手动）

```powershell
python -m naura_topopt train-rl --config configs\sac_real_train.yaml --timesteps 20000 --device cuda
# 恢复
python -m naura_topopt train-rl --config configs\sac_real_train.yaml --resume runs\rl_<时间戳>\checkpoints\model_2000.zip --timesteps 20000 --device cuda
```

第四阶段起 `train-rl` 默认使用 `rl/solid_env.py`（`cfg.rl.use_solid_env=true`）：
奖励来自二值实体真实 PDE 重解，机械未求解记 `UNKNOWN` 而非 PASS。`train_log.csv`
逐行记录 episode、timesteps、reward、binary_rmse_K、best_feasible_objective_K、
actor/critic loss、entropy coefficient、learning rate、replay buffer 大小、
GPU 显存、CPU 占用、PDE 调用数、训练速度、ETA、checkpoint 路径。
训练完成后用 checkpoint 重新运行 `benchmark` 与 `hybrid --solid --resume <checkpoint>`
才会把 SAC 行从 UNTRAINED 改为 EVALUATED。

## 故障排查

- `cuda.is_available()=False`：确认 NVIDIA 驱动 ≥ 555（CUDA 12.8 要求），且装的
  是 `cu128` wheel 而非 CPU wheel；用 `python -c "import torch; print(torch.version.cuda)"` 检查。
- `pip` 下载极慢：优先用官方 PyTorch 索引；不要反复中断重试导致缓存损坏；
  必要时按「离线方案」在别的机器下载后拷贝。
- DLL 加载失败：安装 [Microsoft VC++ Redistributable 2015-2022 x64](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)。
- SB3 `check_env` 警告：本项目 `TopOptEnv` 已通过状态/动作空间形状自检；若仍有
  警告，检查 observation 是否全部落在 `[-5,5]`（见 `_observe` 的 clip）。
