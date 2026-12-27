# 环境诊断报告（2026-11-20，真实探测）

## 主机
- OS: Windows 11 Pro 64-bit (build 26200)
- CPU: Intel Core Ultra 7 270K Plus，24 核 / 24 线程
- RAM: 63.37 GB

## Python
- 系统解释器（PowerShell `python`）: `E:\Apps\Python312\python.exe`，版本 3.12.10，pip 25.0.1
- WorkBuddy 内置解释器: 3.13.14（**不要**用它运行本项目）
- 兼容策略: pyproject 要求 >=3.10；本机 PowerShell 使用系统 3.12

## GPU
- NVIDIA GeForce RTX 5070 Ti，16 GB 显存
- 驱动 591.86，CUDA 13.1
- PyTorch: 未安装（正式训练由用户手动安装对应 CUDA wheel）

## COMSOL
- 安装: 6.0，路径 `E:\Apps\comsol\COMSOL60\Multiphysics`
- comsol.exe: `...\bin\win64\comsol.exe`
- 内置 JRE: `...\java\win64\jre\bin\java.exe`
- license 目录: 存在 `license.dat` / `license.paid`
- **警告**: 检测到 `_SolidSQUAD_` 非标准补丁目录；许可证合法性**未验证**。
  Codex 不评判、不协助任何非授权使用；用户须自行确认拥有合法授权。
- MPh Python 包: 未安装 → `evaluate()` 接口暂不可通（状态 BLOCKED / UNVERIFIED）

## 结论
- Python-only DEMO: 可运行（依赖安装完成后）
- RL 正式训练: 需用户手动安装 torch/SB3 并亲自启动
- COMSOL 高保真: 安装存在但接口未通（缺 MPh）+ 许可证待确认 → BLOCKED/UNVERIFIED

机器可读版本由 `python -m naura_topopt doctor` 生成到 `runs/doctor_*/diagnostics.json`。
