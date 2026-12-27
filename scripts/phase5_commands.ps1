# NAURA-RL-TopOpt 第五阶段：完整可复制 PowerShell 命令（DEMO / NOT OFFICIAL）
# 用法：cd . ; .\scripts\phase5_commands.ps1
# 仅运行低成本审计/搜索/验证；正式训练与 COMSOL 段以 [USER ONLY] 标注，默认不执行。

$ErrorActionPreference = "Stop"
Set-Location "."
$PY = "E:\Apps\Python312\python.exe"
if (-not (Test-Path $PY)) { $PY = "python" }

Write-Host "===== 0. 环境诊断与验证 ====="
& $PY -m naura_topopt doctor
& $PY -m naura_topopt validate

Write-Host "===== 1. 原始结构主导性审计（任务1/2）====="
& $PY -m naura_topopt audit --config configs\benchmark_quick.yaml
& $PY -m naura_topopt baseline --config configs\benchmark_quick.yaml

Write-Host "===== 2. 多起点实体搜索（任务3/5）—— B 类：体分上限 ====="
& $PY -m naura_topopt multistart --config configs\benchmark_quick.yaml --volume-mode cap --iterations 10 --per-iter 3

Write-Host "===== 3. 多起点实体搜索 —— A 类：固定体分布局 ====="
& $PY -m naura_topopt multistart --config configs\benchmark_quick.yaml --volume-mode fixed --iterations 10 --per-iter 3

Write-Host "===== 4. SAC 实体环境验收（任务6，无训练）====="
& $PY scripts\verify_solid_env.py
& $PY scripts\verify_rl_readiness.py --output runs\rl_readiness --device auto

Write-Host "===== 5. 公平对照（任务7/8）====="
& $PY -m naura_topopt benchmark --config configs\benchmark_quick.yaml --methods "Full Solid" "Volume-Matched Baseline" Original SIMP-MMA SIMP+Binary RobustSIMP BESO CMA-ES "Random Search" RandomSearch+Local SAC SAC+Local

Write-Host "===== 6. 低成本单元测试 ====="
& $PY -m pytest tests\ -q

Write-Host "===== 7. 绘图与报告 ====="
& $PY -m naura_topopt render
& $PY -m naura_topopt report

# ---------------------------------------------------------------------------
# [USER ONLY] 以下段落仅在用户取得合法 torch/SB3、官方参数或 COMSOL 授权后手动执行。
# Codex 不会自动运行正式训练、大规模数据生成或 COMSOL 求解。
# ---------------------------------------------------------------------------
<#
Write-Host "===== 正式 SAC 训练（用户手动）====="
& $PY -m naura_topopt train-rl --config configs\sac_real_train.yaml --timesteps 20000 --seed 0 --device cuda

Write-Host "===== 训练后混合优化 + 局部搜索（用户手动）====="
& $PY -m naura_topopt hybrid --config configs\benchmark_quick.yaml --solid --resume runs\rl_<时间戳>\checkpoints\model_final.zip

Write-Host "===== COMSOL 高保真验证（需合法授权；当前 BLOCKED）====="
& $PY -m naura_topopt verify --design runs\multistart_<时间戳>\best_Original.npy
#>

Write-Host "第五阶段低成本链路完成。所有结果 DEMO / NOT OFFICIAL。"
