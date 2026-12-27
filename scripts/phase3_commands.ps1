# ============================================================================
# NAURA-RL-TopOpt 第三阶段完整 PowerShell 命令（全部 DEMO / NOT OFFICIAL）
# 在项目根目录执行：  .\scripts\phase3_commands.ps1
#
# 说明：
#  - 本脚本只运行低成本单元/数学/接口测试与分析；不含正式 SAC 训练、
#    不含大规模数据生成、不含 COMSOL 昂贵求解。
#  - 带 [USER] 标记的段落必须由用户在装好 torch(cu128)+SB3 后手动解除注释执行。
# ============================================================================
$ErrorActionPreference = "Stop"
$PY = "python"   # 系统 Python 3.12；不要用 WorkBuddy 内置 3.13

Write-Host "=== [1/8] 环境诊断 ==="
& $PY -m naura_topopt doctor

Write-Host "=== [2/8] 数值验证套件（11 项）==="
& $PY -m naura_topopt validate

Write-Host "=== [3/8] 二值结构优化与损失分析（真实热+DEMO应力重解）==="
& $PY -m naura_topopt optimize --config configs/simp_mma.yaml --max-evals 20 --seed 0 --with-mechanics
& $PY -m naura_topopt binary-study --density (Get-ChildItem runs\optimize_*\density_final.npy | Sort-Object LastWriteTime | Select-Object -Last 1).FullName --local-iter 8
# 产物：reports/binary_structure_loss.md + runs/binary_study_*/{projection_sensitivity,threshold_sensitivity,design_maps}.png

Write-Host "=== [4/8] MMA 正确性核验（梯度检查 + 独立基准，保留原回归）==="
& $PY -m naura_topopt mma-check --seed 0
& $PY -m pytest tests/unit/test_mma.py tests/unit/test_mma_verification.py -q

Write-Host "=== [5/8] 公平基准（SAC 无 checkpoint 标 UNTRAINED；Random Search 独立）==="
& $PY -m naura_topopt benchmark --config configs/benchmark_quick.yaml
& $PY -m pytest tests/unit/test_benchmark_integrity.py -q

Write-Host "=== [6/8] 低成本单元测试全量 ==="
& $PY -m pytest tests/ -q

Write-Host "=== [7/8] 绘图与报告 ==="
& $PY -m naura_topopt render
& $PY -m naura_topopt report

Write-Host "=== [8/8] SAC 训练准备检查（无 torch 时诚实 BLOCKED）==="
& $PY scripts\verify_rl_readiness.py --output runs\rl_readiness --device auto
& $PY -m pytest tests/unit/test_rl_readiness.py -q

# ---------------------------------------------------------------------------
# [USER ONLY] 装好 torch(cu128)+SB3 后，用户手动执行，Codex 不代跑：
# ---------------------------------------------------------------------------
# python -m pip install --timeout 60 --retries 2 torch torchvision --index-url https://download.pytorch.org/whl/cu128
# python -m pip install --timeout 60 --retries 2 stable-baselines3 tensorboard
# python scripts\verify_rl_readiness.py --output runs\rl_readiness --device auto
# python -m naura_topopt train-rl --config configs\sac_real_train.yaml --timesteps 50000 --seed 0 --device cuda
# python -m naura_topopt benchmark --config configs\benchmark.yaml --methods Original SIMP-MMA CMA-ES "Random Search" SAC "SAC+MMA" --resume runs\rl_<时间戳>\checkpoints\model_final.zip

Write-Host "=== Done. reports/, runs/, figures/ 内均为真实计算结果（DEMO / NOT OFFICIAL）。==="
