# PowerShell 一键 DEMO 链（低成本，可在本地验证；不含正式训练）
# 用法：在项目根目录 PowerShell 执行  .\scripts\run_all_demo.ps1
$ErrorActionPreference = "Stop"
Write-Host "=== NAURA-RL-TopOpt DEMO chain (NOT OFFICIAL) ==="
python -m naura_topopt doctor
python -m naura_topopt validate
python -m naura_topopt optimize --config configs/simp_mma.yaml --max-evals 12 --seed 0
python -m naura_topopt benchmark --config configs/benchmark.yaml --methods Original SIMP-MMA CMA-ES
python -m naura_topopt render
python -m naura_topopt export
python -m naura_topopt report
Write-Host "=== Done. See runs/, figures/, exports/, reports/ ==="
