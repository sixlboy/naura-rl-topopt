# =============================================================================
# Post-training finalisation for the corrected-SAC Model A/B/C campaign.
# Run ONLY after configs/train_corrected_experiments.yaml has finished all 6 runs.
# Every command reads REAL result JSON; nothing is fabricated.
# =============================================================================
$ErrorActionPreference = 'Stop'
$PY = 'E:\Apps\Python312\python.exe'
Set-Location '.'

# 1) Multi-seed A/B/C statistics + five data-driven verdicts.
& $PY scripts\analyze_corrected_experiments.py --budget 2000

# 2) Real learning curves (PBRS / dual lambda / transient / multitask panels)
#    and the equal-budget comparison bar chart.
& $PY scripts\render_corrected_curves.py `
    --experiments-dir runs\official_rl_train\corrected_experiments `
    --out runs\official_rl_train\corrected_delivery\curves

# 3) Honest auxiliary/multitask ablation (Model C, physics multitask ON).
& $PY scripts\eval_aux_ablation.py `
    --run-dir runs\official_rl_train\sac_physics_s0_2000 `
    --out reports\aux_multitask_ablation.json

# 4) Best 3-D structure, signed-volume STL audit, REAL-history animation.
& $PY scripts\build_rl_deliverables.py `
    --experiments-dir runs\official_rl_train\corrected_experiments `
    --dest runs\official_rl_train\corrected_delivery `
    --report reports\corrected_official_rl_training.md `
    --run sac_physics_s0_2000

# 5) Assemble final report with the five mandatory answers verbatim from data.
& $PY scripts\build_corrected_report.py

Write-Host "Finalisation complete. See reports/corrected_sac_delivery.md"
