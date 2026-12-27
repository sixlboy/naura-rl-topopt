# =============================================================================
# Corrected SAC (Model A/B/C) reproduction commands -- official 3-D tungsten.
# All commands use the torch-enabled interpreter E:\Apps\Python312\python.exe.
# Official 100 V / 3273.15 K / tungsten properties / equal-volume are NEVER
# changed by any command here.
#
# GENERATIONS (task §10: keep the original configuration, the reason and the
# result; never overwrite an earlier generation):
#   v1  configs\train_corrected_experiments.yaml
#       -> runs\official_rl_train\corrected_experiments
#       INVALIDATED: the dense learning signal never left stage A (no
#       electric / thermal term in the base reward) and the auxiliary
#       temperature head regressed raw kelvin.  Kept for transparency only.
#   v2  configs\train_corrected_experiments_v2.yaml
#       -> runs\official_rl_train\corrected_experiments_v2
#       THE corrected models: curriculum fixed + auxiliary labels conditioned.
#   random baseline seeds 1 and 2 (seed 0 already exists in experiments\)
#       -> runs\official_rl_train\corrected_experiments
# =============================================================================
$ErrorActionPreference = 'Stop'
$PY = 'E:\Apps\Python312\python.exe'
Set-Location '.'

# 0) Freeze PBRS calibration from REAL project telemetry (version-hashed).
#    Already generated once; re-running reproduces the same frozen bounds.
& $PY scripts\calibrate_pbrs.py --out configs\pbrs_calibration.json

# 1) Math / physics / algorithm unit tests (no long training).
& $PY -m pytest `
    tests\unit\test_algorithm_corrections.py `
    tests\unit\test_rl_experiments_reporting.py `
    tests\unit\test_train_runner.py `
    tests\unit\test_training_monitor.py -q

# 2) Formula <-> code consistency report (independent PDE conservation).
& $PY scripts\build_formula_report.py

# 3) Random-search baseline seeds 1 and 2 so the baseline is a 3-seed
#    DISTRIBUTION (seed 0 already exists in runs\official_rl_train\experiments).
& $PY scripts\run_rl_experiments.py `
    --config configs\train_random_baseline_seeds.yaml --skip-existing

# 4) THE corrected models: Model B v2 (SAC-PBRS) + Model C v2 (SAC-Physics),
#    3 seeds each, equal budget 2000 steps, SAME physics evaluator / action
#    space / curriculum as Model A.  v1 results are NOT overwritten.
& $PY scripts\run_rl_experiments.py `
    --config configs\train_corrected_experiments_v2.yaml --skip-existing

#    To resume a single interrupted run from its latest checkpoint instead:
# & $PY scripts\run_rl_experiments.py `
#     --config configs\train_corrected_experiments_v2.yaml `
#     --only sac_physics_v2_s0_2000 --resume

#    (Optional) v1 generation, for the pre-fix vs post-fix comparison.  It is
#    INVALIDATED by the curriculum defect and must not be used for verdicts.
# & $PY scripts\run_rl_experiments.py `
#     --config configs\train_corrected_experiments.yaml --skip-existing

# 5) Aggregate the multi-seed A/B/C comparison and the five mandatory answers.
& $PY scripts\analyze_corrected_experiments.py --budget 2000

# 6) Real learning curves (PBRS / dual lambda / transient risk panels) for
#    both generations.
& $PY scripts\render_corrected_curves.py `
    --experiments-dir "runs\official_rl_train\experiments,runs\official_rl_train\corrected_experiments,runs\official_rl_train\corrected_experiments_v2" `
    --out runs\official_rl_train\corrected_delivery\curves

# 7) Honest multitask / auxiliary ablation (no held-out gain is claimed
#    unless a real labelled geometry test set is supplied via --heldout).
& $PY scripts\eval_aux_ablation.py `
    --run-dir runs\official_rl_train\sac_physics_v2_s0_2000 `
    --out reports\aux_multitask_ablation.json

# 8) Best 3-D structure + STL + REAL history animation + deliverables.
#    Reuse the existing builder against the corrected experiment directory.
& $PY scripts\build_rl_deliverables.py `
    --experiments-dir runs\official_rl_train\corrected_experiments_v2 `
    --dest runs\official_rl_train\corrected_delivery `
    --report reports\corrected_official_rl_training.md `
    --run sac_physics_v2_s0_2000

# 9) Assemble the final corrected-SAC report (five answers from measured data).
& $PY scripts\build_corrected_report.py
