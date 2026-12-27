# NAURA-RL-TopOpt Phase 4 commands (PowerShell, Python 3.12)
# All results are DEMO / NOT OFFICIAL. Formal training and expensive runs are
# USER-ONLY: remove the comment marker yourself after reading the docs.
$ErrorActionPreference = "Stop"
Set-Location "."
$py = "E:\Apps\Python312\python.exe"

# ---------- 0. environment / validation (cheap) -----------------------------
& $py -m naura_topopt doctor
& $py -m naura_topopt validate
& $py -m pytest tests/ -q

# ---------- 1. strict solid baseline ---------------------------------------
& $py -m naura_topopt baseline --config configs\benchmark_quick.yaml
# Full-resolution baseline (manual):
# & $py -m naura_topopt baseline --config configs\demo_2d.yaml

# ---------- 2. robust SIMP / BESO / binary study ----------------------------
& $py -m naura_topopt robust-simp --config configs\benchmark_quick.yaml --iterations 6 --check-gradient
& $py -m naura_topopt beso --config configs\benchmark_quick.yaml --iterations 6 --exchanges 3
& $py -m naura_topopt binary-study --density runs\optimize_20261120_162749\density_final.npy --local-iter 8

# Full-resolution optimisations (manual, longer):
# & $py -m naura_topopt robust-simp --config configs\simp_mma.yaml --iterations 40 --smooth
# & $py -m naura_topopt beso --config configs\simp_mma.yaml --iterations 40 --exchanges 6
# Resume an interrupted BESO run:
# & $py -m naura_topopt beso --config configs\simp_mma.yaml --resume-history runs\beso_<stamp>\state_iter_*.json

# ---------- 3. RL readiness (no formal training) ----------------------------
# torch / SB3 must be installed by the USER first: see docs\RL_SETUP.md
& $py scripts\verify_rl_readiness.py --output runs\rl_readiness --device auto
& $py -m pytest tests\unit\test_rl_readiness.py -q

# ---------- 4. hybrid solid pipeline ---------------------------------------
# Without a checkpoint the SAC track is UNTRAINED/BLOCKED; the Random Search
# baseline + discrete local optimisation track still runs honestly.
& $py -m naura_topopt hybrid --config configs\benchmark_quick.yaml --solid

# ---------- 5. fair cross-case benchmark ------------------------------------
& $py -m naura_topopt benchmark --config configs\benchmark_quick.yaml --methods "Full Solid" "Volume-Matched Baseline" Original SIMP-MMA MultiStart-MMA SIMP+Binary RobustSIMP BESO CMA-ES "Random Search" RandomSearch+Local SAC SAC+Local SAC+MMA

# Full benchmark (manual, long):
# & $py -m naura_topopt benchmark --config configs\benchmark.yaml

# ---------- 6. figures / reports --------------------------------------------
& $py -m naura_topopt render
& $py -m naura_topopt report
& $py -m naura_topopt mma-check --seed 0

# ============================================================================
# USER ONLY — formal SAC training. Do NOT uncomment until torch + SB3 are
# installed and verified above. No automatic training is performed by Codex.
# ============================================================================
# & $py -m naura_topopt train-rl --config configs\sac_real_train.yaml --timesteps 20000 --seed 0 --device cuda
# & $py -m naura_topopt train-rl --config configs\sac_real_train.yaml --resume runs\rl_<stamp>\checkpoints\model_2000.zip --timesteps 20000 --device cuda
# Then re-run benchmark / hybrid with --resume <checkpoint.zip> so SAC rows
# are no longer UNTRAINED:
# & $py -m naura_topopt benchmark --config configs\benchmark.yaml --methods RobustSIMP BESO SAC SAC+Local
# & $py -m naura_topopt hybrid --config configs\sac_real_train.yaml --solid --resume runs\rl_<stamp>\checkpoints\model_final.zip
