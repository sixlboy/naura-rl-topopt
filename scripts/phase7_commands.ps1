# ============================================================================
#  NAURA-RL-TopOpt  --  Phase 7 commands
#  Physical reconstruction (v3), 4-level mesh convergence, strong baselines,
#  layout-gain decomposition, multi-condition stability, RL admission gate.
#
#  EVERY command below is safe to run: no formal SAC training, no surrogate
#  training, no large data generation, no COMSOL. All output is DEMO / NOT
#  OFFICIAL.
#
#  Usage:  powershell -ExecutionPolicy Bypass -File scripts\phase7_commands.ps1
#       or copy the block you need. Each block is independent.
# ============================================================================

$ErrorActionPreference = 'Stop'
Set-Location '.'
$py  = 'E:\Apps\Python312\python.exe'
$out = 'runs\phase7'

function Step($name) { Write-Host "`n=== $name ===" -ForegroundColor Cyan }

# ---------------------------------------------------------------------------
Step '0. environment check + dry runs (no compute)'
& $py -m naura_topopt doctor
& $py -m naura_topopt freeze-v2     --output $out --dry-run
& $py -m naura_topopt v3-audit      --output $out --dry-run
& $py -m naura_topopt v3-mesh       --output $out --dry-run
& $py -m naura_topopt v3-bench      --output $out --dry-run
& $py -m naura_topopt v3-layout     --output $out --dry-run
& $py -m naura_topopt v3-conditions --output $out --dry-run
& $py -m naura_topopt v3-admission  --output $out --dry-run

# ---------------------------------------------------------------------------
Step '1. freeze model v2 as a reference (task 1)'
#  First produce a v2 benchmark so its structures + logs can be frozen too.
& $py -m naura_topopt v2-bench --output $out
$v2bench = (Get-ChildItem $out -Directory -Filter 'v2bench_*' |
            Sort-Object Name | Select-Object -Last 1).FullName
Write-Host "v2 bench: $v2bench"
& $py -m naura_topopt freeze-v2 --output $out --bench-dir $v2bench
#  -> $out\frozen\v2\<tag>\  (read-only; MANIFEST.json holds per-file hashes)
#  Diagnostics P1..P8: P1 (convection on the Dirichlet row = zero heat) and
#  P3 (power drifts 36 % across the grid family) are the two known v2 defects.

# ---------------------------------------------------------------------------
Step '2. physical audit of v3 (tasks 1-2): 15 invariants'
& $py -m naura_topopt v3-audit --output $out
#  -> $out\phase7\v3_audit.json      expect: PHYSICALLY SOUND, 15/15 PASS

# ---------------------------------------------------------------------------
Step '3. four-level nested mesh convergence (task 4)'
& $py -m naura_topopt v3-mesh --output $out
#  -> $out\phase7\v3_mesh.json
#  levels: 31x21 / 61x41 / 121x81 / 241x161 (4 / 2 / 1 / 0.5 mm)
#  reports Richardson T_inf, order q, energy balance, difference drift,
#  ranking stability, RESOLVED/INCONCLUSIVE per pair.

#  Optional: add specific saved designs to the study
#  & $py -m naura_topopt v3-mesh --output $out --designs runs\x\design_CMA-ES-RBF.npy

# ---------------------------------------------------------------------------
Step '4. strong baseline comparison, 19 methods, one grid, one volume (task 5)'
& $py -m naura_topopt v3-bench --output $out
#  search grid 2 mm, evaluation grid 1 mm; heuristics cost 0 PDE
#  -> $out\phase7\v3_benchmark.json + design_*.npy

Step '4b. class A experiment: every method forced to the SAME volume'
& $py -m naura_topopt v3-bench --output $out --volume-mode fixed
#  -> re-runs with exact-fill matching; compare with the cap run above.

Step '4c. a different load case (die2 / die1 power ratio = 4)'
& $py -m naura_topopt v3-bench --output "$out\ratio4" --power-ratio 4.0

# ---------------------------------------------------------------------------
Step '5. layout-gain decomposition + gain/uncertainty ratio (task 6)'
& $py -m naura_topopt v3-layout --output $out
#  reuses $out\phase7\v3_benchmark.json
#  -> $out\phase7\v3_layout.json     expect: RESOLVED, ratio ~42

# ---------------------------------------------------------------------------
Step '6. multi-condition optimal-layout stability (task 7)'
& $py -m naura_topopt v3-conditions --output $out
#  power ratio sweep 0.25 .. 4.0, cross-evaluation matrix, Hamming distance,
#  sensitivity flatness
#  -> $out\phase7\v3_conditions.json

Step '6b. full budget per condition (slower, ~5x)'
# & $py -m naura_topopt v3-conditions --output $out --full-budget
Step '6c. custom sweep'
# & $py -m naura_topopt v3-conditions --output $out --ratios 1.0 2.0 8.0 --scales 1.0

# ---------------------------------------------------------------------------
Step '7. RL admission gate C1-C5 (task 7) -- NEVER trains anything'
& $py -m naura_topopt v3-admission --output $out
#  -> $out\phase7\v3_admission.json  expect: PARTIAL, sac_authorised = false

# ---------------------------------------------------------------------------
Step '8. figures (12 panels)'
& $py scripts\render_phase7.py --dir "$out\phase7"
#  -> $out\phase7\figures\p7_01 .. p7_12 .png

# ---------------------------------------------------------------------------
Step '9. regression: tests + numerical validation'
& $py -m pytest tests\unit\test_phase7.py -q
& $py -m pytest -q
& $py -m naura_topopt validate --output $out

# ---------------------------------------------------------------------------
#  NOTES
#  * Nothing here starts SAC. `train-rl` is NOT called and must be launched
#    manually by the user, and only after C1-C5 are re-evaluated on a v3-wired
#    environment.
#  * `R_th` and `J_hotspot` are the same objective up to the factor 1/Q
#    (Q = 1.5 W), so they can never disagree about a ranking.
#  * Absolute temperature values carry a first-order discretisation bias
#    (~0.008-0.054 K at 1 mm). Compare DIFFERENCES, and always against the
#    error bar of the specific pair being compared.
# ============================================================================
