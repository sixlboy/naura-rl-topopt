# ============================================================================
#  NAURA-RL-TopOpt  --  Phase 8 commands
#  Multi-source / multi-sink condition families, condition-dependent optimal
#  topology, one fixed solid for every condition, and the RL re-admission gate.
#
#  EVERY command below is safe to run: no formal SAC training, no surrogate
#  training, no large data generation, no COMSOL, no parameter search.
#  All output is DEMO / NOT OFFICIAL.
#
#  Usage:  powershell -ExecutionPolicy Bypass -File scripts\phase8_commands.ps1 -All
#       or  -Audit -Cases -CaseOpt ...   (run only the steps you need)
#       PowerShell execution policy is NEVER modified by this file; if your
#       policy blocks scripts, run the individual `& $py -m naura_topopt ...`
#       lines by hand instead.
# ============================================================================
param(
    [switch]$All, [switch]$Freeze, [switch]$Audit, [switch]$Cases,
    [switch]$CaseOpt, [switch]$Cross, [switch]$Robust, [switch]$Mesh,
    [switch]$Admission, [switch]$Render, [switch]$Test, [switch]$Dry
)

$ErrorActionPreference = 'Stop'
Set-Location '.'
$py  = 'E:\Apps\Python312\python.exe'
$out = 'runs\phase8'
$fig = 'figures'
$rep = 'reports'

if ($All) { $Freeze = $Audit = $Cases = $CaseOpt = $Cross = $Robust =
            $Mesh = $Admission = $Render = $Test = $true }
if (-not ($Freeze -or $Audit -or $Cases -or $CaseOpt -or $Cross -or $Robust -or
          $Mesh -or $Admission -or $Render -or $Test)) { $All = $true;
          $Freeze = $Audit = $Cases = $CaseOpt = $Cross = $Robust =
          $Mesh = $Admission = $Render = $Test = $true }

function Step($name) { Write-Host "`n=== $name ===" -ForegroundColor Cyan }
$dry = @(); if ($Dry) { $dry = @('--dry-run') }

# ---------------------------------------------------------------------------
# 0. environment + the whole plan, with no compute at all
# ---------------------------------------------------------------------------
Step '0. environment check + dry runs (no compute)'
& $py -m naura_topopt doctor
foreach ($c in 'freeze-v3','v4-audit','v4-cases','v4-caseopt','v4-cross',
               'v4-robust','v4-mesh','v4-admission','render-phase8') {
    & $py -m naura_topopt $c --output $out --dry-run
}
if ($Dry) { return }

# ---------------------------------------------------------------------------
# 1. keep v3 frozen (task 2)
# ---------------------------------------------------------------------------
if ($Freeze) {
    Step '1. freeze v3 (task 2) - v3 is NOT modified, only hashed'
    & $py -m naura_topopt freeze-v3 --output runs
    #  -> runs\phase7\frozen_v3\v3_freeze.json
    #     config text, six masks, replication map on all four grids, physics
    #     constants and every phase-7 report/artifact, each hashed.
}

# ---------------------------------------------------------------------------
# 2. physical audit of v4 (task 5) - HARD GATE, run this before anything else
# ---------------------------------------------------------------------------
if ($Audit) {
    Step '2. v4 physical audit (task 5): P1-P8 + W1-W10'
    & $py -m naura_topopt v4-audit --output $out
    #  -> $out\v4_audit.json    expect: 18/18 PASS
    #  If this is not 18/18, STOP. Every number produced afterwards would be
    #  measuring the discretisation, not the design.
}

# ---------------------------------------------------------------------------
# 3. freeze the condition family (tasks 3-4)
# ---------------------------------------------------------------------------
if ($Cases) {
    Step '3. condition family + split manifest (tasks 3-4)'
    & $py -m naura_topopt v4-cases --output $out
    #  -> $out\v4_cases.json    15 conditions, 7/3/2/3 train/val/test splits,
    #     family separation check (A position, B magnitude, C sink),
    #     per-condition hash, leakage check.
}

# ---------------------------------------------------------------------------
# 4. per-condition optimiser comparison (task 6)   ~55 s for 15 conditions
# ---------------------------------------------------------------------------
if ($CaseOpt) {
    Step '4. per-condition topology optimisation (task 6)'
    & $py -m naura_topopt v4-caseopt --output $out
    #  -> $out\v4_caseopt.json + design_<condition>__<method>.npy
    #     6 method classes on one grid, one material budget, 554 PDE/condition.
    #  Reproduce one condition only:
    #    & $py -m naura_topopt v4-caseopt --output $out --ids A6-uniform
}

# ---------------------------------------------------------------------------
# 5. cross-case matrices (task 7)                 ~40 s for 3 methods
# ---------------------------------------------------------------------------
if ($Cross) {
    Step '5. cross-case performance + topology difference (task 7)'
    & $py -m naura_topopt v4-cross --output $out
    Copy-Item "$out\v4_cross.json" "$out\v4_cross_auto.json" -Force
    & $py -m naura_topopt v4-cross --output $out --method SIMP-MMA
    Copy-Item "$out\v4_cross.json" "$out\v4_cross_simp.json" -Force
    & $py -m naura_topopt v4-cross --output $out --method MultiStart-BESO
    Copy-Item "$out\v4_cross.json" "$out\v4_cross_msbeso.json" -Force
    #  -> J[i][j], regret[i][j], IoU[i][j], material_diff[i][j], path stats,
    #     paired uncertainty and RESOLVED/INCONCLUSIVE per pair.
    #  Three methods so the conclusion cannot be an artefact of one optimiser.
}

# ---------------------------------------------------------------------------
# 6. one fixed solid for every condition (tasks 8-9)   ~15 s
# ---------------------------------------------------------------------------
if ($Robust) {
    Step '6. multi-case robust optimisation (tasks 8-9)'
    & $py -m naura_topopt v4-robust --output $out
    #  -> $out\v4_robust.json + design_robust_<mode>.npy
    #     mean / max / norm_mean / norm_max / constrained, all on the train
    #     split, every candidate solved in EVERY condition.
    #  The constrained run uses the split of your choice:
    #    & $py -m naura_topopt v4-robust --output $out --split validation
}

# ---------------------------------------------------------------------------
# 7. grid refinement and paired-difference uncertainty (task 11)   ~4 s
# ---------------------------------------------------------------------------
if ($Mesh) {
    Step '7. four-level mesh convergence (task 11)'
    & $py -m naura_topopt v4-mesh --output $out
    #  -> $out\v4_mesh.json     J(h) on 30/60/120/240 cells, Richardson q,
    #     energy balance per level, solid-area ratio, volume-fraction drift,
    #     and a paired difference WITH ITS OWN Richardson residual.
}

# ---------------------------------------------------------------------------
# 8. RL re-admission (task 10) - a gate, never a training run
# ---------------------------------------------------------------------------
if ($Admission) {
    Step '8. RL admission re-evaluation (task 10)'
    & $py -m naura_topopt v4-admission --output $out
    #  -> $out\v4_admission.json
    #  C1-C5 are scale-free (ratios and fractions, not kelvin); the eight
    #  explicit value checks are answered from the same artifacts.
    #  This command CANNOT train anything.
}

# ---------------------------------------------------------------------------
# 9. figures + reports (task 12)
# ---------------------------------------------------------------------------
if ($Render) {
    Step '9. figures + reports (task 12)'
    & $py -m naura_topopt render-phase8 --output $out --figures $fig --reports $rep
    #  -> $fig\phase8_01 .. phase8_11 .png
    #  -> $rep\phase8_physical_cases.md, phase8_topology_variation.md,
    #            phase8_cross_case_performance.md, phase8_robust_optimization.md,
    #            phase8_rl_admission.md, phase8_delivery.md
}

# ---------------------------------------------------------------------------
# 10. regression
# ---------------------------------------------------------------------------
if ($Test) {
    Step '10. regression: phase-8 tests + full suite + numerical validation'
    & $py -m pytest tests\unit\test_phase8.py -q
    & $py -m pytest -q
    & $py -m naura_topopt validate --output $out
}

# ============================================================================
#  NOTES
#  * Nothing here starts SAC. `train-rl` is NOT called. The admission gate
#    returned RL UNNECESSARY with sac_authorised = false; nothing in this file
#    can override that.
#  * No physical parameter was adjusted anywhere in phase 8 to make RL look
#    better. The only physics change versus v3 is the one the task book asked
#    for: the cold plates are now Robin boundaries whose strength is a
#    parameter (v3 used a Dirichlet pin on a single wall).
#  * A left/right difference below the measured asymmetry floor
#    (0.036 / 0.059 / 0.074 K on 60 / 120 / 240 cells, audit W7) is NOT called
#    a real difference anywhere in the reports.
#  * Absolute temperature carries a discretisation bias; compare DIFFERENCES,
#    each with the Richardson residual of that specific difference.
# ============================================================================
