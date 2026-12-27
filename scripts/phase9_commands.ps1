# ============================================================================
#  NAURA-RL-TopOpt  --  Phase 9 commands
#  Official competition problem, 3-D: pure tungsten billet D5 x H15, 100 V DC,
#  design resolution 0.1 mm, volume strictly equal, T < 3000 degC steady and
#  transient, 0-3 um band net radiative power maximised.
#
#  EVERY command below is safe to run: no SAC training, no surrogate training,
#  no topology optimisation, no COMSOL, no parameter search.
#  The official 100 V is never modified.  Low-voltage / prescribed-power runs
#  are labelled DIAGNOSTIC_NOT_OFFICIAL and cannot be mistaken for the official
#  operating point.
#
#  Usage:  powershell -ExecutionPolicy Bypass -File scripts\phase9_commands.ps1 -All
#       or  -Spec -Geom -Electric ...   (run only the steps you need)
#       or  -B9                         (phase-9b review block only, ~2 min)
#       or  -V9                         (phase-9v 3-D visualisation + audit, ~1 min)
#       or  -P9S                        (small REAL 3-D search + history animation, ~10 s)
#       or  -P9S2                       (space audit + SAC action probe + short GLOBAL search, ~40 s)
#       or  -ORL                        (official-RL unified system: spec/check/dryrun/offline/eval + delivery report, ~30 s)
#       or  -P9S3                       (0.1 mm design lattice + short guard + 3-level screen, ~3 min)
#       PowerShell execution policy is NEVER modified by this file; if your
#       policy blocks scripts, run the individual `& $py -m naura_topopt ...`
#       lines by hand instead.
# ============================================================================
param(
    [switch]$All, [switch]$Spec, [switch]$Geom, [switch]$Electric,
    [switch]$Radiation, [switch]$Thermal, [switch]$Evaporation,
    [switch]$Verify, [switch]$Eval, [switch]$Export, [switch]$Render,
    [switch]$B9, [switch]$V9, [switch]$P9S, [switch]$P9S2, [switch]$P9S3,
    [switch]$ORL, [switch]$Test, [switch]$Dry
)

$ErrorActionPreference = 'Stop'
Set-Location '.'
$py  = 'E:\Apps\Python312\python.exe'
$out = 'runs'
$fig = 'figures'
$rep = 'reports'

if ($All) { $Spec = $Geom = $Electric = $Radiation = $Thermal = $Evaporation =
            $Verify = $Eval = $Export = $Render = $B9 = $V9 = $Test = $true }

function Invoke-Step {
    param([string]$Name, [string[]]$Argv)
    Write-Host ""
    Write-Host ("=" * 76) -ForegroundColor Cyan
    Write-Host ("  " + $Name) -ForegroundColor Cyan
    Write-Host ("=" * 76) -ForegroundColor Cyan
    $full = @('-m', 'naura_topopt') + $Argv + @('--output', $out)
    if ($Dry) { $full += '--dry-run' }
    & $py @full
    if ($LASTEXITCODE -ne 0) {
        Write-Host ("FAILED: " + $Name + " (exit " + $LASTEXITCODE + ")") -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Write-Host ""
Write-Host "NAURA-RL-TopOpt  Phase 9 -- official 3-D electro-thermal-radiative base" -ForegroundColor Yellow
Write-Host "  NOT a DEMO.  NOT the v4 two-dimensional model.  NOT training."       -ForegroundColor Yellow
Write-Host "  All artifacts land in runs\phase9\*.json and reports\phase9_*.md"    -ForegroundColor Yellow

# ---- P0 ---------------------------------------------------------------------
if ($Spec) {
    Invoke-Step 'P0  freeze the official problem + UNVERIFIED register' @('p9-spec')
}

# ---- P1 ---------------------------------------------------------------------
if ($Geom) {
    Invoke-Step 'P1  3-D geometry on the 0.1 mm design grid (volume = integer)' @('p9-geom')
}

# ---- P2 ---------------------------------------------------------------------
if ($Electric) {
    Invoke-Step 'P2  current field, Joule heat, 100 V feasibility verdict' @('p9-electric')
}

# ---- P3 ---------------------------------------------------------------------
if ($Radiation) {
    Invoke-Step 'P3  two-band emissivity, view factors, self-occlusion' @('p9-radiation')
}
if ($Thermal) {
    Invoke-Step 'P3  steady + transient conduction with surface radiation' @('p9-thermal')
}

# ---- P4 ---------------------------------------------------------------------
if ($Evaporation) {
    Invoke-Step 'P4  evaporation sign audit + lifetime range (no life declared)' @('p9-evaporation')
}

# ---- P5 ---------------------------------------------------------------------
if ($Verify) {
    Invoke-Step 'P5  numerical trust suite (gate must be PASS)' @('p9-verify')
}

# ---- P6 ---------------------------------------------------------------------
if ($Eval) {
    Invoke-Step 'P6  unified metrics + resistance convergence (no optimisation)' @('p9-eval')
}

# ---- P7 ---------------------------------------------------------------------
if ($Export) {
    Invoke-Step 'P7  STL (STEP is BLOCKED without a B-rep kernel)' @('p9-export')
}
if ($Render) {
    Invoke-Step 'P7  figures + reports from runs\phase9\*.json' @('p9-render')
}

# ---- supplementary review (phase 9b) ---------------------------------------
#  Four audit questions, four reports.  Still no training, no COMSOL, and no
#  geometry optimisation: this block only *measures* what the model does.
Write-Host ""
Write-Host ("=" * 76) -ForegroundColor DarkYellow
Write-Host "  PHASE 9b -- feasibility / radiation objective / volume / RL admission" -ForegroundColor DarkYellow
Write-Host ("=" * 76) -ForegroundColor DarkYellow

if ($B9) {
    Invoke-Step 'A4  Joule unit audit (W/cell vs W/m3, integrated conservation)' @('p9b-unit')
    Invoke-Step 'B   four-layer volume ledger + STL signature volume'              @('p9b-volume')
    Invoke-Step 'A1  strict power decomposition at 300 W (DIAGNOSTIC)'             @('p9b-power')
    Invoke-Step 'A3+C area model + self-occlusion + truncation audit'              @('p9b-radiation')
    Invoke-Step 'P1  100 V feasibility window (R, wire, T_eq) -- theory+calib'     @('p9b-feasibility')
    Invoke-Step 'P2  fixed-power vs 100 V, same shapes, never mixed'               @('p9b-dual')
    Invoke-Step 'P4  does the ranking survive a finer grid?'                       @('p9b-mesh')
    Invoke-Step 'P6  four review reports from runs\phase9b\*.json'                  @('p9b-report')
}

# ---- 3-D visualisation (phase 9v) ------------------------------------------
#  Draws what phase 9 already solved.  No physics is redefined, no structure is
#  optimised, no policy is trained.
#
#  HARD RULE: `p9v-morph` is a DEMO -- it interpolates between two static shapes
#  and stamps DEMO MORPH / NOT TRUE OPTIMIZATION TRAJECTORY on every frame.
#  `p9v-history` is the only command that animates a real design sequence, and it
#  returns BLOCKED_NO_REAL_HISTORY because phase 9 ran no optimiser.  Never quote
#  the morph as an optimisation path.
Write-Host ""
Write-Host ("=" * 76) -ForegroundColor Magenta
Write-Host "  PHASE 9v -- 3-D structure / field visualisation (no training)" -ForegroundColor Magenta
Write-Host ("=" * 76) -ForegroundColor Magenta

if ($V9) {
    Invoke-Step 'V1  cylinder -> candidate morph (DEMO, 48 frames)' @(
        'p9v-morph', '--frames', '48', '--fps', '12')
    Invoke-Step 'V2  accepted-design history (expected BLOCKED_NO_REAL_HISTORY)' @(
        'p9v-history')
    Invoke-Step 'V3  geometry / T / Joule / phi / radiation, 4 structures' @(
        'p9v-fields')
    Invoke-Step 'V4  9b-vs-9v consistency audit (R chain + morph endpoints)' @(
        'p9v-audit')
    Invoke-Step 'V5  offline review page (relative paths only)' @(
        'p9v-html')
    # one-shot equivalent: morph + history + fields + audit + html + report in ~30 s
    & $py -m naura_topopt p9v-all --output $out --reports $rep
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# ---- Phase 9s: one small REAL 3-D topology search (manual opt-in) -----------
# Deliberately NOT included in -All: large sweeps and SAC training are launched
# by the user in PowerShell, never by the agent.
if ($P9S) {
    Invoke-Step 'S1  small real 3-D topology search (8 x 2, ~7 s)' @(
        'p9s-search', '--steps', '8', '--proposals', '2', '--seed', '7')
    Invoke-Step 'S2  real optimisation history animation (ACTUAL, never DEMO)' @(
        'p9s-history', '--fps', '4')
    Invoke-Step 'S3  refresh the review page with the real history' @(
        'p9v-html')
}

if ($P9S2) {
    Invoke-Step 'G0  SAC continuous action-space interface probe (no training)' @(
        'p9s-global', '--probe-only', '--spaces', 'rbf,local,neural')
    Invoke-Step 'G1  short REAL global topology search (6 steps, feasibility first)' @(
        'p9s-global', '--steps', '6', '--proposals', '2')
    Invoke-Step 'G2  ACTUAL GLOBAL SEARCH HISTORY animation' @(
        'p9s-history', '--history', 'runs/search3d_global/history.json', '--fps', '4')
    Invoke-Step 'G3  refresh the review page' @(
        'p9v-html')
}

if ($P9S3) {
    Invoke-Step 'H0  0.1 mm design-grid ledger + short guard + series benchmark' @(
        'p9s3-check')
    Invoke-Step 'H1  global-move / continuous-action expressiveness audit' @(
        'p9s3-audit', '--probe-n', '3')
    Invoke-Step 'H2  short 3-level search on the design lattice (feasibility first)' @(
        'p9s3-search', '--steps', '4', '--proposals', '2')
    Invoke-Step 'H3  ACTUAL DESIGN-LATTICE SEARCH animation' @(
        'p9s-history', '--history', 'runs/search3d_s3/history.json', '--fps', '4')
    Invoke-Step 'H4  one-shot pass + review report' @(
        'p9s3-all', '--steps', '4', '--proposals', '2', '--probe-n', '3')
}

# ---- official-RL unified system --------------------------------------------
if ($ORL) {
    Invoke-Step 'O0  freeze the official problem spec + unverified register' @(
        'orl-spec')
    Invoke-Step 'O1  cheap interface validation (real env steps, no training)' @(
        'orl-check', '--env-steps', '2')
    Invoke-Step 'O2  full training-plan dry-run (courses / baselines / gates)' @(
        'orl-dryrun')
    Invoke-Step 'O3  offline experience from REAL 9s/9s2/9s3 histories' @(
        'orl-offline')
    Invoke-Step 'O4  low-cost OfficialEvaluation (L0 + L1 screen)' @(
        'orl-eval', '--steps', '2')
    Invoke-Step 'O5  delivery report (requirement matrix + 4 answers)' @(
        'orl-report')
}

# ---- unit tests -------------------------------------------------------------
if ($Test) {
    Write-Host ""
    Write-Host ("=" * 76) -ForegroundColor Cyan
    Write-Host "  Phase-9 / 9b / 9v / 9s unit tests (fast, no physics sweep)" -ForegroundColor Cyan
    Write-Host ("=" * 76) -ForegroundColor Cyan
    & $py -m pytest tests/unit/test_phase9.py tests/unit/test_phase9b.py tests/unit/test_phase9v.py tests/unit/test_search3d.py tests/unit/test_search3d_global.py tests/unit/test_search3d_s3.py tests/unit/test_official_rl.py -q
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host ""
Write-Host "Phase 9 finished." -ForegroundColor Green
Write-Host "  artifacts : runs\phase9\*.json  runs\phase9b\*.json  runs\phase9v\*" -ForegroundColor Green
Write-Host "  figures   : figures\phase9_*.png  runs\phase9v\fields\<structure>\*.png" -ForegroundColor Green
Write-Host "  videos    : runs\phase9v\morph.mp4 / .gif   (DEMO, not a trajectory)" -ForegroundColor Green
Write-Host "  page      : runs\phase9v\review.html"      -ForegroundColor Green
Write-Host "  reports   : reports\phase9_*.md"           -ForegroundColor Green
Write-Host "  SAC state : UNTRAINED (never launched by this script)" -ForegroundColor Green
Write-Host "  orl art.  : runs\official_rl\*.json  reports\official_rl_delivery.md" -ForegroundColor Green
