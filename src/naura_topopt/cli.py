"""Unified CLI.  Every command exposes --help and accepts global overrides."""
from __future__ import annotations

import argparse
import sys
import traceback
from typing import Any

from . import __version__

COMMANDS = [
    ("doctor", "Diagnose Python/GPU/COMSOL/licence environment"),
    ("validate", "Run numerical validation suite (PASS/FAIL, machine readable)"),
    ("optimize", "Run SIMP+MMA topology optimization on the fast solver"),
    ("baseline", "Recompute Full Solid / Volume-Matched / Original baselines"),
    ("audit", "Phase-5 physics audit: why optimised solids lose to Original"),
    ("mesh-study", "Phase-6 grid-consistency / mesh-convergence study"),
    ("thermal-audit", "Phase-6 heat-path, BC and insulation audit"),
    ("objective-study", "Phase-6 objective well-posedness and design-domain audit"),
    ("v2-bench", "Phase-6 corrected model v2: Original/SIMP/BESO/multistart"),
    ("freeze-v2", "Phase-7 task 1: freeze model v2 + 8 physical diagnostics"),
    ("v3-audit", "Phase-7 task 1/2: 13-point physical audit of model v3"),
    ("v3-mesh", "Phase-7 task 4: 4-level nested mesh convergence + uncertainty"),
    ("v3-bench", "Phase-7 task 5: 11-class strong baseline comparison on v3"),
    ("v3-layout", "Phase-7 task 6: layout-gain decomposition + uncertainty ratio"),
    ("v3-conditions", "Phase-7 task 7: multi-condition optimal-layout stability"),
    ("v3-admission", "Phase-7 task 7: C1-C5 RL admission gate (never trains)"),
    ("multistart", "Phase-5 uniform-budget multi-start solid search"),
    ("robust-simp", "Three-projection robust SIMP on the manufacturable solid"),
    ("beso", "Bidirectional discrete solid optimisation (BESO-style search)"),
    ("mma-check", "Audit MMA correctness (gradient + independent benchmarks)"),
    ("binary-study", "Analyse/optimise the manufacturable binary solid (DEMO)"),
    ("generate-data", "Generate surrogate training data (budget-controlled)"),
    ("train-surrogate", "Train neural surrogate model (manual/expensive)"),
    ("train-rl", "Train SAC agent (manual/expensive, never auto-launched)"),
    ("hybrid", "Run SAC+MMA hybrid optimization pipeline"),
    ("verify", "Run COMSOL high-fidelity verification (BLOCKED if absent)"),
    ("benchmark", "Run fair multi-method benchmark"),
    ("render", "Render figures from saved run artifacts"),
    ("export", "Export binary geometry to STL/NPZ/JSON (STEP may be BLOCKED)"),
    ("report", "Generate Markdown/HTML technical report + delivery checklist"),
    ("freeze-v3", "Phase-8 task 2: snapshot frozen v3 (config/data/reports)"),
    ("v4-audit", "Phase-8 task 5: 18-point physical audit of model v4"),
    ("v4-cases", "Phase-8 task 3/4: freeze the multi-source/sink condition set"),
    ("v4-caseopt", "Phase-8 task 6: per-condition topology optimiser comparison"),
    ("v4-cross", "Phase-8 task 7: cross-case performance + IoU matrices"),
    ("v4-robust", "Phase-8 task 8/9: one fixed solid for every condition"),
    ("v4-mesh", "Phase-8 task 11: 4-level grid refinement + paired differences"),
    ("v4-admission", "Phase-8 task 10: scale-free RL admission gate (never trains)"),
    ("render-phase8", "Phase-8 task 12: 11 figures + 6 reports from run artifacts"),
    ("p9-spec", "Phase-9 P0: freeze the official problem + UNVERIFIED register"),
    ("p9-geom", "Phase-9 P1: 3-D free topology geometry on the 0.1 mm design grid"),
    ("p9-electric", "Phase-9 P2: 3-D current field, Joule heat, 100 V feasibility"),
    ("p9-radiation", "Phase-9 P3: two-band emissivity, view factors, occlusion"),
    ("p9-thermal", "Phase-9 P3: 3-D conduction + surface radiation at diagnostic power"),
    ("p9-evaporation", "Phase-9 P4: evaporation sign audit + lifetime range"),
    ("p9-verify", "Phase-9 P5: 44-item numerical trust suite (mesh/energy/radiation)"),
    ("p9-eval", "Phase-9 P6: unified metrics on the volume-preserving shape family"),
    ("p9-export", "Phase-9 P7: STL + STEP (STEP is BLOCKED without a B-rep kernel)"),
    ("p9-render", "Phase-9 P7: 13 figures + reports from runs/phase9/*.json"),
    ("p9-all", "Phase-9 P0-P7 end to end (never trains, never calls COMSOL)"),
    ("p9b-unit", "Phase-9b A4: Joule unit audit + integrated-energy conservation"),
    ("p9b-volume", "Phase-9b B: four-layer volume ledger incl. STL signature volume"),
    ("p9b-power", "Phase-9b A1: strict power decomposition on the 300 W diagnostic"),
    ("p9b-radiation", "Phase-9b A3+C: area-model and self-occlusion convergence audit"),
    ("p9b-feasibility", "Phase-9b P1: 100 V feasibility window (R, wire, T_eq)"),
    ("p9b-dual", "Phase-9b P2: fixed-power vs 100 V objective, never mixed"),
    ("p9b-mesh", "Phase-9b P4: does the candidate ranking survive a finer grid?"),
    ("p9b-report", "Phase-9b P6: four review reports from runs/phase9b/*.json"),
    ("p9b-all", "Phase-9b A-P6 end to end (never trains, never calls COMSOL)"),
    ("p9v-morph", "Phase-9v: cylinder -> candidate shape morph (DEMO, not a trajectory)"),
    ("p9v-history", "Phase-9v: real accepted-design history, else BLOCKED_NO_REAL_HISTORY"),
    ("p9v-fields", "Phase-9v: geometry / temperature / Joule / potential / radiation panels"),
    ("p9v-html", "Phase-9v: offline review.html (relative paths only)"),
    ("p9v-audit", "Phase-9v: R_9b vs R_9v decomposition + morph endpoint audit"),
    ("p9v-all", "Phase-9v: morph + history + fields + audit + html + report"),
    ("p9s-search", "Phase-9s: small REAL 3-D topology search (no SAC, no target shape)"),
    ("p9s-history", "Phase-9s: animate a real search history as ACTUAL OPTIMIZATION HISTORY"),
    ("p9s-global", "Phase-9s2: feasibility-first GLOBAL 3-D search + continuous action probe"),
    ("p9s3-check", "Phase-9s3: 0.1 mm design-grid ledger + gap/short guard + series benchmark"),
    ("p9s3-audit", "Phase-9s3: audit six global moves and three continuous spaces on design grid"),
    ("p9s3-search", "Phase-9s3: three-level SCREEN_ONLY search on the 0.1 mm design lattice"),
    ("p9s3-all", "Phase-9s3: check + audit + short search + review report"),
    ("orl-spec", "Official-RL: freeze the official problem spec + unverified register"),
    ("orl-check", "Official-RL: cheap interface validation (env steps + probe + checkpoint)"),
    ("orl-dryrun", "Official-RL: full training-plan dry-run (courses/baselines/ablations)"),
    ("orl-offline", "Official-RL: offline experience from the REAL 9s/9s2/9s3 histories"),
    ("orl-eval", "Official-RL: low-cost OfficialEvaluation (L0 geometry + L1 screen)"),
    ("orl-train", "Official-RL: gate check for a real training run (execution via driver)"),
    ("orl-baseline", "Official-RL: baseline / ablation entry (smoke size)"),
    ("orl-report", "Official-RL: delivery report (requirement matrix + 4 answers)"),
    ("orl-all", "Official-RL: spec + check + dryrun + offline + eval + report"),
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m naura_topopt",
        description=("NAURA-RL-TopOpt — RL + multiphysics topology optimization. "
                     "All shipped data is DEMO / NOT OFFICIAL."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Examples (PowerShell):\n"
                "  python -m naura_topopt doctor\n"
                "  python -m naura_topopt optimize --dry-run\n"
                "  python -m naura_topopt optimize --max-evals 10\n"
                "  python -m naura_topopt train-rl --dry-run\n"),
    )
    p.add_argument("--version", action="version", version=f"naura-topopt {__version__}")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = p.add_subparsers(dest="command", metavar="<command>")
    for name, helptext in COMMANDS:
        sp = sub.add_parser(name, help=helptext, description=helptext,
                            formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        _add_common(sp, expensive=name in {
            "optimize", "baseline", "audit", "multistart", "robust-simp",
            "beso", "binary-study", "generate-data", "train-surrogate",
            "train-rl", "hybrid", "verify", "benchmark", "mesh-study",
            "thermal-audit", "objective-study", "v2-bench",
            "freeze-v2", "v3-audit", "v3-mesh", "v3-bench", "v3-layout",
            "v3-conditions", "v3-admission", "freeze-v3", "v4-audit",
            "v4-cases", "v4-caseopt", "v4-cross", "v4-robust", "v4-mesh",
            "v4-admission", "render-phase8",
            "p9-spec", "p9-geom", "p9-electric", "p9-radiation", "p9-thermal",
            "p9-evaporation", "p9-verify", "p9-eval", "p9-export", "p9-render",
            "p9-all",
            "p9b-unit", "p9b-volume", "p9b-power", "p9b-radiation",
            "p9b-feasibility", "p9b-dual", "p9b-mesh", "p9b-report",
            "p9b-all",
            "p9v-morph", "p9v-history", "p9v-fields", "p9v-html",
            "p9v-audit", "p9v-all", "p9s-search", "p9s-history",
            "p9s-global", "p9s3-check", "p9s3-audit", "p9s3-search",
            "p9s3-all",
            "orl-spec", "orl-check", "orl-dryrun", "orl-offline",
            "orl-eval", "orl-train", "orl-baseline", "orl-report",
            "orl-all"})
        _add_specific(sp, name)
    return p


def _add_common(sp: argparse.ArgumentParser, expensive: bool) -> None:
    sp.add_argument("--config", default=None,
                    help="YAML config file (default: configs/<command>.yaml)")
    sp.add_argument("--seed", type=int, default=None, help="Override random seed")
    sp.add_argument("--output", default="runs", help="Output root directory")
    sp.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None,
                    help="Compute device for neural nets")
    if expensive:
        sp.add_argument("--dry-run", action="store_true",
                        help="Validate config & print plan only; NO expensive compute")
        sp.add_argument("--max-evals", type=int, default=None,
                        help="Cap expensive evaluations (budget control)")
    sp.add_argument("--resume", default=None,
                    help="Checkpoint path to resume from (train commands)")
    sp.add_argument("-v", "--verbose", action="store_true", help="Debug logging")


def _add_specific(sp: argparse.ArgumentParser, name: str) -> None:
    if name == "optimize":
        sp.add_argument("--objective", choices=["rmse", "std"], default=None)
        sp.add_argument("--volume-fraction", type=float, default=None)
        sp.add_argument("--with-mechanics", action="store_true",
                        help="Also run the DEMO thermo-elastic FEM on the final "
                             "design (adds stress/displacement; still UNVERIFIED)")
    if name == "mesh-study":
        sp.add_argument("--grids", nargs="*", type=int, default=None,
                        help="nx values of the nested grid family")
        sp.add_argument("--variants", nargs="*", default=None,
                        help="A0 A1 A2 A3 (default: all)")
        sp.add_argument("--no-v2", action="store_true",
                        help="skip the v2-physics convergence run")
    if name == "v2-bench":
        sp.add_argument("--grid", nargs=2, type=int, default=None,
                        help="nx ny for the coarse benchmark grid")
        sp.add_argument("--no-refine", action="store_true",
                        help="skip the 2x grid-refinement check")
    if name == "freeze-v2":
        sp.add_argument("--bench-dir", default=None,
                        help="v2-bench run directory whose designs/logs are frozen")
        sp.add_argument("--force", action="store_true",
                        help="Re-create an existing frozen snapshot (otherwise reuse)")
    if name == "v3-mesh":
        sp.add_argument("--designs", nargs="*", default=None,
                        help="Extra .npy lattice designs to include in the study")
    if name == "v3-bench":
        sp.add_argument("--cap", type=float, default=None,
                        help="Design-domain fill cap (default: config value)")
        sp.add_argument("--power-ratio", type=float, default=1.0,
                        help="Die2/Die1 power ratio for this run")
        sp.add_argument("--power-scale", type=float, default=1.0,
                        help="Overall power scale for this run")
        sp.add_argument("--volume-mode", choices=["cap", "fixed"], default="cap",
                        help="cap: at most the budget; fixed: exactly the budget")
        sp.add_argument("--no-refine", action="store_true",
                        help="Skip the cross-grid refinement of every finalist")
    if name == "v3-layout":
        sp.add_argument("--bench-dir", default=None,
                        help="v3-bench directory to reuse (default: <output>/phase7)")
        sp.add_argument("--cap", type=float, default=None)
    if name == "v3-conditions":
        sp.add_argument("--ratios", nargs="*", type=float, default=None,
                        help="Die2/Die1 power ratios (default: config sweep)")
        sp.add_argument("--scales", nargs="*", type=float, default=None,
                        help="Overall power scales (default: config sweep)")
        sp.add_argument("--full-budget", action="store_true",
                        help="Use the full SIMP/BESO budget per condition")
    if name == "v3-admission":
        sp.add_argument("--evidence-dir", default=None,
                        help="Directory holding v3_mesh/v3_layout/... json "
                             "(default: <output>/phase7)")
    if name == "multistart":
        sp.add_argument("--iterations", type=int, default=None,
                        help="Local-search iterations per start")
        sp.add_argument("--per-iter", type=int, default=None,
                        help="Material moves per iteration")
        sp.add_argument("--volume-mode", choices=["cap", "fixed"], default="cap",
                        help="cap: upper-bound volume (class B); fixed: equal-volume layout (class A)")
    if name == "robust-simp":
        sp.add_argument("--density", default=None,
                        help="Warm-start density .npy (default: uniform)")
        sp.add_argument("--iterations", type=int, default=None)
        sp.add_argument("--eta-delta", type=float, default=None)
        sp.add_argument("--smooth", action="store_true",
                        help="Use smooth max instead of active-branch max")
        sp.add_argument("--check-gradient", action="store_true")
    if name == "beso":
        sp.add_argument("--density", default=None,
                        help="Starting binary .npy (default: SIMP+hard cut)")
        sp.add_argument("--iterations", type=int, default=None)
        sp.add_argument("--exchanges", type=int, default=None)
        sp.add_argument("--resume-history", default=None,
                        help="JSON history file from a previous interrupted run")
    if name == "hybrid":
        sp.add_argument("--solid", action="store_true",
                        help="Use phase-4 binary-solid hybrid with staged benefits")
    if name == "binary-study":
        sp.add_argument("--density", default=None,
                        help="density_final.npy start design (default: uniform)")
        sp.add_argument("--beta-values", nargs="*", type=float, default=None)
        sp.add_argument("--threshold-values", nargs="*", type=float, default=None)
        sp.add_argument("--local-iter", type=int, default=None,
                        help="short MMA iterations per variant (budget control)")
    if name == "generate-data":
        sp.add_argument("--n-samples", type=int, default=32)
    if name == "train-rl":
        sp.add_argument("--timesteps", type=int, default=None,
                        help="Override total SAC timesteps")
    if name == "benchmark":
        sp.add_argument("--methods", nargs="*", default=None)
    if name == "export":
        sp.add_argument("--density", default=None, help="NPZ density field to export")
    if name == "render":
        sp.add_argument("--run", default=None, help="Specific run directory to plot")
    if name == "verify":
        sp.add_argument("--design", default=None, help="Design NPZ to verify in COMSOL")
    if name == "report":
        sp.add_argument("--run", default=None, help="Run directory to summarize")
    if name == "freeze-v3":
        sp.add_argument("--force", action="store_true",
                        help="Re-create an existing frozen snapshot (otherwise reuse)")
    if name == "v4-caseopt":
        sp.add_argument("--split", default=None,
                        choices=["train", "validation", "test_id", "test_ood"],
                        help="Restrict to one split (default: all 15 conditions)")
        sp.add_argument("--ids", nargs="*", default=None,
                        help="Explicit condition ids")
        sp.add_argument("--cap", type=float, default=None,
                        help="Design-domain fill cap (default: config value)")
        sp.add_argument("--volume-mode", choices=["cap", "fixed"], default="cap")
    if name == "v4-cross":
        sp.add_argument("--split", default=None,
                        choices=["train", "validation", "test_id", "test_ood"])
        sp.add_argument("--ids", nargs="*", default=None)
        sp.add_argument("--method", default="auto",
                        help="Fix one optimiser name for a like-for-like comparison")
        sp.add_argument("--no-ablation", action="store_true")
    if name == "v4-robust":
        sp.add_argument("--split", default="train",
                        choices=["train", "validation", "test_id", "test_ood"])
        sp.add_argument("--modes", nargs="*", default=None,
                        help="Subset of mean/max/norm_mean/norm_max")
        sp.add_argument("--eps", type=float, default=0.02,
                        help="eps of the constrained mode: max <= (1+eps)*best_max")
        sp.add_argument("--start-from", default="auto",
                        help="Starting lattice design (.npy) or 'auto'")
    if name == "v4-mesh":
        sp.add_argument("--ids", nargs="*", default=None,
                        help="Conditions to refine (default: A6-uniform, A4-ends, "
                             "C1-left-only)")
        sp.add_argument("--designs", nargs="*", default=None,
                        help="Extra .npy lattice designs to include")
    if name == "render-phase8":
        sp.add_argument("--figures", default="figures",
                        help="Figure output directory")
        sp.add_argument("--reports", default="reports",
                        help="Report output directory")
    if name in {"p9-geom", "p9-electric", "p9-radiation"}:
        sp.add_argument("--resolutions", nargs="*", type=float, default=None,
                        help="Solver mesh sizes in mm (must be multiples of 0.1)")
    if name == "p9-thermal":
        sp.add_argument("--powers", nargs="*", type=float, default=None,
                        help="Prescribed total powers in W (DIAGNOSTIC only)")
        sp.add_argument("--voltage", type=float, default=None,
                        help="Also solve this terminal voltage in the official "
                             "mode (100 V will report OVER_TEMPERATURE)")
    if name == "p9-eval":
        sp.add_argument("--power", type=float, default=300.0,
                        help="Prescribed total power in W (DIAGNOSTIC)")
        sp.add_argument("--amplitudes", nargs="*", type=float, default=None,
                        help="Barrel amplitudes of the extra mesh study")
    if name == "p9-export":
        sp.add_argument("--resolution", type=float, default=None,
                        help="Export resolution in m (0.0001 = the design grid)")
    if name == "p9-verify":
        sp.add_argument("--quick", action="store_true",
                        help="Skip the finest mesh levels")
    if name == "p9-all":
        sp.add_argument("--quick", action="store_true")
    if name == "p9-render":
        sp.add_argument("--figures", default="figures")
        sp.add_argument("--reports", default="reports")
    if name in {"p9b-power", "p9b-dual", "p9b-mesh"}:
        sp.add_argument("--power", type=float, default=300.0,
                        help="Prescribed total power in W (DIAGNOSTIC ONLY)")
        sp.add_argument("--n-rays", type=int, default=None,
                        help="Rays per facet for the visibility sampling")
    if name in {"p9b-radiation"}:
        sp.add_argument("--resolutions", nargs="*", type=float, default=None,
                        help="Solver mesh sizes in mm (must be multiples of 0.1)")
        sp.add_argument("--n-rays", type=int, default=None)
    if name == "p9b-feasibility":
        sp.add_argument("--wires", nargs="*", type=float, default=None,
                        help="Wire side lengths in mm for the feasibility window")
        sp.add_argument("--h-cal", type=float, default=None,
                        help="Calibration mesh for the occlusion model, in mm")
    if name == "p9b-mesh":
        sp.add_argument("--resolutions", nargs="*", type=float, default=None,
                        help="Grid ladder in mm (default 0.5 / 0.25 / 0.2)")
    if name == "p9b-report":
        sp.add_argument("--reports", default="reports")
    if name == "p9b-all":
        sp.add_argument("--power", type=float, default=300.0)
        sp.add_argument("--quick", action="store_true",
                        help="Skip the finest radiation audit grid")
    if name in {"p9v-morph", "p9v-all"}:
        sp.add_argument("--frames", type=int, default=48,
                        help="Number of morph frames")
        sp.add_argument("--fps", type=int, default=12, help="Video frame rate")
    if name == "p9v-morph":
        sp.add_argument("--source", default="initial_barrel",
                        help="Start structure key")
        sp.add_argument("--target", default="candidate_meander",
                        help="End structure key (legacy alias "
                             "'candidate_feasible' is accepted)")
        sp.add_argument("--camera-elev", type=float, default=None)
        sp.add_argument("--camera-azim", type=float, default=None)
    if name == "p9v-history":
        sp.add_argument("--history", default=None,
                        help="Path to a real accepted-design history (JSON); "
                             "without it the command writes BLOCKED_NO_REAL_HISTORY")
    if name == "p9v-fields":
        sp.add_argument("--names", nargs="*", default=None,
                        help="Structure keys to render (default: all four)")
        sp.add_argument("--no-turntable", action="store_true",
                        help="Skip the 6-azimuth turntable images")
    if name in {"p9v-html", "p9v-all"}:
        sp.add_argument("--html-out", default=None,
                        help="Path of the generated page (default runs/phase9v/review.html)")
    if name == "p9v-all":
        sp.add_argument("--reports", default="reports",
                        help="Directory for phase9_visualization.md")
    if name == "p9s-search":
        sp.add_argument("--steps", type=int, default=8,
                        help="Number of search iterations (small by design)")
        sp.add_argument("--proposals", type=int, default=2,
                        help="Legal candidate moves generated per iteration")
        sp.add_argument("--run-id", default="search3d-demo")
    if name == "p9s-history":
        sp.add_argument("--history", default=None,
                        help="Real search history JSON (default runs/search3d/history.json)")
        sp.add_argument("--fps", type=int, default=4)
    if name == "p9s-global":
        sp.add_argument("--steps", type=int, default=6,
                        help="Global search iterations (small by design)")
        sp.add_argument("--proposals", type=int, default=2)
        sp.add_argument("--run-id", default="global-search-demo")
        sp.add_argument("--spaces", default="rbf,local",
                        help="Comma-separated continuous action spaces to probe")
        sp.add_argument("--probe-only", action="store_true",
                        help="Only probe action expressiveness; do not search")
    if name in {"p9s3-search", "p9s3-all"}:
        sp.add_argument("--steps", type=int, default=4,
                        help="Design-lattice search steps (small by design)")
        sp.add_argument("--proposals", type=int, default=2)
    if name in {"p9s3-audit", "p9s3-all"}:
        sp.add_argument("--probe-n", type=int, default=3,
                        help="Actions sampled per continuous space")
    if name == "p9s3-all":
        sp.add_argument("--reports", default="reports",
                        help="Directory for phase9s3_design_lattice.md")
    if name == "orl-check":
        sp.add_argument("--env-steps", type=int, default=2,
                        help="REAL env steps executed (small by design)")
    if name == "orl-eval":
        sp.add_argument("--steps", type=int, default=1,
                        help="REAL hierarchical actions to evaluate (1..3)")
    if name == "orl-train":
        sp.add_argument("--course", default="A_geometry_capability",
                        help="Course key (A..F, see orl-dryrun)")
        sp.add_argument("--timesteps", type=int, default=200000)
        sp.add_argument("--launch", action="store_true",
                        help="EXPLICIT user launch flag; without it the "
                             "command is a BLOCKED dry entry")
    if name == "orl-baseline":
        sp.add_argument("--name", default=None,
                        help="Baseline key (see orl-dryrun output)")
        sp.add_argument("--ablation", default=None,
                        help="Ablation key (mutually exclusive with --name)")
        sp.add_argument("--steps", type=int, default=2,
                        help="Smoke steps (Codex limit: <=4; larger = user)")
    if name in {"orl-report", "orl-all"}:
        sp.add_argument("--reports", default="reports",
                        help="Directory for official_rl_delivery.md")


def _overrides_from_args(args: argparse.Namespace) -> dict[str, Any]:
    o: dict[str, Any] = {}
    if getattr(args, "seed", None) is not None:
        o["rl"] = {"seed": args.seed}
        o.setdefault("surrogate", {})["seed"] = args.seed
    if getattr(args, "device", None) is not None:
        o["rl"] = {**o.get("rl", {}), "device": args.device}
        o["surrogate"] = {**o.get("surrogate", {}), "device": args.device}
    if getattr(args, "objective", None) is not None:
        o["simp"] = {"objective": args.objective}
    if getattr(args, "volume_fraction", None) is not None:
        o.setdefault("simp", {})["volume_fraction"] = args.volume_fraction
    if getattr(args, "timesteps", None) is not None:
        o.setdefault("rl", {})["total_timesteps"] = args.timesteps
    if getattr(args, "methods", None) is not None:
        o["benchmark"] = {"methods": tuple(args.methods)}
    return o


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    from .runtime import get_logger
    logger = get_logger("DEBUG" if args.verbose else args.log_level)
    try:
        from . import commands
        fn = getattr(commands, f"cmd_{args.command.replace('-', '_')}")
        return int(fn(args, _overrides_from_args(args), logger) or 0)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user. Partial results (if any) were saved.")
        return 130
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Command '{args.command}' FAILED: {type(exc).__name__}: {exc}")
        if args.verbose:
            traceback.print_exc()
        print("\nFix hints: run with -v for traceback; check --config path; "
              "run 'python -m naura_topopt doctor' for environment issues.",
              file=sys.stderr)
        return 2
