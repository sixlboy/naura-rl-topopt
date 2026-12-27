"""official_rl -- the unified RL system for the NAURA official problem.

One config (problem_spec), one evaluation object (evaluation), one
versioned scorer (scoring), one signal contract (contracts/signals), one
hierarchical action space (actions), one constrained reward (reward),
one fidelity scheduler (fidelity), one curriculum (curriculum), one
budget ledger (budget), one Gym environment (env), one trainer (trainer).

NO training is ever started by importing this package.
"""
from .problem_spec import official_problem_spec, OfficialProblemSpec
from .contracts import Signal, SignalSet, FIDELITY_LADDER, L0, L1, L2, L3, L4
from .evaluation import OfficialEvaluation, evaluate, volume_conservation
from .scoring import OfficialScoreEvaluator
from .signals import CATALOGUE, reliability_summary
from .actions import HierarchicalActionSpace, LAYERS, ACTION_DIM
from .reward import ConstrainedReward, RewardPacket
from .curriculum import COURSES, course_gate, curriculum_manifest, \
    build_offline_experience
from .budget import BudgetLedger
from .baselines import BASELINES, ABLATIONS, baseline_registry
from .fidelity import FidelityScheduler, FidelityBudget
from .instability import official_ripple_parameters, ripple_amplification
from .networks import network_status, probe_report
from .policy import ConstraintSAC, sac_status, policy_summary
from .trainer import Trainer, training_plan
from .delivery import generate_report, requirement_matrix, four_questions

__all__ = [
    "official_problem_spec", "OfficialProblemSpec",
    "Signal", "SignalSet", "FIDELITY_LADDER", "L0", "L1", "L2", "L3", "L4",
    "OfficialEvaluation", "evaluate", "volume_conservation",
    "OfficialScoreEvaluator",
    "CATALOGUE", "reliability_summary",
    "HierarchicalActionSpace", "LAYERS", "ACTION_DIM",
    "ConstrainedReward", "RewardPacket",
    "COURSES", "course_gate", "curriculum_manifest",
    "build_offline_experience",
    "BudgetLedger", "BASELINES", "ABLATIONS", "baseline_registry",
    "FidelityScheduler", "FidelityBudget",
    "official_ripple_parameters", "ripple_amplification",
    "network_status", "probe_report",
    "ConstraintSAC", "sac_status", "policy_summary",
    "Trainer", "training_plan",
    "generate_report", "requirement_matrix", "four_questions",
]
