"""Active-learning selection: request high-fidelity verification when needed."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..constants import DEMO


def select_for_verification(mean: np.ndarray, unc: np.ndarray,
                            unc_threshold: float, top_k: int,
                            stress_near_limit: np.ndarray | None = None,
                            ood: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Rank candidates and decide which need COMSOL re-verification.

    The surrogate never issues a final feasibility verdict: candidates are
    flagged for verification if uncertainty is high, stress is near the limit,
    the point is out-of-distribution, or it is a top performer.
    """
    score = -mean[:, 0] if mean.ndim == 2 else -mean  # lower RMSE is better
    order = np.argsort(score)
    top = np.zeros(len(score), dtype=bool)
    top[order[:top_k]] = True
    high_unc = unc > unc_threshold
    if ood is None:
        ood = np.zeros(len(score), dtype=bool)
    if stress_near_limit is None:
        stress_near_limit = np.zeros(len(score), dtype=bool)
    needs = top | high_unc.any(axis=1) | stress_near_limit | ood
    return {
        "ranking": order,
        "top_candidates": top,
        "needs_verification": needs,
        "reason_high_uncertainty": high_unc.any(axis=1),
        "reason_top": top,
        "reason_ood": ood,
        "provenance": DEMO,
    }
