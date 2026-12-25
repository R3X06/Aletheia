"""Steps shared by several methods."""

import math
from collections.abc import Sequence

import numpy as np

from labelbudget.methods.base import Decision, FloatArray, LabelOracle
from labelbudget.methods.stats import risk_p_value


def coverage_thresholds(scores: FloatArray, coverages: Sequence[float]) -> FloatArray:
    """For each coverage, the highest threshold accepting at least that share of the scores."""
    if not all(0 < c <= 1 for c in coverages):
        raise ValueError("coverage must be in (0, 1]")
    # Rounding first stops float error such as 0.6 * 5 = 3.0000000000000004 adding a question.
    ranks = [scores.size - math.ceil(round(c * scores.size, 9)) for c in coverages]
    return np.partition(scores, ranks)[ranks]


def certify_single(
    threshold: float, oracle: LabelOracle, budget: int, alpha: float, delta: float
) -> Decision:
    """Spend the whole budget above one threshold and test it once."""
    errors = int(oracle.draw(budget, min_score=threshold).errors.sum())
    p_value = float(risk_p_value(errors, budget, alpha))
    return Decision(
        threshold if p_value <= delta else None,
        oracle.used,
        {"candidate": threshold, "errors": errors, "p_value": p_value},
    )
