"""Exact binomial tests and intervals."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import bdtr
from scipy.stats import beta

from labelbudget.methods.base import BoolArray, FloatArray


def risk_p_value(errors: ArrayLike, n: ArrayLike, alpha: float) -> FloatArray:
    """Exact p-value for "risk is at least alpha": P(Binomial(n, alpha) <= errors).

    With no observations this is 1, so nothing can be certified.
    """
    return np.asarray(bdtr(np.asarray(errors, dtype=float), np.asarray(n, dtype=np.int64), alpha))


def holm_reject(p_values: FloatArray, delta: float) -> BoolArray:
    """Holm step-down test; keeps the chance of any false rejection at or below delta."""
    order = np.argsort(p_values, kind="stable")
    passed = p_values[order] <= delta / np.arange(p_values.size, 0, -1)
    rejected = np.zeros(p_values.size, dtype=np.bool_)
    rejected[order] = np.logical_and.accumulate(passed)
    return rejected


def exact_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Two-sided Clopper-Pearson interval for a proportion."""
    if not 0 <= successes <= n or n == 0:
        raise ValueError("need 0 <= successes <= n and n > 0")
    tail = (1 - confidence) / 2
    low = 0.0 if successes == 0 else float(beta.ppf(tail, successes, n - successes + 1))
    high = 1.0 if successes == n else float(beta.ppf(1 - tail, successes + 1, n - successes))
    return low, high
