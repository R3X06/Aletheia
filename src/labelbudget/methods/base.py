"""Shared types: labelled domains, the label oracle and the method interface.

A question is accepted when its score is at or above the threshold.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

# Guards comparisons such as 3/60 <= 0.05 against floating-point rounding.
RISK_TOLERANCE = 1e-12


@dataclass(frozen=True)
class RiskCurve:
    """Selective risk at every distinct score, from the highest threshold to the lowest."""

    thresholds: FloatArray
    risks: FloatArray

    def lowest_threshold(self, max_risk: float) -> float | None:
        allowed = np.flatnonzero(self.risks <= max_risk + RISK_TOLERANCE)
        return float(self.thresholds[allowed[-1]]) if allowed.size else None


def risk_curve(scores: FloatArray, errors: BoolArray, weights: FloatArray) -> RiskCurve:
    order = np.argsort(-scores, kind="stable")
    scores, errors, weights = scores[order], errors[order], weights[order]
    risks = np.cumsum(weights * errors) / np.cumsum(weights)
    # Tied scores are accepted together, so only the last of each tie is a real threshold.
    last_of_tie = np.append(scores[1:] != scores[:-1], True)
    return RiskCurve(scores[last_of_tie], risks[last_of_tie])


@dataclass(frozen=True)
class DomainData:
    """Scores and graded errors for every question of one domain."""

    name: str
    scores: FloatArray
    errors: BoolArray

    def __post_init__(self) -> None:
        if self.scores.ndim != 1 or self.scores.shape != self.errors.shape or not self.scores.size:
            raise ValueError(f"{self.name}: scores and errors must be non-empty and equal length")
        if self.errors.dtype != np.bool_:
            raise ValueError(f"{self.name}: errors must be boolean")
        if not np.isfinite(self.scores).all():
            raise ValueError(f"{self.name}: scores must be finite")

    @cached_property
    def curve(self) -> RiskCurve:
        return risk_curve(self.scores, self.errors, np.ones(self.scores.size))


@dataclass(frozen=True)
class SourceData:
    """Labelled data from the other domains."""

    domains: tuple[DomainData, ...]

    @cached_property
    def pooled_curve(self) -> RiskCurve:
        """Risk curve with every domain given equal total weight."""
        return risk_curve(
            np.concatenate([d.scores for d in self.domains]),
            np.concatenate([d.errors for d in self.domains]),
            np.concatenate([np.full(d.scores.size, 1 / d.scores.size) for d in self.domains]),
        )


class BudgetExceededError(RuntimeError):
    """A method asked for more labels than its budget allows."""


@dataclass(frozen=True)
class LabelDraw:
    scores: FloatArray
    errors: BoolArray


class LabelOracle:
    """Draws labelled questions independently with replacement. Every draw costs one label."""

    def __init__(self, population: DomainData, budget: int, rng: np.random.Generator) -> None:
        if budget < 0:
            raise ValueError("budget must not be negative")
        self._population = population
        self._budget = budget
        self._rng = rng
        self._used = 0

    @property
    def used(self) -> int:
        return self._used

    def draw(self, n: int, min_score: float | None = None) -> LabelDraw:
        """Draw n labels, optionally only from questions scoring at or above min_score."""
        if n < 0:
            raise ValueError("cannot draw a negative number of labels")
        if self._used + n > self._budget:
            raise BudgetExceededError(f"{self._used} used + {n} requested > {self._budget}")
        scores = self._population.scores
        if min_score is None:
            chosen = self._rng.integers(scores.size, size=n)
        else:
            eligible = np.flatnonzero(scores >= min_score)
            if not eligible.size:
                raise ValueError("no question scores at or above min_score")
            chosen = eligible[self._rng.integers(eligible.size, size=n)]
        self._used += n
        return LabelDraw(scores[chosen], self._population.errors[chosen])


@dataclass(frozen=True)
class Decision:
    threshold: float | None  # None means refuse everything
    labels_used: int
    diagnostics: Mapping[str, object] = field(default_factory=dict)


class ThresholdMethod(Protocol):
    name: str
    uses_target_labels: bool

    def select(
        self,
        source: SourceData,
        target_scores: FloatArray,
        label_oracle: LabelOracle,
        budget: int,
        alpha: float,
        delta: float,
        rng: np.random.Generator,
    ) -> Decision: ...
