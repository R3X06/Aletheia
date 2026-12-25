"""Repeats label draws and scores each decision against the exact population risk."""

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel

from labelbudget.methods.base import (
    RISK_TOLERANCE,
    DomainData,
    LabelOracle,
    SourceData,
    ThresholdMethod,
)
from labelbudget.methods.stats import exact_interval


class CellResult(BaseModel):
    """One method on one held-out domain at one budget."""

    method: str
    domain: str
    budget: int
    repetitions: int
    max_labels_used: int
    violations: int
    violation_rate: float
    # None for methods without label randomness; see violated_domain_share.
    violation_interval: tuple[float, float] | None
    certification_rate: float
    mean_coverage: float
    mean_risk_when_certified: float | None
    oracle_coverage: float


def coverage_and_risk(target: DomainData, threshold: float | None) -> tuple[float, float | None]:
    """Exact coverage and selective risk; risk is None when nothing is accepted."""
    if threshold is None:
        return 0.0, None
    accepted = target.scores >= threshold
    if not accepted.any():
        return 0.0, None
    return float(accepted.mean()), float(target.errors[accepted].mean())


def evaluate_cell(
    method: ThresholdMethod,
    source: SourceData,
    target: DomainData,
    budget: int,
    alpha: float,
    delta: float,
    repetitions: int,
    rng: np.random.Generator,
) -> CellResult:
    # Without target labels every repetition would be identical.
    repetitions = repetitions if method.uses_target_labels else 1
    oracle_rng, method_rng = rng.spawn(2)
    coverages: list[float] = []
    certified_risks: list[float] = []
    # Repetitions share a few thresholds, so each one's exact risk is computed once.
    known: dict[float | None, tuple[float, float | None]] = {}
    violations = max_used = certified = 0
    for _ in range(repetitions):
        oracle = LabelOracle(target, budget, oracle_rng)
        decision = method.select(source, target.scores, oracle, budget, alpha, delta, method_rng)
        if decision.threshold not in known:
            known[decision.threshold] = coverage_and_risk(target, decision.threshold)
        coverage, risk = known[decision.threshold]
        max_used = max(max_used, oracle.used)
        coverages.append(coverage)
        certified += decision.threshold is not None
        if risk is not None:
            certified_risks.append(risk)
            violations += risk > alpha + RISK_TOLERANCE
    best = target.curve.lowest_threshold(alpha)
    return CellResult(
        method=method.name,
        domain=target.name,
        budget=budget,
        repetitions=repetitions,
        max_labels_used=max_used,
        violations=violations,
        violation_rate=violations / repetitions,
        violation_interval=(
            exact_interval(violations, repetitions) if method.uses_target_labels else None
        ),
        certification_rate=certified / repetitions,
        mean_coverage=float(np.mean(coverages)),
        mean_risk_when_certified=float(np.mean(certified_risks)) if certified_risks else None,
        oracle_coverage=coverage_and_risk(target, best)[0],
    )


def smallest_budget_reaching(cells: Sequence[CellResult], share: float) -> int | None:
    """Smallest budget whose mean coverage reaches this share of oracle coverage.

    Expects the cells of one method on one domain.
    """
    if len({(c.method, c.domain) for c in cells}) != 1:
        raise ValueError("expected cells from one method and one domain")
    reached = [
        c.budget
        for c in cells
        if c.oracle_coverage > 0 and c.mean_coverage >= share * c.oracle_coverage
    ]
    return min(reached, default=None)


def violated_domain_share(cells: Sequence[CellResult]) -> tuple[float, tuple[float, float]]:
    """Share of domains violated, with an exact interval across domains.

    For methods without label randomness; expects one cell per domain. Held-out runs share
    source domains, so treating them as independent makes the interval approximate.
    """
    if any(c.repetitions != 1 for c in cells) or len({c.domain for c in cells}) != len(cells):
        raise ValueError("expected one deterministic cell per domain")
    violated = sum(c.violations for c in cells)
    return violated / len(cells), exact_interval(violated, len(cells))
