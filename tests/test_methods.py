import numpy as np
import pytest

from labelbudget.evaluate.simulate import METHODS, flat_domain, logistic_domain
from labelbudget.methods.base import (
    BudgetExceededError,
    DomainData,
    LabelOracle,
    SourceData,
    ThresholdMethod,
)
from labelbudget.methods.m1_global import GlobalThreshold
from labelbudget.methods.m3_transfer import TransferThenTest
from labelbudget.methods.threshold import coverage_thresholds


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def domain(scores: list[float], errors: list[int], name: str = "d") -> DomainData:
    return DomainData(name, np.array(scores), np.array(errors, dtype=bool))


def test_oracle_refuses_to_exceed_budget_and_draws_nothing() -> None:
    oracle = LabelOracle(flat_domain("d", 0.1, 50), 10, rng())
    oracle.draw(7)
    with pytest.raises(BudgetExceededError):
        oracle.draw(4)
    assert oracle.used == 7
    oracle.draw(3)
    with pytest.raises(BudgetExceededError):
        oracle.draw(1)


def test_oracle_counts_repeats_and_respects_min_score() -> None:
    oracle = LabelOracle(domain([0.1, 0.5, 0.9], [1, 1, 0]), 100, rng())
    draw = oracle.draw(100, min_score=0.5)
    assert oracle.used == 100  # only two distinct questions were eligible
    assert set(draw.scores) == {0.5, 0.9}


def test_oracle_rejects_negative_draws() -> None:
    # Otherwise a negative request would hand budget back.
    with pytest.raises(ValueError, match="negative"):
        LabelOracle(flat_domain("d", 0.1, 50), 10, rng()).draw(-1)


@pytest.mark.parametrize("method", METHODS, ids=lambda m: m.name)
@pytest.mark.parametrize("budget", [0, 1, 58, 59, 400])
def test_methods_stay_within_budget(method: ThresholdMethod, budget: int) -> None:
    source = SourceData((logistic_domain("s", -2.5, 500, rng(1)),))
    target = logistic_domain("t", -2.5, 500, rng(2))
    oracle = LabelOracle(target, budget, rng(3))
    decision = method.select(source, target.scores, oracle, budget, 0.05, 0.05, rng(4))
    assert decision.labels_used == oracle.used <= budget
    if method.uses_target_labels and budget < 59:
        assert decision.threshold is None


def test_lowest_threshold_treats_ties_together() -> None:
    # Accepting only the correct one of the two questions at 0.8 is impossible.
    assert domain([0.9, 0.8, 0.8], [0, 0, 1]).curve.lowest_threshold(0.05) == 0.9


def test_lowest_threshold_uses_lowest_even_if_risk_is_not_monotone() -> None:
    d = domain([0.9, 0.8, 0.7, 0.6], [1, 0, 0, 0])
    assert d.curve.lowest_threshold(0.25) == 0.6
    assert d.curve.lowest_threshold(0.05) is None


def test_global_weights_domains_equally() -> None:
    small = domain([0.9, 0.8], [0, 1], "small")
    large = domain([0.95] * 98 + [0.85] * 2, [0] * 100, "large")
    # Down to 0.8 the pooled risk is 1/102 by question but 1/4 by equally weighted domain.
    source = SourceData((small, large))
    decision = GlobalThreshold().select(
        source, small.scores, LabelOracle(small, 0, rng()), 0, 0.05, 0.05, rng()
    )
    assert decision.threshold == 0.85


@pytest.mark.parametrize(("coverage", "accepted"), [(1.0, 5), (0.6, 3), (0.5, 3), (0.2, 1)])
def test_coverage_threshold(coverage: float, accepted: int) -> None:
    scores = np.array([0.3, 0.1, 0.5, 0.2, 0.4])
    assert (scores >= coverage_thresholds(scores, (coverage,))[0]).sum() == accepted


def test_transfer_draws_only_above_its_one_candidate() -> None:
    # Errors exist only below the candidate, so drawing elsewhere would find some.
    source = SourceData((domain([0.9, 0.8, 0.3], [0, 0, 1]),))
    target = domain([0.9, 0.85, 0.5, 0.1], [0, 0, 1, 1])
    decision = TransferThenTest().select(
        source, target.scores, LabelOracle(target, 59, rng()), 59, 0.05, 0.05, rng()
    )
    assert decision.threshold == 0.8
    assert decision.diagnostics["errors"] == 0


def test_transfer_refuses_when_no_target_scores_reach_the_candidate() -> None:
    source = SourceData((domain([0.9, 0.3], [0, 1]),))
    target = domain([0.5, 0.4], [0, 0])
    decision = TransferThenTest().select(
        source, target.scores, LabelOracle(target, 100, rng()), 100, 0.05, 0.05, rng()
    )
    assert decision.threshold is None
    assert decision.labels_used == 0
