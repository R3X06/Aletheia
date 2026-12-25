import numpy as np
import pytest

from labelbudget.evaluate.evaluator import (
    CellResult,
    evaluate_cell,
    smallest_budget_reaching,
    violated_domain_share,
)
from labelbudget.evaluate.simulate import (
    SHIFTED_INTERCEPT,
    TYPICAL_INTERCEPT,
    flat_domain,
    logistic_domain,
)
from labelbudget.methods.base import (
    Decision,
    DomainData,
    FloatArray,
    LabelOracle,
    SourceData,
    ThresholdMethod,
)
from labelbudget.methods.fixed_test import FixedThenTest
from labelbudget.methods.m1_global import GlobalThreshold
from labelbudget.methods.m2_domain import PerDomain
from labelbudget.methods.m3_transfer import TransferThenTest

ALPHA = DELTA = 0.05
SOURCE = SourceData(
    tuple(
        logistic_domain(f"s{i}", TYPICAL_INTERCEPT, 1000, np.random.default_rng(i))
        for i in range(4)
    )
)
JUST_ABOVE = flat_domain("just_above", 0.051, 10_000)


def run(method: ThresholdMethod, target: DomainData, budget: int, reps: int = 1000) -> CellResult:
    rng = np.random.default_rng(budget)
    return evaluate_cell(method, SOURCE, target, budget, ALPHA, DELTA, reps, rng)


class NaivePick:
    """Deliberately invalid: trusts the empirical risk of a few labels."""

    name = "naive"
    uses_target_labels = True

    def select(
        self,
        source: SourceData,
        target_scores: FloatArray,
        label_oracle: LabelOracle,
        budget: int,
        alpha: float,
        delta: float,
        rng: np.random.Generator,
    ) -> Decision:
        draw = label_oracle.draw(budget)
        ok = draw.errors.mean() <= alpha
        return Decision(float(target_scores.min()) if ok else None, label_oracle.used)


def test_flat_domain_is_just_above_the_limit_at_every_threshold() -> None:
    assert (JUST_ABOVE.curve.risks >= 0.051 - 1e-12).all()
    assert JUST_ABOVE.errors.mean() == pytest.approx(0.051)


@pytest.mark.parametrize("budget", [59, 100, 200, 400])
@pytest.mark.parametrize("method", [PerDomain(), TransferThenTest(), FixedThenTest()])
def test_violation_rate_when_risk_is_just_above_the_limit(
    method: ThresholdMethod, budget: int
) -> None:
    cell = run(method, JUST_ABOVE, budget, reps=4000)
    assert cell.violation_interval is not None
    assert cell.violation_interval[0] <= DELTA
    assert cell.violation_rate == cell.certification_rate  # every certification is wrong here


@pytest.mark.parametrize("intercept", [SHIFTED_INTERCEPT, TYPICAL_INTERCEPT])
@pytest.mark.parametrize("method", [PerDomain(), TransferThenTest(), FixedThenTest()])
def test_violation_rate_when_only_some_thresholds_are_safe(
    method: ThresholdMethod, intercept: float
) -> None:
    target = logistic_domain("t", intercept, 1000, np.random.default_rng(99))
    cell = run(method, target, 400, reps=2000)
    assert cell.violation_interval is not None
    assert cell.violation_interval[0] <= DELTA


def test_evaluator_catches_an_invalid_method() -> None:
    cell = run(NaivePick(), JUST_ABOVE, 100)
    assert cell.violation_interval is not None
    assert cell.violation_interval[0] > DELTA


@pytest.mark.parametrize(
    ("n", "risk", "expected"),
    [(59, 0.01, 0.55), (100, 0.02, 0.40), (200, 0.02, 0.63), (400, 0.03, 0.58)],
)
def test_transfer_certifies_as_often_as_the_plan_table(
    n: int, risk: float, expected: float
) -> None:
    cell = run(TransferThenTest(), flat_domain("t", risk, 100_000), n, reps=4000)
    assert cell.certification_rate == pytest.approx(expected, abs=0.03)


def test_known_population_metrics() -> None:
    # Ten questions, the lowest-scoring two wrong: best coverage within the limit is 80%.
    target = DomainData("t", np.arange(10) / 10, np.arange(10) < 2)
    source = SourceData((target,))
    rng = np.random.default_rng(0)
    cell = evaluate_cell(GlobalThreshold(), source, target, 0, ALPHA, DELTA, 1000, rng)
    assert cell.oracle_coverage == cell.mean_coverage == 0.8
    assert cell.violations == 0
    assert cell.repetitions == 1
    assert cell.violation_interval is None


def test_same_seed_gives_same_result() -> None:
    target = logistic_domain("t", TYPICAL_INTERCEPT, 1000, np.random.default_rng(5))
    assert run(PerDomain(), target, 400, 50) == run(PerDomain(), target, 400, 50)


def make_cell(**changes: object) -> CellResult:
    values: dict[str, object] = {
        "method": "m", "domain": "d", "budget": 0, "repetitions": 1, "max_labels_used": 0,
        "violations": 0, "violation_rate": 0.0, "violation_interval": None,
        "certification_rate": 0.0, "mean_coverage": 0.0, "mean_risk_when_certified": None,
        "oracle_coverage": 0.6,
    }  # fmt: skip
    return CellResult.model_validate(values | changes)


def test_smallest_budget_reaching_share_of_oracle() -> None:
    cells = [make_cell(budget=b, mean_coverage=c) for b, c in [(0, 0.0), (100, 0.3), (200, 0.5)]]
    assert smallest_budget_reaching(cells, 0.5) == 100
    assert smallest_budget_reaching(cells, 0.8) == 200
    assert smallest_budget_reaching(cells, 0.9) is None


def test_global_uncertainty_is_across_domains() -> None:
    cells = [make_cell(domain=f"d{i}", violations=int(i < 5)) for i in range(10)]
    share, interval = violated_domain_share(cells)
    assert share == 0.5
    assert interval == pytest.approx((0.18709, 0.81291), abs=1e-5)
