import numpy as np
import pytest
from scipy.stats import binom

from labelbudget.methods.stats import exact_interval, holm_reject, risk_p_value


def errors_allowed(n: int, alpha: float = 0.05, delta: float = 0.05) -> int:
    """Most errors that still certify; -1 if none do."""
    return int((risk_p_value(np.arange(n + 1), n, alpha) <= delta).sum()) - 1


# PLAN.md section 6: labels, errors allowed, chance of certifying at true risk 1%, 2%, 3%.
PLAN_TABLE = [
    (58, -1, ("0%", "0%", "0%")),
    (59, 0, ("55%", "30%", "17%")),
    (100, 1, ("74%", "40%", "19%")),
    (200, 4, ("95%", "63%", "28%")),
    (400, 12, (">99%", "94%", "58%")),
]


@pytest.mark.parametrize(("n", "allowed", "chances"), PLAN_TABLE)
def test_plan_table(n: int, allowed: int, chances: tuple[str, ...]) -> None:
    assert errors_allowed(n) == allowed
    for risk, expected in zip((0.01, 0.02, 0.03), chances, strict=True):
        chance = binom.cdf(allowed, n, risk)
        assert (">99%" if chance > 0.995 else f"{chance:.0%}") == expected


def test_nothing_certifies_below_59_labels() -> None:
    assert all(errors_allowed(n) == -1 for n in range(59))


def test_single_test_is_exactly_valid_at_the_limit() -> None:
    # Certification only gets less likely as risk rises, so the limit itself is the worst case.
    for n in range(1, 401):
        assert binom.cdf(errors_allowed(n), n, 0.05) <= 0.05


def test_p_value_matches_scipy_and_is_one_without_data() -> None:
    assert risk_p_value(3, 80, 0.05) == pytest.approx(binom.cdf(3, 80, 0.05))
    assert risk_p_value(0, 0, 0.05) == 1.0


def test_holm_worked_examples() -> None:
    # Limits are 0.0125, 0.0167, 0.025, 0.05: 0.03 fails at the third step and stops the rest.
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert holm_reject(p, 0.05).tolist() == [True, False, False, True]
    assert not holm_reject(np.array([0.02, 0.03, 0.04]), 0.05).any()


def test_exact_interval_known_values() -> None:
    assert exact_interval(0, 10) == (0.0, pytest.approx(0.30850, abs=1e-5))
    assert exact_interval(5, 10) == pytest.approx((0.18709, 0.81291), abs=1e-5)
