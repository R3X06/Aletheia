"""M2. Target labels only: a fixed coverage grid with exact tests and a Holm correction."""

import numpy as np

from labelbudget.methods.base import Decision, FloatArray, LabelOracle, SourceData
from labelbudget.methods.stats import holm_reject, risk_p_value
from labelbudget.methods.threshold import coverage_thresholds

COVERAGE_GRID = (1.0, 0.8, 0.6, 0.4, 0.2)


class PerDomain:
    name = "m2_domain"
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
        grid = coverage_thresholds(target_scores, COVERAGE_GRID)
        labels = label_oracle.draw(budget)
        accepted = labels.scores >= grid[:, None]
        p_values = risk_p_value((accepted & labels.errors).sum(axis=1), accepted.sum(axis=1), alpha)
        certified = grid[holm_reject(p_values, delta)]
        threshold = float(certified.min()) if certified.size else None
        return Decision(threshold, label_oracle.used, {"grid": grid, "p_values": p_values})
