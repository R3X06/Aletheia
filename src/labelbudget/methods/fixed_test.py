"""Baseline. Like M3, but the candidate is a fixed target quantile, so no source data is used."""

import numpy as np

from labelbudget.methods.base import Decision, FloatArray, LabelOracle, SourceData
from labelbudget.methods.threshold import certify_single, coverage_thresholds

FIXED_COVERAGE = 0.5


class FixedThenTest:
    name = "fixed_test"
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
        candidate = float(coverage_thresholds(target_scores, (FIXED_COVERAGE,))[0])
        return certify_single(candidate, label_oracle, budget, alpha, delta)
