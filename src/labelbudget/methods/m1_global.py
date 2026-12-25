"""M1. One threshold from the pooled source domains, using no target labels."""

import numpy as np

from labelbudget.methods.base import Decision, FloatArray, LabelOracle, SourceData


class GlobalThreshold:
    name = "m1_global"
    uses_target_labels = False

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
        return Decision(source.pooled_curve.lowest_threshold(alpha), labels_used=0)
