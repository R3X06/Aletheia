"""M3. Pick one candidate from the source domains, then test it once on target labels."""

import numpy as np

from labelbudget.methods.base import Decision, FloatArray, LabelOracle, SourceData
from labelbudget.methods.threshold import certify_single

CANDIDATE_SOURCE_RISK = 0.02


class TransferThenTest:
    name = "m3_transfer"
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
        candidate = source.pooled_curve.lowest_threshold(CANDIDATE_SOURCE_RISK)
        if candidate is None or not (target_scores >= candidate).any():
            return Decision(None, label_oracle.used, {"candidate": candidate})
        return certify_single(candidate, label_oracle, budget, alpha, delta)
