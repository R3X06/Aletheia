"""One score in [0, 1] from a regularised logistic regression, fitted on source domains only."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from labelbudget.methods.base import BoolArray, FloatArray


@dataclass(frozen=True)
class FeatureTable:
    features: FloatArray  # one row per question
    correct: BoolArray


def fit(sources: Mapping[str, FeatureTable]) -> Pipeline:
    """Predict correctness, with every source domain given equal total weight."""
    x = np.concatenate([t.features for t in sources.values()])
    y = np.concatenate([t.correct for t in sources.values()])
    weights = np.concatenate(
        [np.full(len(t.correct), 1 / len(t.correct)) for t in sources.values()]
    )
    weights *= len(y) / weights.sum()  # mean weight 1, so regularisation keeps its meaning
    # The default is an L2 penalty of strength 1 in every version. It is not passed by name because
    # scikit-learn 1.10 renamed it from C to alpha, and Python 3.11 can only install 1.9.
    model = make_pipeline(StandardScaler(), LogisticRegression())
    return model.fit(
        x, y, standardscaler__sample_weight=weights, logisticregression__sample_weight=weights
    )


def predict(model: Pipeline, features: FloatArray) -> FloatArray:
    return model.predict_proba(features)[:, 1]


def held_out_scores(tables: Mapping[str, FeatureTable], held_out: str) -> FloatArray:
    """Scores for one domain from a model that never sees its labels."""
    sources = {name: t for name, t in tables.items() if name != held_out}
    if not sources:
        raise ValueError("need at least one source domain")
    return predict(fit(sources), tables[held_out].features)


def cross_fitted_source_scores(
    tables: Mapping[str, FeatureTable], held_out: str
) -> dict[str, FloatArray]:
    """Each source domain scored by a model trained on the other source domains only."""
    sources = {name: t for name, t in tables.items() if name != held_out}
    if len(sources) < 2:
        raise ValueError("cross-fitting needs at least two source domains")
    return {name: held_out_scores(sources, name) for name in sources}
