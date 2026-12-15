"""Per-transaction reason codes with SHAP.

A fraud flag a human can't act on is useless: analysts need to know *why*,
and in lending/payments regulators often require the reasons to be recorded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def _transform(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Apply every pre-processing step, skipping samplers (they only act at fit time)."""
    data = X
    for _, step in pipeline.steps[:-1]:
        if hasattr(step, "fit_resample"):
            continue
        data = step.transform(data)
    return pd.DataFrame(np.asarray(data), columns=X.columns, index=X.index)


def explainer_for(pipeline, background: pd.DataFrame):
    clf = pipeline.steps[-1][1]
    bg = _transform(pipeline, background)
    if hasattr(clf, "coef_"):
        return shap.LinearExplainer(clf, bg)
    return shap.TreeExplainer(clf)


def shap_values(pipeline, explainer, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP contributions towards the fraud class, one column per feature."""
    values = explainer.shap_values(_transform(pipeline, X))
    if isinstance(values, list):  # older shap: one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:  # newer shap on sklearn forests: (n, features, classes)
        values = values[:, :, 1]
    return pd.DataFrame(values, columns=X.columns, index=X.index)


def reason_codes(contributions: pd.DataFrame, top_k: int = 3) -> list[list[dict]]:
    """The top_k features pushing each transaction towards 'fraud'."""
    out = []
    for _, row in contributions.iterrows():
        top = row[row > 0].sort_values(ascending=False).head(top_k)
        out.append([{"feature": f, "contribution": round(float(v), 4)} for f, v in top.items()])
    return out
