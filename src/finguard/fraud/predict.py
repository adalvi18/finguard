"""Score transactions with a saved model and attach reason codes."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from . import data as D
from .explain import explainer_for, reason_codes, shap_values


class FraudScorer:
    def __init__(self, path: str | Path = "artifacts/fraud_model.joblib"):
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.calibrator = bundle["calibrator"]
        self.threshold: float = bundle["threshold"]
        self.rule: str = bundle["rule"]
        self.review_cost: float = bundle["review_cost"]
        self.features: list[str] = bundle["features"]
        self.candidate: str = bundle["candidate"]
        self._explainer = None

    def score(self, raw: pd.DataFrame, explain: bool = True, top_k: int = 3) -> pd.DataFrame:
        """raw: rows with the dataset's columns (Time, V1..V28, Amount)."""
        X = D.add_features(raw)[self.features]
        out = pd.DataFrame(index=raw.index)
        scores = self.pipeline.predict_proba(X)[:, 1]
        out["fraud_probability"] = self.calibrator.transform(scores)
        out["expected_loss"] = out["fraud_probability"] * raw["Amount"]
        if self.rule == "amount_aware":
            out["flagged"] = out["expected_loss"] >= self.review_cost
        else:
            out["flagged"] = scores >= self.threshold
        if explain:
            if self._explainer is None:
                self._explainer = explainer_for(self.pipeline, X)
            out["reasons"] = reason_codes(shap_values(self.pipeline, self._explainer, X), top_k)
        return out
