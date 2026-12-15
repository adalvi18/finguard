"""Model zoo: every (model, imbalance strategy) pair is one imblearn Pipeline.

Putting SMOTE inside the pipeline guarantees it runs on training data only:
imblearn skips samplers at predict time, so validation and test rows are never
resampled or synthesized.
"""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODELS = ("logreg", "random_forest", "xgboost")
STRATEGIES = ("none", "class_weight", "smote")

# Oversample frauds to 10% of the majority instead of 1:1. A full balance creates
# hundreds of thousands of synthetic points from ~300 real ones, which mostly adds noise.
SMOTE_RATIO = 0.1


def _estimator(model: str, strategy: str, pos_weight: float, seed: int, n_jobs: int):
    weighted = strategy == "class_weight"
    if model == "logreg":
        return LogisticRegression(
            max_iter=2000, alpha=10.0, class_weight="balanced" if weighted else None
        )
    if model == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=n_jobs,
            random_state=seed,
        )
    if model == "xgboost":
        return XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1,
            scale_pos_weight=pos_weight if weighted else 1.0,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=n_jobs,
            random_state=seed,
        )
    raise ValueError(f"unknown model {model!r}; choose from {MODELS}")


def build(
    model: str, strategy: str, pos_weight: float = 1.0, seed: int = 42, n_jobs: int = -1
) -> Pipeline:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    steps = [("scale", StandardScaler())]
    if strategy == "smote":
        steps.append(("smote", SMOTE(sampling_strategy=SMOTE_RATIO, random_state=seed)))
    steps.append(("clf", _estimator(model, strategy, pos_weight, seed, n_jobs)))
    return Pipeline(steps)
