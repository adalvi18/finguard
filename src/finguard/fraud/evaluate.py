"""Metrics that mean something at a 0.17% base rate, plus cost-based thresholding."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def recall_at_precision(y: np.ndarray, scores: np.ndarray, min_precision: float) -> float:
    """Best recall achievable while keeping precision >= min_precision."""
    precision, recall, _ = precision_recall_curve(y, scores)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def threshold_metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def ranking_metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "recall_at_p90": recall_at_precision(y, scores, 0.90),
        "recall_at_p80": recall_at_precision(y, scores, 0.80),
        "brier": float(brier_score_loss(y, scores)),
        "base_rate": float(np.mean(y)),
    }


def cost_curve(
    y: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    review_cost: float,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Expected business cost at each threshold.

    cost = (amount of fraud we miss) + review_cost * (number of alerts raised)

    Every alert costs an analyst's time, true or false; every missed fraud costs its
    transaction amount (a chargeback).
    """
    if thresholds is None:
        thresholds = np.round(np.linspace(0.01, 0.99, 99), 2)
    y = np.asarray(y)
    amounts = np.asarray(amounts, dtype=float)
    rows = []
    for t in thresholds:
        flagged = scores >= t
        missed = (~flagged) & (y == 1)
        n_alerts = int(flagged.sum())
        missed_amount = float(amounts[missed].sum())
        rows.append(
            {
                "threshold": float(t),
                "alerts": n_alerts,
                "false_positives": int((flagged & (y == 0)).sum()),
                "missed_frauds": int(missed.sum()),
                "missed_amount": missed_amount,
                "review_cost": review_cost * n_alerts,
                "total_cost": missed_amount + review_cost * n_alerts,
            }
        )
    return pd.DataFrame(rows)


def best_threshold(curve: pd.DataFrame) -> float:
    return float(curve.loc[curve["total_cost"].idxmin(), "threshold"])


def decision_cost(y: np.ndarray, flagged: np.ndarray, amounts: np.ndarray,
                  review_cost: float) -> dict:
    """Business cost of a set of decisions (any rule, not just a single threshold)."""
    y, flagged = np.asarray(y), np.asarray(flagged, dtype=bool)
    amounts = np.asarray(amounts, dtype=float)
    missed = (~flagged) & (y == 1)
    tp = int((flagged & (y == 1)).sum())
    n_alerts = int(flagged.sum())
    return {
        "alerts": n_alerts,
        "tp": tp,
        "fp": n_alerts - tp,
        "fn": int(missed.sum()),
        "precision": tp / n_alerts if n_alerts else 0.0,
        "recall": tp / int((y == 1).sum()) if (y == 1).any() else 0.0,
        "missed_amount": float(amounts[missed].sum()),
        "caught_amount": float(amounts[flagged & (y == 1)].sum()),
        "total_cost": float(amounts[missed].sum() + review_cost * n_alerts),
    }


def _stratified_indices(y: np.ndarray, n_boot: int, seed: int):
    """Resample frauds and legitimate rows separately so every replicate has the same
    number of frauds. With ~75 frauds, plain resampling would add noise from the
    fraud count itself."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def bootstrap_ci(
    y: np.ndarray,
    metrics: dict,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Percentile bootstrap CIs.

    metrics maps a name to a function of the resampled row indices, returning a float,
    so it can cover ranking metrics, thresholded metrics and costs alike.
    """
    y = np.asarray(y)
    draws = {name: [] for name in metrics}
    for idx in _stratified_indices(y, n_boot, seed):
        for name, fn in metrics.items():
            draws[name].append(fn(idx))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        name: (float(np.percentile(v, lo)), float(np.percentile(v, hi)))
        for name, v in draws.items()
    }


def paired_pr_auc_diff(
    y: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> dict:
    """PR-AUC(a) - PR-AUC(b) with a paired bootstrap CI (same rows for both models)."""
    y = np.asarray(y)
    diffs = [
        average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i])
        for i in _stratified_indices(y, n_boot, seed)
    ]
    return {
        "diff": float(average_precision_score(y, a) - average_precision_score(y, b)),
        "lo": float(np.percentile(diffs, 2.5)),
        "hi": float(np.percentile(diffs, 97.5)),
        "p_a_not_better": float(np.mean(np.asarray(diffs) <= 0)),
    }
