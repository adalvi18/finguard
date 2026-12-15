"""Reproduce the original paper's evaluation to show why its numbers were too good.

    python -m finguard.fraud.leakage --data data/creditcard.csv

The paper oversampled with SMOTE on the *whole* dataset and then split randomly,
so the test set was 50% fraud and full of synthetic points interpolated from
training frauds. This script runs that flawed protocol next to the correct one
with the same Random Forest, so the gap is visible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from . import data as D
from .evaluate import ranking_metrics, threshold_metrics
from .models import build


def leaky(df: pd.DataFrame, seed: int = 42, n_jobs: int = -1) -> dict:
    X, y = df[D.FEATURES], df[D.TARGET]
    X_bal, y_bal = SMOTE(random_state=seed).fit_resample(X, y)  # resample BEFORE split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_bal, y_bal, test_size=0.3, stratify=y_bal, random_state=seed
    )
    clf = RandomForestClassifier(n_estimators=100, n_jobs=n_jobs, random_state=seed)
    clf.fit(X_tr, y_tr)
    scores = clf.predict_proba(X_te)[:, 1]
    return {**ranking_metrics(y_te.to_numpy(), scores),
            **threshold_metrics(y_te.to_numpy(), scores, 0.3),
            "test_rows": len(y_te), "test_frauds": int(y_te.sum())}


def correct(df: pd.DataFrame, seed: int = 42, n_jobs: int = -1) -> dict:
    split = D.time_split(df)
    X_tr = pd.concat([split.train, split.val])  # no tuning here, so use train+val
    pipe = build("random_forest", "smote", seed=seed, n_jobs=n_jobs)
    pipe.fit(X_tr[D.FEATURES], X_tr[D.TARGET])
    y_te = split.test[D.TARGET].to_numpy()
    scores = pipe.predict_proba(split.test[D.FEATURES])[:, 1]
    return {**ranking_metrics(y_te, scores), **threshold_metrics(y_te, scores, 0.3),
            "test_rows": len(y_te), "test_frauds": int(y_te.sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    ap.add_argument("--out", type=Path, default=Path("reports"))
    args = ap.parse_args()
    df = D.add_features(D.load(args.data))

    cols = ["test_rows", "test_frauds", "pr_auc", "roc_auc", "precision", "recall", "f1", "fn"]
    print("Running the paper's protocol (SMOTE before a random split)...")
    bad = leaky(df)
    print("Running the corrected protocol (time split, SMOTE inside training)...")
    good = correct(df)
    table = pd.DataFrame([bad, good], index=["paper (leaky)", "corrected"])[cols]
    print("\n" + table.to_string(float_format=lambda v: f"{v:.4f}"))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "leakage_comparison.json").write_text(
        json.dumps({"paper_leaky": bad, "corrected": good}, indent=2))


if __name__ == "__main__":
    main()
