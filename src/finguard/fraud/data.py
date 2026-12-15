"""Loading, feature engineering and time-based splitting for the ULB credit card dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PCA_COLS = [f"V{i}" for i in range(1, 29)]
RAW_COLS = ["Time", *PCA_COLS, "Amount", "Class"]
FEATURES = [*PCA_COLS, "log_amount", "hour_sin", "hour_cos"]
TARGET = "Class"


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(RAW_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive model features from raw columns.

    `Time` is seconds since the first transaction. The raw value is useless out of
    sample (the test period has larger values than anything seen in training), so we
    keep only the time of day, encoded cyclically. `Amount` is heavy-tailed, so we log it.
    """
    out = df.copy()
    out["log_amount"] = np.log1p(out["Amount"])
    hour = (out["Time"] / 3600.0) % 24
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        rows = []
        for name, part in (("train", self.train), ("val", self.val), ("test", self.test)):
            rows.append(
                {
                    "split": name,
                    "rows": len(part),
                    "frauds": int(part[TARGET].sum()),
                    "fraud_rate_%": round(100 * part[TARGET].mean(), 3),
                    "time_start_h": round(part["Time"].min() / 3600, 1),
                    "time_end_h": round(part["Time"].max() / 3600, 1),
                }
            )
        return pd.DataFrame(rows)


def time_split(df: pd.DataFrame, val_frac: float = 0.2, test_frac: float = 0.2) -> Split:
    """Chronological split: train on the past, tune on the next slice, test on the last.

    This mirrors deployment (a model scores transactions that happen after it was
    trained) and keeps the test set at its natural fraud rate. No resampling happens
    here: oversampling belongs inside the training pipeline only.
    """
    if not 0 < val_frac < 1 or not 0 < test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be in (0, 1) and sum to < 1")
    ordered = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * (1 - val_frac - test_frac))
    val_end = int(n * (1 - test_frac))
    return Split(
        train=ordered.iloc[:train_end],
        val=ordered.iloc[train_end:val_end],
        test=ordered.iloc[val_end:],
    )
