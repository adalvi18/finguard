"""A small fake dataset with the same schema as the ULB data, for tests and CI only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PCA_COLS


def make_fake(n: int = 20_000, fraud_rate: float = 0.01, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, len(PCA_COLS)))
    # Give a few components real signal, like V14/V10/V12 in the real data.
    for col, shift in ((13, -3.0), (9, -2.0), (11, -2.0), (3, 1.5)):
        X[:, col] += shift * y + rng.normal(scale=0.5, size=n) * y
    df = pd.DataFrame(X, columns=PCA_COLS)
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n)))
    df["Amount"] = np.round(rng.lognormal(3.5, 1.2, n), 2)
    df["Class"] = y
    return df
