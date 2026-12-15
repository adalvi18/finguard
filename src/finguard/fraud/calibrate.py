"""Platt scaling on the logit of the model score.

Class weighting (scale_pos_weight ~ 470) pushes XGBoost's scores towards 1, so a
"0.94" is nowhere near a 94% chance of fraud. We fit a 1-D logistic regression from
logit(score) to the label on the validation period. It is monotonic, so rankings
and PR-AUC don't change, but the outputs become usable as probabilities, which the
amount-aware decision rule needs.

Platt rather than isotonic: with ~60 validation frauds, isotonic regression would
overfit into a step function.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

_EPS = 1e-7


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


class PlattCalibrator:
    def fit(self, scores: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        self._lr = LogisticRegression().fit(_logit(scores), np.asarray(y))
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return self._lr.predict_proba(_logit(scores))[:, 1]

    @property
    def params(self) -> dict:
        return {"slope": float(self._lr.coef_[0, 0]), "intercept": float(self._lr.intercept_[0])}


def reliability_table(y: np.ndarray, p: np.ndarray) -> list[dict]:
    """Predicted vs observed fraud rate in log-spaced probability bins.

    Uniform bins are useless here: >99.8% of transactions sit below 0.01.
    """
    edges = np.array([0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0 + 1e-9])
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & (p < hi)
        if m.any():
            rows.append({"bin": f"[{lo:g}, {min(hi, 1):g})", "n": int(m.sum()),
                         "frauds": int(y[m].sum()), "mean_predicted": float(p[m].mean()),
                         "observed_rate": float(y[m].mean())})
    return rows


def plot_reliability(y: np.ndarray, raw: np.ndarray, calibrated: np.ndarray,
                     path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([1e-5, 1], [1e-5, 1], ls="--", c="grey", lw=1, label="perfect")
    for name, p, c in (("raw XGBoost score", raw, "#d1495b"),
                       ("calibrated", calibrated, "#3b6ea5")):
        t = [r for r in reliability_table(y, p) if r["frauds"] > 0]
        ax.plot([r["mean_predicted"] for r in t], [r["observed_rate"] for r in t],
                marker="o", c=c, label=name)
        for r in t:
            ax.annotate(f"n={r['n']}", (r["mean_predicted"], r["observed_rate"]),
                        fontsize=6, xytext=(3, -8), textcoords="offset points", c=c)
    ax.set(xscale="log", yscale="log", xlim=(1e-5, 1.2), ylim=(1e-5, 1.2),
           xlabel="Predicted fraud probability", ylabel="Observed fraud rate",
           title="Calibration on the test set")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
