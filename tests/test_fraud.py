import numpy as np
import pandas as pd
import pytest

from finguard.fraud import data as D
from finguard.fraud.calibrate import PlattCalibrator
from finguard.fraud.evaluate import (
    best_threshold,
    bootstrap_ci,
    cost_curve,
    decision_cost,
    paired_pr_auc_diff,
    recall_at_precision,
)
from finguard.fraud.models import build
from finguard.fraud.predict import FraudScorer
from finguard.fraud.synthetic import make_fake
from finguard.fraud.train import run


@pytest.fixture(scope="module")
def fake():
    return make_fake(n=8000, fraud_rate=0.02)


def test_time_split_is_chronological_and_disjoint(fake):
    s = D.time_split(D.add_features(fake))
    assert s.train["Time"].max() <= s.val["Time"].min()
    assert s.val["Time"].max() <= s.test["Time"].min()
    assert len(s.train) + len(s.val) + len(s.test) == len(fake)


def test_test_set_keeps_natural_fraud_rate(fake):
    s = D.time_split(D.add_features(fake))
    assert s.test["Class"].mean() < 0.1  # nothing was oversampled into it


def test_smote_does_not_touch_scoring_data(fake):
    s = D.time_split(D.add_features(fake))
    pipe = build("logreg", "smote")
    pipe.fit(s.train[D.FEATURES], s.train["Class"])
    assert len(pipe.predict_proba(s.test[D.FEATURES])) == len(s.test)


def test_cost_curve_tradeoff():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.6, 0.7, 0.9])
    amounts = np.array([10, 10, 10, 500, 100])
    curve = cost_curve(y, scores, amounts, review_cost=5, thresholds=np.array([0.05, 0.65, 0.95]))
    # 0.05: flag all 5 -> 25 review; 0.65: flag 2 -> 10; 0.95: miss 600
    assert curve["total_cost"].tolist() == [25, 10, 600]
    assert best_threshold(curve) == 0.65


def test_recall_at_precision():
    y = np.array([1, 1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.1])
    assert recall_at_precision(y, scores, 1.0) == pytest.approx(2 / 3)


def test_end_to_end(tmp_path, fake):
    result = run(fake, tmp_path, models=["logreg", "xgboost"],
                 strategies=["none", "smote"], n_jobs=1, n_boot=50)
    assert result["test"]["pr_auc"] > 0.5
    for f in ["comparison.csv", "test_metrics.json", "pr_curves_val.png",
              "cost_curve_val.png", "shap_importance.png"]:
        assert (tmp_path / "reports" / f).exists()

    scorer = FraudScorer(tmp_path / "artifacts" / "fraud_model.joblib")
    raw = fake.drop(columns="Class").head(20)
    out = scorer.score(raw)
    assert set(out.columns) == {"fraud_probability", "expected_loss", "flagged", "reasons"}
    assert out["fraud_probability"].between(0, 1).all()
    ci = result["test"]["ci95"]["pr_auc"]
    assert ci[0] <= result["test"]["pr_auc"] <= ci[1]
    assert isinstance(out["reasons"].iloc[0], list)


def test_load_rejects_wrong_schema(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        D.load(p)


def test_platt_fixes_overconfident_scores():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0, 0.2, 50_000)
    y = (rng.random(50_000) < true_p).astype(int)
    overconfident = true_p ** 0.3  # monotonic distortion, ranks unchanged
    cal = PlattCalibrator().fit(overconfident, y).transform(overconfident)
    assert abs(cal.mean() - y.mean()) < 0.01
    assert abs(overconfident.mean() - y.mean()) > 0.3
    assert (np.argsort(cal) == np.argsort(overconfident)).all()


def test_decision_cost_counts():
    y = np.array([1, 1, 0, 0])
    flagged = np.array([True, False, True, False])
    m = decision_cost(y, flagged, np.array([100, 40, 10, 10]), review_cost=5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["total_cost"] == 40 + 2 * 5


def test_bootstrap_keeps_fraud_count_and_brackets_estimate():
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.02).astype(int)
    seen = bootstrap_ci(y, {"n_fraud": lambda i: y[i].sum()}, n_boot=30)
    assert seen["n_fraud"] == (y.sum(), y.sum())  # stratified: fraud count fixed

    scores = y + rng.normal(scale=0.8, size=len(y))
    lo, hi = bootstrap_ci(y, {"m": lambda i: scores[i].mean()}, n_boot=200)["m"]
    assert lo < scores.mean() < hi


def test_paired_diff_detects_better_model():
    rng = np.random.default_rng(2)
    y = (rng.random(20_000) < 0.01).astype(int)
    good = y * 2 + rng.normal(size=len(y))
    bad = y * 0.3 + rng.normal(size=len(y))
    d = paired_pr_auc_diff(y, good, bad, n_boot=100)
    assert d["lo"] > 0
