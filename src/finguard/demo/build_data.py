"""Precompute what the Streamlit demo shows, so it runs without the 150 MB dataset.

    python -m finguard.demo.build_data

Writes app/data/test_scores.csv.gz (every test-period transaction with its calibrated
fraud probability) and app/data/reasons.json (SHAP reason codes for the riskiest ones).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from finguard.fraud import data as D
from finguard.fraud.explain import explainer_for, shap_values

REASON_FLOOR = 0.001  # explain every transaction at or above this probability


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    ap.add_argument("--model", type=Path, default=Path("artifacts/fraud_model.joblib"))
    ap.add_argument("--out", type=Path, default=Path("app/data"))
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    pipe, cal = bundle["pipeline"], bundle["calibrator"]
    split = D.time_split(D.add_features(D.load(args.data)))
    test = split.test.reset_index(drop=True)
    X = test[D.FEATURES]
    prob = cal.transform(pipe.predict_proba(X)[:, 1])

    args.out.mkdir(parents=True, exist_ok=True)
    scores = test[["Time", "Amount", "Class"]].copy()
    scores["prob"] = np.round(prob, 6)
    scores.to_csv(args.out / "test_scores.csv.gz", index_label="id", compression="gzip")

    # "Typical" = median among legitimate training transactions, for plain-language reasons.
    legit = split.train[split.train[D.TARGET] == 0][D.FEATURES]
    typical = legit.median()
    risky = test.index[prob >= REASON_FLOOR]
    explainer = explainer_for(pipe, legit.sample(1000, random_state=0))
    contrib = shap_values(pipe, explainer, X.loc[risky])
    reasons = {}
    for i, row in contrib.iterrows():
        top = row.reindex(row.abs().sort_values(ascending=False).index).head(6)
        reasons[int(i)] = [
            {"feature": f, "shap": round(float(v), 4),
             "value": round(float(X.at[i, f]), 3), "typical": round(float(typical[f]), 3)}
            for f, v in top.items()
        ]
    (args.out / "reasons.json").write_text(json.dumps(reasons))

    meta = {"candidate": bundle["candidate"], "review_cost": bundle["review_cost"],
            "deployed_threshold_prob": float(cal.transform(np.array([bundle["threshold"]]))[0]),
            "rule": bundle["rule"], "rows": int(len(test)), "frauds": int(test.Class.sum())}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(test):,} scored, {len(risky):,} explained -> {args.out}")


if __name__ == "__main__":
    main()
