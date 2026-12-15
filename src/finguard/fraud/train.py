"""Train and compare fraud models without leakage.

    python -m finguard.fraud.train --data data/creditcard.csv

1. Split chronologically into train / validation / test (test keeps the natural ~0.17% rate).
2. Fit every (model, imbalance strategy) pair on train; SMOTE runs inside the pipeline only.
3. Pick the model with the best validation PR-AUC.
4. Pick its alert threshold on validation by minimising expected cost, and fit a
   Platt calibrator on validation so scores become probabilities.
5. Choose between the fixed threshold and an amount-aware rule
   (flag when P(fraud) x amount >= review cost) by validation cost.
6. Score the untouched test set once, with stratified bootstrap CIs, and save the
   model, metrics and plots.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

from . import data as D  # noqa: E402
from .calibrate import PlattCalibrator, plot_reliability, reliability_table  # noqa: E402
from .evaluate import (  # noqa: E402
    best_threshold,
    bootstrap_ci,
    cost_curve,
    decision_cost,
    paired_pr_auc_diff,
    ranking_metrics,
    threshold_metrics,
)
from .explain import explainer_for, shap_values  # noqa: E402
from .models import MODELS, STRATEGIES, build  # noqa: E402


def compare(split: D.Split, models, strategies, seed: int, n_jobs: int):
    X_tr, y_tr = split.train[D.FEATURES], split.train[D.TARGET].to_numpy()
    X_va, y_va = split.val[D.FEATURES], split.val[D.TARGET].to_numpy()
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    rows, fitted, val_scores = [], {}, {}
    for model in models:
        for strategy in strategies:
            name = f"{model}+{strategy}"
            pipe = build(model, strategy, pos_weight=pos_weight, seed=seed, n_jobs=n_jobs)
            start = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            fit_s = time.perf_counter() - start
            scores = pipe.predict_proba(X_va)[:, 1]
            metrics = ranking_metrics(y_va, scores)
            rows.append({"candidate": name, "model": model, "strategy": strategy,
                         "fit_seconds": round(fit_s, 1), **metrics})
            fitted[name], val_scores[name] = pipe, scores
            print(f"  {name:<28} val PR-AUC={metrics['pr_auc']:.4f}  "
                  f"recall@P90={metrics['recall_at_p90']:.3f}  ({fit_s:.0f}s)")
    table = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    return table, fitted, val_scores


def _plot_pr(y_va, val_scores, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, scores in sorted(val_scores.items()):
        p, r, _ = precision_recall_curve(y_va, scores)
        ax.plot(r, p, lw=1.4, label=name)
    ax.axhline(y_va.mean(), ls="--", c="grey", lw=1, label=f"base rate {y_va.mean():.2%}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall on validation",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_cost(curve: pd.DataFrame, threshold: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(curve["threshold"], curve["missed_amount"], label="missed fraud amount")
    ax.plot(curve["threshold"], curve["review_cost"], label="review cost of alerts")
    ax.plot(curve["threshold"], curve["total_cost"], lw=2.2, c="black", label="total")
    ax.axvline(threshold, ls="--", c="crimson", label=f"chosen threshold {threshold:.2f}")
    ax.set(xlabel="Alert threshold", ylabel="Cost (EUR, validation period)",
           title="Choosing the threshold by expected cost")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_shap(contrib: pd.DataFrame, path: Path, top: int = 15) -> None:
    imp = contrib.abs().mean().sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(imp.index, imp.values, color="#3b6ea5")
    ax.set(xlabel="mean |SHAP value|", title="What drives the fraud score (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


RULES = ("fixed_threshold", "amount_aware")


def _decisions(raw, calibrated, amounts, threshold, review_cost) -> dict:
    return {
        "fixed_threshold": raw >= threshold,
        # Flag when the expected loss of letting it through exceeds the cost of a review.
        "amount_aware": calibrated * amounts >= review_cost,
    }


def run(
    df: pd.DataFrame,
    out_dir: Path = Path("."),
    models=MODELS,
    strategies=STRATEGIES,
    review_cost: float = 5.0,
    seed: int = 42,
    n_jobs: int = -1,
    n_boot: int = 1000,
) -> dict:
    reports, artifacts = out_dir / "reports", out_dir / "artifacts"
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)

    split = D.time_split(D.add_features(df))
    print("Split (chronological):")
    print(split.summary().to_string(index=False))
    split.summary().to_csv(reports / "split_summary.csv", index=False)

    print("\nComparing candidates on validation:")
    table, fitted, val_scores = compare(split, models, strategies, seed, n_jobs)
    y_va = split.val[D.TARGET].to_numpy()
    amt_va = split.val["Amount"].to_numpy()
    best = table.loc[0, "candidate"]

    # Is the winner actually better, or just lucky on ~60 validation frauds?
    diffs = [
        paired_pr_auc_diff(y_va, val_scores[best], val_scores[c], min(n_boot, 500), seed)
        if c != best else {"diff": 0.0, "lo": 0.0, "hi": 0.0, "p_a_not_better": float("nan")}
        for c in table["candidate"]
    ]
    table["best_minus_this"] = [d["diff"] for d in diffs]
    table["diff_ci_lo"] = [d["lo"] for d in diffs]
    table["diff_ci_hi"] = [d["hi"] for d in diffs]
    table["best_significantly_better"] = [d["lo"] > 0 for d in diffs]
    table.to_csv(reports / "comparison.csv", index=False)
    _plot_pr(y_va, val_scores, reports / "pr_curves_val.png")
    n_tied = int((~table["best_significantly_better"]).sum()) - 1
    print(f"\n{best} is best on validation; {n_tied} other candidate(s) are within "
          "its 95% CI (paired bootstrap on PR-AUC).")

    pipe = fitted[best]
    raw_va = val_scores[best]
    curve = cost_curve(y_va, raw_va, amt_va, review_cost)
    threshold = best_threshold(curve)
    curve.to_csv(reports / "cost_curve_val.csv", index=False)
    _plot_cost(curve, threshold, reports / "cost_curve_val.png")

    calibrator = PlattCalibrator().fit(raw_va, y_va)
    cal_va = calibrator.transform(raw_va)
    val_rules = {
        name: decision_cost(y_va, flags, amt_va, review_cost)
        for name, flags in _decisions(raw_va, cal_va, amt_va, threshold, review_cost).items()
    }
    deployed = min(val_rules, key=lambda r: val_rules[r]["total_cost"])

    # ---- test set: touched once ----
    X_te, y_te = split.test[D.FEATURES], split.test[D.TARGET].to_numpy()
    amt_te = split.test["Amount"].to_numpy()
    raw_te = pipe.predict_proba(X_te)[:, 1]
    cal_te = calibrator.transform(raw_te)
    flags_te = _decisions(raw_te, cal_te, amt_te, threshold, review_cost)
    test_rules = {n: decision_cost(y_te, f, amt_te, review_cost) for n, f in flags_te.items()}

    def _rule_metric(rule, key):
        return lambda i: decision_cost(y_te[i], flags_te[rule][i], amt_te[i],
                                       review_cost)[key]

    print(f"\nBootstrapping test-set CIs ({n_boot} stratified resamples)...")
    ci = bootstrap_ci(
        y_te,
        {
            "pr_auc": lambda i: average_precision_score(y_te[i], raw_te[i]),
            "roc_auc": lambda i: roc_auc_score(y_te[i], raw_te[i]),
            **{f"{r}.{k}": _rule_metric(r, k) for r in RULES
               for k in ("precision", "recall", "total_cost")},
            "cost_saving_amount_aware": lambda i: (
                _rule_metric("fixed_threshold", "total_cost")(i)
                - _rule_metric("amount_aware", "total_cost")(i)
            ),
        },
        n_boot=n_boot,
        seed=seed,
    )

    reliability = reliability_table(y_te, cal_te)
    plot_reliability(y_te, raw_te, cal_te, reports / "calibration_test.png")

    result = {
        "selected": best,
        "review_cost_per_alert": review_cost,
        "threshold": threshold,
        "threshold_as_probability": float(calibrator.transform(np.array([threshold]))[0]),
        "calibration": calibrator.params,
        "deployed_rule": deployed,
        "validation_rule_costs": val_rules,
        "test": {
            **ranking_metrics(y_te, raw_te),
            **threshold_metrics(y_te, raw_te, threshold),
            "brier_calibrated": float(brier_score_loss(y_te, cal_te)),
            "log_loss_raw": float(log_loss(y_te, np.clip(raw_te, 1e-7, 1 - 1e-7))),
            "log_loss_calibrated": float(log_loss(y_te, cal_te)),
            "rules": test_rules,
            "ci95": ci,
            "reliability": reliability,
            "rows": int(len(y_te)),
            "frauds": int(y_te.sum()),
        },
    }
    (reports / "test_metrics.json").write_text(json.dumps(result, indent=2))

    sample = split.test.sample(min(2000, len(split.test)), random_state=seed)
    explainer = explainer_for(pipe, split.train[D.FEATURES].sample(
        min(1000, len(split.train)), random_state=seed))
    _plot_shap(shap_values(pipe, explainer, sample[D.FEATURES]), reports / "shap_importance.png")

    joblib.dump(
        {"pipeline": pipe, "calibrator": calibrator, "threshold": threshold,
         "rule": deployed, "features": D.FEATURES, "candidate": best,
         "review_cost": review_cost, "test_metrics": result["test"]},
        artifacts / "fraud_model.joblib",
    )

    t = result["test"]

    def fmt(key, val, pct=False):
        lo, hi = ci[key]
        return (f"{val:.1%} [{lo:.1%}, {hi:.1%}]" if pct
                else f"{val:,.3f} [{lo:,.3f}, {hi:,.3f}]")

    print(f"\nSelected {best}; threshold {threshold:.2f} "
          f"(= calibrated P(fraud) {result['threshold_as_probability']:.3f})")
    print(f"Test ({t['rows']:,} rows, {t['frauds']} frauds), 95% CIs in brackets:")
    print(f"  PR-AUC  {fmt('pr_auc', t['pr_auc'])}")
    print(f"  ROC-AUC {fmt('roc_auc', t['roc_auc'])}")
    print(f"  Brier   raw {t['brier']:.5f} -> calibrated {t['brier_calibrated']:.5f}; "
          f"log loss {t['log_loss_raw']:.4f} -> {t['log_loss_calibrated']:.4f}")
    for r in RULES:
        m = test_rules[r]
        tag = "  <- deployed (won on validation)" if r == deployed else ""
        print(f"  {r:<16} alerts {m['alerts']:>4}  TP {m['tp']:>3}  FN {m['fn']:>3}  "
              f"precision {fmt(r + '.precision', m['precision'], True)}  "
              f"recall {fmt(r + '.recall', m['recall'], True)}  "
              f"cost EUR {m['total_cost']:,.0f}{tag}")
    lo, hi = ci["cost_saving_amount_aware"]
    saving = test_rules["fixed_threshold"]["total_cost"] - test_rules["amount_aware"]["total_cost"]
    print(f"  amount-aware saves EUR {saving:,.0f} [{lo:,.0f}, {hi:,.0f}] vs fixed threshold")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    ap.add_argument("--review-cost", type=float, default=5.0,
                    help="cost of an analyst reviewing one alert, in EUR")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for CIs")
    args = ap.parse_args()
    run(D.load(args.data), args.out, args.models, args.strategies, args.review_cost,
        args.seed, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
