# FinGuard

**[Live demo → finguard01.streamlit.app](https://finguard01.streamlit.app/)**

Credit card fraud detection with leakage-free evaluation, cost-based alerting and
per-transaction reason codes, plus an Indian income-tax engine that picks the right regime
and tells you exactly what to invest and how much it saves.

This project rebuilds the ML system from my paper *Enhancing Financial Decision-Making:
Tax Saving Recommendations and Fraud Detection Using XGBoost and Random Forest*.
On review I found the paper's fraud evaluation had data leakage. This repo fixes it
and reports numbers that would hold up in production.

## Demo

Run it with `uv run --group demo streamlit run app/streamlit_app.py`; deep links like
`?tab=tax` and `?tab=eval` open a specific tab, e.g.
[the evaluation story](https://finguard01.streamlit.app/?tab=eval).

| Fraud alert desk | Tax planner | How it was evaluated |
|---|---|---|
| ![Fraud alert desk](docs/screenshots/fraud.png) | ![Tax planner](docs/screenshots/tax.png) | ![Evaluation](docs/screenshots/eval.png) |

- **Fraud alert desk.** Real held-out transactions with a live threshold slider. Shows
  analyst workload, frauds caught, and euros stopped vs missed. Click any alert to see
  its SHAP reasons. The frauds the model misses are listed too.
- **Tax planner.** Preset profiles or your own numbers. Gives the recommended regime,
  exactly what to invest and where, and the full calculation.
- **How it was evaluated.** The paper's leaky protocol next to the corrected one, the
  model comparison with significance tests, CIs, and a calibration plot.

## What was wrong, and what changed

| | Paper | This repo |
|---|---|---|
| Oversampling | SMOTE on the full dataset, then split | SMOTE inside the training pipeline only |
| Split | Random | Chronological: train → validation → test |
| Test set | ~50% fraud, half synthetic | Real transactions at the natural ~0.17% fraud rate |
| Headline metric | Accuracy (99.92%), ROC-AUC 1.00 | PR-AUC, recall at fixed precision |
| Threshold | Fixed at 0.3 | Chosen on validation by expected cost |
| Model choice | Random Forest assumed | 3 models × 3 imbalance strategies compared |
| Explanations | Global feature importance | SHAP reason codes for every flagged transaction |

`python -m finguard.fraud.leakage` runs both protocols side by side with the same model.

## Results

### The leakage, reproduced

Same Random Forest, same 0.3 threshold, two evaluation protocols (`finguard.fraud.leakage`):

| Protocol | Test rows | Test frauds | PR-AUC | ROC-AUC | Precision | Recall | Missed frauds |
|---|---|---|---|---|---|---|---|
| Paper: SMOTE then random split | 170,589 | 85,294 (50%) | 1.000 | 1.000 | 0.999 | 1.000 | 0 |
| Corrected: time split, SMOTE in training only | 56,962 | 75 (0.13%) | 0.819 | 0.988 | 0.706 | 0.800 | 15 |

The leaky run reproduces the paper's confusion matrix almost exactly (85,294 frauds in
the test set, zero false negatives). About 85,000 of those "frauds" are synthetic points
interpolated from training frauds, so the model was largely being tested on its own
training data.

### Model comparison (validation, last ~7 hours before the test period)

| Model | No rebalancing | Class weights | SMOTE |
|---|---|---|---|
| Logistic regression | 0.608 | 0.756 | 0.706 |
| Random Forest | 0.772 | 0.765 | 0.771 |
| **XGBoost** | 0.786 | **0.790** | 0.756 |

Values are PR-AUC. SMOTE never beat plain class weighting, and it made XGBoost worse.

**Is the winner actually better?** A paired bootstrap on validation (same resampled rows
for both models) says XGBoost + class weights is **not** significantly better than plain
XGBoost or any Random Forest variant: the 95% CIs on those PR-AUC gaps all include zero.
It *is* significantly better than logistic regression and than XGBoost + SMOTE
(gap 0.034, CI [0.011, 0.060]), so "SMOTE hurts gradient boosting here" is a supported claim.

### Final model on the held-out test set

XGBoost with class weights, alert threshold 0.94 chosen on validation by cost.
95% confidence intervals from 1,000 stratified bootstrap resamples of the test set:

| Metric | Value | 95% CI |
|---|---|---|
| PR-AUC | 0.796 | 0.704 – 0.878 |
| ROC-AUC | 0.977 | 0.960 – 0.991 |
| Precision | 88.9% | 81.2% – 96.2% |
| Recall | 74.7% | 65.3% – 84.0% |
| Caught / false alarms / missed | 56 / 7 / 19 | |

That's 63 alerts across ~57,000 transactions, and about 8 in 9 of them are real fraud.
The CIs are wide because the test period has only 75 frauds. Any claim finer than
"PR-AUC roughly 0.7 to 0.9" would overstate what this dataset can show.

### Calibration

Class weighting inflates scores, so a raw score of 0.94 corresponds to a calibrated
fraud probability of 0.42. Platt scaling (fit on validation, applied to test) lines
predictions up with observed fraud rates across four orders of magnitude:

| | Raw score | Calibrated |
|---|---|---|
| Brier score | 0.00051 | 0.00040 (−22%) |
| Log loss | 0.0031 | 0.0025 |

Ranking metrics don't change, since the mapping is monotonic. Platt rather than isotonic
because ~60 validation frauds would overfit an isotonic step function.

### Fixed threshold vs amount-aware alerts

Calibrated probabilities allow a decision rule based on expected loss: flag when
`P(fraud) × amount ≥ review cost`. This flags a likely-fraud €2 purchase less readily than
a maybe-fraud €2,000 one.

| Rule | Alerts | Caught | Precision | Recall | Cost (validation) | Cost (test) |
|---|---|---|---|---|---|---|
| Fixed threshold (deployed) | 63 | 56 | 88.9% | 74.7% | €4,705 | €3,950 |
| Amount-aware | 75 | 23 | 30.7% | 30.7% | €4,831 | €3,056 |

The fixed threshold won on validation, so it's the deployed rule. The amount-aware rule
did better on test, saving €894, but the 95% CI on that saving is [−€156, €2,932],
so there's no real evidence either way. The rule is also risky in practice: it waves
through small transactions, and fraudsters often test stolen cards with small purchases
before large ones. A production version would need a floor on probability as well.

**Remaining caveat.** The cost curve is flat between thresholds 0.1 and 0.94, because most
of the missed fraud amount comes from a few frauds the model scores near zero at any
threshold. Better thresholds can't fix those; they need better features.

![PR curves](reports/pr_curves_val.png)
![Cost curve](reports/cost_curve_val.png)
![Calibration](reports/calibration_test.png)
![SHAP importance](reports/shap_importance.png)

## Tax engine

The paper's tax model generated synthetic profiles, labeled them with rules, and trained
XGBoost to rediscover those rules: 99% accuracy that showed nothing, and an output
(one of five labels) that never said how much tax you'd save. This version computes the
tax directly and returns a plan in rupees.

```
$ python -m finguard.tax --salary 2000000 --age 28 --sec-80c 100000 \
    --home-loan-interest 200000 --health-self 25000 --health-parents 50000 \
    --parents-senior --hra-exemption 250000 --budget 150000 --max-lock-in 40

Tax as things stand:
  new regime:     ₹192,400  (taxable ₹1,925,000, effective 9.6%)
  old regime:     ₹218,400  (taxable ₹1,325,000, effective 10.9%)
  The old regime needs ₹83,334 more in deductions to match the new one.

Recommended: old regime
  + ₹50,000 into ELSS mutual fund [80C / new Act s.123]  cuts old-regime tax by ₹15,600, lock-in 3 yrs
  + ₹50,000 into NPS Tier I [80CCD(1B) / new Act s.124(3)]  cuts old-regime tax by ₹15,600, lock-in 32 yrs
  Tax payable: ₹192,400 -> ₹187,200 (net saving ₹5,200 for ₹100,000 invested)
  Note: The real gain over the new regime is ₹5,200, only 5.2% of the ₹100,000 invested...
```

That last line is the point. Tax-saving advice usually quotes the ₹31,200 cut in
old-regime tax. The real comparison is against the new regime, where this person would
pay ₹1,92,400 with no lock-in at all.

**What it computes** (FY 2026-27, [rules file](src/finguard/tax/rules/fy2026_27.yaml)):
both regimes' slabs (with age bands for the old one), standard deduction, the rebate
with marginal relief in the new regime and the ₹5L cliff in the old one, surcharge with
marginal relief, 4% cess, and capped deductions: 80C, 80CCD(1B), 80CCD(2), 80D, 24(b),
HRA, professional tax. Section numbers are given under both the 1961 Act and the
Income-tax Act, 2025 that replaced it on 1 April 2026.

**How it plans.** Every deduction lowers taxable income rupee for rupee, so tax depends
only on the total deducted, subject to each section's cap. Instruments differ only in
cap, lock-in and risk. So a greedy fill, shortest lock-in first and within the user's
lock-in and equity preferences, is optimal; a linear-program solver would add nothing.
After each step it recomputes the exact tax, trims any amount that saves nothing (for
example, money that pushes income below the rebate limit), then compares the result with
the new regime. It also reports the break-even: how much more in deductions the old
regime would need to win.

**Tests** check the calculator against hand-worked cases: the ₹12.75L zero-tax salary,
new-regime rebate marginal relief, the old-regime ₹5L cliff, surcharge marginal relief at
₹50L, senior-citizen exemptions, caps, and regime-specific deductions.

**Limits.** Salaried resident individuals only; no capital gains or other special-rate
income; HRA must be passed in already computed. The rules come from secondary summaries
of the Finance Act and are flagged `verified_against_official_text: false` until checked
against the Act itself.

## How it works (fraud)

1. **Features**: `log(1 + Amount)` and time of day (sin/cos). Raw `Time` is dropped
   because its values in the test period never appear in training.
2. **Split**: the first 60% of transactions by time to train, the next 20% to validate,
   the last 20% to test. The test set is scored once.
3. **Model comparison**: logistic regression, Random Forest and XGBoost, each with no
   rebalancing, class weights, and SMOTE (to a 10% minority ratio). Selected by validation PR-AUC.
4. **Threshold**: minimizes `missed fraud amount + review cost × alerts` on validation.
   The default review cost is €5 per alert (`--review-cost`).
5. **Calibration**: Platt scaling on validation turns scores into probabilities.
6. **Uncertainty**: stratified bootstrap CIs on every test metric, and paired bootstrap
   tests between candidate models.
7. **Explanations**: SHAP values give the top features behind each fraud score.

## API

FastAPI service with typed request/response models, input validation, and interactive
docs at `/docs`.

| Endpoint | What it does |
|---|---|
| `GET /health` | Liveness, and whether the fraud model is loaded |
| `POST /fraud/score` | Up to 1,000 transactions → calibrated fraud probability, expected loss, alert decision, top SHAP reasons |
| `POST /tax/compute` | Tax under both regimes with a full breakdown |
| `POST /tax/plan` | Recommended regime, investments with sections and lock-ins, net saving, break-even |
| `GET /tax/rules/{fy}` | The rules file in use |

Scoring six real test-period transactions with SHAP reasons takes about 25 ms:

```
actual=FRAUD  p=0.9955  flagged=True   reasons=[V14, V10, V4]
actual=FRAUD  p=0.0518  flagged=False  reasons=[V14, V4, V19]    <- one of the 19 misses
actual=FRAUD  p=0.9868  flagged=True   reasons=[V14, V10, V4]
actual=legit  p=0.0002  flagged=False
```

Bad input gets a 422 (negative amounts, missing or unknown fields, malformed financial
year). If no model file is present, tax endpoints still work and scoring returns 503.

```bash
uv run uvicorn finguard.api.app:app --reload          # http://localhost:8000/docs

curl -X POST localhost:8000/tax/plan -H 'Content-Type: application/json' -d '{
  "profile": {"gross_salary": 1800000, "sec_80c": 60000},
  "preferences": {"budget": 150000, "max_lock_in_years": 15}
}'

docker build -t finguard . && docker run -p 8000:8000 finguard   # bundles artifacts/
```

CI runs lint and tests, then builds the Docker image and smoke-tests it.

## Run it

```bash
uv sync                                   # Python 3.12–3.13
# Download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
mv ~/Downloads/creditcard.csv data/

uv run python -m finguard.fraud.train     # writes reports/ and artifacts/fraud_model.joblib
uv run python -m finguard.fraud.leakage   # paper protocol vs corrected
uv run python -m finguard.demo.build_data # precompute demo data (app/data, ~1.5 MB)
uv run --group demo streamlit run app/streamlit_app.py
uv run --group demo pytest                # synthetic data + headless app tests, no download needed
```

Tax plan:

```bash
uv run python -m finguard.tax --salary 1800000 --sec-80c 60000 --budget 150000
uv run python -m finguard.tax --help      # all inputs: NPS, 80D, home loan, HRA, lock-in, equity
```

Scoring new transactions:

```python
from finguard.fraud.predict import FraudScorer
scores = FraudScorer().score(transactions_df)
# fraud_probability, expected_loss, flagged, reasons
```

## Layout

```
src/finguard/fraud/   data.py  models.py  train.py  evaluate.py  calibrate.py  explain.py
                      predict.py  leakage.py
src/finguard/tax/     calculator.py  optimizer.py  rules/fy2026_27.yaml  __main__.py (CLI)
src/finguard/api/     app.py  schemas.py
src/finguard/demo/    build_data.py (precomputes what the demo shows)
app/                  streamlit_app.py, data/ (precomputed scores and SHAP reasons)
tests/                unit, end-to-end, API and headless Streamlit tests
reports/              generated metrics and plots
```

## Roadmap

- [x] Leakage-free fraud pipeline, model comparison, cost-based threshold, SHAP reason codes
- [x] Tax engine: old vs new regime, 80C / 80CCD(1B) / 24(b) / 80D, rules versioned by financial year
- [x] Planner: allocate across ELSS / tax-saver FD / PPF / NPS given lock-in and equity preferences
- [ ] Verify tax rules against the official Income-tax Act, 2025 text; HRA calculation
- [x] FastAPI service (`/fraud/score`, `/tax/compute`, `/tax/plan`) + Docker
- [x] Streamlit demo
- [x] Deploy the demo to Streamlit Community Cloud
- [x] Bootstrap confidence intervals and probability calibration
- [ ] Drift monitoring (PSI)

## Data

ULB Credit Card Fraud Detection: 284,807 European card transactions from September 2013,
492 of them fraud. V1–V28 are PCA components; the original features are confidential.

## Deploying the demo

The demo reads precomputed files in `app/data/` and the JSON/CSV in `reports/`, so it
deploys without the dataset or the model. On [Streamlit Community Cloud](https://share.streamlit.io),
create an app from this repo with main file `app/streamlit_app.py` and Python 3.12.
It installs `app/requirements.txt`, which Community Cloud finds before the root
`uv.lock` because it sits next to the entrypoint. The demo needs no ML libraries,
so that file is short.
