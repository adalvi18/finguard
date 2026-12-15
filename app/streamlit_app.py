"""FinGuard demo.

    uv run --group demo streamlit run app/streamlit_app.py

Fraud tab reads precomputed scores (python -m finguard.demo.build_data), so the app
runs without the raw dataset. Tax tab calls the tax engine live.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# On Streamlit Cloud the package isn't installed; import it from the repo's src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finguard.tax.calculator import Profile  # noqa: E402
from finguard.tax.format import inr  # noqa: E402
from finguard.tax.optimizer import Preferences, optimize  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA, REPORTS = ROOT / "data", ROOT.parent / "reports"

# Reference palette (validated): series slots, diverging pair, status, chrome.
BLUE, ORANGE = "#257de0", "#f47230"
DIV_NEG, DIV_POS = "#257de0", "#ec4647"  # towards legitimate / towards fraud
MUTED, GRID, INK_2 = "#c2c2c2", "#e7e7e7", "#666666"

st.set_page_config(page_title="FinGuard", page_icon="🛡️", layout="wide")


def chart_theme():
    return {
        "config": {
            "view": {"stroke": None},
            "axis": {"gridColor": GRID, "domainColor": MUTED, "tickColor": MUTED,
                     "labelColor": INK_2, "titleColor": INK_2, "labelFontSize": 12,
                     "titleFontSize": 12, "titleFontWeight": "normal"},
            "legend": {"labelColor": INK_2, "titleColor": INK_2, "orient": "top"},
            "font": "sans-serif",
        }
    }


alt.theme.register("finguard", enable=True)(chart_theme)


# ---------------------------------------------------------------- formatting

def eur(x: float, cents: bool = False) -> str:
    return f"€{x:,.2f}" if cents else f"€{x:,.0f}"


def clock(seconds: float) -> str:
    day, rem = divmod(int(seconds), 86400)
    return f"Day {day + 1}, {rem // 3600:02d}:{rem % 3600 // 60:02d}"


# ---------------------------------------------------------------- data

@st.cache_data
def load_fraud():
    scores = pd.read_csv(DATA / "test_scores.csv.gz", index_col="id")
    reasons = {int(k): v for k, v in json.loads((DATA / "reasons.json").read_text()).items()}
    meta = json.loads((DATA / "meta.json").read_text())
    return scores, reasons, meta


@st.cache_data
def load_reports():
    metrics = json.loads((REPORTS / "test_metrics.json").read_text())
    leakage = json.loads((REPORTS / "leakage_comparison.json").read_text())
    comparison = pd.read_csv(REPORTS / "comparison.csv")
    return metrics, leakage, comparison


@st.cache_data
def tradeoff(prob: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    rows = []
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        f = prob >= t
        tp = int((f & (y == 1)).sum())
        rows.append({"threshold": t, "Precision": tp / f.sum() if f.sum() else np.nan,
                     "Recall": tp / (y == 1).sum()})
    return pd.DataFrame(rows).melt("threshold", var_name="metric", value_name="value")


def stats(scores: pd.DataFrame, threshold: float, review_cost: float) -> dict:
    f = scores["prob"] >= threshold
    fraud = scores["Class"] == 1
    tp, alerts = int((f & fraud).sum()), int(f.sum())
    missed = scores.loc[~f & fraud, "Amount"].sum()
    return {
        "alerts": alerts, "tp": tp, "fp": alerts - tp, "frauds": int(fraud.sum()),
        "precision": tp / alerts if alerts else 0.0, "recall": tp / fraud.sum(),
        "caught": scores.loc[f & fraud, "Amount"].sum(), "missed": missed,
        "cost": missed + review_cost * alerts,
    }


def reason_label(r: dict) -> str:
    direction = "unusually low" if r["value"] < r["typical"] else "unusually high"
    if r["feature"] == "log_amount":
        return f"Amount {direction}"
    if r["feature"].startswith("hour_"):
        return "Time of day"
    return f"{r['feature']} {direction} ({r['value']:+.2f} vs typical {r['typical']:+.2f})"


def top_reason(reasons: list[dict]) -> str:
    pos = [r for r in reasons if r["shap"] > 0]
    return reason_label(pos[0]) if pos else "—"


# ---------------------------------------------------------------- header

st.title("🛡️ FinGuard")
st.caption("Fraud detection evaluated the way a bank would deploy it, and an income-tax "
           "planner that tells you what to invest and what it actually saves.")

TABS = {"fraud": "🚨 Fraud alert desk", "tax": "🧾 Tax planner",
        "eval": "🔬 How it was evaluated"}
tab_fraud, tab_tax, tab_eval = st.tabs(
    list(TABS.values()), default=TABS.get(st.query_params.get("tab", "fraud")))


# ================================================================ fraud tab

with tab_fraud:
    scores, reasons, meta = load_fraud()
    deployed = round(meta["deployed_threshold_prob"], 2)

    st.markdown(
        f"The model scores **{meta['rows']:,} real card transactions** from the final 7.7 hours "
        "of the dataset, a period it never saw in training. Move the threshold to trade "
        "analyst workload against missed fraud."
    )
    c1, c2 = st.columns([3, 1])
    threshold = c1.slider("Raise an alert when the fraud probability is at least",
                          0.01, 0.99, deployed, 0.01,
                          help=f"{deployed} is the deployed setting, chosen on an earlier "
                               "validation period by minimising expected cost.")
    review_cost = c2.number_input("Analyst cost per alert (€)", 1.0, 100.0,
                                  float(meta["review_cost"]), 1.0)

    s = stats(scores, threshold, review_cost)
    base = stats(scores, deployed, review_cost)
    changed = threshold != deployed

    def delta(key, fmt=lambda v: f"{v:+,}"):
        return fmt(s[key] - base[key]) if changed else None

    k = st.columns(5)
    k[0].metric("Alerts to review", f"{s['alerts']:,}", delta("alerts"), delta_color="off",
                help="Transactions an analyst has to look at")
    k[1].metric("Frauds caught", f"{s['tp']} of {s['frauds']}", delta("tp"))
    k[2].metric("Alerts that were real fraud", f"{s['precision']:.0%}",
                delta("precision", lambda v: f"{v:+.0%}"))
    k[3].metric("Fraud stopped", eur(s["caught"]),
                delta("caught", lambda v: f"{v:+,.0f} €"))
    k[4].metric("Fraud missed", eur(s["missed"]),
                delta("missed", lambda v: f"{v:+,.0f} €"), delta_color="inverse")
    if not changed:
        st.caption("Showing the deployed setting. Changes are shown relative to it.")

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Alert queue")
        flagged = scores[scores["prob"] >= threshold].sort_values("prob", ascending=False)
        queue = pd.DataFrame({
            "When": flagged["Time"].map(clock),
            "Amount": flagged["Amount"],
            "Fraud probability": flagged["prob"],
            "Outcome": np.where(flagged["Class"] == 1, "🚩 Confirmed fraud", "False alarm"),
            "Main reason": [top_reason(reasons.get(i, [])) for i in flagged.index],
        }, index=flagged.index)
        pick = st.dataframe(
            queue, height=360, hide_index=True, on_select="rerun",
            selection_mode="single-row", width="stretch",
            column_config={
                "Amount": st.column_config.NumberColumn(format="€%.2f"),
                "Fraud probability": st.column_config.ProgressColumn(
                    format="%.2f", min_value=0, max_value=1),
            },
        )
        small = int(((flagged["Class"] == 1) & (flagged["Amount"] < 2)).sum())
        st.caption(f"Select a row to see why it was flagged. Note that {small} of the "
                   f"{s['tp']} frauds caught are under €2: fraudsters test stolen cards "
                   "with tiny purchases before big ones, which is why ignoring small "
                   "amounts would be a mistake.")

    with right:
        if len(flagged):
            rows = pick.selection.rows if pick and pick.selection else []
            tid = flagged.index[rows[0] if rows else 0]
            t = scores.loc[tid]
            outcome = "🚩 confirmed fraud" if t["Class"] == 1 else "false alarm"
            st.subheader(f"Why {eur(t['Amount'], cents=True)} at {clock(t['Time'])} was flagged")
            st.markdown(f"Fraud probability **{t['prob']:.1%}** · turned out to be **{outcome}**")
            contrib = pd.DataFrame(reasons.get(int(tid), []))
            if not contrib.empty:
                contrib["label"] = contrib.apply(reason_label, axis=1)
                contrib["direction"] = np.where(contrib["shap"] > 0, "Raises risk",
                                                "Lowers risk")
                bars = alt.Chart(contrib).mark_bar(cornerRadiusEnd=4, height=18).encode(
                    x=alt.X("shap:Q", title="Push on the fraud score (SHAP, log-odds)"),
                    y=alt.Y("label:N", sort=alt.EncodingSortField("shap", "max", "descending"),
                            title=None, axis=alt.Axis(labelLimit=320)),
                    color=alt.Color("direction:N", title=None,
                                    scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                    range=[DIV_POS, DIV_NEG]),
                                    legend=alt.Legend(orient="bottom")),
                    tooltip=[alt.Tooltip("feature:N", title="Feature"),
                             alt.Tooltip("value:Q", title="This transaction", format="+.3f"),
                             alt.Tooltip("typical:Q", title="Typical legit", format="+.3f"),
                             alt.Tooltip("shap:Q", title="SHAP", format="+.3f")],
                )
                rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x")
                st.altair_chart(bars + rule, width="stretch")
                st.caption("V1–V28 are anonymised by the card issuer (PCA components), so the "
                           "reasons name components rather than merchant or location. With "
                           "raw features the same method gives reasons like \"new device\".")
        else:
            st.info("No alerts at this threshold.")

    st.subheader("Precision and recall across thresholds")
    curve = tradeoff(scores["prob"].to_numpy(), scores["Class"].to_numpy())
    lines = alt.Chart(curve).mark_line(strokeWidth=2).encode(
        x=alt.X("threshold:Q", title="Alert threshold (fraud probability)"),
        y=alt.Y("value:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("metric:N", title=None,
                        scale=alt.Scale(domain=["Precision", "Recall"], range=[BLUE, ORANGE])),
    )
    hover = alt.selection_point(fields=["threshold"], nearest=True, on="pointerover",
                                empty=False)
    wide = curve.pivot(index="threshold", columns="metric", values="value").reset_index()
    points = alt.Chart(wide).mark_rule(color=MUTED).encode(
        x="threshold:Q",
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("threshold:Q", title="Threshold"),
                 alt.Tooltip("Precision:Q", format=".0%"), alt.Tooltip("Recall:Q", format=".0%")],
    ).add_params(hover)
    now = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
        color="#191919", strokeDash=[4, 3]).encode(x="t:Q")
    st.altair_chart((lines + points + now).properties(height=320), width="stretch")
    st.caption("Recall plateaus around 75–80%: the remaining frauds score near zero at any "
               "threshold. Catching them needs better features, not a lower threshold.")

    with st.expander(f"The {s['frauds'] - s['tp']} frauds this setting misses"):
        missed = scores[(scores["prob"] < threshold) & (scores["Class"] == 1)]
        st.dataframe(
            pd.DataFrame({"When": missed["Time"].map(clock), "Amount": missed["Amount"],
                          "Fraud probability": missed["prob"]})
            .sort_values("Amount", ascending=False),
            hide_index=True, width="stretch",
            column_config={"Amount": st.column_config.NumberColumn(format="€%.2f"),
                           "Fraud probability": st.column_config.NumberColumn(format="%.4f")},
        )


# ================================================================ tax tab

PRESETS = {
    "Fresh graduate · ₹8L": dict(salary=800_000, age=23, sec_80c=28_800),
    "Software engineer · ₹18L": dict(salary=1_800_000, age=27, sec_80c=86_400,
                                     health_self=12_000),
    "Home owner · ₹20L": dict(salary=2_000_000, age=34, sec_80c=100_000, home_loan=200_000,
                              health_self=25_000, health_parents=50_000, parents_senior=True,
                              hra=250_000, lock_in=40),
    "Senior manager · ₹45L": dict(salary=4_500_000, age=42, sec_80c=150_000, nps=50_000,
                                  home_loan=200_000, health_self=25_000, hra=600_000),
}
FIELDS = dict(salary=1_800_000, age=27, sec_80c=0, nps=0, health_self=0, health_parents=0,
              parents_senior=False, home_loan=0, hra=0, budget=150_000, lock_in=15,
              equity=True)


def apply_preset():
    choice = st.session_state.get("preset")
    if choice:
        for key, default in FIELDS.items():
            st.session_state[f"tax_{key}"] = PRESETS[choice].get(key, default)


for key, default in FIELDS.items():
    st.session_state.setdefault(f"tax_{key}", default)

with tab_tax:
    st.markdown("Compares both regimes for FY 2026-27 and finds the cheapest way to cut your "
                "tax within your lock-in and risk limits, or tells you not to bother.")
    st.pills("Try a profile", list(PRESETS), key="preset", on_change=apply_preset)

    inputs, results = st.columns([2, 3], gap="large")
    with inputs, st.container(border=True):
        st.markdown("**Income**")
        a, b = st.columns(2)
        a.number_input("Gross salary (₹/yr)", 0, 100_000_000, step=50_000, key="tax_salary")
        b.number_input("Age", 18, 100, key="tax_age")
        st.markdown("**What you already have**")
        a, b = st.columns(2)
        a.number_input("80C so far (EPF, PPF, ELSS…)", 0, 1_000_000, step=10_000,
                       key="tax_sec_80c")
        b.number_input("Own NPS contribution", 0, 1_000_000, step=10_000, key="tax_nps")
        a.number_input("Health insurance, self", 0, 200_000, step=5_000, key="tax_health_self")
        b.number_input("Health insurance, parents", 0, 200_000, step=5_000,
                       key="tax_health_parents")
        a.number_input("Home loan interest", 0, 2_000_000, step=10_000, key="tax_home_loan")
        b.number_input("HRA exemption", 0, 5_000_000, step=10_000, key="tax_hra")
        st.checkbox("Parents are senior citizens", key="tax_parents_senior")
        st.markdown("**What you could invest**")
        st.number_input("Extra money available this year", 0, 10_000_000, step=10_000,
                        key="tax_budget")
        a, b = st.columns(2)
        a.slider("Longest lock-in you'd accept (years)", 0, 40, key="tax_lock_in")
        b.toggle("Equity is fine", key="tax_equity")

    v = {k: st.session_state[f"tax_{k}"] for k in FIELDS}
    profile = Profile(gross_salary=v["salary"], age=v["age"], sec_80c=v["sec_80c"],
                      nps_self=v["nps"], health_self=v["health_self"],
                      health_parents=v["health_parents"], parents_senior=v["parents_senior"],
                      home_loan_interest=v["home_loan"], hra_exemption=v["hra"])
    plan = optimize(profile, Preferences(v["budget"], v["lock_in"], v["equity"]))

    with results:
        regime = plan.recommended_regime
        final = plan.planned[regime] if plan.actions else plan.current[regime]
        st.markdown(f"### Go with the **{regime} regime**")
        m = st.columns(3)
        m[0].metric("Tax you pay", inr(plan.tax_after), help="Including 4% cess")
        m[1].metric("Effective rate", f"{final.effective_rate:.1%}")
        m[2].metric("Saved vs today", inr(plan.tax_saved),
                    help="Against the cheaper regime with no new investments")

        bars = pd.DataFrame([
            {"option": "New regime", "tax": plan.current["new"].total_tax},
            {"option": "Old regime, as you are", "tax": plan.current["old"].total_tax},
        ] + ([{"option": "Old regime + plan", "tax": plan.planned["old"].total_tax}]
             if plan.actions else []))
        best = bars["tax"].min()
        bars["label"] = bars["tax"].map(inr)
        bars["best"] = np.where(bars["tax"] == best, "Lowest", "Other")
        base_chart = alt.Chart(bars).encode(
            y=alt.Y("option:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("tax:Q", title="Tax for the year (₹ lakh)",
                    axis=alt.Axis(labelExpr="format(datum.value / 1e5, '.1~f') + 'L'",
                                  tickCount=5)),
        )
        chart = base_chart.mark_bar(cornerRadiusEnd=4, height=26).encode(
            color=alt.Color("best:N", legend=None,
                            scale=alt.Scale(domain=["Lowest", "Other"], range=[BLUE, MUTED])),
            tooltip=[alt.Tooltip("option:N", title="Option"),
                     alt.Tooltip("label:N", title="Tax")],
        ) + base_chart.mark_text(align="left", dx=6, color="#191919").encode(text="label:N")
        st.altair_chart(chart.properties(height=40 + 44 * len(bars)), width="stretch")

        if plan.actions:
            st.markdown("**Do this**")
            for act in plan.actions:
                with st.container(border=True):
                    st.markdown(f"**Put {inr(act.amount)} into {act.instrument}**")
                    st.caption(f"Section {act.section_1961} (new Act s.{act.section_2025}) · "
                               f"lock-in {act.lock_in_years:g} years · cuts old-regime tax "
                               f"by {inr(act.tax_saved)}. {act.note}.")
        elif plan.rejected_investment:
            st.success(f"No tax-saving investment needed. Even if you invested "
                       f"{inr(plan.rejected_investment)} for deductions, the old regime would "
                       f"still cost {inr(plan.rejected_gap)} more than the new one.")
        else:
            st.success("No tax-saving investment needed. The new regime is already your "
                       "cheapest option.")
        be = plan.break_even_extra_deductions
        if be:
            st.caption(f"The old regime would need {inr(be)} more in deductions to match "
                       "the new one.")
        for note in plan.notes:
            if not note.startswith("Even after investing"):  # covered by the box above
                st.info(note)

        with st.expander("Full calculation"):
            shown = plan.planned if plan.actions else plan.current
            rows = []
            for name, r in shown.items():
                rows += [(name, "Gross income", r.gross_income),
                         (name, "Standard deduction", -r.standard_deduction)]
                rows += [(name, f"Deduction: {k}", -val) for k, val in r.deductions.items()]
                rows += [(name, "Taxable income", r.taxable_income),
                         (name, "Slab tax", r.slab_tax), (name, "Rebate", -r.rebate),
                         (name, "Surcharge", r.surcharge), (name, "Cess", r.cess),
                         (name, "Total tax", r.total_tax)]
            table = pd.DataFrame(rows, columns=["regime", "line", "amount"])
            table["amount"] = table["amount"].map(inr)
            st.dataframe(table.pivot_table(index="line", columns="regime", values="amount",
                                           aggfunc="first", sort=False).fillna("—"),
                         width="stretch")
        st.caption("FY 2026-27 rules for salaried residents, from summaries of the Finance "
                   "Act; not verified against the official text. Not financial advice.")


# ================================================================ evaluation tab

with tab_eval:
    metrics, leakage, comparison = load_reports()
    t = metrics["test"]
    ci = t["ci95"]
    st.markdown("This project rebuilds the system from my published paper. Re-checking it, "
                "I found its fraud results were inflated by **data leakage**: SMOTE created "
                "synthetic frauds *before* the train/test split, so the model was graded on "
                "copies of its own training data.")

    h = st.columns(3)
    h[0].metric("Paper's protocol, PR-AUC", f"{leakage['paper_leaky']['pr_auc']:.3f}",
                help="Test set was 50% fraud, mostly synthetic")
    h[1].metric("Honest PR-AUC (held-out test)", f"{t['pr_auc']:.3f}",
                help=f"95% CI {ci['pr_auc'][0]:.2f} – {ci['pr_auc'][1]:.2f}")
    h[2].metric("Frauds in the paper's test set", f"{leakage['paper_leaky']['test_frauds']:,}",
                help="SMOTE copies, interpolated from training frauds")
    h[2].caption(f"The real test period has {t['frauds']}.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Same model, two ways of testing it")
        rows = []
        protocols = ("Paper's protocol (leaky)", "Corrected protocol")
        for proto, label in zip(("paper_leaky", "corrected"), protocols, strict=True):
            for key, name in (("pr_auc", "PR-AUC"), ("precision", "Precision"),
                              ("recall", "Recall")):
                rows.append({"protocol": label, "metric": name, "value": leakage[proto][key]})
        df = pd.DataFrame(rows)
        enc = dict(
            x=alt.X("metric:N", title=None, sort=["PR-AUC", "Precision", "Recall"],
                    axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("protocol:N", sort=list(protocols)),
            y=alt.Y("value:Q", title=None, axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1.08])),
        )
        grouped = alt.Chart(df).mark_bar(cornerRadiusEnd=4, width={"band": 0.9}).encode(
            **enc,
            color=alt.Color("protocol:N", title=None,
                            scale=alt.Scale(domain=list(protocols), range=[MUTED, BLUE]),
                            legend=alt.Legend(orient="top", labelLimit=300)),
            tooltip=["protocol:N", "metric:N", alt.Tooltip("value:Q", format=".3f")],
        ) + alt.Chart(df).mark_text(dy=-7, fontSize=11, color="#191919").encode(
            **enc, text=alt.Text("value:Q", format=".2f"))
        st.altair_chart(grouped.properties(height=300), width="stretch")
        st.caption("Same Random Forest and 0.3 threshold in both. The paper's protocol "
                   "oversampled before splitting and split at random; the corrected one "
                   "splits by time and oversamples only the training data.")

    with right:
        st.subheader("Which model, and does SMOTE help?")
        comp = comparison.assign(
            Model=comparison["model"].map({"logreg": "Logistic regression",
                                           "random_forest": "Random Forest",
                                           "xgboost": "XGBoost"}),
            Strategy=comparison["strategy"].map({"none": "No rebalancing",
                                                 "class_weight": "Class weights",
                                                 "smote": "SMOTE"}),
            tied=np.where(comparison["best_significantly_better"], "Significantly worse",
                          "Within 95% CI of best"),
        )
        heat = alt.Chart(comp).encode(
            x=alt.X("Strategy:N", sort=["No rebalancing", "Class weights", "SMOTE"],
                    title=None, axis=alt.Axis(labelAngle=0, orient="top")),
            y=alt.Y("Model:N", sort=["XGBoost", "Random Forest", "Logistic regression"],
                    title=None, axis=alt.Axis(labelLimit=200)),
        )
        cells = heat.mark_rect(cornerRadius=4, stroke="white", strokeWidth=2).encode(
            color=alt.Color("pr_auc:Q", title="Validation PR-AUC",
                            scale=alt.Scale(range=["#cce3fd", "#1757ac"])),
            tooltip=["Model", "Strategy", alt.Tooltip("pr_auc:Q", format=".3f"), "tied:N"],
        )
        labels = heat.mark_text(fontSize=13).encode(
            text=alt.Text("pr_auc:Q", format=".3f"),
            color=alt.condition("datum.pr_auc > 0.74", alt.value("white"),
                                alt.value("#191919")),
        )
        st.altair_chart((cells + labels).properties(height=240), width="stretch")
        st.caption("XGBoost with class weights won, but a paired bootstrap shows plain "
                   "XGBoost and every Random Forest are statistically tied with it. SMOTE "
                   "significantly *hurt* XGBoost, contradicting the paper's premise.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Held-out test results, with uncertainty")
        rule = metrics["deployed_rule"]
        res = t["rules"][rule]
        table = pd.DataFrame([
            ("PR-AUC", f"{t['pr_auc']:.3f}", ci["pr_auc"], ".3f"),
            ("ROC-AUC", f"{t['roc_auc']:.3f}", ci["roc_auc"], ".3f"),
            ("Precision", f"{res['precision']:.1%}", ci[f"{rule}.precision"], ".1%"),
            ("Recall", f"{res['recall']:.1%}", ci[f"{rule}.recall"], ".1%"),
        ], columns=["Metric", "Value", "ci", "fmt"])
        table["95% CI"] = [f"{format(lo, f)} – {format(hi, f)}"
                           for (lo, hi), f in zip(table["ci"], table["fmt"], strict=True)]
        st.dataframe(table[["Metric", "Value", "95% CI"]], hide_index=True, width="stretch")
        st.caption(f"{t['rows']:,} transactions, {t['frauds']} frauds. CIs from 1,000 "
                   "stratified bootstrap resamples; wide because frauds are rare.")

    with right:
        st.subheader("Are the probabilities honest?")
        rel = pd.DataFrame([r for r in t["reliability"] if r["frauds"] > 0])
        diag = alt.Chart(pd.DataFrame({"p": [1e-5, 1]})).mark_line(
            color=MUTED, strokeDash=[4, 3]).encode(x="p:Q", y="p:Q")
        log = alt.Scale(type="log", domain=[1e-5, 1])
        DECADES = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]
        pts = alt.Chart(rel).mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(
            size=80, filled=True, color=BLUE, stroke="white", strokeWidth=2)).encode(
            x=alt.X("mean_predicted:Q", scale=log, title="Predicted fraud probability",
                    axis=alt.Axis(values=DECADES, format="~g")),
            y=alt.Y("observed_rate:Q", scale=log, title="Observed fraud rate",
                    axis=alt.Axis(values=DECADES, format="~g")),
            tooltip=[alt.Tooltip("bin:N", title="Bin"), alt.Tooltip("n:Q", title="Transactions"),
                     alt.Tooltip("frauds:Q", title="Frauds"),
                     alt.Tooltip("mean_predicted:Q", format=".4f", title="Predicted"),
                     alt.Tooltip("observed_rate:Q", format=".4f", title="Observed")],
        )
        st.altair_chart((diag + pts).properties(height=260), width="stretch")
        st.caption("After Platt scaling on the validation period, predicted probabilities "
                   "track observed fraud rates across four orders of magnitude (dashed = "
                   f"perfect). Brier score {t['brier']:.5f} → {t['brier_calibrated']:.5f}.")
