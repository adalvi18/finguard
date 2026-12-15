"""Request and response models. Validation lives here so handlers stay thin."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from finguard.fraud.data import PCA_COLS

# ---------- fraud ----------

Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid"),
    Time=(float, Field(ge=0, description="Seconds since the first transaction in the period")),
    Amount=(float, Field(ge=0, description="Transaction amount (EUR)")),
    **{c: (float, Field(description="Anonymised PCA component")) for c in PCA_COLS},
)


class ScoreRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)  # type: ignore[valid-type]
    explain: Literal["flagged", "all", "none"] = Field(
        "flagged", description="Which transactions get SHAP reason codes")
    top_k_reasons: int = Field(3, ge=1, le=10)


class Reason(BaseModel):
    feature: str
    contribution: float


class ScoredTransaction(BaseModel):
    index: int
    fraud_probability: float
    expected_loss: float
    flagged: bool
    reasons: list[Reason] | None = None


class ScoreResponse(BaseModel):
    model: str
    decision_rule: Literal["fixed_threshold", "amount_aware"]
    threshold: float
    review_cost: float
    flagged_count: int
    results: list[ScoredTransaction]
    latency_ms: float


# ---------- tax ----------

Money = Field(0.0, ge=0)
FY_PATTERN = r"^\d{4}-\d{2}$"


class TaxProfileIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gross_salary: float = Field(ge=0, examples=[1_800_000])
    age: int = Field(30, ge=18, le=120)
    basic_salary: float | None = Field(None, ge=0)
    other_income: float = Money
    sec_80c: float = Money
    nps_self: float = Money
    employer_nps: float = Money
    health_self: float = Money
    health_parents: float = Money
    parents_senior: bool = False
    home_loan_interest: float = Money
    hra_exemption: float = Money
    professional_tax: float = Money


class PreferencesIn(BaseModel):
    budget: float = Field(0, ge=0, description="Extra money available to invest this year")
    max_lock_in_years: float = Field(15, ge=0, le=60)
    allow_equity: bool = True


class PlanRequest(BaseModel):
    profile: TaxProfileIn
    preferences: PreferencesIn = PreferencesIn()
    fy: str = Field("2026-27", pattern=FY_PATTERN)


class TaxBreakdown(BaseModel):
    regime: Literal["old", "new"]
    gross_income: float
    standard_deduction: float
    deductions: dict[str, float]
    taxable_income: float
    slab_tax: float
    rebate: float
    surcharge: float
    cess: float
    total_tax: float
    effective_rate: float


class ComputeRequest(BaseModel):
    profile: TaxProfileIn
    fy: str = Field("2026-27", pattern=FY_PATTERN)


class ComputeResponse(BaseModel):
    fy: str
    new: TaxBreakdown
    old: TaxBreakdown
    cheaper: Literal["old", "new"]
    difference: float


class ActionOut(BaseModel):
    instrument: str
    amount: float
    tax_saved: float
    section_1961: str
    section_2025: str
    lock_in_years: float
    note: str


class PlanResponse(BaseModel):
    fy: str
    recommended_regime: Literal["old", "new"]
    tax_now: float
    tax_after: float
    net_saving: float
    invested: float
    actions: list[ActionOut]
    break_even_extra_deductions: float | None
    current: dict[str, TaxBreakdown]
    planned: dict[str, TaxBreakdown]
    notes: list[str]
