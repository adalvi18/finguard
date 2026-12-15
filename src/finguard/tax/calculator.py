"""Income tax for a resident individual under the old and new regimes.

Covers salary and other slab-rate income: standard deduction, Chapter VI-A style
deductions, slab tax, the rebate (with marginal relief where the law allows it),
surcharge with marginal relief, and cess. Out of scope: capital gains and other
special-rate income, losses, AMT, and rounding to the nearest ₹10.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import cache
from importlib import resources
from typing import Literal

import yaml

Regime = Literal["old", "new"]
REGIMES: tuple[Regime, ...] = ("new", "old")
DEFAULT_FY = "2026-27"


@cache
def load_rules(fy: str = DEFAULT_FY) -> dict:
    name = f"fy{fy.replace('-', '_')}.yaml"
    text = resources.files("finguard.tax.rules").joinpath(name).read_text()
    return yaml.safe_load(text)


@dataclass
class Profile:
    """One taxpayer's year. Amounts in rupees; investments are what's already planned."""

    gross_salary: float
    age: int = 30
    basic_salary: float | None = None  # defaults to 50% of gross
    other_income: float = 0.0  # interest etc., taxed at slab rates
    # Already-made deductible spends
    sec_80c: float = 0.0  # EPF + PPF + ELSS + life insurance + principal + tuition ...
    nps_self: float = 0.0  # own NPS: first fills 80CCD(1B), any excess counts in 80C
    employer_nps: float = 0.0
    health_self: float = 0.0
    health_parents: float = 0.0
    parents_senior: bool = False
    home_loan_interest: float = 0.0
    hra_exemption: float = 0.0
    professional_tax: float = 0.0
    other_deductions: float = 0.0  # old regime only; already capped by the caller

    @property
    def age_band(self) -> str:
        return "80_plus" if self.age >= 80 else "60_to_80" if self.age >= 60 else "below_60"

    @property
    def basic(self) -> float:
        return self.basic_salary if self.basic_salary is not None else 0.5 * self.gross_salary


@dataclass
class TaxResult:
    regime: Regime
    gross_income: float
    standard_deduction: float
    deductions: dict[str, float] = field(default_factory=dict)
    taxable_income: float = 0.0
    slab_tax: float = 0.0
    rebate: float = 0.0
    surcharge: float = 0.0
    cess: float = 0.0
    total_tax: float = 0.0

    @property
    def effective_rate(self) -> float:
        return self.total_tax / self.gross_income if self.gross_income else 0.0

    def to_dict(self) -> dict:
        return {**asdict(self), "effective_rate": self.effective_rate}


def slab_tax(income: float, slabs: list) -> float:
    tax, lower = 0.0, 0.0
    for upper, rate in slabs:
        if income <= lower:
            break
        top = income if upper is None else min(income, upper)
        tax += (top - lower) * rate
        if upper is None:
            break
        lower = upper
    return tax


def allowed_deductions(p: Profile, regime: Regime, rules: dict) -> dict[str, float]:
    """Each deduction after its cap. Only the ones the regime allows."""
    d = rules["deductions"]
    senior = p.age >= 60
    nps_1b = min(p.nps_self, d["nps_1b"]["limit"])
    nps_overflow = p.nps_self - nps_1b  # counts as 80CCD(1), inside the 80C limit
    candidates = {
        "employer_nps": min(p.employer_nps, d["employer_nps"]["pct_of_basic"][regime] * p.basic),
        "sec_80c": min(p.sec_80c + nps_overflow, d["sec_80c"]["limit"]),
        "nps_1b": nps_1b,
        "health_self": min(p.health_self,
                           d["health_self"]["limit_senior" if senior else "limit"]),
        "health_parents": min(p.health_parents,
                              d["health_parents"]["limit_senior" if p.parents_senior
                                                  else "limit"]),
        "home_loan_interest": min(p.home_loan_interest, d["home_loan_interest"]["limit"]),
        "hra": p.hra_exemption,
        "professional_tax": min(p.professional_tax, d["professional_tax"]["limit"]),
        "other_deductions": p.other_deductions,
    }
    allowed = rules["regimes"][regime]["deductions"]
    return {k: float(v) for k, v in candidates.items() if k in allowed and v > 0}


def _tax_before_cess(taxable: float, cfg: dict, age_band: str) -> tuple[float, float, float]:
    """(slab tax, rebate, surcharge) with both marginal reliefs applied."""
    slabs = cfg["slabs"][age_band]
    base = slab_tax(taxable, slabs)

    rebate_cfg, rebate = cfg["rebate"], 0.0
    if taxable <= rebate_cfg["max_income"]:
        rebate = min(base, rebate_cfg["max_rebate"])
    elif rebate_cfg["marginal_relief"]:
        # Tax may not exceed the income earned above the rebate limit.
        excess = taxable - rebate_cfg["max_income"]
        if base > excess:
            rebate = base - excess
    after_rebate = base - rebate

    surcharge = 0.0
    for threshold, rate in reversed(cfg["surcharge"]):
        if taxable > threshold:
            surcharge = after_rebate * rate
            # Marginal relief: tax + surcharge may not exceed the tax at the threshold
            # plus the income above it.
            at_threshold, _, s_at = _tax_before_cess(threshold, cfg, age_band)
            cap = at_threshold + s_at + (taxable - threshold)
            surcharge = min(surcharge, max(cap - after_rebate, 0.0))
            break
    return base, rebate, surcharge


def compute(p: Profile, regime: Regime, fy: str = DEFAULT_FY) -> TaxResult:
    rules = load_rules(fy)
    cfg = rules["regimes"][regime]
    gross = p.gross_salary + p.other_income
    std = min(cfg["standard_deduction"], p.gross_salary)
    deductions = allowed_deductions(p, regime, rules)
    taxable = max(gross - std - sum(deductions.values()), 0.0)

    base, rebate, surcharge = _tax_before_cess(taxable, cfg, p.age_band)
    cess = (base - rebate + surcharge) * rules["cess_rate"]
    return TaxResult(
        regime=regime,
        gross_income=gross,
        standard_deduction=std,
        deductions=deductions,
        taxable_income=taxable,
        slab_tax=base,
        rebate=rebate,
        surcharge=surcharge,
        cess=cess,
        total_tax=round(base - rebate + surcharge + cess, 2),
    )


def compare(p: Profile, fy: str = DEFAULT_FY) -> dict[Regime, TaxResult]:
    return {r: compute(p, r, fy) for r in REGIMES}
