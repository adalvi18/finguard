"""Turn a tax profile into a concrete plan: which regime, what to invest, what it saves.

Why a greedy fill is optimal here: every deduction lowers taxable income rupee for
rupee, so tax depends only on the *total* deducted, subject to each section's cap.
Instruments therefore differ only in their cap and in what they cost the user
(lock-in, market risk). Filling the least restrictive eligible instrument first, up
to its cap, can never lose tax saving to any other allocation of the same budget.
After each step the exact tax is recomputed (rebate, marginal relief, surcharge,
cess), and amounts that would save nothing are trimmed off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from .calculator import DEFAULT_FY, Profile, Regime, TaxResult, compare, compute, load_rules
from .format import inr


@dataclass(frozen=True)
class Instrument:
    key: str
    name: str
    field: str  # Profile field the money goes into
    deduction: str  # rules["deductions"] key whose cap applies
    lock_in_years: float | None  # None: locked until age 60
    equity: bool
    note: str


INSTRUMENTS = (
    Instrument("elss", "ELSS mutual fund", "sec_80c", "sec_80c", 3, True,
               "Shortest 80C lock-in; returns follow the equity market"),
    Instrument("tax_fd", "Tax-saver fixed deposit", "sec_80c", "sec_80c", 5, False,
               "Guaranteed return; the interest is taxable"),
    Instrument("ppf", "Public Provident Fund", "sec_80c", "sec_80c", 15, False,
               "Government-backed, tax-free returns; partial withdrawals from year 7"),
    Instrument("nps", "NPS Tier I (own contribution)", "nps_self", "nps_1b", None, False,
               "Extra ₹50,000 on top of 80C; mostly locked until 60, choose your equity share"),
)


@dataclass
class Preferences:
    budget: float  # extra money available to invest this year
    max_lock_in_years: float = 15
    allow_equity: bool = True


@dataclass
class Action:
    instrument: str
    amount: float
    tax_saved: float
    section_1961: str
    section_2025: str
    lock_in_years: float
    note: str


@dataclass
class Plan:
    fy: str
    current: dict[Regime, TaxResult]
    recommended_regime: Regime
    actions: list[Action]
    planned: dict[Regime, TaxResult]
    tax_now: float  # best of the two regimes before acting
    tax_after: float  # best of the two regimes after the plan
    invested: float
    break_even_extra_deductions: float | None  # more old-regime deductions to beat new
    notes: list[str] = field(default_factory=list)
    # When investing was considered but the new regime still won:
    rejected_investment: float = 0.0
    rejected_gap: float = 0.0  # how much more the old regime would still cost

    @property
    def tax_saved(self) -> float:
        return self.tax_now - self.tax_after


def _lock_in(inst: Instrument, age: int) -> float:
    return max(60 - age, 0) if inst.lock_in_years is None else inst.lock_in_years


def eligible(p: Profile, prefs: Preferences) -> list[Instrument]:
    ok = [
        i for i in INSTRUMENTS
        if _lock_in(i, p.age) <= prefs.max_lock_in_years and (prefs.allow_equity or not i.equity)
    ]
    return sorted(ok, key=lambda i: _lock_in(i, p.age))


def headroom(p: Profile, inst: Instrument, fy: str) -> float:
    d = load_rules(fy)["deductions"]
    nps_1b_used = min(p.nps_self, d["nps_1b"]["limit"])
    if inst.deduction == "nps_1b":
        return d["nps_1b"]["limit"] - nps_1b_used
    used_80c = p.sec_80c + (p.nps_self - nps_1b_used)
    return max(d["sec_80c"]["limit"] - used_80c, 0.0)


def _old_tax(p: Profile, fy: str) -> float:
    return compute(p, "old", fy).total_tax


def _smallest_amount_for_full_saving(p: Profile, inst: Instrument, amount: float,
                                     fy: str, step: float = 100.0) -> float:
    """If part of `amount` saves nothing (e.g. it pushes income below the rebate limit),
    find the smallest amount that achieves the same saving."""
    base = _old_tax(p, fy)
    target = _old_tax(_add(p, inst, amount), fy)
    lo, hi = 0.0, amount
    while hi - lo > step:
        mid = (lo + hi) / 2
        if _old_tax(_add(p, inst, mid), fy) <= target + 0.5:
            hi = mid
        else:
            lo = mid
    if base == target:
        return amount
    trimmed = math.ceil(hi / step) * step
    return amount if amount - trimmed < step else trimmed


def _add(p: Profile, inst: Instrument, amount: float) -> Profile:
    return replace(p, **{inst.field: getattr(p, inst.field) + amount})


def break_even(p: Profile, fy: str = DEFAULT_FY) -> float | None:
    """Extra old-regime deductions needed for the old regime to be no worse than new.
    0 if old already wins; None if no amount of deductions gets there."""
    new_tax = compute(p, "new", fy).total_tax

    def gap(extra: float) -> float:
        return _old_tax(replace(p, other_deductions=p.other_deductions + extra), fy) - new_tax

    if gap(0) <= 0:
        return 0.0
    hi = p.gross_salary + p.other_income
    if gap(hi) > 0:
        return None
    lo = 0.0
    while hi - lo > 1:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if gap(mid) <= 0 else (mid, hi)
    return float(round(hi))


def optimize(p: Profile, prefs: Preferences, fy: str = DEFAULT_FY) -> Plan:
    rules = load_rules(fy)["deductions"]
    current = compare(p, fy)
    tax_now = min(r.total_tax for r in current.values())

    actions, planned_profile, budget = [], p, prefs.budget
    for inst in eligible(p, prefs):
        amount = min(headroom(planned_profile, inst, fy), budget)
        if amount <= 0:
            continue
        before = _old_tax(planned_profile, fy)
        amount = _smallest_amount_for_full_saving(planned_profile, inst, amount, fy)
        candidate = _add(planned_profile, inst, amount)
        saved = before - _old_tax(candidate, fy)
        if saved <= 0:
            continue
        sec = rules[inst.deduction]
        actions.append(Action(inst.name, amount, round(saved, 2), sec["section_1961"],
                              sec["section_2025"], _lock_in(inst, p.age), inst.note))
        planned_profile, budget = candidate, budget - amount

    planned = compare(planned_profile, fy)
    old_after, new_tax = planned["old"].total_tax, planned["new"].total_tax
    notes = []
    rejected_investment = rejected_gap = 0.0
    if old_after < new_tax:
        regime: Regime = "old"
        tax_after = old_after
    else:
        regime = "new"
        tax_after = new_tax
        if actions:
            rejected_investment = sum(a.amount for a in actions)
            rejected_gap = old_after - new_tax
            notes.append(
                f"Even after investing {inr(rejected_investment)}, the old regime "
                f"costs {inr(rejected_gap)} more than the new one, so none of these "
                "investments are worth making for tax reasons."
            )
        actions, planned = [], current

    invested = sum(a.amount for a in actions)
    if regime == "old" and invested and (tax_now - tax_after) / invested < 0.10:
        notes.append(
            f"The real gain over the new regime is {inr(tax_now - tax_after)}, only "
            f"{(tax_now - tax_after) / invested:.1%} of the {inr(invested)} invested. Worth it "
            "only if you'd put money in these instruments anyway; otherwise the new regime "
            "with no lock-in is nearly as good."
        )
    if regime == "old" and p.health_self == 0:
        notes.append("You have no health insurance on record. A policy for yourself is "
                     "worth having anyway, and premiums up to ₹25,000 are deductible (80D).")
    if regime == "new" and p.home_loan_interest > 0:
        notes.append("Home loan interest on a self-occupied house is not deductible "
                     "under the new regime.")
    if p.age >= 60 or p.age < 18:
        notes.append("Check the age-specific rules; this tool assumes a working-age salaried "
                     "individual for instrument suggestions.")

    return Plan(
        fy=fy,
        current=current,
        recommended_regime=regime,
        actions=actions,
        planned=planned,
        tax_now=tax_now,
        tax_after=tax_after,
        invested=invested,
        break_even_extra_deductions=break_even(p, fy),
        notes=notes,
        rejected_investment=rejected_investment,
        rejected_gap=rejected_gap,
    )
