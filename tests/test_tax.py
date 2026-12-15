"""Expected values below are worked out by hand from the FY 2026-27 slabs."""

import pytest

from finguard.tax.calculator import Profile, compute, slab_tax
from finguard.tax.optimizer import Preferences, break_even, optimize


def tax(regime, salary, **kw):
    return compute(Profile(gross_salary=salary, **kw), regime).total_tax


def test_slab_tax_basic():
    slabs = [[100, 0.0], [200, 0.1], [None, 0.2]]
    assert slab_tax(50, slabs) == 0
    assert slab_tax(150, slabs) == 5
    assert slab_tax(300, slabs) == 10 + 20


def test_new_regime_zero_tax_up_to_12_75_lakh_salary():
    # 12.75L - 75k std = 12L taxable -> slab tax 60,000, fully rebated
    assert tax("new", 1_275_000) == 0


def test_new_regime_rebate_marginal_relief():
    # 13L salary -> 12.25L taxable. Slab tax 63,750, but tax is capped at the
    # 25,000 earned above 12L. Plus 4% cess.
    assert tax("new", 1_300_000) == pytest.approx(26_000)


def test_new_regime_20_lakh_taxable():
    # 20k + 40k + 60k + 80k = 2,00,000; cess 8,000
    assert tax("new", 2_075_000) == pytest.approx(208_000)


def test_old_regime_with_80c():
    # 10L - 50k std - 1.5L 80C = 8L taxable: 12,500 + 60,000 = 72,500; +4% = 75,400
    assert tax("old", 1_000_000, sec_80c=150_000) == pytest.approx(75_400)


def test_old_regime_rebate_and_cliff():
    assert tax("old", 550_000) == 0  # taxable 5L -> 12,500 fully rebated
    # One rupee over 5L: no marginal relief in the old regime, the full 12,500 is due.
    assert tax("old", 550_001) == pytest.approx((12_500 + 0.20) * 1.04)


def test_80c_cap_and_nps_overflow():
    r = compute(Profile(gross_salary=2_000_000, sec_80c=200_000, nps_self=80_000), "old")
    assert r.deductions["sec_80c"] == 150_000
    assert r.deductions["nps_1b"] == 50_000


def test_old_only_deductions_ignored_in_new_regime():
    r = compute(Profile(gross_salary=1_500_000, sec_80c=150_000, home_loan_interest=200_000,
                        employer_nps=50_000), "new")
    assert set(r.deductions) == {"employer_nps"}


def test_surcharge_marginal_relief():
    # New regime, 50.1L taxable. Slab tax 10,83,000 + 10% surcharge = 11,91,300,
    # but capped at tax on 50L (10,80,000) + 10,000 = 10,90,000. Plus cess.
    assert tax("new", 5_010_000 + 75_000) == pytest.approx(1_090_000 * 1.04)


def test_surcharge_without_relief():
    # 60L taxable: 13,80,000 + 10% = 15,18,000; +4% = 15,78,720
    assert tax("new", 6_075_000) == pytest.approx(1_578_720)


def test_senior_old_regime_exemption():
    assert tax("old", 350_000, age=65) == 0


def test_low_income_stays_in_new_regime_and_invests_nothing():
    plan = optimize(Profile(gross_salary=1_000_000), Preferences(budget=200_000))
    assert plan.recommended_regime == "new"
    assert plan.actions == []
    assert plan.tax_after == 0


HEAVY_DEDUCTIONS = Profile(gross_salary=2_000_000, sec_80c=100_000, home_loan_interest=200_000,
                           health_self=25_000, health_parents=50_000, parents_senior=True,
                           hra_exemption=250_000)


def test_nps_tips_the_regime_choice():
    # New regime: 19.25L taxable -> 1,85,000 + cess = 1,92,400.
    # Old + 50k ELSS: 12.75L taxable -> 1,95,000 + cess = 2,02,800. New still wins.
    short = optimize(HEAVY_DEDUCTIONS, Preferences(budget=150_000, max_lock_in_years=15))
    assert short.recommended_regime == "new"
    assert short.tax_after == pytest.approx(192_400)

    # Accepting NPS's lock-in adds 50k more: 12.25L -> 1,80,000 + cess = 1,87,200. Old wins.
    long = optimize(HEAVY_DEDUCTIONS, Preferences(budget=150_000, max_lock_in_years=40))
    assert long.recommended_regime == "old"
    assert [a.instrument for a in long.actions] == ["ELSS mutual fund",
                                                    "NPS Tier I (own contribution)"]
    assert long.tax_after == pytest.approx(187_200)
    assert long.invested == 100_000


def test_preferences_filter_instruments():
    p = Profile(gross_salary=2_500_000, age=30, home_loan_interest=200_000,
                hra_exemption=300_000)
    plan = optimize(p, Preferences(budget=300_000, max_lock_in_years=10, allow_equity=False))
    names = [a.instrument for a in plan.actions]
    assert "ELSS mutual fund" not in names  # equity not allowed
    assert "Public Provident Fund" not in names  # 15-yr lock-in too long
    assert "NPS Tier I (own contribution)" not in names  # locked 30 years


def test_trims_investment_that_saves_nothing():
    # Old regime, 7L salary, 1L already in 80C: taxable 5.5L. Investing 50k gets to 5L,
    # where the rebate wipes out tax; anything beyond that saves nothing.
    p = Profile(gross_salary=700_000, sec_80c=100_000)
    plan = optimize(p, Preferences(budget=150_000))
    # New regime is already zero tax at 7L, so it wins outright.
    assert plan.recommended_regime == "new" and plan.tax_after == 0
    from finguard.tax.optimizer import INSTRUMENTS, _smallest_amount_for_full_saving
    elss = INSTRUMENTS[0]
    assert _smallest_amount_for_full_saving(p, elss, 50_000, "2026-27") == 50_000
    assert _smallest_amount_for_full_saving(
        Profile(gross_salary=700_000, sec_80c=50_000), elss, 100_000, "2026-27") == 100_000


def test_break_even():
    p = Profile(gross_salary=2_000_000)
    be = break_even(p)
    assert be is not None and be > 0
    from dataclasses import replace
    new = compute(p, "new").total_tax
    assert compute(replace(p, other_deductions=be), "old").total_tax <= new + 1
    assert compute(replace(p, other_deductions=be - 1000), "old").total_tax > new
