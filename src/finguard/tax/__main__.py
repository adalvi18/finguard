"""Command-line tax plan.

    python -m finguard.tax --salary 1800000 --age 28 --sec-80c 60000 --budget 150000
"""

from __future__ import annotations

import argparse

from .calculator import DEFAULT_FY, Profile
from .format import inr as _inr
from .optimizer import Preferences, optimize


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salary", type=float, required=True, help="gross annual salary")
    ap.add_argument("--age", type=int, default=30)
    ap.add_argument("--basic", type=float, help="basic salary (default: 50%% of gross)")
    ap.add_argument("--other-income", type=float, default=0)
    ap.add_argument("--sec-80c", type=float, default=0, help="EPF + existing 80C investments")
    ap.add_argument("--nps", type=float, default=0, help="own NPS contribution")
    ap.add_argument("--employer-nps", type=float, default=0)
    ap.add_argument("--health-self", type=float, default=0)
    ap.add_argument("--health-parents", type=float, default=0)
    ap.add_argument("--parents-senior", action="store_true")
    ap.add_argument("--home-loan-interest", type=float, default=0)
    ap.add_argument("--hra-exemption", type=float, default=0)
    ap.add_argument("--professional-tax", type=float, default=0)
    ap.add_argument("--budget", type=float, default=0, help="extra money you could invest")
    ap.add_argument("--max-lock-in", type=float, default=15, help="years")
    ap.add_argument("--no-equity", action="store_true")
    ap.add_argument("--fy", default=DEFAULT_FY)
    a = ap.parse_args()

    profile = Profile(
        gross_salary=a.salary, age=a.age, basic_salary=a.basic, other_income=a.other_income,
        sec_80c=a.sec_80c, nps_self=a.nps, employer_nps=a.employer_nps,
        health_self=a.health_self, health_parents=a.health_parents,
        parents_senior=a.parents_senior, home_loan_interest=a.home_loan_interest,
        hra_exemption=a.hra_exemption, professional_tax=a.professional_tax,
    )
    plan = optimize(profile, Preferences(a.budget, a.max_lock_in, not a.no_equity), a.fy)

    print(f"FY {plan.fy}")
    print("Tax as things stand:")
    for regime, r in plan.current.items():
        print(f"  {regime:>3} regime: {_inr(r.total_tax):>12}  "
              f"(taxable {_inr(r.taxable_income)}, effective {r.effective_rate:.1%})")
    be = plan.break_even_extra_deductions
    if be is None:
        print("  No amount of extra deductions makes the old regime cheaper.")
    elif be > 0:
        print(f"  The old regime needs {_inr(be)} more in deductions to match the new one.")

    print(f"\nRecommended: {plan.recommended_regime} regime")
    for act in plan.actions:
        print(f"  + {_inr(act.amount):>10} into {act.instrument} "
              f"[{act.section_1961} / new Act s.{act.section_2025}]  "
              f"cuts old-regime tax by {_inr(act.tax_saved)}, lock-in {act.lock_in_years:g} yrs")
    print(f"  Tax payable: {_inr(plan.tax_now)} -> {_inr(plan.tax_after)} "
          f"(net saving {_inr(plan.tax_saved)} for {_inr(plan.invested)} invested)")
    for note in plan.notes:
        print(f"  Note: {note}")


if __name__ == "__main__":
    main()
