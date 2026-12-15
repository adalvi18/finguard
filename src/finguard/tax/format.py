"""Rupee formatting with Indian digit grouping (lakh / crore): ₹18,00,000."""

from __future__ import annotations


def inr(x: float) -> str:
    neg, digits = x < 0, str(int(round(abs(x))))
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        groups.insert(0, head)
        digits = ",".join(groups) + "," + tail
    return f"{'−' if neg else ''}₹{digits}"
