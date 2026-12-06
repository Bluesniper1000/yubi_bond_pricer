"""Day-count conventions computed in exact rational arithmetic.

Every year fraction is a :class:`fractions.Fraction`, so accrued interest and
coupon amounts carry *zero* floating-point error before the final rounding.
"""
from __future__ import annotations

from datetime import date
from enum import Enum
from fractions import Fraction
from typing import Sequence

from .dates import days_in_month, is_last_day_of_feb, is_leap
from .errors import TermSheetError

RefPeriods = Sequence[tuple[date, date]]


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"

    @property
    def fixed_coupon(self) -> bool:
        """Regular coupons pay exactly rate/frequency (bond-market style)."""
        return self in _FIXED_COUPON


_FIXED_COUPON = frozenset({DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_US, DayCount.THIRTY_E_360})


def days_30_360_us(d1: date, d2: date) -> int:
    """30/360 US (SIA / NASD, Excel basis 0) including the February EOM rule."""
    D1, D2 = d1.day, d2.day
    if is_last_day_of_feb(d1):
        if is_last_day_of_feb(d2):
            D2 = 30
        D1 = 30
    if D2 == 31 and D1 >= 30:
        D2 = 30
    if D1 == 31:
        D1 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (D2 - D1)


def days_30e_360(d1: date, d2: date) -> int:
    """30E/360 (Eurobond basis): both 31sts become 30."""
    D1, D2 = min(d1.day, 30), min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (D2 - D1)


def _act_act_isda(d1: date, d2: date) -> Fraction:
    if d1.year == d2.year:
        return Fraction((d2 - d1).days, 366 if is_leap(d1.year) else 365)
    first = Fraction((date(d1.year + 1, 1, 1) - d1).days, 366 if is_leap(d1.year) else 365)
    last = Fraction((d2 - date(d2.year, 1, 1)).days, 366 if is_leap(d2.year) else 365)
    return first + (d2.year - d1.year - 1) + last


def _act_act_icma(d1: date, d2: date, refs: RefPeriods, freq: int) -> Fraction:
    """Sum over notional reference periods of overlap / (freq * period length)."""
    total = Fraction(0)
    for rs, re in refs:
        lo, hi = max(d1, rs), min(d2, re)
        if hi > lo:
            total += Fraction((hi - lo).days, freq * (re - rs).days)
    return total


def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    refs: RefPeriods | None = None,
    freq: int | None = None,
) -> Fraction:
    """Exact year fraction between ``d1`` and ``d2`` (``d1 <= d2``)."""
    if d2 < d1:
        raise ValueError(f"year_fraction requires d1 <= d2, got {d1} > {d2}")
    if dc is DayCount.ACT_360:
        return Fraction((d2 - d1).days, 360)
    if dc is DayCount.ACT_365F:
        return Fraction((d2 - d1).days, 365)
    if dc is DayCount.THIRTY_360_US:
        return Fraction(days_30_360_us(d1, d2), 360)
    if dc is DayCount.THIRTY_E_360:
        return Fraction(days_30e_360(d1, d2), 360)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if dc is DayCount.ACT_ACT_ICMA:
        if not refs or not freq:
            raise TermSheetError("ACT/ACT ICMA needs reference periods and a frequency")
        return _act_act_icma(d1, d2, refs, freq)
    raise TermSheetError(f"unsupported day count {dc!r}")


__all__ = ["DayCount", "year_fraction", "days_30_360_us", "days_30e_360", "days_in_month"]
