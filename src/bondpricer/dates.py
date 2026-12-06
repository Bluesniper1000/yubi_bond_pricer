"""Calendar-free date arithmetic used by schedule generation."""
from __future__ import annotations

import calendar as _cal
from datetime import date


_DIM = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def days_in_month(year: int, month: int) -> int:
    if month == 2 and _cal.isleap(year):
        return 29
    return _DIM[month - 1]


def is_leap(year: int) -> bool:
    return _cal.isleap(year)


def is_eom(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and is_eom(d)


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift ``d`` by ``months`` calendar months.

    The day is clamped to the target month length.  With ``eom=True`` and ``d``
    on a month end, the result is pinned to the target month end (EOM rule).
    Callers must always shift from a fixed anchor (never iteratively) so that
    a 31st -> 30th -> 30th drift cannot occur.
    """
    y, m0 = divmod(d.month - 1 + months, 12)
    y += d.year
    m = m0 + 1
    dim = days_in_month(y, m)
    day = dim if (eom and is_eom(d)) else min(d.day, dim)
    return date(y, m, day)
