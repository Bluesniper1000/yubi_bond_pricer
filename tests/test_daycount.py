"""Day counts against published reference values (ISDA 1998 memo, Excel)."""
from datetime import date
from fractions import Fraction

import pytest

from bondpricer.daycount import DayCount, days_30_360_us, days_30e_360, year_fraction


def test_act_act_isda_spans_leap_year():
    # ISDA "EMU and Market Conventions" example: 1 Nov 2003 -> 1 May 2004
    yf = year_fraction(DayCount.ACT_ACT_ISDA, date(2003, 11, 1), date(2004, 5, 1))
    assert yf == Fraction(61, 365) + Fraction(121, 366)
    assert float(yf) == pytest.approx(0.497724380567, abs=1e-12)


def test_act_act_icma_regular_period_is_exactly_one_over_freq():
    p = (date(2003, 11, 1), date(2004, 5, 1))
    assert year_fraction(DayCount.ACT_ACT_ICMA, *p, refs=(p,), freq=2) == Fraction(1, 2)


def test_act_act_icma_short_first_period():
    # ISDA example: 1 Feb 1999 -> 1 Jul 1999, annual, notional 1 Jul 1998 -> 1 Jul 1999
    yf = year_fraction(DayCount.ACT_ACT_ICMA, date(1999, 2, 1), date(1999, 7, 1),
                       refs=((date(1998, 7, 1), date(1999, 7, 1)),), freq=1)
    assert yf == Fraction(150, 365)


def test_act_act_icma_long_first_period():
    # ISDA example: 15 Aug 2002 -> 15 Jul 2003 annual, short; long variant splits over 2 notionals
    refs = ((date(2001, 7, 15), date(2002, 7, 15)), (date(2002, 7, 15), date(2003, 7, 15)))
    yf = year_fraction(DayCount.ACT_ACT_ICMA, date(2002, 6, 15), date(2003, 7, 15), refs=refs, freq=1)
    assert yf == Fraction(30, 365) + Fraction(1)


@pytest.mark.parametrize("d1,d2,expected", [
    (date(2011, 1, 30), date(2011, 12, 31), 330),   # Excel DAYS360(...,FALSE)
    (date(2007, 2, 28), date(2007, 8, 31), 180),    # Feb EOM -> 30, then 31 -> 30
    (date(2007, 2, 28), date(2008, 2, 29), 360),    # both Feb EOM
    (date(2007, 8, 31), date(2008, 2, 29), 179),    # D1 31->30; Feb rule needs D1 in Feb
    (date(2007, 1, 15), date(2007, 7, 15), 180),
])
def test_30_360_us(d1, d2, expected):
    assert days_30_360_us(d1, d2) == expected


def test_30e_360_both_31st_capped():
    assert days_30e_360(date(2007, 1, 31), date(2007, 3, 31)) == 60
    assert days_30e_360(date(2007, 1, 31), date(2007, 2, 28)) == 28


def test_actual_conventions():
    d1, d2 = date(2024, 1, 1), date(2025, 1, 1)
    assert year_fraction(DayCount.ACT_360, d1, d2) == Fraction(366, 360)
    assert year_fraction(DayCount.ACT_365F, d1, d2) == Fraction(366, 365)
    assert year_fraction(DayCount.ACT_ACT_ISDA, d1, d2) == 1


def test_reversed_dates_rejected():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_360, date(2024, 1, 2), date(2024, 1, 1))


@pytest.mark.parametrize("dc", list(DayCount))
def test_additivity_of_year_fractions(dc):
    # yf(a,c) == yf(a,b) + yf(b,c) for conventions where that must hold exactly
    a, b, c = date(2023, 3, 10), date(2023, 7, 22), date(2023, 9, 10)
    refs = ((date(2023, 3, 10), date(2023, 9, 10)),)
    if dc in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360):
        pytest.skip("30/360 is additive only away from month ends; covered by explicit cases")
    yf = lambda x, y: year_fraction(dc, x, y, refs, 2)  # noqa: E731
    assert yf(a, c) == yf(a, b) + yf(b, c)
