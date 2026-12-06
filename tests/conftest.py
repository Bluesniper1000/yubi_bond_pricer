from __future__ import annotations

import os
from datetime import date
from decimal import Decimal

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

from bondpricer.calendars import NO_HOLIDAYS, WEEKENDS_ONLY, BusinessDayConvention, HolidayCalendar
from bondpricer.dates import add_months, is_eom
from bondpricer.daycount import DayCount
from bondpricer.termsheet import BondSpec

# "ci" (default): derandomised so every build sees the identical example set.
# "explore": fresh random seeds and 10x examples, for hunting new counter-examples.
settings.register_profile("ci", max_examples=300, deadline=None, derandomize=True,
                          suppress_health_check=[HealthCheck.too_slow])
settings.register_profile("explore", max_examples=3000, deadline=None,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))

CALS = {"NONE": NO_HOLIDAYS, "WEEKENDS": WEEKENDS_ONLY}


def cal_for(spec: BondSpec) -> HolidayCalendar:
    return CALS[spec.calendar]


def bond(issue=date(2020, 1, 15), maturity=date(2030, 1, 15), coupon="0.05", freq=2,
         dc=DayCount.ACT_ACT_ICMA, bdc=BusinessDayConvention.UNADJUSTED, cal="NONE", **kw) -> BondSpec:
    return BondSpec("T", issue, maturity, Decimal(coupon), freq, dc, bdc, cal, **kw)


@st.composite
def bond_and_settle(draw, max_years: int = 40):
    freq = draw(st.sampled_from([1, 2, 4, 12]))
    step = 12 // freq
    dc = draw(st.sampled_from(list(DayCount)))
    bdc = draw(st.sampled_from(list(BusinessDayConvention)))
    cal = draw(st.sampled_from(sorted(CALS)))
    issue = draw(st.dates(date(1995, 1, 1), date(2035, 12, 31)))
    n = draw(st.integers(1, max_years * freq))
    maturity = add_months(issue, n * step, eom=draw(st.booleans()))
    maturity = maturity.replace(day=min(maturity.day, 28)) if draw(st.booleans()) else maturity
    if maturity <= issue:
        maturity = add_months(issue, step)
    eom = draw(st.booleans())
    first_coupon = None
    if draw(st.integers(0, 3)) == 0 and n >= 2:
        k = draw(st.integers(1, n))
        fc = add_months(maturity, -k * step, eom and is_eom(maturity))
        if issue < fc <= maturity:
            first_coupon = fc
    coupon = Decimal(draw(st.integers(0, 20_000))) / Decimal(100_000)
    spec = BondSpec("H", issue, maturity, coupon, freq, dc, bdc, cal, first_coupon, eom)
    settle_off = draw(st.integers(0, (maturity - issue).days - 1))
    settle = date.fromordinal(issue.toordinal() + settle_off)
    return spec, settle
