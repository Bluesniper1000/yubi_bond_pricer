from datetime import date
from decimal import Decimal
from fractions import Fraction

import pytest

from bondpricer.calendars import WEEKENDS_ONLY, BusinessDayConvention as B, HolidayCalendar
from bondpricer.daycount import DayCount
from bondpricer.errors import SettlementError, TermSheetError
from bondpricer.schedule import build_schedule, cashflows
from conftest import bond
from bondpricer.calendars import NO_HOLIDAYS


def test_regular_semiannual_schedule():
    s = build_schedule(bond(), NO_HOLIDAYS)
    assert len(s.periods) == 20
    assert all(p.regular and p.measure == 1 and p.coupon == Decimal("2.5") for p in s.periods)
    assert s.periods[0].start == date(2020, 1, 15) and s.periods[-1].end == date(2030, 1, 15)
    # contiguity
    assert all(a.end == b.start for a, b in zip(s.periods, s.periods[1:]))


def test_eom_rule_pins_month_ends():
    s = build_schedule(bond(issue=date(2020, 2, 29), maturity=date(2025, 8, 31), eom=True), NO_HOLIDAYS)
    ends = [p.end for p in s.periods]
    assert date(2021, 2, 28) in ends and date(2024, 2, 29) in ends and date(2022, 8, 31) in ends


def test_no_eom_keeps_anchor_day_without_drift():
    s = build_schedule(bond(issue=date(2020, 2, 29), maturity=date(2025, 8, 31), eom=False), NO_HOLIDAYS)
    ends = [p.end for p in s.periods]
    assert date(2022, 8, 31) in ends and date(2023, 2, 28) in ends  # back to 31, never stuck on 28/30


def test_short_front_stub():
    s = build_schedule(bond(issue=date(2020, 3, 1)), NO_HOLIDAYS)
    stub = s.periods[0]
    assert not stub.regular and stub.end == date(2020, 7, 15)
    assert stub.measure == Fraction((date(2020, 7, 15) - date(2020, 3, 1)).days,
                                    (date(2020, 7, 15) - date(2020, 1, 15)).days)
    assert abs(stub.coupon - Decimal("2.5") * 68 / 91) < Decimal("1e-26")
    assert stub.measure == Fraction(68, 91)


def test_long_front_stub_via_first_coupon():
    s = build_schedule(bond(issue=date(2019, 12, 1), first_coupon_date=date(2020, 7, 15)), NO_HOLIDAYS)
    stub = s.periods[0]
    assert not stub.regular and 1 < stub.measure < 2
    assert len(stub.refs) == 2


def test_off_grid_first_coupon_rejected():
    with pytest.raises(TermSheetError):
        build_schedule(bond(first_coupon_date=date(2020, 7, 20)), NO_HOLIDAYS)


def test_modified_following_does_not_cross_month():
    # 2026-01-31 is a Saturday: FOLLOWING -> Feb 2, MODIFIED_FOLLOWING -> Jan 30
    s1 = build_schedule(bond(issue=date(2025, 7, 31), maturity=date(2026, 1, 31), bdc=B.FOLLOWING,
                             cal="WEEKENDS"), WEEKENDS_ONLY)
    s2 = build_schedule(bond(issue=date(2025, 7, 31), maturity=date(2026, 1, 31),
                             bdc=B.MODIFIED_FOLLOWING, cal="WEEKENDS"), WEEKENDS_ONLY)
    assert s1.periods[-1].payment_date == date(2026, 2, 2)
    assert s2.periods[-1].payment_date == date(2026, 1, 30)
    assert s2.periods[-1].end == date(2026, 1, 31)  # accrual stays unadjusted


def test_holiday_calendar_adjustment():
    cal = HolidayCalendar("X", frozenset({date(2026, 1, 15)}))
    assert cal.adjust(date(2026, 1, 15), B.FOLLOWING) == date(2026, 1, 16)
    assert cal.adjust(date(2026, 1, 15), B.PRECEDING) == date(2026, 1, 14)


def test_settlement_bounds():
    s = build_schedule(bond(), NO_HOLIDAYS)
    with pytest.raises(SettlementError):
        cashflows(s, date(2020, 1, 14))
    with pytest.raises(SettlementError):
        cashflows(s, date(2030, 1, 15))
    cf = cashflows(s, date(2030, 1, 14))
    assert len(cf.amounts) == 1 and cf.amounts[0] == Decimal("102.5")


def test_coupon_on_settlement_date_goes_to_seller():
    s = build_schedule(bond(), NO_HOLIDAYS)
    cf = cashflows(s, date(2025, 1, 15))
    assert cf.accrued == 0 and cf.times[0] == 1 and len(cf.amounts) == 10


def test_actual_accrual_conventions_pay_actual_coupons():
    s = build_schedule(bond(dc=DayCount.ACT_360, issue=date(2024, 1, 15), maturity=date(2025, 1, 15)),
                       NO_HOLIDAYS)
    assert abs(s.periods[0].coupon - Decimal(5) * 182 / 360) < Decimal("1e-26")


def test_zero_length_30_360_stub_is_legal():
    s = build_schedule(bond(dc=DayCount.THIRTY_360_US, issue=date(2023, 8, 30),
                            maturity=date(2028, 8, 31)), NO_HOLIDAYS)
    assert s.periods[0].measure == 0 and s.periods[0].coupon == 0
    cf = cashflows(s, date(2023, 8, 30))
    assert cf.times[0] == 0


def test_invalid_term_sheets():
    for kw in (dict(freq=3), dict(maturity=date(2020, 1, 15)), dict(coupon="-0.01"), dict(coupon="1.5"),
               dict(redemption=Decimal(0)), dict(first_coupon_date=date(2019, 1, 1))):
        with pytest.raises(TermSheetError):
            bond(**kw)
