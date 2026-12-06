"""Coupon schedule generation and settlement-time cash-flow extraction.

Schedules are generated *backward from maturity* from a fixed anchor
(``add_months(maturity, -k*step)``), the market standard that keeps the
irregular period (stub) at the front and makes date drift impossible.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .calendars import HolidayCalendar
from .dates import add_months, is_eom
from .daycount import DayCount, year_fraction
from .errors import SettlementError, TermSheetError
from .numeric import REFERENCE_CONTEXT, frac_to_decimal
from .termsheet import BondSpec

_MAX_PERIODS = 12 * 100  # 100 years of monthly coupons


@dataclass(frozen=True, slots=True)
class Period:
    start: date            # unadjusted accrual start
    end: date              # unadjusted accrual end (drives accrual + discount time)
    payment_date: date     # business-day adjusted cash date
    coupon: Decimal        # coupon per 100 face (exact)
    measure: Fraction      # length in coupon periods (1 for regular)
    refs: tuple[tuple[date, date], ...]  # notional reference periods (ICMA)
    regular: bool


@dataclass(frozen=True, slots=True)
class Schedule:
    spec: BondSpec
    periods: tuple[Period, ...]
    ends: tuple[date, ...]           # period ends, for O(log n) settlement lookup
    coupons_f: np.ndarray            # float64 mirrors for the vectorised kernel
    cum_measure_f: np.ndarray        # cumulative period measure, len = n+1

    def accrual_fraction(self, idx: int, settle: date) -> Fraction:
        """Fraction of period ``idx`` elapsed at ``settle`` (in [0, 1])."""
        p = self.periods[idx]
        spec = self.spec
        if settle <= p.start:
            return Fraction(0)
        if p.regular and spec.day_count.fixed_coupon:
            f = year_fraction(spec.day_count, p.start, settle, p.refs, spec.frequency) * spec.frequency
        else:
            num = year_fraction(spec.day_count, p.start, settle, p.refs, spec.frequency)
            den = year_fraction(spec.day_count, p.start, p.end, p.refs, spec.frequency)
            f = num / den if den else Fraction(0)
        return min(f, Fraction(1))


@dataclass(frozen=True, slots=True)
class CashflowSet:
    """Remaining cash flows for one bond at one settlement date (exact)."""

    settle: date
    first_idx: int
    accrual_fraction: Fraction
    accrued: Decimal                 # per 100 face
    amounts: tuple[Decimal, ...]     # per 100 face, coupons (+ redemption on last)
    times: tuple[Fraction, ...]      # in coupon periods from settlement
    payment_dates: tuple[date, ...]
    frequency: int


def _grid(spec: BondSpec, k: int) -> date:
    eom = spec.eom and is_eom(spec.maturity_date)
    return add_months(spec.maturity_date, -k * spec.months_per_period, eom)


def _refs_for(spec: BondSpec, start: date, k_end: int) -> tuple[tuple[date, date], ...]:
    """Notional regular periods on the maturity grid covering [start, grid(k_end)]."""
    refs: list[tuple[date, date]] = []
    k = k_end
    while True:
        hi, lo = _grid(spec, k), _grid(spec, k + 1)
        refs.append((lo, hi))
        if lo <= start:
            break
        k += 1
        if k > _MAX_PERIODS + k_end:
            raise TermSheetError(f"{spec.bond_id}: stub reference periods do not terminate")
    return tuple(reversed(refs))


def _make_period(spec: BondSpec, cal: HolidayCalendar, start: date, end: date,
                 refs: tuple[tuple[date, date], ...], regular: bool,
                 regular_coupon: Decimal | None = None) -> Period:
    if regular and regular_coupon is not None:  # fast path: fixed-coupon regular period
        return Period(start, end, cal.adjust(end, spec.bdc), regular_coupon, _ONE, refs, True)
    dc, f = spec.day_count, spec.frequency
    yf = year_fraction(dc, start, end, refs, f)
    with localcontext(REFERENCE_CONTEXT):
        coupon = spec.coupon_rate * 100 * frac_to_decimal(yf)
    measure = _ONE if regular else yf * f
    if measure < 0:
        raise TermSheetError(f"{spec.bond_id}: negative-length period {start}..{end}")
    # measure == 0 is legal for a stub, e.g. a 30th->31st stub under 30/360
    # accrues 0 days: it carries a zero coupon at time offset 0.
    return Period(start, end, cal.adjust(end, spec.bdc), coupon, measure, refs, regular)


_ONE = Fraction(1)


def build_schedule(spec: BondSpec, cal: HolidayCalendar) -> Schedule:
    return _build_schedule_cached(spec, cal)


@lru_cache(maxsize=1 << 16)
def _build_schedule_cached(spec: BondSpec, cal: HolidayCalendar) -> Schedule:
    boundary = spec.first_coupon_date or spec.issue_date
    step = spec.months_per_period
    eom = spec.eom and is_eom(spec.maturity_date)
    mat = spec.maturity_date
    grid = [mat]
    k = 0
    while grid[-1] > boundary:
        k += 1
        if k > _MAX_PERIODS:
            raise TermSheetError(f"{spec.bond_id}: more than {_MAX_PERIODS} periods")
        grid.append(add_months(mat, -k * step, eom))
    # grid[-1] <= boundary < grid[-2] (or grid == [maturity] if boundary == maturity)
    if spec.first_coupon_date is not None:
        if grid[-1] != spec.first_coupon_date:
            raise TermSheetError(
                f"{spec.bond_id}: first_coupon_date {spec.first_coupon_date} is not on the "
                f"{spec.frequency}x/yr grid anchored at maturity {spec.maturity_date}"
            )
        regular_dates = grid  # first coupon ... maturity (descending)
        k_first = len(grid) - 1
    else:
        regular_dates = grid[:-1] if grid[-1] < spec.issue_date else grid
        k_first = len(regular_dates) - 1

    with localcontext(REFERENCE_CONTEXT):
        reg_coupon = spec.coupon_rate * 100 / spec.frequency if spec.day_count.fixed_coupon else None
    periods: list[Period] = []
    asc = list(reversed(regular_dates))  # ascending: first regular date ... maturity
    front_start, front_end = spec.issue_date, asc[0]
    if front_end > front_start:
        prev_grid = _grid(spec, k_first + 1)
        if prev_grid == front_start:
            periods.append(_make_period(spec, cal, front_start, front_end,
                                        ((front_start, front_end),), True, reg_coupon))
        else:
            refs = _refs_for(spec, front_start, k_first)
            periods.append(_make_period(spec, cal, front_start, front_end, refs, False))
    for a, b in zip(asc, asc[1:]):
        periods.append(_make_period(spec, cal, a, b, ((a, b),), True, reg_coupon))
    if not periods:
        raise TermSheetError(f"{spec.bond_id}: empty schedule")
    if len(periods) == 1 and periods[0].measure == 0:
        raise TermSheetError(f"{spec.bond_id}: bond has zero total accrual time")

    pays = [p.payment_date for p in periods]
    if any(b < a for a, b in zip(pays, pays[1:])):
        raise TermSheetError(f"{spec.bond_id}: payment dates not monotone after adjustment")

    coupons_f = np.array([float(p.coupon) for p in periods], dtype=np.float64)
    # Only the first period can be irregular, so the cumulative measure is exact
    # as float: m0 + k for integer k.
    cum = np.arange(len(periods) + 1, dtype=np.float64)
    cum[1:] += float(periods[0].measure) - 1.0
    return Schedule(spec, tuple(periods), tuple(p.end for p in periods), coupons_f, cum)


def locate(schedule: Schedule, settle: date) -> int:
    """Index of the period containing ``settle`` (first period with end > settle)."""
    spec = schedule.spec
    if settle < spec.issue_date:
        raise SettlementError(f"{spec.bond_id}: settlement {settle} before issue {spec.issue_date}")
    idx = bisect_right(schedule.ends, settle)
    if idx >= len(schedule.periods):
        raise SettlementError(f"{spec.bond_id}: settlement {settle} on/after maturity {spec.maturity_date}")
    return idx


def cashflows(schedule: Schedule, settle: date) -> CashflowSet:
    """Exact remaining cash flows. Coupon on the settlement date goes to the seller."""
    idx = locate(schedule, settle)
    spec = schedule.spec
    periods = schedule.periods[idx:]
    frac = schedule.accrual_fraction(idx, settle)
    with localcontext(REFERENCE_CONTEXT):
        accrued = periods[0].coupon * frac_to_decimal(frac)
        amounts = [p.coupon for p in periods]
        amounts[-1] += spec.redemption
    t = periods[0].measure * (1 - frac)
    times: list[Fraction] = []
    for j, p in enumerate(periods):
        if j:
            t += p.measure
        times.append(t)
    return CashflowSet(settle, idx, frac, accrued, tuple(amounts), tuple(times),
                       tuple(p.payment_date for p in periods), spec.frequency)


def fast_rows(schedule: Schedule, settle: date) -> tuple[int, float, float, np.ndarray, np.ndarray]:
    """Float64 view of :func:`cashflows` for the vectorised kernel.

    Returns (first_idx, accrual_fraction, accrued, amounts, times).  Derived from
    the same exact Fractions, so it differs from the reference path only by the
    final float rounding of each quantity.
    """
    idx = locate(schedule, settle)
    frac = schedule.accrual_fraction(idx, settle)
    p0 = schedule.periods[idx]
    amounts = schedule.coupons_f[idx:].copy()
    amounts[-1] += float(schedule.spec.redemption)
    cum = schedule.cum_measure_f
    t1 = float(p0.measure * (1 - frac))
    times = t1 + (cum[idx + 1:] - cum[idx + 1])
    with localcontext(REFERENCE_CONTEXT):
        accrued = float(p0.coupon * frac_to_decimal(frac))
    return idx, float(frac), accrued, amounts, times
