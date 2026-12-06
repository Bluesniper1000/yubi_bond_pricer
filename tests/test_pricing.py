"""Closed-form and published anchors for both kernels."""
from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bondpricer import kernel, reference
from bondpricer.calendars import NO_HOLIDAYS
from bondpricer.daycount import DayCount
from bondpricer.errors import SolverError
from bondpricer.schedule import build_schedule, cashflows, fast_rows
from conftest import bond

EXCEL = dict(issue=date(2007, 11, 15), coupon="0.0575", dc=DayCount.THIRTY_360_US)


def _fast_price(spec, settle, y):
    _, _, ai, amt, t = fast_rows(build_schedule(spec, NO_HOLIDAYS), settle)
    M = kernel.build_matrix([amt], [t])
    x = np.array([np.log1p(y / spec.frequency)])
    return kernel.yield_analytics(M, x, np.array([float(spec.frequency)])), ai, M


def test_excel_price_example():
    # Microsoft Excel PRICE(2008-02-15, 2017-11-15, 5.75%, 6.5%, 100, 2, 0) = 94.63436162
    spec = bond(maturity=date(2017, 11, 15), **EXCEL)
    cf = cashflows(build_schedule(spec, NO_HOLIDAYS), date(2008, 2, 15))
    clean = reference.dirty_price(cf, Decimal("0.065")) - cf.accrued
    assert abs(clean - Decimal("94.63436162")) < Decimal("5e-9")
    an, ai, _ = _fast_price(spec, date(2008, 2, 15), 0.065)
    assert an.dirty[0] - ai == pytest.approx(94.63436162, abs=5e-9)


def test_excel_yield_example():
    # Microsoft Excel YIELD(2008-02-15, 2016-11-15, 5.75%, 95.04287, 100, 2, 0) = 6.5% (to 7 dp)
    spec = bond(maturity=date(2016, 11, 15), **EXCEL)
    cf = cashflows(build_schedule(spec, NO_HOLIDAYS), date(2008, 2, 15))
    y = reference.yield_from_dirty(cf, Decimal("95.04287") + cf.accrued)
    assert abs(y - Decimal("0.065")) < Decimal("1e-7")
    assert cf.accrued == Decimal("1.4375")  # 90/360 * 5.75


def test_par_bond_on_coupon_date():
    spec = bond(coupon="0.0625")
    an, ai, _ = _fast_price(spec, date(2022, 7, 15), 0.0625)
    assert ai == 0 and an.dirty[0] == pytest.approx(100.0, abs=1e-11)


def test_annuity_closed_form():
    c, y, n = 5.0, 0.06, 20
    v = 1 / (1 + y / 2)
    closed = (c / 2) * (1 - v ** n) / (y / 2) + 100 * v ** n
    an, _, _ = _fast_price(bond(), date(2020, 1, 15), y)
    assert an.dirty[0] == pytest.approx(closed, abs=1e-11)
    # Macaulay duration closed form (in years)
    mac = sum((k / 2) * (c / 2 if k < n else c / 2 + 100) * v ** k for k in range(1, n + 1)) / closed
    assert an.macaulay[0] == pytest.approx(mac, rel=1e-12)


def test_zero_coupon_closed_form():
    spec = bond(coupon="0", freq=1, maturity=date(2030, 1, 15))
    an, ai, _ = _fast_price(spec, date(2020, 1, 15), 0.04)
    assert ai == 0 and an.dirty[0] == pytest.approx(100 / 1.04 ** 10, abs=1e-11)
    assert an.macaulay[0] == pytest.approx(10.0, abs=1e-12)


def test_risk_measures_match_finite_differences():
    spec = bond(issue=date(2020, 3, 3), coupon="0.0437")
    settle, y, h = date(2023, 5, 17), 0.051, 1e-5
    an, _, M = _fast_price(spec, settle, y)
    f = np.array([2.0])
    p = lambda yy: kernel.present_value(M, np.log1p(np.array([yy]) / 2))[0]  # noqa: E731
    dp = (p(y + h) - p(y - h)) / (2 * h)
    d2p = (p(y + h) - 2 * p(y) + p(y - h)) / h ** 2
    assert an.modified[0] == pytest.approx(-dp / p(y), rel=1e-7)
    assert an.convexity[0] == pytest.approx(d2p / p(y), rel=1e-4)
    assert an.dv01[0] == pytest.approx(-dp * 1e-4, rel=1e-7)
    assert an.yield_elasticity[0] == pytest.approx(-an.modified[0] * y)
    assert f.shape == (1,)


@pytest.mark.parametrize("y", [-0.5, -0.01, 0.0, 1e-9, 0.25, 2.0, 10.0])
def test_extreme_yields_round_trip(y):
    spec = bond(coupon="0.08", maturity=date(2050, 1, 15))
    an, _, M = _fast_price(spec, date(2021, 4, 1), y)
    x, _ = kernel.solve(M, an.dirty)
    assert 2 * np.expm1(x[0]) == pytest.approx(y, abs=1e-12)


def test_solver_rejects_impossible_prices():
    _, _, M = _fast_price(bond(), date(2021, 4, 1), 0.05)
    for bad in (0.0, -5.0, np.nan, np.inf):
        with pytest.raises(SolverError):
            kernel.solve(M, np.array([bad]))


def test_reference_rejects_yield_below_minus_frequency():
    cf = cashflows(build_schedule(bond(), NO_HOLIDAYS), date(2021, 4, 1))
    with pytest.raises(SolverError):
        reference.dirty_price(cf, Decimal("-2"))
