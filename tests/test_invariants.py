"""Property-based invariants over randomly generated term sheets (Hypothesis).

Every test draws hundreds of bonds spanning all frequencies, day counts,
business-day conventions, EOM flags, short/long stubs and settlement dates.
"""
from datetime import date
from decimal import Decimal, localcontext

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from bondpricer import kernel, reference
from bondpricer.numeric import REFERENCE_CONTEXT
from bondpricer.schedule import build_schedule, cashflows, fast_rows
from conftest import bond_and_settle, cal_for

yields = st.floats(-0.05, 0.40, allow_nan=False)


def _row(spec, settle):
    return fast_rows(build_schedule(spec, cal_for(spec)), settle)


@given(bond_and_settle(), yields)
def test_yield_price_round_trip(bs, y):
    spec, settle = bs
    _, _, _, amt, t = _row(spec, settle)
    M = kernel.build_matrix([amt], [t])
    x = np.array([np.log1p(y / spec.frequency)])
    p = kernel.present_value(M, x)
    x2, _ = kernel.solve(M, p)
    assert abs(spec.frequency * np.expm1(x2[0]) - y) < 1e-10


@given(bond_and_settle(), yields, st.floats(1e-6, 0.05))
def test_price_strictly_decreasing_and_convex_in_yield(bs, y, dy):
    spec, settle = bs
    _, _, _, amt, t = _row(spec, settle)
    M = kernel.build_matrix([amt], [t])
    f = np.array([float(spec.frequency)])
    an = kernel.yield_analytics(M, np.log1p(np.array([y]) / f), f)
    p_up = kernel.present_value(M, np.log1p(np.array([y + dy]) / f))[0]
    assert p_up < an.dirty[0]
    assert an.convexity[0] > 0 and an.modified[0] > 0 and an.dv01[0] > 0
    assert an.macaulay[0] <= (spec.maturity_date - settle).days / 365.0 * 1.02 + 1.0


@given(bond_and_settle())
def test_accrued_interest_bounds_and_dirty_clean_identity(bs):
    spec, settle = bs
    sched = build_schedule(spec, cal_for(spec))
    cf = cashflows(sched, settle)
    coupon = sched.periods[cf.first_idx].coupon
    assert 0 <= cf.accrued <= coupon
    assert 0 <= cf.accrual_fraction <= 1
    assert all(b >= a for a, b in zip(cf.times, cf.times[1:]))  # times non-decreasing
    assert cf.times[0] >= 0
    # Accrued is exactly coupon * elapsed fraction (rational arithmetic, 34-digit rounding)
    with localcontext(REFERENCE_CONTEXT):
        expected = coupon * cf.accrual_fraction.numerator / cf.accrual_fraction.denominator
        assert abs(cf.accrued - expected) <= Decimal("1e-29")


@given(bond_and_settle(max_years=30), yields)
def test_fast_kernel_matches_34_digit_reference(bs, y):
    spec, settle = bs
    cf = cashflows(build_schedule(spec, cal_for(spec)), settle)
    _, _, ai, amt, t = _row(spec, settle)
    M = kernel.build_matrix([amt], [t])
    fast = kernel.present_value(M, np.log1p(np.array([y]) / spec.frequency))[0]
    ref = reference.dirty_price(cf, Decimal(y))
    assert abs(Decimal(fast) - ref) < Decimal("1e-9")
    assert abs(Decimal(ai) - cf.accrued) < Decimal("1e-12")


@given(st.lists(st.tuples(bond_and_settle(), yields), min_size=2, max_size=12), st.randoms())
def test_batch_invariance_is_bitwise(items, rnd):
    """A bond's price is bit-identical whether priced alone or in any batch/order."""
    rows = [_row(s, d) for (s, d), _ in items]
    xs = np.array([np.log1p(y / s.frequency) for (s, _), y in items])
    alone = [kernel.present_value(kernel.build_matrix([r[3]], [r[4]]), xs[i:i + 1])[0]
             for i, r in enumerate(rows)]
    order = list(range(len(rows)))
    rnd.shuffle(order)
    M = kernel.build_matrix([rows[i][3] for i in order], [rows[i][4] for i in order])
    batch = kernel.present_value(M, xs[order])
    for k, i in enumerate(order):
        assert batch[k] == alone[i]  # exact equality, not approx
    # Solver is batch-invariant too
    xb, _ = kernel.solve(M, batch)
    for k, i in enumerate(order):
        xa, _ = kernel.solve(kernel.build_matrix([rows[i][3]], [rows[i][4]]), np.array([alone[i]]))
        assert xb[k] == xa[0]


@given(bond_and_settle(), st.floats(0.0, 0.2))
def test_dirty_price_drops_by_coupon_across_payment(bs, y):
    """Pull-to-par sanity: dirty(day before coupon) ~ dirty(coupon date) + coupon."""
    spec, settle = bs
    s = build_schedule(spec, cal_for(spec))
    cf = cashflows(s, settle)
    if len(cf.amounts) < 2 or cf.times[0] == 0:
        return
    pay = s.periods[cf.first_idx].end
    before = date.fromordinal(pay.toordinal() - 1)
    if before < spec.issue_date:
        return
    cb, ca = cashflows(s, before), cashflows(s, pay)
    yd = Decimal(y)
    pb, pa = reference.dirty_price(cb, yd), reference.dirty_price(ca, yd)
    coupon = cb.amounts[0]
    # one day of carry is tiny relative to the jump
    assert abs((pb - pa) - coupon) < Decimal("0.2") + coupon * Decimal("0.01")
