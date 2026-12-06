"""34-digit Decimal reference kernel.

Independent of the float kernel (no shared numerics beyond the exact
CashflowSet).  Used for (a) ``--precision reference`` runs and (b) the parity
audit, which proves the fast kernel matches to < 1e-9 per 100 face.
"""
from __future__ import annotations

from decimal import Decimal, localcontext

from .errors import SolverError
from .numeric import REFERENCE_CONTEXT, frac_to_decimal
from .schedule import CashflowSet

_TOL = Decimal("1e-28")


def _pv_at_log_base(cfs: CashflowSet, L: Decimal) -> tuple[Decimal, Decimal]:
    """P and dP/dL where L = ln(1 + y/f)."""
    p = Decimal(0)
    d = Decimal(0)
    for amt, t in zip(cfs.amounts, cfs.times):
        td = frac_to_decimal(t)
        v = amt * (-td * L).exp()
        p += v
        d -= td * v
    return p, d


def dirty_price(cfs: CashflowSet, y: Decimal) -> Decimal:
    f = Decimal(cfs.frequency)
    with localcontext(REFERENCE_CONTEXT):
        base = 1 + y / f
        if base <= 0:
            raise SolverError(f"yield {y} <= -frequency")
        return _pv_at_log_base(cfs, base.ln())[0]


def yield_from_dirty(cfs: CashflowSet, target: Decimal, max_iter: int = 200) -> Decimal:
    if target <= 0:
        raise SolverError("price must be > 0")
    f = Decimal(cfs.frequency)
    with localcontext(REFERENCE_CONTEXT):
        lo, hi = Decimal("-0.5"), Decimal("0.5")
        while _pv_at_log_base(cfs, lo)[0] < target:
            lo *= 2
            if lo < -1000:
                raise SolverError("cannot bracket")
        while _pv_at_log_base(cfs, hi)[0] > target:
            hi *= 2
            if hi > 1000:
                raise SolverError("cannot bracket")
        L = (lo + hi) / 2
        for _ in range(max_iter):
            p, d = _pv_at_log_base(cfs, L)
            g = p - target
            if g > 0:
                lo = L
            else:
                hi = L
            step = L - g / d if d else hi + 1
            nxt = step if lo < step < hi else (lo + hi) / 2
            if abs(nxt - L) <= _TOL:
                L = nxt
                break
            L = nxt
        else:
            raise SolverError("reference solver did not converge")
        return f * (L.exp() - 1)
