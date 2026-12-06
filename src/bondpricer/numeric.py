"""Shared exact-arithmetic helpers."""
from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction

#: 34 significant digits (IEEE-754 decimal128) for the reference kernel.
REFERENCE_CONTEXT = Context(prec=34, rounding=ROUND_HALF_EVEN)


def frac_to_decimal(f: Fraction) -> Decimal:
    with localcontext(REFERENCE_CONTEXT):
        return Decimal(f.numerator) / Decimal(f.denominator)


_WIDE = Context(prec=400, rounding=ROUND_HALF_EVEN, Emax=999_999, Emin=-999_999)
_QUANTA = {p: Decimal(1).scaleb(-p) for p in range(0, 19)}


def quantize(x: float | Decimal | None, places: int) -> str:
    """Deterministic banker's rounding of a float/Decimal to a fixed-point string."""
    if x is None:
        return ""
    d = x if isinstance(x, Decimal) else Decimal(x)  # Decimal(float) is exact
    if not d.is_finite():
        return ""
    # Wide context: any finite float (|x| < 1.8e308) quantizes without overflow.
    q = d.quantize(_QUANTA[places], rounding=ROUND_HALF_EVEN, context=_WIDE)
    if q.is_zero():
        q = abs(q)  # never emit "-0.000"
    return format(q, "f")
