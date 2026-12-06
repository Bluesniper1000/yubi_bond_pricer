"""Price elasticity of demand for bonds.

Model: constant-elasticity demand ``Q = A * P^eps`` fitted by OLS on
``ln Q = a + eps * ln P`` over observed (price, quantity) prints.  For a bond
``eps`` is typically large and negative (small price moves clear large size).

Application: the price at which the market absorbs an order of size ``q``
when fair value is ``P0``::

    Q0 = A * P0^eps                     (natural demand at fair value)
    P(q) = P0 * (q / Q0)^(1/eps)        (move along the demand curve)

so selling more than natural demand requires a concession (P < P0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MIN_OBS = 5


@dataclass(frozen=True, slots=True)
class DemandCurve:
    elasticity: float
    log_a: float
    std_err: float
    r2: float
    n: int

    @property
    def significant(self) -> bool:
        """Downward sloping and |t| > 1.96 (95% two-sided, normal approx.)."""
        return self.elasticity < 0 and self.std_err > 0 and abs(self.elasticity / self.std_err) > 1.96

    def quantity_at(self, price: float) -> float:
        return math.exp(self.log_a + self.elasticity * math.log(price))

    def price_for_quantity(self, fair_price: float, quantity: float) -> float:
        if quantity <= 0 or fair_price <= 0:
            raise ValueError("price and quantity must be positive")
        q0 = self.quantity_at(fair_price)
        return fair_price * (quantity / q0) ** (1.0 / self.elasticity)


def fit_demand(prices: np.ndarray, quantities: np.ndarray) -> DemandCurve | None:
    """OLS log-log fit. Returns None if the data cannot identify a curve."""
    p = np.asarray(prices, float)
    q = np.asarray(quantities, float)
    keep = np.isfinite(p) & np.isfinite(q) & (p > 0) & (q > 0)
    p, q = p[keep], q[keep]
    n = int(p.size)
    if n < MIN_OBS:
        return None
    x, y = np.log(p), np.log(q)
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    if sxx <= 1e-18:
        return None
    eps = float(((x - xm) * (y - ym)).sum() / sxx)
    a = float(ym - eps * xm)
    resid = y - (a + eps * x)
    sse = float((resid ** 2).sum())
    sst = float(((y - ym) ** 2).sum())
    se = math.sqrt(sse / (n - 2) / sxx) if n > 2 else float("inf")
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    return DemandCurve(eps, a, se, r2, n)
