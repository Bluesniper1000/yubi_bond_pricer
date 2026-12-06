"""Zero-coupon discount curve (continuously compounded, ACT/365F time)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from .errors import QuoteError


@dataclass(frozen=True)
class ZeroCurve:
    """Linear interpolation in zero rate; flat extrapolation at both ends.

    Linear-in-zero-rate is chosen over cubic splines because it is local (a
    pillar bump only moves its neighbours), monotone-safe and O(log n).
    """

    tenors: np.ndarray  # years, strictly increasing, > 0
    rates: np.ndarray   # continuously compounded

    def __post_init__(self) -> None:
        t, r = np.asarray(self.tenors, float), np.asarray(self.rates, float)
        if t.ndim != 1 or t.size == 0 or t.size != r.size:
            raise QuoteError("curve needs matching, non-empty tenor/rate vectors")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
            raise QuoteError("curve contains non-finite values")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise QuoteError("curve tenors must be positive and strictly increasing")
        object.__setattr__(self, "tenors", t)
        object.__setattr__(self, "rates", r)

    def zero_rate(self, t: np.ndarray) -> np.ndarray:
        return np.interp(t, self.tenors, self.rates)

    def discount(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, float)
        return np.exp(-self.zero_rate(t) * t)

    @classmethod
    def from_csv(cls, path: Path) -> "ZeroCurve":
        with open(path, newline="", encoding="utf-8") as fh:
            rows = sorted((float(r["tenor_years"]), float(r["zero_rate"])) for r in csv.DictReader(fh))
        return cls(np.array([a for a, _ in rows]), np.array([b for _, b in rows]))


def year_times(settle: date, pay_dates: tuple[date, ...]) -> np.ndarray:
    """ACT/365F year fractions from settlement to each payment (>= 0)."""
    o = settle.toordinal()
    return np.maximum(np.array([d.toordinal() - o for d in pay_dates], float), 0.0) / 365.0
