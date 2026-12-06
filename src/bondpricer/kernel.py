"""Vectorised float64 pricing kernel.

All discounting is written in one canonical form::

    P(x) = sum_j CF_j * exp(-(A_j + T_j * x))

* Yield-to-maturity: ``x = ln(1 + y/f)``, ``T`` = time in coupon periods, ``A = 0``.
* Z-spread:          ``x = s`` (cont. comp.), ``T`` = years, ``A = z(T) * T``.

``P`` is strictly decreasing and convex in ``x`` whenever all CF >= 0 and some
T > 0, so the root of ``P(x) = target`` is unique and a bracketed Newton solve
is globally convergent.

Determinism contract (tested): accumulation is a strictly sequential left-to-right
row scan (``np.add.accumulate``), and padded columns hold CF = 0, T = 0, A = 0 which add an
exact ``+0.0``.  Each row's result is therefore *bitwise* independent of the
batch it is priced in, of batch order, and of the padding width.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import SolverError

X_TOL = 1e-15
P_RTOL = 1e-14
MAX_ITER = 200


@dataclass(slots=True)
class CashflowMatrix:
    cf: np.ndarray  # (n, m)
    T: np.ndarray   # (n, m)
    A: np.ndarray   # (n, m)

    @property
    def n(self) -> int:
        return self.cf.shape[0]


def build_matrix(rows_cf: list[np.ndarray], rows_t: list[np.ndarray],
                 rows_a: list[np.ndarray] | None = None) -> CashflowMatrix:
    n = len(rows_cf)
    m = max((len(r) for r in rows_cf), default=1)
    cf = np.zeros((n, m))
    T = np.zeros((n, m))
    A = np.zeros((n, m))
    for i in range(n):
        k = len(rows_cf[i])
        cf[i, :k] = rows_cf[i]
        T[i, :k] = rows_t[i]
        if rows_a is not None:
            A[i, :k] = rows_a[i]
    return CashflowMatrix(cf, T, A)


def _rowsum(v: np.ndarray) -> np.ndarray:
    """Strictly sequential left-to-right row sum.

    ``np.add.accumulate`` is sequential by definition, unlike ``np.sum`` whose
    pairwise tree depends on the row length; with trailing zero padding this
    makes every row's sum bitwise independent of the padding width.
    """
    if v.shape[1] == 0:
        return np.zeros(v.shape[0])
    return np.add.accumulate(v, axis=1)[:, -1].copy()


def present_value(M: CashflowMatrix, x: np.ndarray) -> np.ndarray:
    return _rowsum(M.cf * np.exp(-(M.A + M.T * x[:, None])))


def pv_and_derivs(M: CashflowMatrix, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (P, dP/dx, d2P/dx2)."""
    v = M.cf * np.exp(-(M.A + M.T * x[:, None]))
    tv = M.T * v
    return _rowsum(v), -_rowsum(tv), _rowsum(M.T * tv)


def _masked_pv(M: CashflowMatrix, x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    sub = CashflowMatrix(M.cf[rows], M.T[rows], M.A[rows])
    return present_value(sub, x[rows])


def solve(M: CashflowMatrix, target: np.ndarray, x0: np.ndarray | None = None
          ) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``P(x) = target`` row-wise. Returns (x, iterations).

    Phase 1 expands a bracket [lo, hi] with P(lo) >= target >= P(hi).
    Phase 2 runs Newton, falling back to bisection whenever a step leaves the
    bracket.  Rows freeze individually on convergence.
    """
    n = M.n
    target = np.asarray(target, dtype=np.float64)
    if n == 0:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    if not np.all(np.isfinite(target)) or np.any(target <= 0):
        raise SolverError("target prices must be finite and > 0")
    if np.any(M.cf.sum(axis=1) <= 0):
        raise SolverError("each row needs positive cash flows")

    lo = np.full(n, -0.5)
    hi = np.full(n, 0.5)
    for _ in range(64):
        bad = present_value(M, lo) < target
        if not bad.any():
            break
        lo = np.where(bad, lo * 2.0, lo)
    else:
        raise SolverError("could not bracket root from below (price too high)")
    for _ in range(64):
        bad = present_value(M, hi) > target
        if not bad.any():
            break
        hi = np.where(bad, hi * 2.0, hi)
    else:
        raise SolverError("could not bracket root from above (price too low)")

    x = np.clip(x0 if x0 is not None else np.zeros(n), lo, hi)
    x = np.where(np.isfinite(x), x, 0.5 * (lo + hi))
    iters = np.zeros(n, dtype=np.int64)
    active = np.ones(n, dtype=bool)
    for _ in range(MAX_ITER):
        rows = np.flatnonzero(active)
        if rows.size == 0:
            break
        sub = CashflowMatrix(M.cf[rows], M.T[rows], M.A[rows])
        xr = x[rows]
        p, d1, _ = pv_and_derivs(sub, xr)
        g = p - target[rows]
        lo_r = np.where(g > 0, xr, lo[rows])   # P decreasing: P > target -> root to the right
        hi_r = np.where(g > 0, hi[rows], xr)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = xr - g / d1
        ok = np.isfinite(newton) & (newton > lo_r) & (newton < hi_r)
        x_new = np.where(ok, newton, 0.5 * (lo_r + hi_r))
        done = (np.abs(x_new - xr) <= X_TOL * np.maximum(1.0, np.abs(xr))) | \
               (np.abs(g) <= P_RTOL * target[rows])
        lo[rows], hi[rows] = lo_r, hi_r
        x[rows] = np.where(np.abs(g) <= P_RTOL * target[rows], xr, x_new)
        iters[rows] += 1
        active[rows[done]] = False
    if active.any():
        raise SolverError(f"{int(active.sum())} rows failed to converge in {MAX_ITER} iterations")
    return x, iters


@dataclass(slots=True)
class YieldAnalytics:
    dirty: np.ndarray
    ytm: np.ndarray
    macaulay: np.ndarray
    modified: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray           # price change per 100 face for -1bp
    yield_elasticity: np.ndarray  # (dP/P)/(dy/y)


def yield_analytics(M: CashflowMatrix, x: np.ndarray, freq: np.ndarray) -> YieldAnalytics:
    """Risk measures w.r.t. the periodically-compounded yield y = f(e^x - 1)."""
    p, px, pxx = pv_and_derivs(M, x)
    y = freq * np.expm1(x)
    dxdy = 1.0 / (freq * np.exp(x))
    py = px * dxdy
    pyy = dxdy * dxdy * (pxx - px)
    modified = -py / p
    macaulay = -px / (freq * p)
    convexity = pyy / p
    return YieldAnalytics(p, y, macaulay, modified, convexity, -py * 1e-4, -modified * y)
