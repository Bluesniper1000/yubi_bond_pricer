"""Batch pricing engine: quotes in -> analytics out.

Pipeline per batch
  1. resolve term sheet -> cached schedule -> settlement cash flows (exact)
  2. width-bucket rows (sort by #cash flows) and chunk to bound memory
  3. convert every quote into a target dirty price or a known yield
  4. vectorised yield solve + analytics; z-spread solve if a curve is present
  5. liquidity (demand-elasticity) adjustment for sized orders
  6. deterministic Decimal rounding; failures isolated row-by-row into rejects
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Iterable

import numpy as np

from . import kernel, reference
from .calendars import CalendarRegistry
from .curve import ZeroCurve, year_times
from .elasticity import DemandCurve
from .errors import BondPricerError, QuoteError, SolverError
from .marketdata import Quote, QuoteType, Reject
from .numeric import quantize
from .schedule import build_schedule, cashflows, fast_rows
from .termsheet import BondSpec

RESULT_FIELDS = [
    "quote_id", "bond_id", "settlement_date", "quote_type",
    "clean_price", "dirty_price", "accrued_interest", "yield_to_maturity",
    "macaulay_duration", "modified_duration", "convexity", "dv01_per_100",
    "dv01_notional", "yield_elasticity", "z_spread",
    "demand_elasticity", "size_adjusted_clean_price", "price_impact_bps",
    "solver_iterations",
]


@dataclass(slots=True)
class _Row:
    pos: int
    quote: Quote
    spec: BondSpec
    accrued: float
    amounts: np.ndarray
    times: np.ndarray
    pay_dates: tuple


@dataclass
class RunStats:
    priced: int = 0
    rejected: int = 0
    max_iterations: int = 0
    parity_rows: int = 0
    parity_max_price_diff: float = 0.0
    parity_max_yield_diff: float = 0.0
    extra: dict = field(default_factory=dict)


class PricingEngine:
    def __init__(self, bonds: dict[str, BondSpec], calendars: CalendarRegistry | None = None,
                 curve: ZeroCurve | None = None, demand: dict[str, DemandCurve] | None = None,
                 chunk_size: int = 1024) -> None:
        self.bonds = bonds
        self.calendars = calendars or CalendarRegistry()
        self.curve = curve
        self.demand = demand or {}
        self.chunk_size = chunk_size

    def onboard(self) -> list[Reject]:
        """Eagerly build every schedule so a broken term sheet is rejected at load
        time (not only when first quoted), and warm the schedule cache."""
        rejects = []
        for bid in sorted(self.bonds):
            spec = self.bonds[bid]
            try:
                build_schedule(spec, self.calendars.get(spec.calendar))
            except BondPricerError as e:
                rejects.append(Reject("bond", bid, f"{type(e).__name__}: {e}"))
                del self.bonds[bid]
        return rejects

    # ------------------------------------------------------------------ prep
    def _prepare(self, quotes: list[Quote]) -> tuple[list[_Row], list[Reject]]:
        rows: list[_Row] = []
        rejects: list[Reject] = []
        for pos, q in enumerate(quotes):
            try:
                spec = self.bonds.get(q.bond_id)
                if spec is None:
                    raise QuoteError(f"unknown or rejected bond {q.bond_id!r}")
                sched = build_schedule(spec, self.calendars.get(spec.calendar))
                idx, _, accrued, amounts, times = fast_rows(sched, q.settle)
                pays = tuple(p.payment_date for p in sched.periods[idx:])
                if q.qtype in (QuoteType.CURVE, QuoteType.ZSPREAD) and self.curve is None:
                    raise QuoteError(f"{q.qtype.value} quote needs a zero curve")
                rows.append(_Row(pos, q, spec, accrued, amounts, times, pays))
            except BondPricerError as e:
                rejects.append(Reject("quote", q.quote_id, f"{type(e).__name__}: {e}"))
        return rows, rejects

    # ----------------------------------------------------------------- price
    def price(self, quotes: list[Quote], audit_sample: int = 0
              ) -> tuple[list[dict[str, str]], list[Reject], RunStats]:
        rows, rejects = self._prepare(quotes)
        # Width bucketing: similar-length rows share a chunk -> less padding work.
        rows.sort(key=lambda r: (len(r.amounts), r.pos))
        out: dict[int, dict[str, str]] = {}
        stats = RunStats()
        for chunk in self._chunks(rows):
            res, rej = self._price_isolating(chunk)
            out.update(res)
            rejects.extend(rej)
        stats.priced = len(out)
        stats.rejected = len(rejects)
        if out:
            stats.max_iterations = max(int(r["solver_iterations"]) for r in out.values())
        if audit_sample:
            self._audit(rows, out, audit_sample, stats)
        ordered = [out[k] for k in sorted(out)]
        return ordered, rejects, stats

    def _chunks(self, rows: list[_Row]) -> Iterable[list[_Row]]:
        """Cut width-sorted rows into chunks of <= chunk_size whose widest row is
        at most 2x the narrowest, bounding wasted (padded) work to < 50%."""
        chunk: list[_Row] = []
        for r in rows:
            if chunk and (len(chunk) >= self.chunk_size or len(r.amounts) > 2 * len(chunk[0].amounts)):
                yield chunk
                chunk = []
            chunk.append(r)
        if chunk:
            yield chunk

    def _price_isolating(self, chunk: list[_Row]) -> tuple[dict[int, dict], list[Reject]]:
        """Price a chunk; on failure bisect it so one bad row cannot sink the batch."""
        try:
            return self._price_chunk(chunk), []
        except (SolverError, QuoteError, FloatingPointError, ValueError) as e:
            if len(chunk) == 1:
                return {}, [Reject("quote", chunk[0].quote.quote_id, f"{type(e).__name__}: {e}")]
            mid = len(chunk) // 2
            a, ra = self._price_isolating(chunk[:mid])
            b, rb = self._price_isolating(chunk[mid:])
            a.update(b)
            return a, ra + rb

    def _price_chunk(self, chunk: list[_Row]) -> dict[int, dict[str, str]]:
        n = len(chunk)
        M = kernel.build_matrix([r.amounts for r in chunk], [r.times for r in chunk])
        freq = np.array([r.spec.frequency for r in chunk], float)
        accrued = np.array([r.accrued for r in chunk])
        qt = [r.quote.qtype for r in chunk]
        val = np.array([float(r.quote.value) if r.quote.value is not None else np.nan for r in chunk])

        # Curve-based targets
        target = np.full(n, np.nan)
        Y = None
        if self.curve is not None:
            Y = kernel.build_matrix(
                [r.amounts for r in chunk],
                [year_times(r.quote.settle, r.pay_dates) for r in chunk],
            )
            zt = self.curve.zero_rate(Y.T) * Y.T
            Y.A[:] = np.where(Y.cf != 0, zt, 0.0)

        x = np.full(n, np.nan)
        iters = np.zeros(n, dtype=np.int64)
        for i, t in enumerate(qt):
            if t is QuoteType.YIELD:
                if not (val[i] > -freq[i]) or not math.isfinite(val[i]):
                    raise QuoteError(f"yield {val[i]} must exceed -frequency")
                x[i] = math.log1p(val[i] / freq[i])
            elif t is QuoteType.CLEAN_PRICE:
                target[i] = val[i] + accrued[i]
            elif t is QuoteType.DIRTY_PRICE:
                target[i] = val[i]
        need_curve = np.array([t in (QuoteType.CURVE, QuoteType.ZSPREAD) for t in qt])
        if need_curve.any():
            s = np.where(np.array([t is QuoteType.ZSPREAD for t in qt]), val, 0.0)
            pv = kernel.present_value(Y, s)
            target[need_curve] = pv[need_curve]
        solve_rows = np.flatnonzero(np.isnan(x))
        if solve_rows.size:
            tgt = target[solve_rows]
            if not np.all(np.isfinite(tgt)) or np.any(tgt <= 0):
                raise QuoteError("price must be finite and > 0")
            sub = kernel.CashflowMatrix(M.cf[solve_rows], M.T[solve_rows], M.A[solve_rows])
            # Warm start at the coupon rate: near-par bonds converge in 2-4 Newton steps.
            x0 = np.log1p(np.array([float(chunk[i].spec.coupon_rate) for i in solve_rows])
                          / freq[solve_rows])
            xs, its = kernel.solve(sub, tgt, x0)
            x[solve_rows] = xs
            iters[solve_rows] = its

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            an = kernel.yield_analytics(M, x, freq)
        if not np.all(np.isfinite(an.dirty)) or np.any(an.dirty <= 0):
            raise QuoteError("non-positive or non-finite price")

        zspread = np.full(n, np.nan)
        if Y is not None:
            zs, _ = kernel.solve(Y, an.dirty)
            zspread = zs

        result: dict[int, dict[str, str]] = {}
        for i, r in enumerate(chunk):
            dirty = an.dirty[i]
            clean = dirty - accrued[i]
            notional = float(r.spec.notional)
            dc = self.demand.get(r.spec.bond_id)
            adj = impact = None
            eps = dc.elasticity if dc is not None else None
            if dc is not None and dc.significant and r.quote.order_size and clean > 0:
                adj = dc.price_for_quantity(clean, r.quote.order_size)
                impact = (adj / clean - 1.0) * 1e4
            result[r.pos] = {
                "quote_id": r.quote.quote_id,
                "bond_id": r.spec.bond_id,
                "settlement_date": r.quote.settle.isoformat(),
                "quote_type": r.quote.qtype.value,
                "clean_price": quantize(clean, 8),
                "dirty_price": quantize(dirty, 8),
                "accrued_interest": quantize(accrued[i], 8),
                "yield_to_maturity": quantize(an.ytm[i], 10),
                "macaulay_duration": quantize(an.macaulay[i], 8),
                "modified_duration": quantize(an.modified[i], 8),
                "convexity": quantize(an.convexity[i], 6),
                "dv01_per_100": quantize(an.dv01[i], 10),
                "dv01_notional": quantize(an.dv01[i] * notional / 100.0, 4),
                "yield_elasticity": quantize(an.yield_elasticity[i], 8),
                "z_spread": quantize(zspread[i], 10) if math.isfinite(zspread[i]) else "",
                "demand_elasticity": quantize(eps, 6) if eps is not None else "",
                "size_adjusted_clean_price": quantize(adj, 8) if adj is not None else "",
                "price_impact_bps": quantize(impact, 4) if impact is not None else "",
                "solver_iterations": str(int(iters[i])),
                "_dirty": float(dirty),
                "_ytm": float(an.ytm[i]),
            }
        return result

    # ----------------------------------------------------------------- audit
    def _audit(self, rows: list[_Row], out: dict[int, dict], k: int, stats: RunStats) -> None:
        """Re-price a deterministic stride sample with the 34-digit Decimal kernel."""
        priced = [r for r in sorted(rows, key=lambda r: r.pos) if r.pos in out]
        if not priced:
            return
        stride = max(1, len(priced) // k)
        sample = priced[::stride][:k]
        for r in sample:
            res = out[r.pos]
            sched = build_schedule(r.spec, self.calendars.get(r.spec.calendar))
            cfs = cashflows(sched, r.quote.settle)
            if r.quote.qtype is QuoteType.YIELD:
                # Price parity: both kernels evaluated at the identical (exact) yield.
                ref = reference.dirty_price(cfs, Decimal(res["_ytm"]))
                diff = float(abs(ref - Decimal(res["_dirty"])))
                stats.parity_max_price_diff = max(stats.parity_max_price_diff, diff)
            else:
                # Yield parity: both kernels solved against the identical dirty price.
                ref_y = reference.yield_from_dirty(cfs, Decimal(res["_dirty"]))
                diff = float(abs(ref_y - Decimal(res["_ytm"])))
                stats.parity_max_yield_diff = max(stats.parity_max_yield_diff, diff)
            stats.parity_rows += 1


def results_to_rows(results: Iterable[dict[str, str]]) -> list[list[str]]:
    return [[r[f] for f in RESULT_FIELDS] for r in results]
