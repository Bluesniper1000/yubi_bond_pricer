# Problem 1 – High-Precision Bond Pricing Engine

- **Name:** Anubhab Saha
- **Institution & Roll No.:** VIT Vellore, 23BBS0059
- **Repository:** https://github.com/Bluesniper1000/yubi_bond_pricer
- **Target Commit:** `de7ce9a27319b1e7880ec933444627f8f932ef34`

---

## 1. Problem Definition
Price fixed-rate bonds (including zeros) from term sheets and quotes, getting every convention right (day counts, schedules, stubs, EOM, business days), deterministically and at batch throughput, with risk measures and size-aware prices via demand elasticity.

## 2. Solution Approach
1. The user supplies `bonds.csv`, `quotes.csv`, and optionally a zero curve, trade prints and holidays.
2. Every term sheet is validated and its schedule built once. Broken bonds go to `rejects.csv`.
3. Each quote (YIELD, CLEAN, DIRTY, CURVE, ZSPREAD) becomes a yield. Output: clean/dirty, accrued, YTM, durations, convexity, DV01, Z-spread, demand-adjusted price.
4. A stride sample is re-priced by an independent 34-digit Decimal kernel. `summary.json` reports the parity error and the output's SHA-256.

**Trade-offs**
- Exact rationals for conventions (errors there are permanent); float64 for iterative discounting, verified by the Decimal kernel.
- A failing chunk is bisected so only the offending row is rejected.

## 3. User Interface
Containerised CLI (`generate | price | bench | demo`), CSV/JSON in and out.

## 4. Architecture & Formulation
For a bond with frequency *f*, cash flows CFₖ and times tₖ (in coupon periods):

```
P(x) = Σ CFₖ · exp(−(Aₖ + Tₖ·x))
```

- **Yield:** x = ln(1+y/f), A = 0. **Z-spread:** T in ACT/365F years, A = z(T)·T.
- **Timing:** t₁ = measure·(1 − accrued fraction) (Excel/SIA DSC/E); tₖ = t₁ + Σ subsequent measures.
- **Solver:** P is strictly decreasing and convex in x, so the root is unique. Bracket expansion, then Newton with bisection fallback (globally convergent).
- **Schedules:** backward from a fixed maturity anchor (no date drift); ICMA stubs use notional reference periods.
- **Data structures:** width-bucketed padded numpy matrices, LRU-cached immutable schedules, bisect settlement lookup.
- **Demand:** OLS fit of ln Q = a + ε·ln P. A block of size q prices at P₀·(q/Q₀)^(1/ε).

## 5. Invariants & Edge Conditions
Tested with Hypothesis (300 derandomised examples per property, plus a 10× "explore" profile):

- **Bitwise batch invariance:** sequential `add.accumulate` row sums; zero padding adds an exact +0.0. A bond's price and yield are identical alone, in any batch, in any order. Output SHA is stable across runs, shuffles and chunk sizes.
- **Round trip:** yield→price→yield < 1e-10.
- **Shape:** price strictly decreasing and convex; 0 ≤ AI ≤ coupon.
- **Parity:** fast kernel matches the reference within 1e-9 per 100.
- **Anchors:** Excel PRICE/YIELD documentation examples, ISDA ACT/ACT examples, DAYS360, closed-form annuity, zero-coupon and duration results.
- **Edge cases:** leap-day/EOM maturities, month-end Modified Following, zero-length and long/short stubs, off-grid first coupon, settlement on a coupon date, before issue or at maturity, negative and 500%+ yields, prices ≤ 0/NaN/∞, malformed CSV, a 10,000-quote adversarial stress batch.

## 6. Benchmarks
- **Machine:** Windows 11 laptop, Intel Core (Family 6 Model 142), single thread.
- **Software:** CPython 3.14.6, numpy 2.5.5.
- **Data:** seeded synthetic 20,000-bond universe, all conventions, 0.5–30y maturities.

| Metric | Value |
|---|---|
| Warm throughput (fast kernel) | ~8,000 quotes/s |
| 1,000-quote batch latency p50 / p99 | 119 ms / 174 ms |
| Single quote p50 | ~1.1 ms (Python call overhead) |
| 34-digit reference kernel | ~1,080 quotes/s (fast is 7.4× faster) |
| Cold schedule build | ~0.5 ms/bond (one-off) |
| Parity: max \|Δprice\| / \|Δyield\| | 4.8e-14 per 100 / 2.4e-15 |
| Solver iterations (max) | 8 |

## 7. Trade-offs & Scalability
- **Memory for speed:** vectorised matrices; bucketing bounds padding below 2×.
- **Bottleneck at 10×:** cold schedule construction in pure Python (~0.5 ms/bond), then per-row result formatting. Fixes:
  - Persist schedules keyed by term-sheet hash.
  - Shard by bond_id across processes (batch invariance keeps results identical).
  - Move schedule generation to Rust/numba; stream Arrow instead of CSV.
- **Not modelled:** floaters, callables, amortisers, ex-coupon periods.

## 8. AI Assistance Audit Log
Tool: Claude Code (Claude Opus 5.5) for code, tests and review.

1. **Wrong test expectation.** The AI asserted 30/360 US from 31-Aug-2007 to 29-Feb-2008 is 180 days. The February end-of-month rule applies only when the *start* date is the last day of February, so the count is 179.\
   **Fix:** test corrected; code was right.
2. **Silent precision loss.** Stub and actual-accrual coupons were computed outside the 34-digit context, silently rounding to Python's default 28 digits. A property test comparing accrued interest with `coupon × fraction` exposed a 1e-28 error.\
   **Fix:** all Decimal arithmetic runs in `REFERENCE_CONTEXT`.
3. **Overflow on valid input.** At a −190% yield the price is ~1e60, and `Decimal.quantize` raised `InvalidOperation`.\
   **Fix:** a wide-context quantize.
