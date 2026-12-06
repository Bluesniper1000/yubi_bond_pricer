# Yubi Challenge — Problem 1: High-Precision Bond Pricing Engine

[![docker-one-command](https://github.com/Bluesniper1000/yubi_bond_pricer/actions/workflows/docker.yml/badge.svg)](https://github.com/Bluesniper1000/yubi_bond_pricer/actions/workflows/docker.yml)

A deterministic, vectorised pricing engine for fixed-rate bullet bonds (zero-coupon bonds included). It takes term sheets, market quotes, a zero curve and trade prints, and outputs clean and dirty price, accrued interest, YTM, Macaulay and modified duration, convexity, DV01, Z-spread, price-yield elasticity and a demand-elasticity size adjustment for every quote.

## One-command run

```bash
docker build -t yubi-bondpricer . && docker run --rm yubi-bondpricer
```

(`make run` does the same.) The build installs hash-locked wheels and **runs the full invariant test suite**, so the image does not build unless every test passes. The container then:

1. prices the hand-written sample market in `data/sample/` (Excel reference bond, ICMA treasury, 30/360 G-sec, EOM Eurobond, long and short stubs, zero coupon, monthly ACT/360, a negative-yield premium bond, and 6 deliberately broken rows that must be rejected),
2. generates a **fresh seeded synthetic market of 20,000 bonds** (out-of-sample: every convention, stubs, holiday calendars, Nelson-Siegel curve) and prices it, with a 34-digit Decimal parity audit,
3. runs a latency and throughput benchmark.

The whole run takes well under the 3-minute budget. Outputs are written to `/app/output/{sample,priced,bench}/` (`results.csv`, `rejects.csv`, `summary.json`, `benchmark.json`).

Other commands:

```bash
make test                       # invariant suite inside the container
make bench                      # 100k-bond demo
docker run --rm -v "$PWD/my_market:/in" -v "$PWD/out:/app/output" yubi-bondpricer price --data /in --out output/mine
# local (Python 3.14):
pip install --require-hashes --no-deps -r requirements.lock && pytest
PYTHONPATH=src python -m bondpricer demo --data data/sample --out output
HYPOTHESIS_PROFILE=explore pytest tests/test_invariants.py   # 10x random examples, new seeds
```

## Execution flow

```
bonds.csv ─► parse+validate (TermSheetError → rejects.csv)
                 │
                 ▼
          onboard(): build every schedule once (lru-cached, exact Fractions)
          backward from maturity · EOM · short/long stubs · BDC on payment dates
                 │
quotes.csv ─► per quote: locate settlement period (bisect) ─► CashflowSet
                 │   exact rational accrual fraction → accrued (34-digit Decimal)
                 ▼
          width-bucketed chunks (≤1024 rows, widest ≤ 2× narrowest)
                 │
                 ▼
   ┌───────── vectorised float64 kernel:  P(x) = Σ CF·exp(−(A + T·x)) ─────────┐
   │ YIELD        → x = ln(1+y/f) directly                                      │
   │ CLEAN/DIRTY  → bracketed Newton solve for x                                │
   │ CURVE/ZSPREAD→ price off zero curve (A = z(t)·t), then solve for YTM       │
   │ analytics: dirty, YTM, Mac/Mod duration, convexity, DV01, elasticity       │
   │ Z-spread: same solver with T = ACT/365F years                              │
   └────────────────────────────────────────────────────────────────────────────┘
                 │                     failure → chunk bisected → only bad row rejected
                 ▼
   demand elasticity (trades.csv, log-log OLS) → size-adjusted price, impact bps
                 │
                 ▼
   banker's rounding via Decimal → results.csv (input order) + SHA-256 in summary.json
                 │
                 ▼
   parity audit: stride sample re-priced by independent 34-digit Decimal kernel
```

## Source layout

| Module | Responsibility |
|---|---|
| `src/bondpricer/daycount.py` | ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA (notional periods), 30/360 US (Feb EOM rule), 30E/360, all as exact `Fraction`s |
| `src/bondpricer/calendars.py` | Holiday calendars loaded as data; Following / Modified Following / Preceding / Modified Preceding / Unadjusted |
| `src/bondpricer/schedule.py` | Backward schedule generation, stubs, EOM, settlement lookup, exact and float cash-flow views |
| `src/bondpricer/kernel.py` | Vectorised price, derivatives, safeguarded Newton solver, risk analytics |
| `src/bondpricer/reference.py` | Independent 34-digit Decimal kernel (price and yield), used for audits |
| `src/bondpricer/curve.py` | Zero curve (linear in zero rate, flat extrapolation) |
| `src/bondpricer/elasticity.py` | Constant-elasticity demand fit and size-adjusted pricing |
| `src/bondpricer/engine.py` | Batch orchestration, chunking, fault isolation, rounding, parity audit |
| `src/bondpricer/marketdata.py` | CSV parsing with per-row rejection |
| `src/bondpricer/datagen.py` | Seeded synthetic market generator |

## Input formats (`--data DIR`)

| File | Columns |
|---|---|
| `bonds.csv` | `bond_id, issue_date, maturity_date, coupon_rate (0.0575), frequency (1/2/4/12), day_count, business_day_convention, calendar, first_coupon_date?, end_of_month, redemption, notional` |
| `quotes.csv` | `quote_id, bond_id, settlement_date, quote_type (YIELD, CLEAN_PRICE, DIRTY_PRICE, CURVE, ZSPREAD), quote_value, order_size?` |
| `curve.csv` *(optional)* | `tenor_years, zero_rate` (continuously compounded) |
| `trades.csv` *(optional)* | `bond_id, price, quantity` (demand prints for elasticity) |
| `holidays.csv` *(optional)* | `calendar, date` |

## Conventions (stated explicitly)

* Prices are per 100 face. Yields use periodic compounding at the coupon frequency (street convention). A zero-coupon bond's frequency is its compounding frequency.
* Accrual and discount time use **unadjusted** dates. Payments use business-day-adjusted dates (relevant only for curve/Z-spread time).
* Regular coupons under ICMA, 30/360 and 30E/360 pay exactly `rate/f`. Under ACT/360, ACT/365F and ACT/ACT ISDA they pay `rate × yf`.
* The time to the first cash flow is `measure × (1 − accrued fraction)`, i.e. Excel/SIA DSC/E. A coupon falling on the settlement date belongs to the seller.
* Settlement must satisfy `issue ≤ settle < maturity`. Anything else is rejected, not extrapolated.

## Tests (`tests/`, 62 cases, ~25 s)

* **Published anchors:** Excel `PRICE` (94.63436162) and `YIELD` (6.5%) documentation examples, ISDA ACT/ACT memo examples, Excel `DAYS360` cases, plus closed-form annuity, zero-coupon and Macaulay duration results.
* **Property-based invariants (Hypothesis, 300 derandomised examples each):** yield→price→yield round trip < 1e-10; price strictly decreasing and convex in yield; 0 ≤ accrued ≤ coupon; fast kernel equal to the 34-digit reference within 1e-9 per 100; **bitwise batch invariance** (a bond's price and yield are identical alone, in any batch, in any order); dirty price drops by the coupon across a payment date.
* **Engine:** end-to-end SHA-256 determinism, independence from input order and chunk size, quote-type consistency (YIELD ↔ CLEAN ↔ DIRTY ↔ ZSPREAD round trip), fault isolation (6 kinds of bad row in one batch), 10k-quote adversarial stress test, malformed CSV, demand-curve recovery.
