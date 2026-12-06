"""Seeded synthetic market generator (out-of-sample data for runs/benchmarks).

Generates term sheets across every supported convention, front stubs (short
and long), EOM bonds, holiday calendars, a Nelson-Siegel zero curve, quotes of
every type, and noisy demand prints drawn from a hidden elasticity.
"""
from __future__ import annotations

import csv
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .calendars import BusinessDayConvention
from .dates import add_months, is_eom
from .daycount import DayCount
from .marketdata import QuoteType

_DCS = [d.value for d in DayCount]
_BDCS = [b.value for b in BusinessDayConvention]
_FREQS = [1, 2, 4, 12]


def nelson_siegel(t: np.ndarray, b0: float, b1: float, b2: float, tau: float) -> np.ndarray:
    k = t / tau
    f = (1 - np.exp(-k)) / k
    return b0 + b1 * f + b2 * (f - np.exp(-k))


def generate(out_dir: Path, n_bonds: int, seed: int, quotes_per_bond: int = 1,
             valuation: date = date(2026, 12, 7)) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: out_dir / f"{k}.csv" for k in ("bonds", "quotes", "curve", "trades", "holidays")}

    # Holiday calendar: random weekdays, as data.
    hol = sorted({valuation + timedelta(days=int(d)) for d in rng.integers(-40 * 365, 40 * 365, 2000)})
    with open(paths["holidays"], "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["calendar", "date"])
        for d in hol:
            w.writerow(["SYNTH", d.isoformat()])

    tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50])
    b0, b1, b2, tau = 0.04 + 0.03 * rng.random(), -0.03 + 0.04 * rng.random(), \
        -0.02 + 0.04 * rng.random(), 0.5 + 3 * rng.random()
    zr = nelson_siegel(tenors, b0, b1, b2, tau)
    with open(paths["curve"], "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tenor_years", "zero_rate"])
        for t, r in zip(tenors, zr):
            w.writerow([f"{t:g}", f"{r:.8f}"])

    bonds, quotes, trades = [], [], []
    for i in range(n_bonds):
        bid = f"B{i:07d}"
        freq = int(rng.choice(_FREQS, p=[0.2, 0.5, 0.2, 0.1]))
        tenor_m = int(rng.integers(6, 30 * 12 + 1))
        tenor_m -= tenor_m % (12 // freq) or 0
        tenor_m = max(tenor_m, 12 // freq)
        issue = valuation - timedelta(days=int(rng.integers(0, 15 * 365)))
        if rng.random() < 0.15:  # month-end issues exercise the EOM rule
            issue = add_months(issue, 0).replace(day=1) - timedelta(days=1)
        maturity = add_months(issue, tenor_m, eom=True)
        if maturity <= valuation + timedelta(days=5):
            maturity = add_months(valuation, tenor_m, eom=False)
        eom = bool(is_eom(maturity) and rng.random() < 0.7)
        # Stubs: shift issue off-grid -> short stub; or set an explicit first coupon -> long stub.
        first_coupon = ""
        r = rng.random()
        if r < 0.25:
            issue = issue + timedelta(days=int(rng.integers(1, 25)))
        elif r < 0.35:
            step = 12 // freq
            k = tenor_m // step - 1
            if k >= 2:
                fc = add_months(maturity, -k * step, eom and is_eom(maturity))
                issue = add_months(fc, -step) - timedelta(days=int(rng.integers(5, 40)))
                first_coupon = fc.isoformat()
        coupon = 0.0 if rng.random() < 0.08 else round(float(rng.uniform(0.0, 0.12)), 5)
        dc = str(rng.choice(_DCS))
        bdc = str(rng.choice(_BDCS))
        cal = str(rng.choice(["WEEKENDS", "SYNTH", "NONE"]))
        bonds.append([bid, issue.isoformat(), maturity.isoformat(), f"{coupon:.5f}", freq, dc, bdc,
                      cal, first_coupon, "true" if eom else "false", "100",
                      str(int(rng.choice([1e5, 1e6, 1e7])))])

        for j in range(quotes_per_bond):
            settle = valuation + timedelta(days=int(rng.integers(0, 4)))
            if settle >= maturity or settle < issue:
                settle = max(issue, min(valuation, maturity - timedelta(days=1)))
            ytm = float(nelson_siegel(np.array([max(tenor_m / 12, 0.1)]), b0, b1, b2, tau)[0]) \
                + float(rng.uniform(0.0, 0.03))
            qt = rng.choice([q.value for q in QuoteType], p=[0.35, 0.3, 0.1, 0.1, 0.15])
            if qt == "YIELD":
                v = f"{ytm:.8f}"
            elif qt in ("CLEAN_PRICE", "DIRTY_PRICE"):
                v = f"{max(1.0, 100 * math.exp(-(ytm - coupon) * min(tenor_m / 12, 8))):.6f}"
            elif qt == "ZSPREAD":
                v = f"{rng.uniform(-0.002, 0.03):.6f}"
            else:
                v = ""
            size = f"{rng.choice([1e6, 5e6, 25e6]):.0f}" if rng.random() < 0.3 else ""
            quotes.append([f"Q{i:07d}_{j}", bid, settle.isoformat(), qt, v, size])

        if rng.random() < 0.2:  # demand prints from a hidden elasticity
            eps = -float(rng.uniform(5, 80))
            p0 = 100.0
            q0 = float(rng.uniform(2e6, 2e7))
            for _ in range(int(rng.integers(8, 40))):
                p = p0 * (1 + rng.normal(0, 0.004))
                q = q0 * (p / p0) ** eps * math.exp(rng.normal(0, 0.15))
                trades.append([bid, f"{p:.6f}", f"{q:.2f}"])

    with open(paths["bonds"], "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count",
                    "business_day_convention", "calendar", "first_coupon_date", "end_of_month",
                    "redemption", "notional"])
        w.writerows(bonds)
    with open(paths["quotes"], "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quote_id", "bond_id", "settlement_date", "quote_type", "quote_value", "order_size"])
        w.writerows(quotes)
    with open(paths["trades"], "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "price", "quantity"])
        w.writerows(trades)
    return paths
