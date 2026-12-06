"""Engine-level behaviour: determinism, isolation of bad rows, curve, demand."""
from __future__ import annotations

import hashlib
import random
import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from bondpricer.calendars import CalendarRegistry
from bondpricer.cli import cmd_price
from bondpricer.curve import ZeroCurve
from bondpricer.datagen import generate
from bondpricer.elasticity import fit_demand
from bondpricer.engine import PricingEngine
from bondpricer.errors import QuoteError
from bondpricer.marketdata import Quote, QuoteType, load_bonds, load_quotes
from conftest import bond

CURVE = ZeroCurve(np.array([0.5, 1, 2, 5, 10, 30]), np.array([0.03, 0.032, 0.035, 0.038, 0.04, 0.042]))


def _q(qid, qt, v, settle=date(2024, 3, 1), bid="T", size=None):
    return Quote(qid, bid, settle, qt, None if v is None else Decimal(v), size)


@pytest.fixture(scope="module")
def market(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("mkt")
    generate(d, 1500, seed=12345)
    return d


def test_end_to_end_is_deterministic_and_order_independent(market, tmp_path):
    a = cmd_price(market, tmp_path / "a", audit=0)
    b = cmd_price(market, tmp_path / "b", audit=0)
    assert a["results_sha256"] == b["results_sha256"]
    # Shuffle input order: per-quote output must be identical.
    lines = (market / "quotes.csv").read_text().splitlines()
    body = lines[1:]
    random.Random(1).shuffle(body)
    shuffled = tmp_path / "shuf"
    shutil.copytree(market, shuffled)
    (shuffled / "quotes.csv").write_text("\n".join([lines[0]] + body) + "\n")
    cmd_price(shuffled, tmp_path / "c", audit=0)
    ra = sorted((tmp_path / "a" / "results.csv").read_text().splitlines())
    rc = sorted((tmp_path / "c" / "results.csv").read_text().splitlines())
    assert ra == rc


def test_parity_audit_on_generated_market(market, tmp_path):
    s = cmd_price(market, tmp_path / "p", audit=200)
    assert s["parity_audit_rows"] >= 150
    assert s["parity_max_abs_price_diff_per_100"] < 1e-9
    assert s["parity_max_abs_yield_diff"] < 1e-10
    assert s["priced"] + s["rejected"] >= s["quotes_in"]
    assert s["priced"] > 0.98 * s["quotes_in"]


def test_chunk_size_does_not_change_results(market):
    bonds, _ = load_bonds(market / "bonds.csv")
    quotes, _ = load_quotes(market / "quotes.csv")
    cals = CalendarRegistry.from_csv(market / "holidays.csv")
    curve = ZeroCurve.from_csv(market / "curve.csv")
    r1, _, _ = PricingEngine(bonds, cals, curve, chunk_size=7).price(quotes)
    r2, _, _ = PricingEngine(bonds, cals, curve, chunk_size=4096).price(quotes)
    assert r1 == r2


def test_bad_rows_are_isolated_not_fatal():
    eng = PricingEngine({"T": bond()}, curve=None)
    quotes = [
        _q("ok1", QuoteType.YIELD, "0.05"),
        _q("neg", QuoteType.CLEAN_PRICE, "-3"),
        _q("y_low", QuoteType.YIELD, "-2.5"),
        _q("pre_issue", QuoteType.YIELD, "0.05", settle=date(2019, 1, 1)),
        _q("post_mat", QuoteType.YIELD, "0.05", settle=date(2030, 1, 15)),
        _q("unknown", QuoteType.YIELD, "0.05", bid="NOPE"),
        _q("no_curve", QuoteType.CURVE, None),
        _q("ok2", QuoteType.CLEAN_PRICE, "101.25"),
    ]
    res, rej, _ = eng.price(quotes)
    assert [r["quote_id"] for r in res] == ["ok1", "ok2"]
    assert {r.key for r in rej} == {"neg", "y_low", "pre_issue", "post_mat", "unknown", "no_curve"}


def test_quote_types_are_mutually_consistent():
    eng = PricingEngine({"T": bond(issue=date(2020, 2, 10))}, curve=CURVE)
    (r,), _, _ = eng.price([_q("y", QuoteType.YIELD, "0.047")])
    clean, dirty, z = r["clean_price"], r["dirty_price"], r["z_spread"]
    out, rej, _ = eng.price([_q("c", QuoteType.CLEAN_PRICE, clean), _q("d", QuoteType.DIRTY_PRICE, dirty),
                             _q("z", QuoteType.ZSPREAD, z)])
    assert not rej
    for o in out:
        assert abs(float(o["yield_to_maturity"]) - 0.047) < 2e-9
    (cv,), _, _ = eng.price([_q("cv", QuoteType.CURVE, None)])
    assert abs(float(cv["z_spread"])) < 1e-12


def test_curve_validation():
    with pytest.raises(QuoteError):
        ZeroCurve(np.array([1.0, 1.0]), np.array([0.01, 0.02]))
    with pytest.raises(QuoteError):
        ZeroCurve(np.array([1.0, np.nan]), np.array([0.01, 0.02]))


def test_demand_elasticity_recovered_and_applied():
    rng = np.random.default_rng(3)
    eps_true = -40.0
    p = 100 * (1 + rng.normal(0, 0.004, 400))
    q = 1e7 * (p / 100) ** eps_true * np.exp(rng.normal(0, 0.1, 400))
    fit = fit_demand(p, q)
    assert fit is not None and fit.significant
    assert abs(fit.elasticity - eps_true) < 4 * fit.std_err
    # Selling more than natural demand requires a concession; monotone in size
    fair = 100.0
    q0 = fit.quantity_at(fair)
    prices = [fit.price_for_quantity(fair, k * q0) for k in (0.5, 1, 2, 4)]
    assert prices[1] == pytest.approx(fair)
    assert prices == sorted(prices, reverse=True)

    eng = PricingEngine({"T": bond()}, demand={"T": fit})
    (r,), _, _ = eng.price([_q("s", QuoteType.YIELD, "0.05", size=4 * q0)])
    assert float(r["price_impact_bps"]) < 0


def test_demand_fit_refuses_unidentifiable_data():
    assert fit_demand(np.array([100.0] * 10), np.arange(1, 11) * 1.0) is None  # no price variation
    assert fit_demand(np.array([99.0, 100.0]), np.array([1.0, 2.0])) is None   # too few points


def test_malformed_csv_rows_rejected(tmp_path):
    (tmp_path / "bonds.csv").write_text(
        "bond_id,issue_date,maturity_date,coupon_rate,frequency,day_count\n"
        "A,2020-01-15,2030-01-15,0.05,2,ACT/ACT ICMA\n"
        "B,2020-13-15,2030-01-15,0.05,2,ACT/ACT ICMA\n"
        "C,2020-01-15,2030-01-15,abc,2,ACT/ACT ICMA\n"
        "D,2020-01-15,2030-01-15,0.05,2,BOGUS\n"
        "A,2020-01-15,2030-01-15,0.05,2,ACT/ACT ICMA\n"
        "E,2020-01-15,2030-01-15,NaN,2,ACT/ACT ICMA\n")
    bonds, rej = load_bonds(tmp_path / "bonds.csv")
    assert list(bonds) == ["A"] and len(rej) == 5


def test_stress_mixed_universe_never_crashes():
    """10k random quotes (incl. garbage) must all be priced or cleanly rejected."""
    rng = np.random.default_rng(99)
    spec = bond(maturity=date(2054, 1, 15), coupon="0.0")
    eng = PricingEngine({"T": spec}, curve=CURVE)
    qs = []
    for i in range(10_000):
        kind = rng.integers(0, 4)
        settle = date.fromordinal(date(2019, 6, 1).toordinal() + int(rng.integers(0, 13000)))
        if kind == 0:
            qs.append(_q(f"{i}", QuoteType.YIELD, f"{rng.uniform(-3, 5):.6f}", settle))
        elif kind == 1:
            qs.append(_q(f"{i}", QuoteType.CLEAN_PRICE, f"{rng.uniform(-10, 400):.4f}", settle))
        elif kind == 2:
            qs.append(_q(f"{i}", QuoteType.ZSPREAD, f"{rng.uniform(-0.5, 2):.6f}", settle))
        else:
            qs.append(_q(f"{i}", QuoteType.CURVE, None, settle))
    res, rej, _ = eng.price(qs)
    assert len(res) + len(rej) == len(qs)
    for r in res:
        assert r["_dirty"] > 0 and float(r["dirty_price"]) >= 0
        assert float(r["modified_duration"]) >= 0
