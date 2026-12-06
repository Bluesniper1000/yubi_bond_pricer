"""CSV loaders with per-row validation. Bad rows are rejected, never fatal."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path

import numpy as np

from .calendars import BusinessDayConvention
from .daycount import DayCount
from .elasticity import DemandCurve, fit_demand
from .errors import BondPricerError, QuoteError, TermSheetError
from .termsheet import BondSpec


class QuoteType(str, Enum):
    YIELD = "YIELD"              # periodically compounded YTM, decimal (0.065)
    CLEAN_PRICE = "CLEAN_PRICE"  # per 100 face
    DIRTY_PRICE = "DIRTY_PRICE"  # per 100 face
    CURVE = "CURVE"              # price off the zero curve (value ignored)
    ZSPREAD = "ZSPREAD"          # cont. comp. spread over the zero curve, decimal


@dataclass(frozen=True, slots=True)
class Quote:
    quote_id: str
    bond_id: str
    settle: date
    qtype: QuoteType
    value: Decimal | None
    order_size: float | None = None


@dataclass(frozen=True, slots=True)
class Reject:
    kind: str
    key: str
    reason: str


def _dec(s: str, field: str) -> Decimal:
    try:
        d = Decimal(s.strip())
    except (InvalidOperation, AttributeError):
        raise TermSheetError(f"{field}: not a number: {s!r}") from None
    if not d.is_finite():
        raise TermSheetError(f"{field}: non-finite value {s!r}")
    return d


def _date(s: str, field: str) -> date:
    try:
        return date.fromisoformat(s.strip())
    except (ValueError, AttributeError):
        raise TermSheetError(f"{field}: bad ISO date {s!r}") from None


def _enum(cls, s: str, field: str):
    try:
        return cls(s.strip().upper() if cls is not DayCount else s.strip())
    except ValueError:
        raise TermSheetError(f"{field}: unsupported value {s!r}") from None


def parse_bond(row: dict[str, str]) -> BondSpec:
    fc = (row.get("first_coupon_date") or "").strip()
    return BondSpec(
        bond_id=(row.get("bond_id") or "").strip(),
        issue_date=_date(row["issue_date"], "issue_date"),
        maturity_date=_date(row["maturity_date"], "maturity_date"),
        coupon_rate=_dec(row["coupon_rate"], "coupon_rate"),
        frequency=int(_dec(row["frequency"], "frequency")),
        day_count=_enum(DayCount, row["day_count"], "day_count"),
        bdc=_enum(BusinessDayConvention, row.get("business_day_convention") or "FOLLOWING", "bdc"),
        calendar=(row.get("calendar") or "WEEKENDS").strip(),
        first_coupon_date=_date(fc, "first_coupon_date") if fc else None,
        eom=(row.get("end_of_month") or "false").strip().lower() in ("1", "true", "yes", "y"),
        redemption=_dec(row.get("redemption") or "100", "redemption"),
        notional=_dec(row.get("notional") or "1000000", "notional"),
    )


def parse_quote(row: dict[str, str]) -> Quote:
    qt = _enum(QuoteType, row["quote_type"], "quote_type")
    raw = (row.get("quote_value") or "").strip()
    value = None
    if qt is not QuoteType.CURVE:
        if not raw:
            raise QuoteError("quote_value required")
        value = _dec(raw, "quote_value")
    size_raw = (row.get("order_size") or "").strip()
    size = float(size_raw) if size_raw else None
    if size is not None and not (math.isfinite(size) and size > 0):
        raise QuoteError(f"order_size must be > 0, got {size_raw!r}")
    return Quote(
        quote_id=(row.get("quote_id") or "").strip(),
        bond_id=(row.get("bond_id") or "").strip(),
        settle=_date(row["settlement_date"], "settlement_date"),
        qtype=qt,
        value=value,
        order_size=size,
    )


def _read(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_bonds(path: Path) -> tuple[dict[str, BondSpec], list[Reject]]:
    bonds: dict[str, BondSpec] = {}
    rejects: list[Reject] = []
    for i, row in enumerate(_read(path)):
        key = (row.get("bond_id") or f"row{i}").strip()
        try:
            spec = parse_bond(row)
            if spec.bond_id in bonds:
                raise TermSheetError(f"duplicate bond_id {spec.bond_id}")
            bonds[spec.bond_id] = spec
        except (BondPricerError, KeyError, ValueError) as e:
            rejects.append(Reject("bond", key, f"{type(e).__name__}: {e}"))
    return bonds, rejects


def load_quotes(path: Path) -> tuple[list[Quote], list[Reject]]:
    quotes: list[Quote] = []
    rejects: list[Reject] = []
    for i, row in enumerate(_read(path)):
        key = (row.get("quote_id") or f"row{i}").strip()
        try:
            quotes.append(parse_quote(row))
        except (BondPricerError, KeyError, ValueError) as e:
            rejects.append(Reject("quote", key, f"{type(e).__name__}: {e}"))
    return quotes, rejects


def load_demand(path: Path | None) -> dict[str, DemandCurve]:
    if path is None or not Path(path).exists():
        return {}
    buckets: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for row in _read(path):
        try:
            p, q = float(row["price"]), float(row["quantity"])
        except (KeyError, ValueError):
            continue
        b = buckets[row["bond_id"].strip()]
        b[0].append(p)
        b[1].append(q)
    out = {}
    for bid in sorted(buckets):
        fit = fit_demand(np.array(buckets[bid][0]), np.array(buckets[bid][1]))
        if fit is not None:
            out[bid] = fit
    return out
