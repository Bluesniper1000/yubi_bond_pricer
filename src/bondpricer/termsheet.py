"""Immutable, validated bond term sheet."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .calendars import BusinessDayConvention
from .daycount import DayCount
from .errors import TermSheetError

SUPPORTED_FREQUENCIES = (1, 2, 4, 12)


@dataclass(frozen=True, slots=True)
class BondSpec:
    """Fixed-rate (incl. zero-coupon) bullet bond.

    ``coupon_rate`` is an annual decimal (0.0575 == 5.75%). A zero-coupon bond
    is ``coupon_rate == 0``; its ``frequency`` is then the yield compounding
    frequency.  Prices are always expressed per 100 of face.
    """

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal
    frequency: int
    day_count: DayCount
    bdc: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: str = "WEEKENDS"
    first_coupon_date: date | None = None
    eom: bool = False
    redemption: Decimal = Decimal(100)
    notional: Decimal = Decimal(1_000_000)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not self.bond_id:
            raise TermSheetError("bond_id is empty")
        if self.frequency not in SUPPORTED_FREQUENCIES:
            raise TermSheetError(f"{self.bond_id}: frequency {self.frequency} not in {SUPPORTED_FREQUENCIES}")
        if self.maturity_date <= self.issue_date:
            raise TermSheetError(f"{self.bond_id}: maturity {self.maturity_date} <= issue {self.issue_date}")
        if not self.coupon_rate.is_finite() or not (Decimal(0) <= self.coupon_rate < Decimal(1)):
            raise TermSheetError(f"{self.bond_id}: coupon_rate {self.coupon_rate} outside [0, 1)")
        if not self.redemption.is_finite() or self.redemption <= 0:
            raise TermSheetError(f"{self.bond_id}: redemption must be > 0")
        if not self.notional.is_finite() or self.notional <= 0:
            raise TermSheetError(f"{self.bond_id}: notional must be > 0")
        fc = self.first_coupon_date
        if fc is not None and not (self.issue_date < fc <= self.maturity_date):
            raise TermSheetError(f"{self.bond_id}: first_coupon_date {fc} outside (issue, maturity]")

    @property
    def months_per_period(self) -> int:
        return 12 // self.frequency
