"""Business-day calendars and adjustment conventions.

Holiday lists are *data* (``holidays.csv``), never compiled into the code.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from pathlib import Path

from .errors import TermSheetError


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


_ONE = timedelta(days=1)


@dataclass(frozen=True)
class HolidayCalendar:
    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekends: bool = True

    def is_business_day(self, d: date) -> bool:
        if self.weekends and d.weekday() >= 5:
            return False
        return d not in self.holidays

    def _roll(self, d: date, step: timedelta) -> date:
        # Bounded: no realistic calendar has > 30 consecutive non-business days.
        for _ in range(31):
            if self.is_business_day(d):
                return d
            d += step
        raise TermSheetError(f"calendar {self.name!r}: no business day near {d}")

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED:
            return d
        if bdc is BusinessDayConvention.FOLLOWING:
            return self._roll(d, _ONE)
        if bdc is BusinessDayConvention.PRECEDING:
            return self._roll(d, -_ONE)
        if bdc is BusinessDayConvention.MODIFIED_FOLLOWING:
            a = self._roll(d, _ONE)
            return a if a.month == d.month else self._roll(d, -_ONE)
        if bdc is BusinessDayConvention.MODIFIED_PRECEDING:
            a = self._roll(d, -_ONE)
            return a if a.month == d.month else self._roll(d, _ONE)
        raise TermSheetError(f"unknown business day convention {bdc!r}")


NO_HOLIDAYS = HolidayCalendar("NONE", frozenset(), weekends=False)
WEEKENDS_ONLY = HolidayCalendar("WEEKENDS", frozenset(), weekends=True)


class CalendarRegistry:
    def __init__(self) -> None:
        self._cals: dict[str, HolidayCalendar] = {
            NO_HOLIDAYS.name: NO_HOLIDAYS,
            WEEKENDS_ONLY.name: WEEKENDS_ONLY,
        }

    def register(self, cal: HolidayCalendar) -> None:
        self._cals[cal.name] = cal

    def get(self, name: str) -> HolidayCalendar:
        try:
            return self._cals[name]
        except KeyError:
            raise TermSheetError(f"unknown calendar {name!r}") from None

    def __contains__(self, name: str) -> bool:
        return name in self._cals

    @classmethod
    def from_csv(cls, path: Path | None) -> "CalendarRegistry":
        reg = cls()
        if path is None or not Path(path).exists():
            return reg
        buckets: dict[str, set[date]] = {}
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                buckets.setdefault(row["calendar"].strip(), set()).add(
                    date.fromisoformat(row["date"].strip())
                )
        for name, days in sorted(buckets.items()):
            reg.register(HolidayCalendar(name, frozenset(days), weekends=True))
        return reg
