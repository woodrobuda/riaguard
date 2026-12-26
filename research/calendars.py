"""Locked holiday and Gotobi calendars for the four-strategy study.

Analysis, not financial advice.
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    d = date(year, month, 1)
    shift = (weekday - d.weekday()) % 7
    return d + timedelta(days=shift + 7 * (n - 1))


def _vernal_equinox(year: int) -> date:
    return date(year, 3, 20 if year >= 2024 or year % 4 != 3 else 21)


def _autumn_equinox(year: int) -> date:
    if year in {2020, 2021, 2024, 2025}:
        return date(year, 9, 22)
    return date(year, 9, 23)


@lru_cache(maxsize=None)
def japanese_bank_holidays(year: int) -> frozenset[date]:
    """Locked Japanese bank-holiday set, including Sunday substitute holidays."""
    emp = date(year, 12, 23) if year < 2019 else date(year, 2, 23)
    days = {
        date(year, 1, 1), date(year, 1, 2), date(year, 1, 3),
        _nth_weekday(year, 1, 0, 2),
        date(year, 2, 11),
        emp,
        _vernal_equinox(year),
        date(year, 4, 29),
        date(year, 5, 3), date(year, 5, 4), date(year, 5, 5),
        _nth_weekday(year, 7, 0, 3),
        _nth_weekday(year, 9, 0, 3),
        _autumn_equinox(year),
        date(year, 10, 10) if year in {2020, 2021} else _nth_weekday(year, 10, 0, 2),
        date(year, 11, 3),
        date(year, 11, 23),
        date(year, 12, 31),
    }
    if year >= 2016:
        days.add(date(year, 8, 11))
    extra = set()
    for d in list(days):
        if d.weekday() == 6:
            nxt = d + timedelta(days=1)
            while nxt in days or nxt in extra or nxt.weekday() >= 5:
                nxt += timedelta(days=1)
            extra.add(nxt)
    return frozenset(days | extra)


def is_jp_business_day(d: date) -> bool:
    return d.weekday() < 5 and d not in japanese_bank_holidays(d.year)


def previous_jp_business_day(d: date) -> date:
    cur = d
    while not is_jp_business_day(cur):
        cur -= timedelta(days=1)
    return cur


def gotobi_sessions(start: date, end: date) -> list[date]:
    """Gotobi observation dates with locked backward rollback; collapsed duplicates once."""
    out = []
    seen = set()
    y, m = start.year, start.month
    while date(y, m, 1) <= end:
        last = (date(y + (m == 12), 1 if m == 12 else m + 1, 1) - timedelta(days=1)).day
        for nominal in (5, 10, 15, 20, 25, 30):
            if nominal > last:
                continue
            raw = date(y, m, nominal)
            obs = raw if is_jp_business_day(raw) else previous_jp_business_day(raw)
            if start <= obs <= end and obs not in seen:
                seen.add(obs)
                out.append(obs)
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def _easter(year: int) -> date:
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _last_monday(year: int, month: int) -> date:
    if month == 12:
        d = date(year, 12, 31)
    else:
        d = date(year, month + 1, 1) - timedelta(days=1)
    while d.weekday() != 0:
        d -= timedelta(days=1)
    return d


@lru_cache(maxsize=None)
def uk_bank_holidays(year: int) -> frozenset[date]:
    easter = _easter(year)
    days = {
        date(year, 1, 1),
        easter - timedelta(days=2),
        easter + timedelta(days=1),
        _nth_weekday(year, 5, 0, 1),
        _last_monday(year, 5),
        _last_monday(year, 8),
        date(year, 12, 25),
        date(year, 12, 26),
    }
    extra = set()
    for d in list(days):
        if d.weekday() >= 5:
            nxt = d + timedelta(days=1)
            while nxt.weekday() >= 5 or nxt in days or nxt in extra:
                nxt += timedelta(days=1)
            extra.add(nxt)
    return frozenset({d for d in days if d.weekday() < 5} | extra)


def is_uk_business_day(d: date) -> bool:
    return d.weekday() < 5 and d not in uk_bank_holidays(d.year)
