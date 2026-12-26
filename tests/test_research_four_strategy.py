"""Offline unit tests for the four-strategy research helpers.

Analysis, not financial advice.
"""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from research.calendars import gotobi_sessions, is_jp_business_day, is_uk_business_day
from research.costs import ETF, USDJPY
from research.metrics_ext import profit_factor, trade_win_rate
from research.regimes import label_regimes
from research.strategies import gemini_blend, grok_nasdaq
from research import DISCLAIMER


def test_disclaimer_constant():
    assert DISCLAIMER == "Analysis, not financial advice."


def test_gotobi_weekend_rollback():
    # 2024-05-05 is Sunday; locked rule rolls backward to the previous JP business day.
    sessions = gotobi_sessions(date(2024, 5, 1), date(2024, 5, 31))
    assert date(2024, 5, 5) not in sessions
    assert date(2024, 5, 2) in sessions  # Friday before Golden Week cluster; 5 May rolls back
    assert all(is_jp_business_day(d) for d in sessions)


def test_gotobi_collapses_duplicates():
    sessions = gotobi_sessions(date(2024, 1, 1), date(2024, 1, 31))
    assert len(sessions) == len(set(sessions))


def test_uk_christmas_not_business_day():
    assert not is_uk_business_day(date(2024, 12, 25))
    assert is_uk_business_day(date(2024, 12, 24))


def _ohlc(n=260, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n)))
    high = close * (1 + rng.uniform(0.001, 0.01, n))
    low = close * (1 - rng.uniform(0.001, 0.01, n))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "adj_close": close, "volume": 1_000_000}, index=idx)


def test_grok_three_tranches_and_costs():
    df = _ohlc()
    z = grok_nasdaq(df, ETF.scaled(0.0))
    c = grok_nasdaq(df, ETF.scaled(1.0))
    allowed = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    pos = z.position.dropna().to_numpy()
    assert all(np.min(np.abs(allowed - v)) < 1e-9 for v in pos)
    assert c.costs.sum() >= z.costs.sum()
    # delay: first bar position is 0
    assert z.position.iloc[0] == 0.0


def test_gemini_dip_enters_on_bottom_fifth():
    idx = pd.bdate_range("2024-01-02", periods=8, tz="UTC")
    # day 1: close in bottom fifth
    rows = [
        (100, 110, 90, 100),
        (100, 110, 90, 91),   # bottom fifth -> enter
        (91, 100, 90, 99),    # upper half -> exit next day
        (99, 101, 98, 100),
        (100, 102, 99, 101),
        (101, 103, 100, 102),
        (102, 104, 101, 103),
        (103, 105, 102, 104),
    ]
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    df["adj_close"] = df["close"]
    gld = df.copy()
    n225 = df.copy()
    usdjpy = pd.Series(150.0, index=idx)
    from research.strategies import _gemini_one
    from research.costs import ETF as C
    one = _gemini_one(df, "dip", C.scaled(0.0), "t")
    assert one.trades, "expected a dip trade"
    assert one.trades[0]["entry"] == "2024-01-03"


def test_profit_factor_and_win_rate():
    assert trade_win_rate([0.1, -0.05, 0.02]) == pytest.approx(2 / 3)
    assert profit_factor([0.2, -0.1]) == pytest.approx(2.0)


def test_regimes_are_causal_and_boolean():
    spy = _ohlc(400)["adj_close"]
    cpi = pd.Series(np.linspace(200, 260, 48),
                    index=pd.date_range("2019-01-01", periods=48, freq="MS", tz="UTC"))
    fed = pd.Series(2.5, index=pd.date_range("2019-01-01", periods=400, freq="B", tz="UTC"))
    lab = label_regimes(spy, cpi, fed)
    assert set(lab.columns) >= {"bull_low_vol", "bear_drawdown", "high_rate_inflation",
                                "sideways_choppy", "other"}
    # first rows cannot be bull_low_vol before SMA warm-up
    assert not bool(lab["bull_low_vol"].iloc[50])


def test_fx_cost_scales():
    a = USDJPY.scaled(1.0).side_return(150.0)
    b = USDJPY.scaled(2.0).side_return(150.0)
    z = USDJPY.scaled(0.0).side_return(150.0)
    assert z == 0.0
    assert b == pytest.approx(2 * a)


def test_research_modules_carry_disclaimer():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "research"
    for p in root.glob("*.py"):
        text = p.read_text()
        assert "Analysis, not financial advice." in text, p.name
