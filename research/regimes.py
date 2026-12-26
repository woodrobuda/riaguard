"""Locked causal market-regime labels.

Analysis, not financial advice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _asof_monthly(cpi: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    yoy = cpi.pct_change(12)
    # publication lag: month M print is usable from the first session of month M+1
    usable = yoy.copy()
    usable.index = usable.index + pd.offsets.MonthBegin(1)
    usable = usable.dropna().sort_index()
    left = pd.DataFrame({"date": index.tz_convert("UTC") if index.tz is not None else index})
    right = usable.rename("cpi_yoy").rename_axis("date").reset_index()
    right["date"] = pd.to_datetime(right["date"], utc=True)
    left["date"] = pd.to_datetime(left["date"], utc=True)
    merged = pd.merge_asof(left.sort_values("date"), right.sort_values("date"), on="date")
    return pd.Series(merged["cpi_yoy"].to_numpy(), index=index)


def label_regimes(spy_close: pd.Series, cpi: pd.Series, fed_upper: pd.Series) -> pd.DataFrame:
    close = spy_close.astype(float)
    sma200 = close.rolling(200, min_periods=200).mean()
    vol20 = close.pct_change().rolling(20, min_periods=20).std() * np.sqrt(252)
    vol_med = vol20.rolling(252, min_periods=60).median()
    peak = close.cummax()
    dd = close / peak - 1.0
    ret60 = close.pct_change(60)
    # causal: use prior close information for day t labels
    sma200_l = sma200.shift(1)
    vol20_l = vol20.shift(1)
    vol_med_l = vol_med.shift(1)
    dd_l = dd.shift(1)
    ret60_l = ret60.shift(1)
    close_l = close.shift(1)
    cpi_yoy = _asof_monthly(cpi, close.index).shift(1)
    fed = fed_upper.copy()
    fed.index = pd.to_datetime(fed.index, utc=True)
    fed = fed.reindex(close.index, method="ffill").shift(1)
    out = pd.DataFrame(index=close.index)
    out["bull_low_vol"] = (close_l > sma200_l) & (vol20_l < vol_med_l)
    out["bear_drawdown"] = dd_l <= -0.10
    out["high_rate_inflation"] = (cpi_yoy >= 0.03) | (fed >= 3.0)
    out["sideways_choppy"] = (ret60_l.abs() < 0.03) & (vol20_l >= vol_med_l)
    known = out.fillna(False)
    out["other"] = ~known.any(axis=1)
    return out.fillna(False)
