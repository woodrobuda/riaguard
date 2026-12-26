"""Study metrics that wrap riaguard.metrics without changing production code.

Analysis, not financial advice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from riaguard import metrics as M


def profit_factor(trade_pnls) -> float:
    x = np.asarray(list(trade_pnls), float)
    if not len(x):
        return float("nan")
    gains = x[x > 0].sum()
    losses = -x[x < 0].sum()
    if losses <= 0:
        return float("inf") if gains > 0 else float("nan")
    return float(gains / losses)


def trade_win_rate(trade_pnls) -> float:
    x = np.asarray(list(trade_pnls), float)
    return float((x > 0).mean()) if len(x) else float("nan")


def corr(a: pd.Series, b: pd.Series) -> float:
    df = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(df) < 3:
        return float("nan")
    return float(df.iloc[:, 0].corr(df.iloc[:, 1]))


def slice_returns(r: pd.Series, start, end) -> pd.Series:
    idx = r.index
    if getattr(idx, "tz", None) is not None:
        start = pd.Timestamp(start, tz=idx.tz) if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start)
        end = pd.Timestamp(end, tz=idx.tz) if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end)
    else:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
    return r.loc[(r.index >= start) & (r.index <= end)]


def summarize(returns: pd.Series, position: pd.Series | None = None, trades=None,
              costs: pd.Series | None = None, periods_per_year: int = 252) -> dict:
    r = returns.astype(float).fillna(0.0)
    pos = None if position is None else position.reindex(r.index).fillna(0.0)
    out = M.summary(r, pos, periods_per_year)
    trade_pnls = [] if trades is None else [t["net"] for t in trades]
    out["trade_count"] = int(len(trade_pnls))
    out["trades_per_year"] = float(len(trade_pnls) * periods_per_year / max(len(r), 1))
    out["win_rate_trades"] = trade_win_rate(trade_pnls)
    out["profit_factor"] = profit_factor(trade_pnls)
    out["win_rate_invested_days"] = M.hit_rate(r, pos)
    if costs is not None:
        c = costs.reindex(r.index).fillna(0.0)
        out["cost_drag_bps_yr"] = float(c.mean() * periods_per_year * 1e4)
        gross = r + c
        out["gross_CAGR"] = M.cagr(gross, periods_per_year)
        out["cost_drag_cagr"] = float(out["gross_CAGR"] - out["CAGR"])
    else:
        out["cost_drag_bps_yr"] = float("nan")
        out["gross_CAGR"] = float("nan")
        out["cost_drag_cagr"] = float("nan")
    return out
