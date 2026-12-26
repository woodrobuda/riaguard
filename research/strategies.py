"""Locked four-strategy implementations. Hypothetical research only.

Analysis, not financial advice.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from research.calendars import gotobi_sessions, is_uk_business_day
from research.costs import DAX_ORB, ETF, EURUSD, NIKKEI, SPX_ORB, USDJPY, FxCost, SideCost


@dataclass
class SleeveResult:
    name: str
    returns: pd.Series
    gross: pd.Series
    costs: pd.Series
    position: pd.Series
    trades: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def _empty_like(index) -> pd.Series:
    return pd.Series(0.0, index=index)


def grok_nasdaq(qqq: pd.DataFrame, cost: SideCost = ETF) -> SleeveResult:
    close = qqq["adj_close"].astype(float)
    idx = close.index
    tranche = []
    for n in (50, 150, 200):
        sma = close.rolling(n, min_periods=n).mean()
        sig = (close > sma).astype(float)
        sig[sma.isna()] = 0.0
        tranche.append(sig)
    target = sum(tranche) / 3.0
    pos = target.shift(1).fillna(0.0)
    ret = close.pct_change().fillna(0.0)
    dpos = pos.diff().fillna(pos)
    costs = dpos.abs() * cost.per_side_bps / 1e4
    gross = pos * ret
    trades = []
    for k, sig in enumerate(tranche):
        p = sig.shift(1).fillna(0.0)
        chg = p.diff().fillna(p)
        entry_i = None
        entry_px = None
        for i, (ts, dp) in enumerate(chg.items()):
            if dp > 0 and entry_i is None:
                entry_i, entry_px = i, float(close.iloc[i])
            elif dp < 0 and entry_i is not None:
                exit_px = float(close.iloc[i])
                net = (exit_px / entry_px - 1.0) - 2 * cost.per_side_bps / 1e4
                trades.append({"entry": str(idx[entry_i].date()), "exit": str(ts.date()),
                               "side": 1, "tranche": (50, 150, 200)[k], "net": net})
                entry_i = None
    return SleeveResult("grok", gross - costs, gross, costs, pos, trades,
                        {"instrument": "QQQ", "rule": "3-tranche SMA 50/150/200"})


def _range_pos(row) -> float:
    h, l, c = float(row["high"]), float(row["low"]), float(row["close"])
    if h <= l:
        return float("nan")
    return (c - l) / (h - l)


def _gemini_one(df: pd.DataFrame, mode: str, cost: SideCost, name: str) -> SleeveResult:
    """mode='dip' or 'momentum'. Daily OHLC; delay is implicit in overnight hold after close entry."""
    idx = df.index
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    n = len(df)
    pos = np.zeros(n)
    gross = np.zeros(n)
    costs = np.zeros(n)
    trades = []
    i = 1
    while i < n - 1:
        rp = _range_pos(df.iloc[i])
        enter = (mode == "dip" and rp <= 0.20) or (mode == "momentum" and rp >= 0.80)
        if not enter or not np.isfinite(rp):
            i += 1
            continue
        entry_px = float(c.iloc[i])
        stop_px = entry_px * 0.98
        # hold day 1 = i+1, optional day 2 = i+2
        exit_i = None
        exit_px = None
        stopped = False
        for hold, j in enumerate((i + 1, i + 2), start=1):
            if j >= n:
                break
            pos[j] = 1.0
            day_open, day_low, day_close = float(o.iloc[j]), float(l.iloc[j]), float(c.iloc[j])
            prev_close = float(c.iloc[j - 1])
            # mark-to-market path with stop priority
            if day_open <= stop_px:
                exit_i, exit_px, stopped = j, day_open, True
                gross[j] = day_open / prev_close - 1.0
                break
            if day_low <= stop_px:
                exit_i, exit_px, stopped = j, stop_px, True
                gross[j] = stop_px / prev_close - 1.0
                break
            rp_j = _range_pos(df.iloc[j])
            take = False
            if hold == 1:
                if mode == "dip" and np.isfinite(rp_j) and rp_j >= 0.50:
                    take = True
                if mode == "momentum" and np.isfinite(rp_j) and rp_j <= 0.50:
                    take = True
            if take or hold == 2:
                exit_i, exit_px = j, day_close
                gross[j] = day_close / prev_close - 1.0
                break
            gross[j] = day_close / prev_close - 1.0
        if exit_i is None:
            i += 1
            continue
        costs[i] += cost.per_side_bps / 1e4
        costs[exit_i] += cost.per_side_bps / 1e4
        net = (exit_px / entry_px - 1.0) - 2 * cost.per_side_bps / 1e4
        trades.append({"entry": str(idx[i].date()), "exit": str(idx[exit_i].date()),
                       "side": 1, "stopped": stopped, "net": net, "instrument": name})
        i = exit_i + 1
    rets = pd.Series(gross - costs, index=idx)
    return SleeveResult(name, rets, pd.Series(gross, index=idx), pd.Series(costs, index=idx),
                        pd.Series(pos, index=idx), trades, {"mode": mode})


def _usd_convert_jpy(n225_ret: pd.Series, usdjpy: pd.Series) -> pd.Series:
    fx = usdjpy.reindex(n225_ret.index).ffill()
    fx_ret = fx.pct_change().fillna(0.0)
    # JPY asset in USD: (1+r_jpy)/(1+r_usdjpy) - 1, because USDJPY up = yen down
    return (1.0 + n225_ret) / (1.0 + fx_ret) - 1.0


def gemini_blend(spy: pd.DataFrame, n225: pd.DataFrame, gld: pd.DataFrame,
                 usdjpy_close: pd.Series, spy_cost: SideCost = ETF,
                 nikkei_cost: SideCost = NIKKEI, gld_cost: SideCost = ETF) -> SleeveResult:
    a = _gemini_one(spy, "dip", spy_cost, "gemini_spy")
    b = _gemini_one(n225, "dip", nikkei_cost, "gemini_n225")
    g = _gemini_one(gld, "momentum", gld_cost, "gemini_gld")
    idx = spy.index.union(n225.index).union(gld.index).sort_values()
    # convert Nikkei JPY returns to USD
    b_usd = b.returns.copy()
    b_usd_gross = b.gross.copy()
    fx = usdjpy_close.copy()
    fx.index = pd.to_datetime(fx.index, utc=True)
    b_usd = _usd_convert_jpy(b.returns.reindex(idx).fillna(0.0), fx)
    # costs already in JPY-return space; convert gross similarly and keep cost drag in USD approx
    b_gross_usd = _usd_convert_jpy(b.gross.reindex(idx).fillna(0.0), fx)
    b_cost_usd = b_gross_usd - b_usd
    parts_r = [
        a.returns.reindex(idx).fillna(0.0),
        b_usd,
        g.returns.reindex(idx).fillna(0.0),
    ]
    parts_g = [
        a.gross.reindex(idx).fillna(0.0),
        b_gross_usd,
        g.gross.reindex(idx).fillna(0.0),
    ]
    parts_c = [
        a.costs.reindex(idx).fillna(0.0),
        b_cost_usd,
        g.costs.reindex(idx).fillna(0.0),
    ]
    parts_p = [
        a.position.reindex(idx).fillna(0.0),
        b.position.reindex(idx).fillna(0.0),
        g.position.reindex(idx).fillna(0.0),
    ]
    rets = sum(parts_r) / 3.0
    gross = sum(parts_g) / 3.0
    costs = sum(parts_c) / 3.0
    pos = sum(parts_p) / 3.0
    trades = a.trades + b.trades + g.trades
    return SleeveResult("gemini", rets, gross, costs, pos, trades,
                        {"legs": ["SPY dip", "N225 dip USD", "GLD momentum"]})


def _minute_at(df: pd.DataFrame, ts: pd.Timestamp) -> pd.Series | None:
    if ts in df.index:
        return df.loc[ts]
    # nearest at or after within 3 minutes
    later = df.loc[ts: ts + pd.Timedelta(minutes=3)]
    if later.empty:
        return None
    return later.iloc[0]


def claude_fx(usdjpy_1m: pd.DataFrame, eurusd_1m: pd.DataFrame,
              usdjpy_cost: FxCost = USDJPY, eurusd_cost: FxCost = EURUSD) -> SleeveResult:
    trades = []
    daily = {}

    def add_day(ts, gross, cost):
        day = pd.Timestamp(ts.tz_convert("UTC").date(), tz="UTC")
        g, c = daily.get(day, (0.0, 0.0))
        daily[day] = (g + gross, c + cost)

    # Gotobi USDJPY
    if not usdjpy_1m.empty:
        start = usdjpy_1m.index.min().tz_convert("Asia/Tokyo").date()
        end = usdjpy_1m.index.max().tz_convert("Asia/Tokyo").date()
        tokyo = usdjpy_1m.copy()
        tokyo.index = tokyo.index.tz_convert("Asia/Tokyo")
        for session in gotobi_sessions(start, end):
            for side, h1, m1, h2, m2 in ((1, 9, 30, 9, 55), (-1, 9, 55, 10, 30)):
                t_entry = pd.Timestamp(session.year, session.month, session.day, h1, m1, tz="Asia/Tokyo")
                t_exit = pd.Timestamp(session.year, session.month, session.day, h2, m2, tz="Asia/Tokyo")
                row_e = _minute_at(tokyo, t_entry)
                if row_e is None:
                    continue
                entry = float(row_e["open"])
                stop = entry * (1 - 0.002) if side > 0 else entry * (1 + 0.002)
                window = tokyo.loc[t_entry:t_exit]
                exit_px = None
                stopped = False
                exit_ts = t_exit
                for ts, bar in window.iloc[1:].iterrows():
                    if side > 0 and float(bar["low"]) <= stop:
                        exit_px = min(float(bar["open"]), stop) if float(bar["open"]) <= stop else stop
                        stopped, exit_ts = True, ts
                        break
                    if side < 0 and float(bar["high"]) >= stop:
                        exit_px = max(float(bar["open"]), stop) if float(bar["open"]) >= stop else stop
                        stopped, exit_ts = True, ts
                        break
                    if ts >= t_exit:
                        exit_px = float(bar["open"])
                        exit_ts = ts
                        break
                if exit_px is None:
                    row_x = _minute_at(tokyo, t_exit)
                    if row_x is None:
                        continue
                    exit_px = float(row_x["open"])
                raw = side * (exit_px / entry - 1.0)
                c = usdjpy_cost.side_return(entry) + usdjpy_cost.side_return(exit_px, stop=stopped)
                net = raw - c
                trades.append({"entry": str(t_entry), "exit": str(exit_ts), "side": side,
                               "pair": "USDJPY", "stopped": stopped, "net": net, "gross": raw})
                add_day(t_entry, raw, c)

    # Weekday EURUSD short 09:00-13:00 London
    if not eurusd_1m.empty:
        london = eurusd_1m.copy()
        london.index = london.index.tz_convert("Europe/London")
        days = sorted({ts.date() for ts in london.index})
        for session in days:
            if not is_uk_business_day(session):
                continue
            t_entry = pd.Timestamp(session.year, session.month, session.day, 9, 0, tz="Europe/London")
            t_exit = pd.Timestamp(session.year, session.month, session.day, 13, 0, tz="Europe/London")
            row_e = _minute_at(london, t_entry)
            if row_e is None:
                continue
            entry = float(row_e["open"])
            side = -1
            stop = entry * (1 + 0.002)
            window = london.loc[t_entry:t_exit]
            exit_px = None
            stopped = False
            exit_ts = t_exit
            for ts, bar in window.iloc[1:].iterrows():
                if float(bar["high"]) >= stop:
                    exit_px = max(float(bar["open"]), stop) if float(bar["open"]) >= stop else stop
                    stopped, exit_ts = True, ts
                    break
                if ts >= t_exit:
                    exit_px = float(bar["open"])
                    exit_ts = ts
                    break
            if exit_px is None:
                row_x = _minute_at(london, t_exit)
                if row_x is None:
                    continue
                exit_px = float(row_x["open"])
            raw = side * (exit_px / entry - 1.0)
            c = eurusd_cost.side_return(entry) + eurusd_cost.side_return(exit_px, stop=stopped)
            net = raw - c
            trades.append({"entry": str(t_entry), "exit": str(exit_ts), "side": side,
                           "pair": "EURUSD", "stopped": stopped, "net": net, "gross": raw})
            add_day(t_entry, raw, c)

    if not daily:
        idx = pd.DatetimeIndex([], tz="UTC")
        z = pd.Series(dtype=float)
        return SleeveResult("claude", z, z, z, z, trades, {"missing": True})
    idx = pd.DatetimeIndex(sorted(daily))
    gross = pd.Series([daily[d][0] for d in idx], index=idx)
    costs = pd.Series([daily[d][1] for d in idx], index=idx)
    pos = pd.Series(1.0, index=idx)
    return SleeveResult("claude", gross - costs, gross, costs, pos, trades,
                        {"rule": "Gotobi USDJPY + London EURUSD short"})


def _orb_one(df_1m: pd.DataFrame, tz: str, open_hm: tuple[int, int], cost: SideCost,
             name: str) -> SleeveResult:
    local = df_1m.copy()
    local.index = local.index.tz_convert(tz)
    trades = []
    daily = {}
    days = sorted({ts.date() for ts in local.index if ts.weekday() < 5})
    oh, om = open_hm
    for session in days:
        t_open = pd.Timestamp(session.year, session.month, session.day, oh, om, tz=tz)
        t_range_end = t_open + pd.Timedelta(minutes=30)
        t_flat = t_open + pd.Timedelta(hours=2, minutes=30)
        opening = local.loc[t_open: t_range_end - pd.Timedelta(minutes=1)]
        if len(opening) < 10:
            continue
        rng_high = float(opening["high"].max())
        rng_low = float(opening["low"].min())
        open_px = float(opening.iloc[0]["open"])
        last_px = float(opening.iloc[-1]["close"])
        if rng_high <= rng_low or last_px == open_px:
            continue
        direction = 1 if last_px > open_px else -1
        after = local.loc[t_range_end: t_flat]
        if after.empty:
            continue
        bars5 = after.resample("5min", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}
        ).dropna()
        entry_ts = None
        entry_px = None
        for ts, bar in bars5.iterrows():
            if direction > 0 and float(bar["close"]) > rng_high:
                entry_ts, entry_px = ts + pd.Timedelta(minutes=5), float(bar["close"])
                break
            if direction < 0 and float(bar["close"]) < rng_low:
                entry_ts, entry_px = ts + pd.Timedelta(minutes=5), float(bar["close"])
                break
        if entry_ts is None:
            continue
        stop = rng_low if direction > 0 else rng_high
        path = local.loc[entry_ts: t_flat]
        exit_px = None
        stopped = False
        exit_ts = t_flat
        for ts, bar in path.iterrows():
            if direction > 0 and float(bar["low"]) <= stop:
                exit_px = min(float(bar["open"]), stop) if float(bar["open"]) <= stop else stop
                stopped, exit_ts = True, ts
                break
            if direction < 0 and float(bar["high"]) >= stop:
                exit_px = max(float(bar["open"]), stop) if float(bar["open"]) >= stop else stop
                stopped, exit_ts = True, ts
                break
        if exit_px is None:
            row = _minute_at(local, t_flat)
            if row is None:
                if path.empty:
                    continue
                exit_px = float(path.iloc[-1]["close"])
                exit_ts = path.index[-1]
            else:
                exit_px = float(row["open"])
        raw = direction * (exit_px / entry_px - 1.0)
        c = 2 * cost.per_side_bps / 1e4
        net = raw - c
        trades.append({"entry": str(entry_ts), "exit": str(exit_ts), "side": direction,
                       "instrument": name, "stopped": stopped, "net": net, "gross": raw})
        day = pd.Timestamp(session, tz="UTC")
        daily[day] = (raw, c)
    if not daily:
        z = pd.Series(dtype=float)
        return SleeveResult(name, z, z, z, z, trades, {})
    idx = pd.DatetimeIndex(sorted(daily))
    gross = pd.Series([daily[d][0] for d in idx], index=idx)
    costs = pd.Series([daily[d][1] for d in idx], index=idx)
    pos = pd.Series(1.0, index=idx)
    return SleeveResult(name, gross - costs, gross, costs, pos, trades, {"tz": tz})


def chatgpt_orb(spx_1m: pd.DataFrame, dax_1m: pd.DataFrame, eurusd_daily: pd.Series,
                spx_cost: SideCost = SPX_ORB, dax_cost: SideCost = DAX_ORB) -> SleeveResult:
    a = _orb_one(spx_1m, "America/New_York", (9, 30), spx_cost, "orb_spx")
    b = _orb_one(dax_1m, "Europe/Berlin", (9, 0), dax_cost, "orb_dax")
    idx = a.returns.index.union(b.returns.index).sort_values()
    dax_r = b.returns.reindex(idx).fillna(0.0)
    dax_g = b.gross.reindex(idx).fillna(0.0)
    fx = eurusd_daily.copy()
    fx.index = pd.to_datetime(fx.index, utc=True)
    fx = fx.reindex(idx).ffill()
    fx_ret = fx.pct_change().fillna(0.0)
    # EUR P&L to USD
    dax_r_usd = (1.0 + dax_r) * (1.0 + fx_ret) - 1.0
    dax_g_usd = (1.0 + dax_g) * (1.0 + fx_ret) - 1.0
    # only convert on days DAX traded
    traded = b.returns.reindex(idx).notna() & (b.position.reindex(idx).fillna(0.0) != 0)
    dax_r_usd = dax_r_usd.where(traded, 0.0)
    dax_g_usd = dax_g_usd.where(traded, 0.0)
    spx_r = a.returns.reindex(idx).fillna(0.0)
    spx_g = a.gross.reindex(idx).fillna(0.0)
    rets = 0.5 * (spx_r + dax_r_usd)
    gross = 0.5 * (spx_g + dax_g_usd)
    costs = gross - rets
    pos = 0.5 * (a.position.reindex(idx).fillna(0.0) + b.position.reindex(idx).fillna(0.0))
    return SleeveResult("chatgpt", rets, gross, costs, pos, a.trades + b.trades,
                        {"legs": ["USA500IDXUSD ORB", "DEUIDXEUR ORB"]})


def spy_buy_hold(spy: pd.DataFrame, cost: SideCost = ETF) -> SleeveResult:
    close = spy["adj_close"].astype(float)
    ret = close.pct_change().fillna(0.0)
    pos = pd.Series(1.0, index=close.index)
    costs = pd.Series(0.0, index=close.index)
    if len(costs):
        costs.iloc[0] = cost.per_side_bps / 1e4
    trades = [{"entry": str(close.index[0].date()), "exit": str(close.index[-1].date()),
               "side": 1, "net": float((1 + ret - costs).prod() - 1)}]
    return SleeveResult("spy_bh", ret - costs, ret, costs, pos, trades, {})
