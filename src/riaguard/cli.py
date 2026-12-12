# Copyright 2026 Roy Woods
# SPDX-License-Identifier: Apache-2.0
"""JSON CLI for the Python reference implementation.

Contract ``riaguard.cli.v1``. Analysis and alerts only. Not investment advice.
This module does not change existing library behavior; it calls it.

``ai.status`` and ``ai.explain_alert`` match the Rust CLI envelope. With
``RIAGUARD_AI`` unset they report ``ai_disabled`` (status still returns
``enabled: false``) and do not call a model. Other analysis ops are unchanged.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from riaguard import __version__
from riaguard import backtest as bt
from riaguard import bars
from riaguard import data
from riaguard import datasources as ds
from riaguard import engine as eng
from riaguard import explain as ex
from riaguard import metrics as M
from riaguard import plugins
from riaguard import quality as Q
from riaguard import signals as sigs
from riaguard import spectral as sp
from riaguard import splits as splits
from riaguard import strategies as strat
from riaguard import streaming as st
from riaguard.costs import CostModel

CONTRACT = "riaguard.cli.v1"
AI_DISABLED = (
    "AI is disabled. Set RIAGUARD_AI=on to draft explanations. Analysis ops are unaffected."
)
AI_NO_BACKEND = (
    "AI is enabled but this process has no model backend wired in the request. "
    "Use the library with a mock or set RIAGUARD_AI_BASE_URL and call riaguard-ai."
)


def _ai_enabled() -> bool:
    return os.environ.get("RIAGUARD_AI", "") in ("on", "1", "true", "TRUE")


def _finite(v):
    if isinstance(v, (np.floating, float)):
        x = float(v)
        return None if not math.isfinite(x) else x
    if isinstance(v, (np.integer, int)) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    return v


def clean(obj):
    if obj is None or (isinstance(obj, float) and not math.isfinite(obj)):
        return None
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, pd.Series):
        return clean(obj.to_numpy())
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        return {"index": [t.isoformat() if hasattr(t, "isoformat") else str(t) for t in obj.index],
                **{c: clean(obj[c].to_numpy()) for c in obj.columns}}
    return _finite(obj)


def f64s(xs):
    out = []
    for x in xs or []:
        if x is None:
            out.append(float("nan"))
        else:
            out.append(float(x))
    return np.asarray(out, float)


def series(values, index=None, name="close"):
    idx = None
    if index:
        idx = pd.to_datetime(index, utc=True)
    return pd.Series(f64s(values), index=idx, name=name)


def ok(op, result):
    return {"contract": CONTRACT, "ok": True, "op": op, "engine": "python", "version": __version__,
            "result": clean(result)}


def err(op, typ, message):
    return {"contract": CONTRACT, "ok": False, "op": op, "engine": "python", "version": __version__,
            "error": {"type": typ, "message": message}}


def _signal(args):
    params = tuple(args.get("params") or [])
    # Preserve ints when the JSON number is integral and not written as a float.
    parsed = []
    for p in params:
        if isinstance(p, bool):
            parsed.append(p)
        elif isinstance(p, int):
            parsed.append(p)
        elif isinstance(p, float) and p.is_integer() and abs(p) < 2**53:
            # JSON 20.0 arrives as float. Keep float so config hashes follow the request.
            parsed.append(p)
        else:
            parsed.append(p)
    return sigs.make(args["name"], *parsed, kind=args.get("kind"))


def _cost(args):
    c = args.get("costs") or {}
    return CostModel(
        commission_bps=c.get("commission_bps", 1.0),
        half_spread_bps=c.get("half_spread_bps", 1.0),
        slippage_bps=c.get("slippage_bps", 2.0),
        vol_slippage_k=c.get("vol_slippage_k", 0.0),
        borrow_bps_per_year=c.get("borrow_bps_per_year", 0.0),
        periods_per_year=c.get("periods_per_year", 252),
    )


def _sizing(args):
    s = args.get("sizing") or {}
    return eng.Sizing(
        method=s.get("method", "unit"),
        target_vol=s.get("target_vol", 0.10),
        vol_span=s.get("vol_span", 60),
        max_leverage=s.get("max_leverage", 1.0),
        periods_per_year=s.get("periods_per_year", 252),
    )


def _frame(frame, index):
    out = {"direction": frame["direction"].to_numpy(), "score": frame["score"].to_numpy(), "features": {}}
    for c in frame.columns:
        if c not in ("direction", "score"):
            out["features"][c] = frame[c].to_numpy()
    if index:
        out["index"] = index
    return out


def op_streaming_ema(a):
    if a.get("alpha") is not None:
        f = st.EMA(alpha=float(a["alpha"]))
    else:
        f = st.EMA(span=float(a.get("span", 10)))
    return {"values": st.run(f, f64s(a["values"]))}


def op_streaming_fir(a):
    return {"values": st.run(st.FIR(f64s(a["taps"])), f64s(a["values"]))}


def op_streaming_sma(a):
    return {"values": st.run(st.FIR.sma(int(a["n"])), f64s(a["values"]))}


def op_streaming_wma(a):
    return {"values": st.run(st.FIR.wma(int(a["n"])), f64s(a["values"]))}


def op_streaming_iir(a):
    return {"values": st.run(st.IIR(f64s(a["b"]), f64s(a["a"])), f64s(a["values"]))}


def op_streaming_kalman_trend(a):
    states = st.run(st.KalmanLocalLinearTrend(a.get("q_level", 1e-4), a.get("q_slope", 1e-6), a.get("r", 1e-2)),
                    f64s(a["values"]))
    return {"level": states[:, 0], "slope": states[:, 1]}


def op_streaming_kalman_hedge(a):
    k = st.KalmanHedgeRatio(delta=a.get("delta", 1e-4), r=a.get("r", 1e-3))
    rows = [k.update(x, y) for x, y in zip(f64s(a["x"]), f64s(a["y"]))]
    return {"beta": [r[0] for r in rows], "alpha": [r[1] for r in rows],
            "innovation": [r[2] for r in rows], "variance": [r[3] for r in rows]}


def op_streaming_z(a):
    z = st.RollingZScore(int(a["n"]))
    return {"values": [z.update(x) for x in f64s(a["values"])]}


def op_periodogram(a):
    f, p = sp.periodogram(f64s(a["values"]), fs=a.get("fs", 1.0), detrend=a.get("detrend", "linear"),
                          window=a.get("window", "hann"))
    return {"frequency": f, "power": p}


def op_welch(a):
    f, p = sp.welch(f64s(a["values"]), nperseg=int(a.get("nperseg", 256)), fs=a.get("fs", 1.0))
    return {"frequency": f, "power": p}


def op_dominant(a):
    return {"value": sp.dominant_period(f64s(a["values"]), min_period=a.get("min_period", 4),
                                        max_period=a.get("max_period"))}


def op_butter(a):
    b, aa = sp.butter_lowpass(float(a["cutoff_period"]), order=int(a.get("order", 2)))
    return {"b": b, "a": aa}


def op_zero_phase(a):
    return {"values": sp.zero_phase(f64s(a["values"]), f64s(a["b"]), f64s(a["a"]))}


def op_group_delay(a):
    w, gd = sp.group_delay(f64s(a["b"]), f64s(a.get("a", [1.0])), n=int(a.get("n", 512)))
    return {"frequency": w, "group_delay": gd}


def op_denoise(a):
    return {"values": sp.wavelet_denoise(f64s(a["values"]), wavelet=a.get("wavelet", "db4"),
                                         level=a.get("level"), mode=a.get("mode", "soft"))}


def op_mra(a):
    parts = sp.wavelet_mra(f64s(a["values"]), wavelet=a.get("wavelet", "db4"), level=int(a.get("level", 4)))
    return {"components": [{"name": n, "values": v} for n, v in parts]}


def op_hilbert(a):
    amp, ph, per = sp.hilbert_phase(f64s(a["values"]))
    return {"amplitude": amp, "phase": ph, "period": per}


def op_rolling(a):
    b, aa = f64s(a["b"]), f64s(a["a"])
    fn = lambda s: sp.zero_phase(s, b, aa)  # noqa: E731
    return {"values": sp.rolling_causal(f64s(a["values"]), fn, int(a["window"]), a.get("min_periods"))}


def op_signals(a):
    s = _signal(a)
    close = series(a["close"], a.get("index"))
    return _frame(s.compute(close), a.get("index"))


def op_strategies(a):
    name = a["name"]
    close = series(a["close"], a.get("index"))
    params = a.get("params") or []
    if name == "buy_and_hold":
        y = strat.buy_and_hold(close)
    elif name == "ema_cross":
        p = tuple(params) if params else (20, 100)
        y = strat.ema_cross(close, p)
    elif name == "sma_trend":
        y = strat.sma_trend(close, int(params[0]) if params else 200)
    elif name == "kalman_slope":
        p = tuple(params) if params else (1e-4, 1e-6)
        y = strat.kalman_slope(close, p)
    else:
        raise KeyError(name)
    return {"index": a.get("index"), "values": y.to_numpy()}


def _bt_body(res):
    return {"name": res.name, "equity": res.equity.to_numpy(), "returns": res.returns.to_numpy(),
            "position": res.position.to_numpy(), "index": [t.isoformat() for t in res.equity.index] if len(res.equity) else [],
            "stats": res.stats()}


def op_run_signal(a):
    close = series(a["close"], a.get("index"))
    signal = pd.Series(f64s(a["signal"]), index=close.index)
    res = bt.run_signal(close, signal, a.get("name", "strategy"), cost_bps=a.get("cost_bps", 5.0))
    return _bt_body(res)


def op_bt_wf(a):
    close = series(a["close"], a.get("index"))
    family = a.get("family", "ema_cross")
    grid = [tuple(p) for p in a["grid"]]

    def make(hist, p):
        if family == "sma_trend":
            return strat.sma_trend(hist, int(p[0]))
        if family == "kalman_slope":
            return strat.kalman_slope(hist, p)
        return strat.ema_cross(hist, p)

    res, chosen = bt.walk_forward(close, make, grid, train=int(a.get("train", 504)), test=int(a.get("test", 126)),
                                  cost_bps=a.get("cost_bps", 5.0), name=a.get("name", "wf"))
    body = _bt_body(res)
    body["chosen"] = [{"index": i.isoformat() if hasattr(i, "isoformat") else str(i), "params": list(p)} for i, p in chosen]
    return body


def op_bt_causal(a):
    close = series(a["close"], a.get("index"))
    name = a.get("name", "ema_cross")
    params = tuple(a.get("params") or [])

    def fn(c):
        if name == "sma_trend":
            return strat.sma_trend(c, int(params[0]) if params else 200)
        if name == "kalman_slope":
            return strat.kalman_slope(c, params or (1e-4, 1e-6))
        if name == "buy_and_hold":
            return strat.buy_and_hold(c)
        if name == "lookahead":
            return (c.shift(-1) > c).astype(float)
        return strat.ema_cross(c, params or (20, 100))

    bt.assert_causal(fn, close, n_check=int(a.get("n_check", 5)), seed=int(a.get("seed", 0)))
    return {"causal": True}


def _ticks(a):
    idx = pd.to_datetime(a["index"], utc=True)
    return pd.DataFrame({"price": f64s(a["price"]), "size": f64s(a["size"])}, index=idx)


def op_time_bars(a):
    out = bars.time_bars(_ticks(a), a.get("freq", "1min"))
    return clean(out)


def op_tick_bars(a):
    return bars.tick_bars(_ticks(a), int(a["n_ticks"]))


def op_volume_bars(a):
    return bars.volume_bars(_ticks(a), float(a["threshold"]))


def op_dollar_bars(a):
    return bars.dollar_bars(_ticks(a), float(a["threshold"]))


def op_costs(a):
    cm = _cost({"costs": a})
    idx = pd.RangeIndex(len(a.get("dpos") or a.get("position") or []))
    dpos = pd.Series(f64s(a.get("dpos") or []), index=idx[: len(a.get("dpos") or [])])
    vol = None
    if a.get("vol") is not None:
        vol = pd.Series(f64s(a["vol"]), index=dpos.index)
    pos = pd.Series(f64s(a.get("position") or []), index=pd.RangeIndex(len(a.get("position") or [])))
    return {"per_side_bps": cm.per_side_bps, "trade_cost": cm.trade_cost(dpos, vol).to_numpy() if len(dpos) else [],
            "holding_cost": cm.holding_cost(pos).to_numpy() if len(pos) else []}


def _sim_body(r):
    return {"name": r.name, "returns": r.returns.to_numpy(), "gross": r.gross.to_numpy(),
            "costs": r.costs.to_numpy(), "position": r.position.to_numpy(),
            "index": [t.isoformat() for t in r.returns.index], "equity": r.equity.to_numpy(),
            "stats": r.stats()}


def op_simulate(a):
    close = series(a["close"], a.get("index"))
    target = pd.Series(f64s(a["target"]), index=close.index)
    r = eng.simulate(close, target, _cost(a), delay=int(a.get("delay", 1)), name=a.get("name", "strategy"))
    return _sim_body(r)


def op_engine_run(a):
    close = series(a["close"], a.get("index"))
    r = eng.run(close, _signal(a["signal"]), mode=a.get("mode", "long_flat"), costs=_cost(a),
                sizing=_sizing(a), delay=int(a.get("delay", 1)))
    return _sim_body(r)


def op_engine_wf(a):
    close = series(a["close"], a.get("index"))
    cands = [_signal(c) for c in a["candidates"]]
    res, _nets = eng.walk_forward(close, cands, train=int(a.get("train", 756)), test=int(a.get("test", 126)),
                                  mode=a.get("mode", "long_flat"), costs=_cost(a), sizing=_sizing(a),
                                  delay=int(a.get("delay", 1)), gap=int(a.get("gap", 0)),
                                  expanding=bool(a.get("expanding", False)), name=a.get("name", "walk_forward"))
    body = _sim_body(res)
    body["chosen"] = res.meta.get("folds", [])
    return body


def op_target(a):
    d = pd.Series(f64s(a["direction"]))
    scale = a.get("scale", 1.0)
    if isinstance(scale, list):
        scale = pd.Series(f64s(scale), index=d.index)
    return {"values": eng.target_position(d, a.get("mode", "long_flat"), scale).to_numpy()}


def op_scale(a):
    close = series(a["close"], a.get("index"))
    return {"values": _sizing(a).scale(close).to_numpy()}


def op_engine_causal(a):
    close = series(a["close"], a.get("index"))
    s = _signal(a)

    def fn(c):
        if a.get("lookahead"):
            return np.sign(c.shift(-1) - c).fillna(0).to_numpy()
        return s.compute(c)[["direction", "score"]].to_numpy()

    eng.assert_causal(fn, close, n_check=int(a.get("n_check", 4)), seed=int(a.get("seed", 0)),
                      perturb=bool(a.get("perturb", True)))
    return {"causal": True}


def op_alerts(a):
    close = series(a["close"], a.get("index"))
    s = _signal(a["signal"] if "name" not in a else a)
    spec = a.get("signal", a)
    s = _signal(spec)
    extra = a.get("config") or {}
    recs = ex.alerts_from_signal(a.get("symbol", "SYN"), s, close, extra, lookback_inputs=int(a.get("lookback_inputs", 5)))
    return {"alerts": recs}


def op_hash(a):
    return {"config_hash": ex.config_hash(a["config"])}


def op_write_jsonl(a):
    path = ex.write_jsonl(a["records"], a["path"])
    return {"path": str(path)}


def _metric_args(a):
    return f64s(a["returns"]), a.get("periods_per_year", 252)


def op_sharpe(a):
    r, ppy = _metric_args(a)
    return {"value": M.sharpe(r, ppy, a.get("rf", 0.0))}


def op_sortino(a):
    r, ppy = _metric_args(a)
    return {"value": M.sortino(r, ppy, a.get("mar", 0.0))}


def op_cagr(a):
    r, ppy = _metric_args(a)
    return {"value": M.cagr(r, ppy)}


def op_maxdd(a):
    return {"value": M.max_drawdown(f64s(a["returns"]))}


def op_maxdd_dur(a):
    return {"value": M.max_drawdown_duration(f64s(a["returns"]))}


def op_calmar(a):
    r, ppy = _metric_args(a)
    return {"value": M.calmar(r, ppy)}


def op_hit(a):
    pos = f64s(a["position"]) if a.get("position") is not None else None
    return {"value": M.hit_rate(f64s(a["returns"]), pos)}


def op_turnover(a):
    return {"value": M.turnover(f64s(a["position"]), a.get("periods_per_year", 252))}


def op_exposure(a):
    return {"value": M.exposure(f64s(a["position"]))}


def op_psr(a):
    return {"value": M.probabilistic_sharpe_ratio(f64s(a["returns"]), a.get("sr_benchmark", 0.0))}


def op_emax(a):
    return {"value": M.expected_max_sharpe(int(a["n_trials"]), float(a["var_sr"]))}


def op_dsr(a):
    trials = f64s(a["trial_sharpes"]) if a.get("trial_sharpes") is not None else None
    var = a.get("var_trial_sr")
    return {"value": M.deflated_sharpe_ratio(f64s(a["returns"]), int(a["n_trials"]), var, trials)}


def op_pbo(a):
    return M.pbo_cscv(np.asarray(a["rows"], float), n_splits=int(a.get("n_splits", 10)))


def op_summary(a):
    pos = f64s(a["position"]) if a.get("position") is not None else None
    return M.summary(f64s(a["returns"]), pos, a.get("periods_per_year", 252))


def op_drawdown(a):
    return {"values": M.drawdown(f64s(a["returns"]))}


def op_equity(a):
    return {"values": M.equity_curve(f64s(a["returns"]))}


def op_splits_wf(a):
    folds = splits.walk_forward_splits(int(a["n"]), int(a["train"]), int(a["test"]),
                                       step=a.get("step"), expanding=bool(a.get("expanding", False)),
                                       gap=int(a.get("gap", 0)))
    return {"folds": [{"train": tr.tolist(), "test": te.tolist()} for tr, te in folds]}


def op_purged(a):
    folds = splits.purged_kfold(int(a["n"]), k=int(a.get("k", 5)), purge=int(a.get("purge", 0)),
                                embargo=int(a.get("embargo", 0)))
    return {"folds": [{"train": tr.tolist(), "test": te.tolist()} for tr, te in folds]}


def _bars_df(a):
    idx = pd.to_datetime(a["index"], utc=True)
    df = pd.DataFrame({
        "open": f64s(a["open"]), "high": f64s(a["high"]), "low": f64s(a["low"]),
        "close": f64s(a["close"]), "volume": f64s(a["volume"]),
    }, index=idx)
    if a.get("splits") is not None:
        df["splits"] = f64s(a["splits"])
    if a.get("dividends") is not None:
        df["dividends"] = f64s(a["dividends"])
    return df


def op_check(a):
    return Q.check_bars(_bars_df(a), daily=bool(a.get("daily", True)))


def op_clean(a):
    out = Q.clean_bars(_bars_df(a), drop_bad_ticks=bool(a.get("drop_bad_ticks", False)))
    return out


def op_sessions(a):
    days = Q.expected_sessions(a["start"], a["end"])
    return {"dates": [str(pd.Timestamp(d).date()) for d in days]}


def op_bad_ticks(a):
    flags = Q.bad_ticks(pd.Series(f64s(a["close"])), z=a.get("z", 12.0), window=int(a.get("window", 50)))
    return {"flags": [bool(x) if x == x else False for x in flags.fillna(False)]}


def op_adjust(a):
    df = _bars_df(a)
    return Q.adjust_for_splits(df)


def op_session_filter(a):
    idx = pd.to_datetime(a["index"], utc=True)
    ticks = pd.DataFrame({"price": f64s(a.get("price") or [0] * len(idx))}, index=idx)
    out = Q.regular_session(ticks, start=a.get("start", "09:30"), end=a.get("end", "16:00"))
    return {"index": [t.isoformat() for t in out.index], "price": out["price"].to_numpy()}


def op_synth_prices(a):
    df = data.synthetic_prices(n=int(a.get("n", 32)), seed=int(a.get("seed", 0)), mu=a.get("mu", 0.0003),
                               sigma=a.get("sigma", 0.012), cycle_period=a.get("cycle_period", 60),
                               cycle_amp=a.get("cycle_amp", 0.0), start=a.get("start", "2018-01-01"))
    return df


def op_synth_ticks(a):
    return data.synthetic_ticks(n=int(a.get("n", 32)), seed=int(a.get("seed", 0)),
                                start=a.get("start", "2024-01-02 14:30"),
                                mean_gap_s=a.get("mean_gap_s", 1.5), sigma=a.get("sigma", 0.0002))


def op_load_csv(a):
    return data.load_csv(a["path"], time_col=a.get("time_col"))


def op_fetch(a):
    if not a.get("allow_network", False):
        df = data.synthetic_prices()
        return {"frame": df, "source": "synthetic (network disabled)"}
    df, src = data.fetch_yfinance(a.get("ticker", "SPY"), start=a.get("start", "2015-01-01"),
                                  fallback=a.get("fallback", True))
    return {"frame": df, "source": src}


def op_plugins(_a):
    return {"names": plugins.available()}


OPS = {
    "streaming.ema": op_streaming_ema,
    "streaming.fir": op_streaming_fir,
    "streaming.sma": op_streaming_sma,
    "streaming.wma": op_streaming_wma,
    "streaming.iir": op_streaming_iir,
    "streaming.kalman_trend": op_streaming_kalman_trend,
    "streaming.kalman_hedge": op_streaming_kalman_hedge,
    "streaming.rolling_zscore": op_streaming_z,
    "spectral.periodogram": op_periodogram,
    "spectral.welch": op_welch,
    "spectral.dominant_period": op_dominant,
    "spectral.butter_lowpass": op_butter,
    "spectral.zero_phase": op_zero_phase,
    "spectral.group_delay": op_group_delay,
    "spectral.wavelet_denoise": op_denoise,
    "spectral.wavelet_mra": op_mra,
    "spectral.hilbert_phase": op_hilbert,
    "spectral.rolling_causal": op_rolling,
    "signals.compute": op_signals,
    "strategies.compute": op_strategies,
    "backtest.run_signal": op_run_signal,
    "backtest.walk_forward": op_bt_wf,
    "backtest.assert_causal": op_bt_causal,
    "bars.time": op_time_bars,
    "bars.tick": op_tick_bars,
    "bars.volume": op_volume_bars,
    "bars.dollar": op_dollar_bars,
    "costs.apply": op_costs,
    "engine.simulate": op_simulate,
    "engine.run": op_engine_run,
    "engine.walk_forward": op_engine_wf,
    "engine.target_position": op_target,
    "engine.sizing_scale": op_scale,
    "engine.assert_causal": op_engine_causal,
    "explain.alerts": op_alerts,
    "explain.config_hash": op_hash,
    "explain.write_jsonl": op_write_jsonl,
    "metrics.sharpe": op_sharpe,
    "metrics.sortino": op_sortino,
    "metrics.cagr": op_cagr,
    "metrics.max_drawdown": op_maxdd,
    "metrics.max_drawdown_duration": op_maxdd_dur,
    "metrics.calmar": op_calmar,
    "metrics.hit_rate": op_hit,
    "metrics.turnover": op_turnover,
    "metrics.exposure": op_exposure,
    "metrics.psr": op_psr,
    "metrics.expected_max_sharpe": op_emax,
    "metrics.dsr": op_dsr,
    "metrics.pbo": op_pbo,
    "metrics.summary": op_summary,
    "metrics.drawdown": op_drawdown,
    "metrics.equity_curve": op_equity,
    "splits.walk_forward": op_splits_wf,
    "splits.purged_kfold": op_purged,
    "quality.check_bars": op_check,
    "quality.clean_bars": op_clean,
    "quality.expected_sessions": op_sessions,
    "quality.bad_ticks": op_bad_ticks,
    "quality.adjust_for_splits": op_adjust,
    "quality.regular_session": op_session_filter,
    "data.synthetic_prices": op_synth_prices,
    "data.synthetic_ticks": op_synth_ticks,
    "data.load_csv": op_load_csv,
    "data.fetch": op_fetch,
    "plugins.list": op_plugins,
}


def dispatch(req: dict) -> tuple[dict, int]:
    if not isinstance(req, dict) or "op" not in req:
        return err(None, "bad_request", "request needs an op field"), 2
    op = req["op"]
    if op == "ai.status":
        return ok(op, {"enabled": _ai_enabled(), "engine": "python"}), 0
    if op.startswith("ai."):
        if not _ai_enabled():
            return err(op, "ai_disabled", AI_DISABLED), 1
        return err(op, "value_error", AI_NO_BACKEND), 1
    fn = OPS.get(op)
    if fn is None:
        return err(op, "unsupported_op", f"unknown op {op!r}"), 1
    try:
        result = fn(req.get("args") or {})
        return ok(op, result), 0
    except AssertionError as e:
        return err(op, "assertion_error", str(e)), 1
    except (KeyError, ValueError, TypeError) as e:
        return err(op, "value_error", str(e)), 1
    except Exception as e:  # noqa: BLE001 — CLI boundary
        return err(op, type(e).__name__, str(e)), 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="riaguard", description="riaguard JSON CLI (analysis only; never places orders)")
    p.add_argument("--input", "-i", help="JSON request file; default stdin")
    args = p.parse_args(argv)
    raw = Path(args.input).read_text(encoding="utf-8") if args.input else sys.stdin.read()
    if not raw.strip():
        body, code = err(None, "bad_request", "empty request"), 2
    else:
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as e:
            body, code = err(None, "bad_request", str(e)), 2
        else:
            body, code = dispatch(req)
    json.dump(body, sys.stdout, allow_nan=False)
    sys.stdout.write("\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
