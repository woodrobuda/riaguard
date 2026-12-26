#!/usr/bin/env python3
"""Reproduce the four-strategy / Calmar study.

    python research/run_four_strategy_calmar.py

Analysis, not financial advice. Hypothetical simulations only; never places orders.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from riaguard import engine as E  # noqa: E402
from riaguard import metrics as M  # noqa: E402
from riaguard import quality as Q  # noqa: E402
from riaguard.costs import CostModel  # noqa: E402
from research.blend import align_to, blend  # noqa: E402
from research.calmar_audit import (  # noqa: E402
    CORE_COSTS, neighborhood, pbo_on_selection, static_pick, walk_forward_core,
)
from research.costs import (  # noqa: E402
    COST_MULTIPLIERS, DAX_ORB, ETF, EURUSD, NIKKEI, SPX_ORB, USDJPY,
)
from research.data import (  # noqa: E402
    fetch_fred, fetch_histdata_m1, fetch_yahoo_daily,
)
from research.metrics_ext import corr, slice_returns, summarize  # noqa: E402
from research.regimes import label_regimes  # noqa: E402
from research.strategies import (  # noqa: E402
    SleeveResult, chatgpt_orb, claude_fx, gemini_blend, grok_nasdaq, spy_buy_hold,
)

OUT = ROOT / "docs" / "research"
SEL_START, SEL_END = "2010-01-04", "2018-12-31"
HO_START, HO_END = "2019-01-01", "2026-12-24"
DISCLAIMER = "Analysis, not financial advice."


def _yahoo_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).lower().replace(" ", "_") for c in out.columns]
    if "adj_close" not in out.columns:
        out["adj_close"] = out["close"]
    out.index = pd.to_datetime(out.index, utc=True)
    return out.sort_index()


def _scale_costs(mult: float):
    return {
        "etf": ETF.scaled(mult),
        "nikkei": NIKKEI.scaled(mult),
        "spx": SPX_ORB.scaled(mult),
        "dax": DAX_ORB.scaled(mult),
        "usdjpy": USDJPY.scaled(mult),
        "eurusd": EURUSD.scaled(mult),
        "core": CostModel(1.0 * mult, 1.0 * mult, 2.0 * mult, borrow_bps_per_year=50.0 * mult),
    }


def _window_metrics(sleeve: SleeveResult, start, end, spy, core) -> dict:
    r = slice_returns(sleeve.returns, start, end)
    p = slice_returns(sleeve.position, start, end)
    c = slice_returns(sleeve.costs, start, end)
    trades = []
    for t in sleeve.trades:
        key = str(t.get("exit") or t.get("entry") or "")[:10]
        if start <= key <= end:
            trades.append(t)
    st = summarize(r, p, trades, c)
    st["corr_core"] = corr(r, slice_returns(core, start, end))
    st["corr_spy"] = corr(r, slice_returns(spy, start, end))
    st["n_days"] = int(len(r))
    st["start"] = str(r.index.min().date()) if len(r) else None
    st["end"] = str(r.index.max().date()) if len(r) else None
    return st


def _regime_table(sleeve: SleeveResult, spy_bh: pd.Series, regimes: pd.DataFrame, start, end) -> dict:
    r = slice_returns(sleeve.returns, start, end)
    b = slice_returns(spy_bh, start, end)
    out = {}
    for col in ["bull_low_vol", "bear_drawdown", "high_rate_inflation", "sideways_choppy", "other"]:
        mask = regimes[col].reindex(r.index).fillna(False)
        rr, bb = r[mask], b[mask]
        if len(rr) < 5:
            out[col] = {"n_days": int(len(rr))}
            continue
        out[col] = {
            "n_days": int(len(rr)),
            "sleeve_CAGR": M.cagr(rr),
            "spy_CAGR": M.cagr(bb),
            "sleeve_Sharpe": M.sharpe(rr),
            "spy_Sharpe": M.sharpe(bb),
            "sleeve_Calmar": M.calmar(rr),
            "spy_Calmar": M.calmar(bb),
            "sleeve_maxDD": M.max_drawdown(rr),
            "spy_maxDD": M.max_drawdown(bb),
            "excess_CAGR": M.cagr(rr) - M.cagr(bb),
        }
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def main():
    print(DISCLAIMER, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    print("Fetching Yahoo daily and FRED...", flush=True)
    yahoo = {k: _yahoo_frame(v) for k, v in fetch_yahoo_daily().items()}
    cpi = fetch_fred("CPIAUCSL")
    fed = fetch_fred("DFEDTARU")
    spy = yahoo["SPY"]
    spy_close = spy["adj_close"].astype(float)

    print("Downloading HistData M1 bid bars (cached after first run)...", flush=True)
    print("Dukascopy was probed and then rate-limited (HTTP 503 / SSL EOF); see the report.", flush=True)
    duka_meta = {}
    usdjpy_1m, duka_meta["USDJPY"] = fetch_histdata_m1("USDJPY")
    eurusd_1m, duka_meta["EURUSD"] = fetch_histdata_m1("EURUSD")
    spx_1m, duka_meta["SPXUSD"] = fetch_histdata_m1("SPXUSD")
    dax_1m, duka_meta["GRXEUR"] = fetch_histdata_m1("GRXEUR")

    # scale sanity vs Yahoo daily closes; abort rather than invent a scale
    def _check_scale(name, intra, daily_close, tol=0.05):
        if intra.empty or daily_close.empty:
            return {"ok": False, "reason": "empty"}
        last_day = intra.index.max().tz_convert("UTC").normalize()
        day = intra.loc[last_day: last_day + pd.Timedelta(days=1) - pd.Timedelta(minutes=1)]
        if day.empty:
            return {"ok": False, "reason": "no last day"}
        px = float(day["close"].iloc[-1])
        ref = float(daily_close.reindex([last_day], method="nearest").iloc[0]) if last_day in daily_close.index or True else float("nan")
        # nearest daily
        dc = daily_close.copy()
        dc.index = pd.to_datetime(dc.index, utc=True)
        if last_day in dc.index:
            ref = float(dc.loc[last_day])
        else:
            ref = float(dc.iloc[(dc.index.get_indexer([last_day], method="nearest")[0])])
        rel = abs(px / ref - 1.0) if ref else float("inf")
        return {"ok": rel < tol, "intraday_close": px, "daily_ref": ref, "rel_err": rel}

    scale_checks = {
        "USDJPY": _check_scale("USDJPY", usdjpy_1m, yahoo["USDJPY"]["close"]),
        "EURUSD": _check_scale("EURUSD", eurusd_1m, yahoo["EURUSD"]["close"]),
        "SPXUSD": _check_scale("SPXUSD", spx_1m, yahoo["GSPC"]["close"], tol=0.08),
        "GRXEUR": _check_scale("GRXEUR", dax_1m, yahoo["GDAXI"]["close"], tol=0.08),
    }
    print("scale checks", json.dumps(_jsonable(scale_checks)), flush=True)

    spy_index = spy.index
    regimes = label_regimes(spy_close, cpi, fed)

    results = {"disclaimer": DISCLAIMER, "scale_checks": scale_checks, "dukascopy": duka_meta,
               "windows": {"selection": [SEL_START, SEL_END], "holdout": [HO_START, HO_END]},
               "cost_sweeps": {}}

    # Part 2 uses 1x core costs; run once
    print("Part 2 walk-forward Sharpe vs Calmar...", flush=True)
    wf = {}
    for select in ("sharpe", "calmar"):
        for gap in (0, 21):
            res, nets = walk_forward_core(spy_close, select=select, gap=gap)
            wf[f"{select}_gap{gap}"] = (res, nets)
    static = {}
    for metric in ("sharpe", "calmar"):
        sig, res, ranking = static_pick(spy_close, SEL_END, metric)
        static[metric] = {"winner": sig.label, "ranking": ranking, "result": res}

    part2 = {"walk_forward": {}, "static": {}, "neighborhood": {}, "pbo": {}, "dsr": {}}
    for key, (res, nets) in wf.items():
        part2["walk_forward"][key] = {
            "selection": summarize(slice_returns(res.returns, SEL_START, SEL_END),
                                   slice_returns(res.position, SEL_START, SEL_END),
                                   costs=slice_returns(res.costs, SEL_START, SEL_END)),
            "holdout": summarize(slice_returns(res.returns, HO_START, HO_END),
                                 slice_returns(res.position, HO_START, HO_END),
                                 costs=slice_returns(res.costs, HO_START, HO_END)),
            "folds_holdout": [f for f in res.meta.get("folds", []) if f["test_start"] >= HO_START],
            "n_folds": len(res.meta.get("folds", [])),
        }
        part2["pbo"][key] = pbo_on_selection(nets, SEL_START, SEL_END)
        ho = slice_returns(res.returns, HO_START, HO_END)
        trial_sr = [M.sharpe(slice_returns(v, HO_START, HO_END), 1) for v in nets.values()]
        part2["dsr"][key] = M.deflated_sharpe_ratio(ho, n_trials=len(nets), trial_sharpes=trial_sr)

    for metric, payload in static.items():
        res = payload["result"]
        part2["static"][metric] = {
            "winner": payload["winner"],
            "ranking_selection": payload["ranking"],
            "selection": summarize(slice_returns(res.returns, SEL_START, SEL_END),
                                   slice_returns(res.position, SEL_START, SEL_END),
                                   costs=slice_returns(res.costs, SEL_START, SEL_END)),
            "holdout": summarize(slice_returns(res.returns, HO_START, HO_END),
                                 slice_returns(res.position, HO_START, HO_END),
                                 costs=slice_returns(res.costs, HO_START, HO_END)),
        }
    part2["neighborhood"] = neighborhood(spy_close, static["calmar"]["winner"], HO_START, HO_END)

    # verdict locked in preregistration
    cal_ho = part2["walk_forward"]["calmar_gap0"]["holdout"]
    sh_ho = part2["walk_forward"]["sharpe_gap0"]["holdout"]
    meaningful = (
        cal_ho["Calmar"] > sh_ho["Calmar"]
        and cal_ho["maxDD"] > sh_ho["maxDD"]  # less negative is better
        and (cal_ho["Sharpe"] + 0.05) >= sh_ho["Sharpe"]
    )
    part2["verdict"] = {
        "meaningful_held_out_improvement": bool(meaningful),
        "rule": "holdout Calmar up AND maxDD improved AND Sharpe not worse by more than 0.05",
        "calmar_selector_holdout": {k: cal_ho[k] for k in ("CAGR", "Sharpe", "Calmar", "maxDD")},
        "sharpe_selector_holdout": {k: sh_ho[k] for k in ("CAGR", "Sharpe", "Calmar", "maxDD")},
    }
    results["part2"] = part2

    # Part 1 cost sweep
    core_res_1x, _ = wf["sharpe_gap0"]
    for mult in COST_MULTIPLIERS:
        print(f"Part 1 cost multiplier {mult}x ...", flush=True)
        cst = _scale_costs(mult)
        core_run, _ = E.walk_forward(spy_close, [s for g in __import__("riaguard.signals", fromlist=["DSP_GRIDS"]).DSP_GRIDS.values() for s in g],
                                     train=756, test=126, mode="long_flat", costs=cst["core"],
                                     name="core")
        core = SleeveResult("core", core_run.returns, core_run.gross, core_run.costs, core_run.position,
                            [], {"folds": core_run.meta.get("folds", [])})
        grok = grok_nasdaq(yahoo["QQQ"], cst["etf"])
        gem = gemini_blend(spy, yahoo["N225"], yahoo["GLD"], yahoo["USDJPY"]["close"],
                           cst["etf"], cst["nikkei"], cst["etf"])
        claude = claude_fx(usdjpy_1m, eurusd_1m, cst["usdjpy"], cst["eurusd"])
        orb = chatgpt_orb(spx_1m, dax_1m, yahoo["EURUSD"]["close"], cst["spx"], cst["dax"])
        bh = spy_buy_hold(spy, cst["etf"])

        sleeves = {
            "core": align_to(spy_index, core),
            "grok": align_to(spy_index, grok),
            "gemini": align_to(spy_index, gem),
            "chatgpt": align_to(spy_index, orb),
            "claude": align_to(spy_index, claude),
            "spy_bh": align_to(spy_index, bh),
        }
        blends = {
            "core_plus_grok": blend("core_plus_grok", [(0.5, sleeves["core"]), (0.5, sleeves["grok"])], spy_index, cst["etf"]),
            "core_plus_gemini": blend("core_plus_gemini", [(0.5, sleeves["core"]), (0.5, sleeves["gemini"])], spy_index, cst["etf"]),
            "core_plus_chatgpt": blend("core_plus_chatgpt", [(0.5, sleeves["core"]), (0.5, sleeves["chatgpt"])], spy_index, cst["etf"]),
            "core_plus_claude": blend("core_plus_claude", [(0.5, sleeves["core"]), (0.5, sleeves["claude"])], spy_index, cst["etf"]),
            "four_equal": blend("four_equal", [(0.25, sleeves[k]) for k in ("grok", "gemini", "chatgpt", "claude")], spy_index, cst["etf"]),
            "five_equal": blend("five_equal", [(0.2, sleeves[k]) for k in ("core", "grok", "gemini", "chatgpt", "claude")], spy_index, cst["etf"]),
        }
        pack = {}
        spy_r = sleeves["spy_bh"].returns
        core_r = sleeves["core"].returns
        for name, sl in {**sleeves, **blends}.items():
            pack[name] = {
                "selection": _window_metrics(sl, SEL_START, SEL_END, spy_r, core_r),
                "holdout": _window_metrics(sl, HO_START, HO_END, spy_r, core_r),
                "regimes_selection": _regime_table(sl, spy_r, regimes, SEL_START, SEL_END),
                "regimes_holdout": _regime_table(sl, spy_r, regimes, HO_START, HO_END),
                "n_trades_all": len(sl.trades),
            }
        results["cost_sweeps"][str(mult)] = pack

    out_json = OUT / "2026-12-25-four-strategy-calmar-results.json"
    out_json.write_text(json.dumps(_jsonable(results), indent=1))
    print(f"wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
