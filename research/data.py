"""Public-data loaders for the four-strategy study. No fabricated prices.

Analysis, not financial advice.
"""
from __future__ import annotations

import io
import lzma
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parent / "cache"
DAILY_TICKERS = {
    "SPY": "SPY",
    "QQQ": "QQQ",
    "GLD": "GLD",
    "N225": "^N225",
    "USDJPY": "USDJPY=X",
    "EURUSD": "EURUSD=X",
    "GDAXI": "^GDAXI",
    "IXIC": "^IXIC",
    "GSPC": "^GSPC",
}
DUKA_SCALE_HINTS = {
    "USDJPY": 1e3,
    "EURUSD": 1e5,
    "USA500IDXUSD": 1e3,
    "DEUIDXEUR": 1e3,
}


def _ensure_cache() -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE


def fetch_yahoo_daily(start="2010-01-01", end="2026-12-26") -> dict[str, pd.DataFrame]:
    import yfinance as yf

    _ensure_cache()
    out = {}
    for name, ticker in DAILY_TICKERS.items():
        path = CACHE / f"yahoo_{name}.csv.gz"
        if path.exists():
            df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
            df.index = pd.to_datetime(df.index, utc=True)
        else:
            raw = yf.download(ticker, start=start, end=end, interval="1d",
                              auto_adjust=False, actions=True, progress=False)
            if raw is None or raw.empty:
                raise RuntimeError(f"Yahoo returned no daily data for {ticker}")
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            df = raw.rename(columns={"Adj Close": "adj_close", "Close": "close", "Open": "open",
                                     "High": "high", "Low": "low", "Volume": "volume"})
            df.index = pd.to_datetime(df.index, utc=True)
            df.index.name = "date"
            df.reset_index().to_csv(path, index=False)
        out[name] = df.sort_index()
    return out


def fetch_fred(series_id: str) -> pd.Series:
    _ensure_cache()
    path = CACHE / f"fred_{series_id}.csv"
    if not path.exists():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        raw = urllib.request.urlopen(url, timeout=60).read()
        path.write_bytes(raw)
    df = pd.read_csv(path)
    df.columns = ["date", "value"]
    s = pd.to_numeric(df["value"], errors="coerce")
    s.index = pd.to_datetime(df["date"], utc=True)
    return s.dropna().sort_index()


def _duka_url(instrument: str, day: pd.Timestamp, side: str = "BID") -> str:
    return (f"https://datafeed.dukascopy.com/datafeed/{instrument}/"
            f"{day.year}/{day.month - 1:02d}/{day.day:02d}/{side}_candles_min_1.bi5")


def _decode_bi5(raw: bytes, day: pd.Timestamp, scale: float) -> pd.DataFrame:
    data = lzma.decompress(raw)
    n = len(data) // 24
    rows = []
    for i in range(n):
        t, o, c, l, h = struct.unpack(">5i", data[i * 24:i * 24 + 20])
        vol = struct.unpack(">f", data[i * 24 + 20:i * 24 + 24])[0]
        ts = pd.Timestamp(day.year, day.month, day.day, tz="UTC") + pd.Timedelta(seconds=int(t))
        rows.append((ts, o / scale, h / scale, l / scale, c / scale, vol))
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"]).set_index("date")
    return df


def _day_cache_path(instrument: str, day: pd.Timestamp) -> Path:
    d = CACHE / "duka_days" / instrument
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{day.date()}.parquet"


def _download_one(instrument: str, day: pd.Timestamp, scale: float, retries: int = 5) -> pd.DataFrame | None:
    cached = _day_cache_path(instrument, day)
    miss = cached.with_suffix(".missing")
    if cached.exists():
        df = pd.read_parquet(cached)
        if df.index.tz is None:
            df.index = pd.to_datetime(df.index, utc=True)
        return df
    if miss.exists():
        return None
    url = _duka_url(instrument, day)
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 riaguard-research"})
            raw = urllib.request.urlopen(req, timeout=25).read()
            if not raw:
                miss.write_text("empty")
                return None
            df = _decode_bi5(raw, day, scale)
            df.to_parquet(cached)
            return df
        except urllib.error.HTTPError as e:
            if e.code == 404:
                miss.write_text("404")
                return None
            last = e
        except Exception as e:
            last = e
        time.sleep(0.8 * (i + 1))
    raise RuntimeError(f"Dukascopy failed {instrument} {day.date()}: {last}")


def infer_scale(instrument: str, sample: pd.DataFrame, yahoo_close: float | None) -> float:
    hint = DUKA_SCALE_HINTS.get(instrument, 1e3)
    if sample is None or sample.empty or yahoo_close is None or not np.isfinite(yahoo_close):
        return hint
    px = float(sample["close"].median())
    # decoded with hint already if caller passed decoded frame; this helper is for raw ints
    return hint


def download_dukascopy(instrument: str, start: str, end: str, scale: float,
                       weekdays_only: bool = True, workers: int = 3) -> tuple[pd.DataFrame, dict]:
    """Download 1-minute BID candles. Missing days are logged, never filled."""
    _ensure_cache()
    out_path = CACHE / f"duka_{instrument}_{start}_{end}.parquet"
    meta_path = CACHE / f"duka_{instrument}_{start}_{end}.meta.json"
    if out_path.exists():
        df = pd.read_parquet(out_path)
        if df.index.tz is None:
            df.index = pd.to_datetime(df.index, utc=True)
        meta = {"cached": True, "rows": int(len(df))}
        if meta_path.exists():
            import json
            meta.update(json.loads(meta_path.read_text()))
        return df, meta

    days = pd.date_range(start, end, freq="D", tz="UTC")
    if weekdays_only:
        days = days[days.dayofweek < 5]
    frames = []
    missing, failed = [], []

    def job(day):
        try:
            df = _download_one(instrument, day, scale)
            return day, df, None
        except Exception as e:
            return day, None, str(e)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(job, d) for d in days]
        done = 0
        for fut in as_completed(futs):
            day, df, err = fut.result()
            done += 1
            if done % 100 == 0:
                print(f"  {instrument}: {done}/{len(days)} days", flush=True)
            if err:
                failed.append({"date": str(day.date()), "error": err})
            elif df is None or df.empty:
                missing.append(str(day.date()))
            else:
                frames.append(df)

    if not frames:
        raise RuntimeError(f"no Dukascopy data for {instrument}")
    all_df = pd.concat(frames).sort_index()
    all_df = all_df[~all_df.index.duplicated(keep="last")]
    all_df.to_parquet(out_path)
    meta = {
        "instrument": instrument,
        "start": start,
        "end": end,
        "scale": scale,
        "rows": int(len(all_df)),
        "first": str(all_df.index.min()),
        "last": str(all_df.index.max()),
        "missing_days": missing,
        "failed_days": failed,
        "n_missing": len(missing),
        "n_failed": len(failed),
        "source": "Dukascopy datafeed BID_candles_min_1",
        "timezone": "UTC",
    }
    import json
    meta_path.write_text(json.dumps(meta, indent=1))
    return all_df, meta


def _histdata_token_page(pair: str, year: int, month: int | None = None) -> tuple[str, str]:
    if month is None:
        page = ("https://www.histdata.com/download-free-forex-historical-data/"
                f"?/ascii/1-minute-bar-quotes/{pair.lower()}/{year}")
    else:
        page = ("https://www.histdata.com/download-free-forex-historical-data/"
                f"?/ascii/1-minute-bar-quotes/{pair.lower()}/{year}/{month}")
    html = urllib.request.urlopen(
        urllib.request.Request(page, headers={"User-Agent": "Mozilla/5.0"}), timeout=30
    ).read().decode("utf-8", "replace")
    return page, html


def _download_histdata_zip(pair: str, year: int, month: int | None = None) -> bytes | None:
    import re
    page, html = _histdata_token_page(pair, year, month)
    tk = re.search(r'id="tk" value="([^"]+)"', html)
    date = re.search(r'id="date" value="([^"]+)"', html)
    dm = re.search(r'id="datemonth" value="([^"]+)"', html)
    if not tk or not date or not dm:
        return None
    payload = urllib.parse.urlencode({
        "tk": tk.group(1), "date": date.group(1), "datemonth": dm.group(1),
        "platform": "ASCII", "timeframe": "M1", "fxpair": pair.upper(),
    }).encode()
    req = urllib.request.Request(
        "https://www.histdata.com/get.php", data=payload,
        headers={"User-Agent": "Mozilla/5.0", "Referer": page,
                 "Content-Type": "application/x-www-form-urlencoded"},
    )
    raw = urllib.request.urlopen(req, timeout=120).read()
    return raw if raw[:2] == b"PK" else None


def _parse_histdata_csv(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        stamp, o, h, l, c, v = line.split(";")
        rows.append((stamp, float(o), float(h), float(l), float(c), float(v)))
    df = pd.DataFrame(rows, columns=["stamp", "open", "high", "low", "close", "volume"])
    # HistData ASCII stamps are Eastern Standard Time with NO daylight-saving shift.
    naive = pd.to_datetime(df["stamp"], format="%Y%m%d %H%M%S")
    idx = naive.dt.tz_localize("Etc/GMT+5").dt.tz_convert("UTC")
    out = df.drop(columns=["stamp"])
    out.index = pd.DatetimeIndex(idx, name="date")
    return out.sort_index()


def fetch_histdata_m1(pair: str, start_year: int = 2010, end_year: int = 2026) -> tuple[pd.DataFrame, dict]:
    """Download HistData Generic ASCII M1 bid bars and cache them. No gap filling."""
    import io
    import json
    import zipfile

    _ensure_cache()
    out_path = CACHE / f"histdata_{pair.upper()}_M1.parquet"
    meta_path = CACHE / f"histdata_{pair.upper()}_M1.meta.json"
    if out_path.exists():
        df = pd.read_parquet(out_path)
        if df.index.tz is None:
            df.index = pd.to_datetime(df.index, utc=True)
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"cached": True}
        return df, meta

    frames = []
    files = []
    missing = []
    for year in range(start_year, end_year + 1):
        raw = _download_histdata_zip(pair, year, None)
        months = [None]
        if raw is None and year == end_year:
            months = list(range(1, 13))
        for month in months:
            blob = raw if month is None else _download_histdata_zip(pair, year, month)
            label = f"{year}" if month is None else f"{year}-{month:02d}"
            if blob is None:
                missing.append(label)
                print(f"  HistData {pair} {label}: missing", flush=True)
                continue
            z = zipfile.ZipFile(io.BytesIO(blob))
            csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            part = _parse_histdata_csv(z.read(csv_name).decode("utf-8", "replace"))
            frames.append(part)
            files.append({"label": label, "rows": int(len(part)),
                          "first": str(part.index.min()), "last": str(part.index.max())})
            print(f"  HistData {pair} {label}: {len(part)} bars", flush=True)
            time.sleep(0.4)
        raw = None
    if not frames:
        raise RuntimeError(f"no HistData M1 for {pair}")
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.to_parquet(out_path)
    meta = {
        "source": "HistData.com Generic ASCII M1 bid bars",
        "pair": pair.upper(),
        "timezone_raw": "EST (UTC-5) without daylight-saving adjustment",
        "timezone_stored": "UTC",
        "rows": int(len(df)),
        "first": str(df.index.min()),
        "last": str(df.index.max()),
        "files": files,
        "missing": missing,
    }
    meta_path.write_text(json.dumps(meta, indent=1))
    return df, meta


def to_5min(df_1m: pd.DataFrame) -> pd.DataFrame:
    ohlc = df_1m.resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return ohlc.dropna(subset=["open", "high", "low", "close"])


def daily_from_yahoo(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    cols = {c.lower(): c for c in out.columns}
    rename = {}
    for want in ("open", "high", "low", "close", "adj_close", "volume"):
        if want in out.columns:
            continue
        for c in out.columns:
            if str(c).lower().replace(" ", "_") == want:
                rename[c] = want
    out = out.rename(columns=rename)
    if "adj_close" not in out.columns:
        out["adj_close"] = out["close"]
    return out
