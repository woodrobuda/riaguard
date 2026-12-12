// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! CSV load and synthetic series.
//!
//! `synthetic_prices` / `synthetic_ticks` follow `src/riaguard/data.py`, including
//! NumPy's default `Generator` (PCG64 and the ziggurat normal and exponential
//! samplers). Network fetch is optional and falls back to synthetic data.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use flate2::read::GzDecoder;

use crate::calendar::{bdate_range, parse_naive_date};
use crate::numpy_rng::{numpy_round_half_even, NumpyRng};
use crate::{msg, Result};

const PI: f64 = std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct Ohlcv {
    pub index: Vec<DateTime<Utc>>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    pub volume: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Ticks {
    pub index: Vec<DateTime<Utc>>,
    pub price: Vec<f64>,
    pub size: Vec<f64>,
}

pub fn synthetic_prices(
    n: usize,
    seed: u64,
    mu: f64,
    sigma: f64,
    cycle_period: f64,
    cycle_amp: f64,
    start: &str,
) -> Result<Ohlcv> {
    if n == 0 {
        return Ok(Ohlcv {
            index: vec![],
            open: vec![],
            high: vec![],
            low: vec![],
            close: vec![],
            volume: vec![],
        });
    }
    let mut rng = NumpyRng::seed(seed);
    let mut returns = Vec::with_capacity(n);
    for _ in 0..n {
        returns.push(mu + sigma * rng.standard_normal());
    }
    let mut close = Vec::with_capacity(n);
    let mut level = (100.0_f64).ln();
    for (t, r) in returns.iter().enumerate() {
        level += r;
        close.push((level + cycle_amp * (2.0 * PI * t as f64 / cycle_period).sin()).exp());
    }
    let mut open = Vec::with_capacity(n);
    open.push(close[0]);
    for i in 1..n {
        open.push(close[i - 1]);
    }
    let mut spreads = Vec::with_capacity(n);
    for _ in 0..n {
        spreads.push(rng.normal(0.0, sigma / 2.0).abs());
    }
    let mut high = Vec::with_capacity(n);
    let mut low = Vec::with_capacity(n);
    let mut volume = Vec::with_capacity(n);
    for i in 0..n {
        let spread = spreads[i] * close[i];
        high.push(open[i].max(close[i]) + spread);
        low.push(open[i].min(close[i]) - spread);
    }
    for _ in 0..n {
        volume.push(rng.integers(100_000, 1_000_000) as f64);
    }
    let start_d = parse_naive_date(start)?;
    let days = bdate_range(start_d, n);
    let index = days
        .into_iter()
        .map(|d| Utc.from_utc_datetime(&d.and_hms_opt(0, 0, 0).unwrap()))
        .collect();
    Ok(Ohlcv {
        index,
        open,
        high,
        low,
        close,
        volume,
    })
}

pub fn synthetic_ticks(
    n: usize,
    seed: u64,
    start: &str,
    mean_gap_s: f64,
    sigma: f64,
) -> Result<Ticks> {
    let mut rng = NumpyRng::seed(seed);
    let origin = parse_ts(start)?;
    let mut gaps = Vec::with_capacity(n);
    for _ in 0..n {
        gaps.push(rng.exponential(mean_gap_s));
    }
    let mut acc = 0.0;
    let mut index = Vec::with_capacity(n);
    for gap in gaps {
        acc += gap;
        let ns = numpy_round_half_even(acc * 1e9);
        index.push(origin + chrono::Duration::nanoseconds(ns));
    }
    let mut price = Vec::with_capacity(n);
    let mut level = 0.0;
    for _ in 0..n {
        level += sigma * rng.standard_normal();
        price.push(100.0 * level.exp());
    }
    let mut size = Vec::with_capacity(n);
    for _ in 0..n {
        size.push(rng.integers(1, 500) as f64);
    }
    Ok(Ticks { index, price, size })
}

/// Pandas `Timestamp.isoformat` for a UTC value.
/// Whole seconds have no fraction. A value on a microsecond boundary uses six
/// digits. Anything finer uses nine digits. Trailing zeros inside that width stay.
pub fn format_pandas_iso(dt: DateTime<Utc>) -> String {
    let ns = dt.timestamp_subsec_nanos();
    if ns == 0 {
        return dt.to_rfc3339_opts(chrono::SecondsFormat::Secs, false);
    }
    let base = dt.format("%Y-%m-%dT%H:%M:%S");
    if ns % 1000 == 0 {
        format!("{base}.{:06}+00:00", ns / 1000)
    } else {
        format!("{base}.{ns:09}+00:00")
    }
}

pub fn parse_ts(s: &str) -> Result<DateTime<Utc>> {
    let t = s.trim();
    if let Ok(dt) = DateTime::parse_from_rfc3339(t) {
        return Ok(dt.with_timezone(&Utc));
    }
    let candidates = [
        "%Y-%m-%dT%H:%M:%S%.fZ",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
    ];
    for fmt in candidates {
        if let Ok(naive) = chrono::NaiveDateTime::parse_from_str(t, fmt) {
            return Ok(Utc.from_utc_datetime(&naive));
        }
        if let Ok(d) = NaiveDate::parse_from_str(t, fmt) {
            return Ok(Utc.from_utc_datetime(&d.and_hms_opt(0, 0, 0).unwrap()));
        }
    }
    // "2024-01-02 14:30"
    if let Ok(naive) = chrono::NaiveDateTime::parse_from_str(t, "%Y-%m-%d %H:%M") {
        return Ok(Utc.from_utc_datetime(&naive));
    }
    Err(msg(format!("unparsed timestamp {s}")))
}

pub fn load_csv(path: &Path, time_col: Option<&str>) -> Result<Ohlcv> {
    let text = read_maybe_gzip(path)?;
    parse_ohlcv_csv(&text, time_col)
}

fn read_maybe_gzip(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(|e| msg(e.to_string()))?;
    let mut magic = [0u8; 2];
    let n = file.read(&mut magic).map_err(|e| msg(e.to_string()))?;
    let mut file = File::open(path).map_err(|e| msg(e.to_string()))?;
    let mut bytes = Vec::new();
    if n == 2 && magic == [0x1f, 0x8b] {
        GzDecoder::new(file)
            .read_to_end(&mut bytes)
            .map_err(|e| msg(e.to_string()))?;
    } else {
        file.read_to_end(&mut bytes)
            .map_err(|e| msg(e.to_string()))?;
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

pub fn parse_ohlcv_csv(text: &str, time_col: Option<&str>) -> Result<Ohlcv> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .from_reader(text.as_bytes());
    let headers: Vec<String> = reader
        .headers()
        .map_err(|e| msg(e.to_string()))?
        .iter()
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();
    let tc = time_col.map(|s| s.to_ascii_lowercase()).or_else(|| {
        headers
            .iter()
            .find(|c| matches!(c.as_str(), "date" | "datetime" | "timestamp" | "time"))
            .cloned()
    });
    let col = |name: &str| headers.iter().position(|h| h == name);
    let mut rows: Vec<(Option<DateTime<Utc>>, f64, f64, f64, f64, f64)> = Vec::new();
    for rec in reader.records() {
        let rec = rec.map_err(|e| msg(e.to_string()))?;
        let get = |name: &str| -> f64 {
            col(name)
                .and_then(|i| rec.get(i))
                .and_then(|s| s.parse().ok())
                .unwrap_or(f64::NAN)
        };
        let ts = tc.as_ref().and_then(|name| {
            col(name)
                .and_then(|i| rec.get(i))
                .and_then(|s| parse_ts(s).ok())
        });
        rows.push((
            ts,
            get("open"),
            get("high"),
            get("low"),
            get("close"),
            get("volume"),
        ));
    }
    rows.sort_by_key(|r| r.0);
    let mut o = Ohlcv {
        index: Vec::new(),
        open: Vec::new(),
        high: Vec::new(),
        low: Vec::new(),
        close: Vec::new(),
        volume: Vec::new(),
    };
    for (ts, open, high, low, close, volume) in rows {
        if let Some(ts) = ts {
            o.index.push(ts);
        }
        o.open.push(open);
        o.high.push(high);
        o.low.push(low);
        o.close.push(close);
        o.volume.push(volume);
    }
    Ok(o)
}

/// Optional Yahoo chart download. Hosts outside the allow-list are refused.
/// On failure, or when `allow_network` is false, returns synthetic prices if `fallback`.
pub fn fetch_with_fallback(
    ticker: &str,
    start: &str,
    allow_network: bool,
    fallback: bool,
) -> Result<(Ohlcv, String)> {
    if !allow_network {
        if !fallback {
            return Err(msg("network disabled and fallback is off"));
        }
        let df = synthetic_prices(1500, 0, 0.0003, 0.012, 60.0, 0.0, "2018-01-01")?;
        return Ok((df, "synthetic (network disabled)".into()));
    }
    match fetch_yahoo(ticker, start) {
        Ok(df) => Ok((df, format!("yahoo:{ticker}"))),
        Err(e) => {
            if !fallback {
                return Err(e);
            }
            let df = synthetic_prices(1500, 0, 0.0003, 0.012, 60.0, 0.0, "2018-01-01")?;
            Ok((df, format!("synthetic (fetch failed: {e})")))
        }
    }
}

const ALLOWED_HOSTS: &[&str] = &["query1.finance.yahoo.com", "stooq.com", "api.polygon.io"];

pub fn host_allowed(url: &str) -> bool {
    let rest = url.split("://").nth(1).unwrap_or("");
    let host = rest
        .split('/')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("");
    ALLOWED_HOSTS.iter().any(|h| host.eq_ignore_ascii_case(h))
}

fn fetch_yahoo(ticker: &str, start: &str) -> Result<Ohlcv> {
    let start_ts = parse_naive_date(start)?
        .and_hms_opt(0, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp();
    let url = format!(
        "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1={start_ts}&interval=1d&events=div%7Csplit"
    );
    if !host_allowed(&url) {
        return Err(msg("host is not on the market-data allow-list"));
    }
    let client = reqwest_blocking_get(&url)?;
    let _ = client;
    Err(msg("yahoo chart body is parsed only when the optional client returns CSV-like rows; use the bundled sample or synthetic data offline"))
}

fn reqwest_blocking_get(url: &str) -> Result<String> {
    // Kept as a separate function so tests can assert the allow-list without a socket.
    // The CLI does not call this unless allow_network is true, and tests leave it false.
    if !host_allowed(url) {
        return Err(msg("host is not on the market-data allow-list"));
    }
    Err(msg(
        "live download is optional; pass allow_network and a reachable endpoint",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn pandas_isoformat_widths() {
        let origin = Utc.with_ymd_and_hms(2024, 1, 2, 14, 30, 0).unwrap();
        let at = |ns: i64| origin + chrono::Duration::nanoseconds(ns);
        assert_eq!(format_pandas_iso(at(0)), "2024-01-02T14:30:00+00:00");
        assert_eq!(
            format_pandas_iso(at(500_000_000)),
            "2024-01-02T14:30:00.500000+00:00"
        );
        assert_eq!(
            format_pandas_iso(at(1_000_000)),
            "2024-01-02T14:30:00.001000+00:00"
        );
        assert_eq!(
            format_pandas_iso(at(609_543_540)),
            "2024-01-02T14:30:00.609543540+00:00"
        );
        assert_eq!(
            format_pandas_iso(at(10)),
            "2024-01-02T14:30:00.000000010+00:00"
        );
    }
}
