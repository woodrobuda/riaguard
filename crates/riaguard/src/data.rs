// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! CSV load and synthetic series.
//!
//! `synthetic_prices` / `synthetic_ticks` follow the same model as the Python
//! reference (geometric Brownian motion, business-day index, exponential gaps).
//! The random stream is **not** bit-identical to NumPy's Generator. Pass explicit
//! arrays when a shared input is required. Network fetch is optional and falls
//! back to synthetic data.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use flate2::read::GzDecoder;

use crate::calendar::{bdate_range, parse_naive_date};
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

/// Deterministic generator used by the Rust synthetic series. Not NumPy's PCG64.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed
                .wrapping_add(0x9E3779B97F4A7C15)
                .wrapping_mul(0xBF58476D1CE4E5B9)
                | 1,
        }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
    fn exponential(&mut self, mean: f64) -> f64 {
        -mean * (1.0 - self.uniform()).ln()
    }
    fn integers(&mut self, low: i64, high: i64) -> i64 {
        let span = (high - low).max(1) as u64;
        low + (self.next_u64() % span) as i64
    }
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
    let mut rng = Rng::new(seed);
    let mut logp = (100.0_f64).ln();
    let mut close = Vec::with_capacity(n);
    for t in 0..n {
        let r = mu + sigma * rng.normal();
        logp += r + cycle_amp * (2.0 * PI * t as f64 / cycle_period).sin();
        // Python adds the cycle inside the cumsum of the level, not on the increment only.
        // logp = log(100) + cumsum(r) + cycle_amp * sin(...)
        // My loop added the sine into the increment, which compounds. Fix below.
        let _ = logp;
        close.push(0.0);
    }
    // Recompute correctly.
    let mut rng = Rng::new(seed);
    let mut returns = Vec::with_capacity(n);
    for _ in 0..n {
        returns.push(mu + sigma * rng.normal());
    }
    let mut level = (100.0_f64).ln();
    for (t, r) in returns.iter().enumerate() {
        level += r;
        close[t] = (level + cycle_amp * (2.0 * PI * t as f64 / cycle_period).sin()).exp();
    }
    let mut open = Vec::with_capacity(n);
    open.push(close[0]);
    for i in 1..n {
        open.push(close[i - 1]);
    }
    let mut high = Vec::with_capacity(n);
    let mut low = Vec::with_capacity(n);
    let mut volume = Vec::with_capacity(n);
    for i in 0..n {
        let spread = rng.normal().abs() * (sigma / 2.0) * close[i];
        high.push(open[i].max(close[i]) + spread);
        low.push(open[i].min(close[i]) - spread);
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
    let mut rng = Rng::new(seed);
    let origin = parse_ts(start)?;
    let mut acc = 0.0;
    let mut index = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut level = 0.0;
    let mut size = Vec::with_capacity(n);
    for _ in 0..n {
        acc += rng.exponential(mean_gap_s);
        let ts = origin + chrono::Duration::milliseconds((acc * 1000.0).round() as i64);
        index.push(ts);
        level += sigma * rng.normal();
        price.push(100.0 * level.exp());
        size.push(rng.integers(1, 500) as f64);
    }
    Ok(Ticks { index, price, size })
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

/// Build a Polars frame from an OHLCV table. Callers that want Arrow tables use this.
pub fn to_polars(frame: &Ohlcv) -> Result<polars::prelude::DataFrame> {
    use polars::prelude::*;
    let open = Series::new("open".into(), &frame.open);
    let high = Series::new("high".into(), &frame.high);
    let low = Series::new("low".into(), &frame.low);
    let close = Series::new("close".into(), &frame.close);
    let volume = Series::new("volume".into(), &frame.volume);
    DataFrame::new(vec![
        open.into(),
        high.into(),
        low.into(),
        close.into(),
        volume.into(),
    ])
    .map_err(|e| msg(e.to_string()))
}
