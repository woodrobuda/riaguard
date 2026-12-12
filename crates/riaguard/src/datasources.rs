// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Market-data sources. Live HTTP is optional, host-allow-listed, and not used by tests.
//! Keys come from the environment and are never written into URLs or logs by this module.

use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::{TimeZone, Utc};

use crate::data::{host_allowed, parse_ohlcv_csv, parse_ts, Ohlcv};
use crate::{msg, Result};

pub const BAR_COLUMNS: &[&str] = &["open", "high", "low", "close", "volume"];

pub fn sample_dir() -> PathBuf {
    if let Ok(p) = std::env::var("RIAGUARD_SAMPLE_DIR") {
        return PathBuf::from(p);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../src/riaguard/sample_data")
}

pub struct PolygonRequest {
    pub url: String,
    pub authorization: String,
}

pub struct PolygonClient<F, S, C> {
    pub api_key: String,
    pub min_interval: f64,
    pub max_retries: usize,
    pub sleep: S,
    pub clock: C,
    pub open: F,
    pub last_call: f64,
}

impl<F, S, C> PolygonClient<F, S, C>
where
    F: FnMut(&PolygonRequest) -> std::result::Result<String, (u16, String)>,
    S: FnMut(f64),
    C: FnMut() -> f64,
{
    pub fn get(&mut self, url: &str) -> Result<serde_json::Value> {
        if !host_allowed(url) && !url.starts_with("https://api.polygon.io/") {
            return Err(msg("polygon URL is not allow-listed"));
        }
        if url.contains(&self.api_key) {
            return Err(msg("refusing to put the API key in the URL"));
        }
        let mut attempt = 0;
        loop {
            let now = (self.clock)();
            let wait = self.last_call + self.min_interval - now;
            if wait > 0.0 {
                (self.sleep)(wait);
            }
            self.last_call = (self.clock)();
            let req = PolygonRequest {
                url: url.to_string(),
                authorization: format!("Bearer {}", self.api_key),
            };
            match (self.open)(&req) {
                Ok(body) => return serde_json::from_str(&body).map_err(|e| msg(e.to_string())),
                Err((429, _)) if attempt < self.max_retries => {
                    let pause = self.min_interval.max(1.0) * (attempt as f64 + 1.0);
                    (self.sleep)(pause);
                    attempt += 1;
                }
                Err((code, body)) => return Err(msg(format!("polygon HTTP {code}: {body}"))),
            }
        }
    }
}

pub fn polygon_bars_from_pages(pages: &[serde_json::Value]) -> Result<Ohlcv> {
    let mut rows = Vec::new();
    for page in pages {
        if let Some(arr) = page.get("results").and_then(|v| v.as_array()) {
            for row in arr {
                rows.push(row.clone());
            }
        }
    }
    if rows.is_empty() {
        return Err(msg("polygon returned no data"));
    }
    let mut index = Vec::new();
    let mut open = Vec::new();
    let mut high = Vec::new();
    let mut low = Vec::new();
    let mut close = Vec::new();
    let mut volume = Vec::new();
    for row in rows {
        let t = row.get("t").and_then(|v| v.as_i64()).unwrap_or(0);
        let ts = Utc
            .timestamp_millis_opt(t)
            .single()
            .ok_or_else(|| msg("bad polygon timestamp"))?;
        index.push(ts);
        open.push(row.get("o").and_then(|v| v.as_f64()).unwrap_or(f64::NAN));
        high.push(row.get("h").and_then(|v| v.as_f64()).unwrap_or(f64::NAN));
        low.push(row.get("l").and_then(|v| v.as_f64()).unwrap_or(f64::NAN));
        close.push(row.get("c").and_then(|v| v.as_f64()).unwrap_or(f64::NAN));
        volume.push(row.get("v").and_then(|v| v.as_f64()).unwrap_or(f64::NAN));
    }
    Ok(Ohlcv {
        index,
        open,
        high,
        low,
        close,
        volume,
    })
}

pub fn stooq_symbol(symbol: &str) -> String {
    let s = symbol.to_ascii_lowercase();
    if s.contains('.') {
        s
    } else {
        format!("{s}.us")
    }
}

pub fn stooq_url(symbol: &str) -> String {
    format!("https://stooq.com/q/d/l/?s={}&i=d", stooq_symbol(symbol))
}

pub fn parse_stooq_csv(text: &str) -> Result<Ohlcv> {
    if !text.to_ascii_lowercase().starts_with("date") {
        return Err(msg("stooq did not return CSV (blocked or unknown symbol)"));
    }
    parse_ohlcv_csv(text, None)
}

pub fn require_polygon_key() -> Result<String> {
    match std::env::var("POLYGON_API_KEY") {
        Ok(k) if !k.is_empty() => Ok(k),
        _ => Err(msg("set POLYGON_API_KEY to use PolygonSource")),
    }
}

pub fn local_csv(root: &Path, symbol: &str) -> Result<PathBuf> {
    for ext in [".parquet", ".csv.gz", ".csv"] {
        let p = root.join(format!("{symbol}{ext}"));
        if p.exists() {
            return Ok(p);
        }
    }
    Err(msg(format!("no file for {symbol} in {}", root.display())))
}

/// Minimum spacing for the free-tier default of 5 calls per minute.
pub fn polygon_min_interval(calls_per_minute: f64) -> Duration {
    if calls_per_minute <= 0.0 {
        Duration::from_secs(0)
    } else {
        Duration::from_secs_f64(60.0 / calls_per_minute)
    }
}

pub fn _parse_ts_reexport(s: &str) -> Result<chrono::DateTime<Utc>> {
    parse_ts(s)
}

/// Follow `next_url` the way `PolygonSource.get_bars` does. The key stays in the header.
pub fn follow_polygon_pages<F, S, C>(
    client: &mut PolygonClient<F, S, C>,
    mut url: String,
) -> Result<Vec<serde_json::Value>>
where
    F: FnMut(&PolygonRequest) -> std::result::Result<String, (u16, String)>,
    S: FnMut(f64),
    C: FnMut() -> f64,
{
    let mut pages = Vec::new();
    while !url.is_empty() {
        let page = client.get(&url)?;
        let next = page
            .get("next_url")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        pages.push(page);
        url = next;
    }
    Ok(pages)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polygon_throttle_pagination_and_429_keep_key_out_of_the_url() {
        let clock = std::rc::Rc::new(std::cell::Cell::new(0.0));
        let sleeps = std::rc::Rc::new(std::cell::RefCell::new(Vec::<f64>::new()));
        let calls = std::rc::Rc::new(std::cell::RefCell::new(Vec::<String>::new()));
        let clock_s = clock.clone();
        let sleeps_s = sleeps.clone();
        let calls_o = calls.clone();
        let pages = [
            r#"{"results":[{"t":1704153600000,"o":1.0,"h":2.0,"l":0.5,"c":1.5,"v":10.0}],"next_url":"https://api.polygon.io/next"}"#,
            r#"{"results":[{"t":1704240000000,"o":1.5,"h":2.0,"l":1.0,"c":1.8,"v":12.0}]}"#,
        ];
        let mut client = PolygonClient {
            api_key: "test-key".into(),
            min_interval: 12.0,
            max_retries: 3,
            last_call: -1.0e9,
            sleep: move |s: f64| {
                sleeps_s.borrow_mut().push(s);
                clock_s.set(clock_s.get() + s);
            },
            clock: move || clock.get(),
            open: move |req: &PolygonRequest| {
                calls_o.borrow_mut().push(req.url.clone());
                let n = calls_o.borrow().len();
                if n == 2 {
                    return Err((429, "rate".into()));
                }
                let body = if n == 1 { pages[0] } else { pages[1] };
                assert!(!req.url.contains("test-key"));
                assert!(req.authorization.starts_with("Bearer "));
                Ok(body.to_string())
            },
        };
        let pages = follow_polygon_pages(
            &mut client,
            "https://api.polygon.io/v2/aggs/ticker/SYN/range/1/day/2024-01-02/2024-01-03".into(),
        )
        .unwrap();
        let frame = polygon_bars_from_pages(&pages).unwrap();
        assert_eq!(frame.close.len(), 2);
        assert_eq!(calls.borrow().len(), 3);
        assert!(calls
            .borrow()
            .iter()
            .skip(1)
            .all(|u| u == "https://api.polygon.io/next"));
        assert!(sleeps.borrow().iter().all(|s| *s >= 12.0 - 1e-9));
        assert!(calls.borrow().iter().all(|u| !u.contains("test-key")));
    }
}
