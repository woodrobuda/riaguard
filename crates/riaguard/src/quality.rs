// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Data-quality checks. `check_bars` reports; it does not silently edit data.

use chrono::{DateTime, Datelike, Duration, NaiveDate, Timelike, Utc, Weekday};

use crate::calendar::{expected_sessions, parse_naive_date};
use crate::num::{nsign, rolling_median, shift};

#[derive(Clone, Debug)]
pub struct BarReport {
    pub rows: usize,
    pub duplicate_timestamps: usize,
    pub non_monotonic: bool,
    pub nan_rows: usize,
    pub non_positive_price: usize,
    pub ohlc_inconsistent: usize,
    pub negative_volume: usize,
    pub suspect_bad_ticks: Vec<String>,
    pub missing_sessions: Vec<String>,
    pub unexpected_sessions: Vec<String>,
    pub split_events: Vec<(String, f64)>,
    pub dividend_events: Option<usize>,
    pub ok: bool,
}

pub fn bad_ticks(close: &[f64], z: f64, window: usize) -> Vec<bool> {
    let mut r = vec![f64::NAN; close.len()];
    for i in 1..close.len() {
        if close[i] > 0.0 && close[i - 1] > 0.0 {
            r[i] = close[i].ln() - close[i - 1].ln();
        }
    }
    let med = shift(&rolling_median(&r, window, 10), 1);
    let abs_dev: Vec<f64> = r
        .iter()
        .zip(&med)
        .map(|(ri, mi)| {
            if ri.is_nan() || mi.is_nan() {
                f64::NAN
            } else {
                (ri - mi).abs()
            }
        })
        .collect();
    let mad = shift(&rolling_median(&abs_dev, window, 10), 1);
    let r_next = shift(&r, -1);
    let mut flags = vec![false; close.len()];
    for i in 0..close.len() {
        let scale = mad[i] * 1.4826;
        if scale == 0.0 || mad[i].is_nan() || r[i].is_nan() || med[i].is_nan() {
            continue;
        }
        let score = (r[i] - med[i]) / scale;
        let revert = !r_next[i].is_nan()
            && nsign(r[i]) != nsign(r_next[i])
            && r_next[i].abs() > 0.8 * r[i].abs();
        flags[i] = score.abs() > z && revert;
    }
    flags
}

pub struct Bars<'a> {
    pub index: &'a [DateTime<Utc>],
    pub open: &'a [f64],
    pub high: &'a [f64],
    pub low: &'a [f64],
    pub close: &'a [f64],
    pub volume: &'a [f64],
    pub splits: Option<&'a [f64]>,
    pub dividends: Option<&'a [f64]>,
}

pub fn check_bars(bars: Bars<'_>, daily: bool) -> BarReport {
    let n = bars.close.len();
    let dup;
    let mut non_mono = false;
    let mut seen_last: Option<DateTime<Utc>> = None;
    let mut counts = std::collections::HashMap::<DateTime<Utc>, usize>::new();
    for ts in bars.index.iter().take(n) {
        *counts.entry(*ts).or_insert(0) += 1;
        if let Some(prev) = seen_last {
            if *ts < prev {
                non_mono = true;
            }
        }
        seen_last = Some(*ts);
    }
    dup = counts.values().map(|c| c.saturating_sub(1)).sum();
    let mut nan_rows = 0;
    let mut non_pos = 0;
    let mut inconsistent = 0;
    for i in 0..n {
        let o = bars.open[i];
        let h = bars.high[i];
        let l = bars.low[i];
        let c = bars.close[i];
        if o.is_nan() || h.is_nan() || l.is_nan() || c.is_nan() {
            nan_rows += 1;
        }
        if o <= 0.0 || h <= 0.0 || l <= 0.0 || c <= 0.0 {
            non_pos += 1;
        }
        let mx = o.max(c).max(l);
        let mn = o.min(c).min(h);
        if h < mx - 1e-9 || l > mn + 1e-9 {
            inconsistent += 1;
        }
    }
    let negative_volume = bars.volume.iter().take(n).filter(|v| **v < 0.0).count();
    let flags = bad_ticks(bars.close, 12.0, 50);
    let suspect = flags
        .iter()
        .enumerate()
        .filter_map(|(i, f)| {
            if *f {
                bars.index
                    .get(i)
                    .map(|t| t.date_naive().format("%Y-%m-%d").to_string())
            } else {
                None
            }
        })
        .collect();
    let mut missing = Vec::new();
    let mut unexpected = Vec::new();
    if daily && n > 0 {
        let local: Vec<_> = bars.index.iter().take(n).map(|t| t.date_naive()).collect();
        let start = *local.iter().min().unwrap();
        let end = *local.iter().max().unwrap();
        let exp = expected_sessions(start, end);
        let have: std::collections::BTreeSet<_> = local.iter().copied().collect();
        let want: std::collections::BTreeSet<_> = exp.iter().copied().collect();
        missing = want
            .difference(&have)
            .map(|d| d.format("%Y-%m-%d").to_string())
            .collect();
        unexpected = have
            .difference(&want)
            .map(|d| d.format("%Y-%m-%d").to_string())
            .collect();
    }
    let mut split_events = Vec::new();
    if let Some(splits) = bars.splits {
        for (i, v) in splits.iter().enumerate() {
            if *v != 0.0 && *v != 1.0 {
                if let Some(ts) = bars.index.get(i) {
                    split_events.push((ts.date_naive().format("%Y-%m-%d").to_string(), *v));
                }
            }
        }
    }
    let dividend_events = bars
        .dividends
        .map(|d| d.iter().filter(|v| **v > 0.0).count());
    let ok = dup == 0 && !non_mono && nan_rows == 0 && non_pos == 0 && inconsistent == 0;
    let _ = parse_naive_date;
    BarReport {
        rows: n,
        duplicate_timestamps: dup,
        non_monotonic: non_mono,
        nan_rows,
        non_positive_price: non_pos,
        ohlc_inconsistent: inconsistent,
        negative_volume,
        suspect_bad_ticks: suspect,
        missing_sessions: missing,
        unexpected_sessions: unexpected,
        split_events,
        dividend_events,
        ok,
    }
}

pub fn adjust_for_splits(
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    splits: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = close.len();
    let s: Vec<f64> = (0..n)
        .map(|i| {
            let v = splits.get(i).copied().unwrap_or(1.0);
            if v == 0.0 || v.is_nan() {
                1.0
            } else {
                v
            }
        })
        .collect();
    let mut rev = vec![1.0; n];
    let mut acc = 1.0;
    for i in (0..n).rev() {
        acc *= s[i];
        rev[i] = acc;
    }
    let mut factor = vec![1.0; n];
    for i in 0..n.saturating_sub(1) {
        factor[i] = rev[i + 1];
    }
    let adj = |xs: &[f64]| {
        xs.iter()
            .zip(&factor)
            .map(|(v, f)| v / f)
            .collect::<Vec<_>>()
    };
    let vol = volume.iter().zip(&factor).map(|(v, f)| v * f).collect();
    (adj(open), adj(high), adj(low), adj(close), vol)
}

pub fn clean_bars(
    index: &[DateTime<Utc>],
    open: &[f64],
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    drop_bad: bool,
) -> (
    Vec<DateTime<Utc>>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
) {
    let n = close.len();
    let mut last_at = std::collections::HashMap::<DateTime<Utc>, usize>::new();
    for i in 0..n {
        if let Some(ts) = index.get(i) {
            last_at.insert(*ts, i);
        }
    }
    let mut order: Vec<usize> = last_at.into_values().collect();
    order.sort_by_key(|i| index[*i]);
    let mut keep = Vec::new();
    for i in order {
        if close[i].is_nan() {
            continue;
        }
        if open[i] <= 0.0 || high[i] <= 0.0 || low[i] <= 0.0 || close[i] <= 0.0 {
            continue;
        }
        keep.push(i);
    }
    if drop_bad {
        let closes: Vec<f64> = keep.iter().map(|&i| close[i]).collect();
        let flags = bad_ticks(&closes, 12.0, 50);
        keep = keep
            .into_iter()
            .zip(flags)
            .filter_map(|(i, bad)| if bad { None } else { Some(i) })
            .collect();
    }
    let take = |xs: &[f64]| keep.iter().map(|&i| xs[i]).collect::<Vec<_>>();
    (
        keep.iter().map(|&i| index[i]).collect(),
        take(open),
        take(high),
        take(low),
        take(close),
        take(volume),
    )
}

/// US Eastern civil time for dates from 2007 onward: UTC-4 from 07:00 UTC on the
/// second Sunday in March until 06:00 UTC on the first Sunday in November, otherwise UTC-5.
/// This matches America/New_York for the post-2007 rule. `chrono-tz` is not used; that crate
/// is marked unmaintained with no upgrade.
fn eastern_hm_dow(ts: DateTime<Utc>) -> (u32, u32, u32) {
    let year = ts.year();
    let start = nth_sunday(year, 3, 2)
        .and_hms_opt(7, 0, 0)
        .unwrap()
        .and_utc();
    let end = nth_sunday(year, 11, 1)
        .and_hms_opt(6, 0, 0)
        .unwrap()
        .and_utc();
    let offset = if ts >= start && ts < end { -4 } else { -5 };
    let local = ts + Duration::hours(offset);
    (
        local.hour(),
        local.minute(),
        local.weekday().num_days_from_monday(),
    )
}

fn nth_sunday(year: i32, month: u32, n: u32) -> NaiveDate {
    let mut d = NaiveDate::from_ymd_opt(year, month, 1).unwrap();
    while d.weekday() != Weekday::Sun {
        d += Duration::days(1);
    }
    d + Duration::days(7 * (n as i64 - 1))
}

pub fn regular_session(index: &[DateTime<Utc>], start: &str, end: &str) -> Vec<bool> {
    index
        .iter()
        .map(|ts| {
            let (hour, minute, dow) = eastern_hm_dow(*ts);
            let hm = format!("{hour:02}:{minute:02}");
            hm.as_str() >= start && hm.as_str() < end && dow < 5
        })
        .collect()
}
