// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Bar construction from irregular ticks.

use chrono::{DateTime, TimeZone, Utc};

#[derive(Clone, Debug)]
pub struct TickBars {
    pub index: Vec<DateTime<Utc>>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    pub volume: Vec<f64>,
    pub dollar: Vec<f64>,
    pub ticks: Vec<f64>,
    pub vwap: Vec<f64>,
}

pub fn threshold_groups(values: &[f64], threshold: f64) -> Vec<i64> {
    let mut grp = vec![0i64; values.len()];
    let mut acc = 0.0;
    let mut b = 0i64;
    for (i, v) in values.iter().enumerate() {
        grp[i] = b;
        acc += v;
        if acc >= threshold {
            b += 1;
            acc = 0.0;
        }
    }
    grp
}

fn aggregate(index: &[DateTime<Utc>], price: &[f64], size: &[f64], group: &[i64]) -> TickBars {
    let mut ids: Vec<i64> = Vec::new();
    for g in group {
        if ids.last().copied() != Some(*g) {
            ids.push(*g);
        }
    }
    let mut out = TickBars {
        index: Vec::new(),
        open: Vec::new(),
        high: Vec::new(),
        low: Vec::new(),
        close: Vec::new(),
        volume: Vec::new(),
        dollar: Vec::new(),
        ticks: Vec::new(),
        vwap: Vec::new(),
    };
    for id in ids {
        let idx: Vec<usize> = group
            .iter()
            .enumerate()
            .filter_map(|(i, g)| if *g == id { Some(i) } else { None })
            .collect();
        if idx.is_empty() {
            continue;
        }
        let mut high = f64::MIN;
        let mut low = f64::MAX;
        let mut volume = 0.0;
        let mut dollar = 0.0;
        for i in &idx {
            high = high.max(price[*i]);
            low = low.min(price[*i]);
            volume += size[*i];
            dollar += price[*i] * size[*i];
        }
        out.index.push(index[*idx.last().unwrap()]);
        out.open.push(price[idx[0]]);
        out.high.push(high);
        out.low.push(low);
        out.close.push(price[*idx.last().unwrap()]);
        out.volume.push(volume);
        out.dollar.push(dollar);
        out.ticks.push(idx.len() as f64);
        out.vwap.push(if volume == 0.0 {
            f64::NAN
        } else {
            dollar / volume
        });
    }
    out
}

pub fn tick_bars(index: &[DateTime<Utc>], price: &[f64], size: &[f64], n_ticks: usize) -> TickBars {
    let n = n_ticks.max(1);
    let group: Vec<i64> = (0..price.len()).map(|i| (i / n) as i64).collect();
    aggregate(index, price, size, &group)
}

pub fn volume_bars(
    index: &[DateTime<Utc>],
    price: &[f64],
    size: &[f64],
    threshold: f64,
) -> TickBars {
    aggregate(index, price, size, &threshold_groups(size, threshold))
}

pub fn dollar_bars(
    index: &[DateTime<Utc>],
    price: &[f64],
    size: &[f64],
    threshold: f64,
) -> TickBars {
    let dv: Vec<f64> = price.iter().zip(size).map(|(p, s)| p * s).collect();
    aggregate(index, price, size, &threshold_groups(&dv, threshold))
}

pub fn parse_step_seconds(freq: &str) -> crate::Result<i64> {
    let f = freq.trim().to_ascii_lowercase();
    if let Some(rest) = f.strip_suffix("min") {
        let n: i64 = if rest.is_empty() {
            1
        } else {
            rest.parse()
                .map_err(|_| crate::msg(format!("bad freq {freq}")))?
        };
        return Ok(n * 60);
    }
    if let Some(rest) = f.strip_suffix('t') {
        // pandas "1min" also accepts "1T" historically; ignore
        let _ = rest;
    }
    if let Some(rest) = f.strip_suffix('h') {
        let n: i64 = if rest.is_empty() {
            1
        } else {
            rest.parse()
                .map_err(|_| crate::msg(format!("bad freq {freq}")))?
        };
        return Ok(n * 3600);
    }
    if f == "1d" || f == "d" {
        return Ok(86400);
    }
    Err(crate::msg(format!("unsupported bar frequency {freq}")))
}

fn bin_right(ts: DateTime<Utc>, step: i64) -> DateTime<Utc> {
    let s = ts.timestamp();
    let ns = ts.timestamp_subsec_nanos();
    if ns == 0 && s.rem_euclid(step) == 0 {
        return ts;
    }
    let next = s.div_euclid(step) * step + step;
    Utc.timestamp_opt(next, 0).single().unwrap_or(ts)
}

/// Calendar bars. Empty intervals are dropped. Index is the right edge of the bin.
pub fn time_bars(
    index: &[DateTime<Utc>],
    price: &[f64],
    size: &[f64],
    freq: &str,
) -> crate::Result<TickBars> {
    let step = parse_step_seconds(freq)?;
    let labels: Vec<DateTime<Utc>> = index.iter().map(|t| bin_right(*t, step)).collect();
    // group by label, preserving time order
    let mut map: std::collections::BTreeMap<DateTime<Utc>, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, lab) in labels.iter().enumerate() {
        map.entry(*lab).or_default().push(i);
    }
    let mut out = TickBars {
        index: Vec::new(),
        open: Vec::new(),
        high: Vec::new(),
        low: Vec::new(),
        close: Vec::new(),
        volume: Vec::new(),
        dollar: Vec::new(),
        ticks: Vec::new(),
        vwap: Vec::new(),
    };
    for (lab, idx) in map {
        if idx.is_empty() {
            continue;
        }
        let mut high = f64::MIN;
        let mut low = f64::MAX;
        let mut volume = 0.0;
        let mut dollar = 0.0;
        for i in &idx {
            high = high.max(price[*i]);
            low = low.min(price[*i]);
            volume += size[*i];
            dollar += price[*i] * size[*i];
        }
        out.index.push(lab);
        out.open.push(price[idx[0]]);
        out.high.push(high);
        out.low.push(low);
        out.close.push(price[*idx.last().unwrap()]);
        out.volume.push(volume);
        out.dollar.push(dollar);
        out.ticks.push(idx.len() as f64);
        out.vwap.push(if volume == 0.0 {
            f64::NAN
        } else {
            dollar / volume
        });
    }
    Ok(out)
}
