// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Walk-forward backtest of simulated positions. No broker, no orders.

use crate::num::{mean, pct_change, shift, std_sample};
use crate::strategies;
use crate::{msg, Result};

#[derive(Clone, Debug)]
pub struct ResultSeries {
    pub name: String,
    pub equity: Vec<f64>,
    pub returns: Vec<f64>,
    pub position: Vec<f64>,
    pub index: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct BacktestStats {
    pub strategy: String,
    pub cagr: f64,
    pub vol: f64,
    pub sharpe: f64,
    pub max_dd: f64,
    pub turnover_per_year: f64,
    pub exposure: f64,
}

impl ResultSeries {
    pub fn stats(&self, periods_per_year: f64) -> Option<BacktestStats> {
        let r: Vec<f64> = self
            .returns
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .collect();
        if r.is_empty() {
            return None;
        }
        let prod = r.iter().fold(1.0, |a, v| a * (1.0 + v));
        let ann = prod.powf(periods_per_year / r.len() as f64) - 1.0;
        let s = std_sample(&r);
        let vol = s * periods_per_year.sqrt();
        let sharpe = if s > 0.0 {
            mean(&r) / s * periods_per_year.sqrt()
        } else {
            f64::NAN
        };
        let mut peak = f64::NEG_INFINITY;
        let mut max_dd = 0.0;
        for v in &self.equity {
            if *v > peak {
                peak = *v;
            }
            let dd = v / peak - 1.0;
            if dd < max_dd {
                max_dd = dd;
            }
        }
        let mut turn = 0.0;
        for w in self.position.windows(2) {
            turn += (w[1] - w[0]).abs();
        }
        let exposure = if self.position.is_empty() {
            f64::NAN
        } else {
            mean(&self.position)
        };
        Some(BacktestStats {
            strategy: self.name.clone(),
            cagr: ann,
            vol,
            sharpe,
            max_dd,
            turnover_per_year: turn * periods_per_year / r.len() as f64,
            exposure,
        })
    }
}

pub fn run_signal(
    close: &[f64],
    signal: &[f64],
    name: &str,
    cost_bps: f64,
    index: &[String],
) -> ResultSeries {
    let ret = pct_change(close);
    let shifted = shift(signal, 1);
    let pos: Vec<f64> = shifted
        .into_iter()
        .map(|v| {
            let v = if v.is_nan() { 0.0 } else { v };
            v.clamp(-1.0, 1.0)
        })
        .collect();
    let mut dabs = vec![0.0; pos.len()];
    if !pos.is_empty() {
        dabs[0] = pos[0].abs();
        for i in 1..pos.len() {
            dabs[i] = (pos[i] - pos[i - 1]).abs();
        }
    }
    let strat: Vec<f64> = pos
        .iter()
        .zip(&ret)
        .zip(&dabs)
        .map(|((p, r), d)| {
            let r = if r.is_nan() { 0.0 } else { *r };
            p * r - d * cost_bps / 1e4
        })
        .collect();
    let mut equity = Vec::with_capacity(strat.len());
    let mut acc = 1.0;
    for v in &strat {
        acc *= 1.0 + v;
        equity.push(acc);
    }
    ResultSeries {
        name: name.to_string(),
        equity,
        returns: strat,
        position: pos,
        index: index.to_vec(),
    }
}

/// Look-ahead check. Cut points are an internal sampler; the pass/fail result is the contract.
pub fn assert_causal<F>(mut signal_fn: F, close: &[f64], n_check: usize, seed: u64) -> Result<()>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let full = signal_fn(close);
    for t in sample_cuts(close.len(), n_check, seed, false) {
        let part = signal_fn(&close[..=t]);
        if part.len() > full.len() || !allclose(&full[..part.len()], &part) {
            return Err(msg(format!(
                "signal at/before t={t} changes when future data is removed"
            )));
        }
    }
    Ok(())
}

pub fn walk_forward(
    close: &[f64],
    index: &[String],
    family: &str,
    grid: &[(f64, f64)],
    train: usize,
    test: usize,
    cost_bps: f64,
    name: &str,
) -> Result<(ResultSeries, Vec<(String, f64, f64)>)> {
    let make = |hist: &[f64], p: (f64, f64)| -> Vec<f64> {
        match family {
            "sma_trend" => strategies::sma_trend(hist, p.0.round() as usize),
            "kalman_slope" => strategies::kalman_slope(hist, p.0, p.1),
            _ => strategies::ema_cross(hist, p.0.round() as usize, p.1.round() as usize),
        }
    };
    let mut oos_r = Vec::new();
    let mut oos_p = Vec::new();
    let mut oos_i = Vec::new();
    let mut chosen = Vec::new();
    if close.len() <= train + 1 {
        return Ok((
            ResultSeries {
                name: name.into(),
                equity: vec![],
                returns: vec![],
                position: vec![],
                index: vec![],
            },
            chosen,
        ));
    }
    let mut start = 0usize;
    while start + train + 1 < close.len() {
        let tr_end = start + train;
        let te_end = (tr_end + test).min(close.len());
        let hist = &close[..tr_end];
        let mut best = grid[0];
        let mut best_s = f64::NEG_INFINITY;
        for p in grid {
            let sig = make(hist, *p);
            let res = run_signal(hist, &sig, "x", cost_bps, &[]);
            let r = &res.returns[start.min(res.returns.len())..];
            let sdev = std_sample(r);
            let s = if sdev > 0.0 {
                mean(r) / sdev
            } else {
                f64::NEG_INFINITY
            };
            if s > best_s {
                best = *p;
                best_s = s;
            }
        }
        let upto = &close[..te_end];
        let sig = make(upto, best);
        let res = run_signal(upto, &sig, "x", cost_bps, &[]);
        let sl = tr_end.min(res.returns.len())..te_end.min(res.returns.len());
        oos_r.extend_from_slice(&res.returns[sl.clone()]);
        oos_p.extend_from_slice(&res.position[sl.clone()]);
        if !index.is_empty() {
            oos_i.extend(index[sl].iter().cloned());
            let ts = index.get(tr_end).cloned().unwrap_or_default();
            chosen.push((ts, best.0, best.1));
        } else {
            chosen.push((tr_end.to_string(), best.0, best.1));
        }
        start += test;
    }
    let mut equity = Vec::with_capacity(oos_r.len());
    let mut acc = 1.0;
    for v in &oos_r {
        acc *= 1.0 + v;
        equity.push(acc);
    }
    Ok((
        ResultSeries {
            name: name.into(),
            equity,
            returns: oos_r,
            position: oos_p,
            index: oos_i,
        },
        chosen,
    ))
}

fn allclose(a: &[f64], b: &[f64]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).all(|(x, y)| {
        if x.is_nan() && y.is_nan() {
            true
        } else {
            let scale = x.abs().max(y.abs());
            (x - y).abs() <= 1e-8 + 1e-5 * scale
        }
    })
}

fn sample_cuts(n: usize, n_check: usize, seed: u64, engine: bool) -> Vec<usize> {
    if n < 8 {
        return vec![];
    }
    let lo = n / 4;
    let hi = if engine {
        n.saturating_sub(2)
    } else {
        n.saturating_sub(1)
    };
    if hi <= lo {
        return vec![];
    }
    let mut state = seed
        .wrapping_add(0x9E3779B97F4A7C15)
        .wrapping_mul(0xBF58476D1CE4E5B9)
        | 1;
    let mut out = Vec::new();
    for _ in 0..n_check {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = (state >> 33) as usize;
        out.push(lo + u % (hi - lo));
    }
    out
}

pub fn sample_cuts_engine(n: usize, n_check: usize, seed: u64) -> Vec<usize> {
    sample_cuts(n, n_check, seed, true)
}
