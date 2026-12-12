// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Performance metrics and overfitting statistics for simulated returns.
//! Hypothetical figures only. Not investment advice.

use statrs::distribution::{ContinuousCDF, Normal};

use crate::num::{finite, kurtosis_pearson, mean, skew_bias, std_sample};

pub const EULER_GAMMA: f64 = 0.5772156649015329;

fn normal() -> Normal {
    Normal::new(0.0, 1.0).expect("standard normal")
}

pub fn sharpe(returns: &[f64], periods_per_year: f64, rf: f64) -> f64 {
    let r: Vec<f64> = finite(returns)
        .into_iter()
        .map(|v| v - rf / periods_per_year)
        .collect();
    let s = if r.len() > 1 { std_sample(&r) } else { 0.0 };
    if s > 0.0 {
        mean(&r) / s * periods_per_year.sqrt()
    } else {
        f64::NAN
    }
}

pub fn sortino(returns: &[f64], periods_per_year: f64, mar: f64) -> f64 {
    let r: Vec<f64> = finite(returns).into_iter().map(|v| v - mar).collect();
    if r.is_empty() {
        return f64::NAN;
    }
    let dd = (r.iter().map(|v| v.min(0.0).powi(2)).sum::<f64>() / r.len() as f64).sqrt();
    if dd > 0.0 {
        mean(&r) / dd * periods_per_year.sqrt()
    } else {
        f64::NAN
    }
}

pub fn equity_curve(returns: &[f64]) -> Vec<f64> {
    let mut acc = 1.0;
    returns
        .iter()
        .map(|v| {
            acc *= 1.0 + if v.is_nan() { 0.0 } else { *v };
            acc
        })
        .collect()
}

pub fn cagr(returns: &[f64], periods_per_year: f64) -> f64 {
    let r = finite(returns);
    if r.is_empty() {
        return f64::NAN;
    }
    let prod = r.iter().fold(1.0, |a, v| a * (1.0 + v));
    prod.powf(periods_per_year / r.len() as f64) - 1.0
}

pub fn drawdown(returns: &[f64]) -> Vec<f64> {
    let eq = equity_curve(returns);
    let mut path = Vec::with_capacity(eq.len() + 1);
    path.push(1.0);
    path.extend_from_slice(&eq);
    let mut peak = f64::NEG_INFINITY;
    let mut dd = Vec::with_capacity(path.len());
    for v in &path {
        if *v > peak {
            peak = *v;
        }
        dd.push(v / peak - 1.0);
    }
    dd.split_off(1)
}

pub fn max_drawdown(returns: &[f64]) -> f64 {
    let d = drawdown(returns);
    if d.is_empty() {
        0.0
    } else {
        d.into_iter().fold(f64::INFINITY, f64::min)
    }
}

pub fn max_drawdown_duration(returns: &[f64]) -> i64 {
    let mut best = 0i64;
    let mut cur = 0i64;
    for v in drawdown(returns) {
        if v < 0.0 {
            cur += 1;
            best = best.max(cur);
        } else {
            cur = 0;
        }
    }
    best
}

pub fn calmar(returns: &[f64], periods_per_year: f64) -> f64 {
    let mdd = max_drawdown(returns);
    if mdd < 0.0 {
        cagr(returns, periods_per_year) / mdd.abs()
    } else {
        f64::NAN
    }
}

pub fn hit_rate(returns: &[f64], position: Option<&[f64]>) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, r) in returns.iter().enumerate() {
        if r.is_nan() {
            continue;
        }
        if let Some(p) = position {
            if p.get(i).copied().unwrap_or(0.0).abs() <= 1e-12 {
                continue;
            }
        }
        den += 1.0;
        if *r > 0.0 {
            num += 1.0;
        }
    }
    if den == 0.0 {
        f64::NAN
    } else {
        num / den
    }
}

pub fn turnover(position: &[f64], periods_per_year: f64) -> f64 {
    if position.is_empty() {
        return f64::NAN;
    }
    let p: Vec<f64> = position
        .iter()
        .map(|v| if v.is_nan() { 0.0 } else { *v })
        .collect();
    let mut s = p[0].abs();
    for w in p.windows(2) {
        s += (w[1] - w[0]).abs();
    }
    s * periods_per_year / p.len() as f64
}

pub fn exposure(position: &[f64]) -> f64 {
    if position.is_empty() {
        return f64::NAN;
    }
    let p: Vec<f64> = position
        .iter()
        .map(|v| if v.is_nan() { 0.0 } else { v.abs() })
        .collect();
    mean(&p)
}

pub fn probabilistic_sharpe_ratio(returns: &[f64], sr_benchmark: f64) -> f64 {
    let r = finite(returns);
    let n = r.len();
    if n < 3 {
        return f64::NAN;
    }
    let s = std_sample(&r);
    if s == 0.0 || s.is_nan() {
        return f64::NAN;
    }
    let sr = mean(&r) / s;
    let g3 = skew_bias(&r);
    let g4 = kurtosis_pearson(&r);
    let inside = (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr).max(1e-12);
    let den = inside.sqrt();
    let z = (sr - sr_benchmark) * ((n - 1) as f64).sqrt() / den;
    normal().cdf(z)
}

pub fn expected_max_sharpe(n_trials: i64, var_sr: f64) -> f64 {
    if n_trials <= 1 {
        return 0.0;
    }
    let n = n_trials as f64;
    let z = |p: f64| normal().inverse_cdf(p);
    let e = std::f64::consts::E;
    var_sr.sqrt() * ((1.0 - EULER_GAMMA) * z(1.0 - 1.0 / n) + EULER_GAMMA * z(1.0 - 1.0 / (n * e)))
}

pub fn deflated_sharpe_ratio(
    returns: &[f64],
    n_trials: i64,
    var_trial_sr: Option<f64>,
    trial_sharpes: Option<&[f64]>,
) -> f64 {
    let var = if let Some(v) = var_trial_sr {
        v
    } else if let Some(ts) = trial_sharpes {
        let t = finite(ts);
        if t.len() > 1 {
            let m = mean(&t);
            t.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (t.len() as f64 - 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };
    probabilistic_sharpe_ratio(returns, expected_max_sharpe(n_trials, var))
}

#[derive(Clone, Debug)]
pub struct Pbo {
    pub pbo: f64,
    pub n_combinations: usize,
    pub median_logit: f64,
}

pub fn pbo_cscv(trial_returns: &[Vec<f64>], n_splits: usize) -> crate::Result<Pbo> {
    // trial_returns is T rows, each row N columns. Or we accept column-major?
    // Callers pass rows: trial_returns[t][trial].
    if trial_returns.is_empty() || trial_returns[0].len() < 2 {
        return Err(crate::msg("need >= 2 trials"));
    }
    let t_len = trial_returns.len();
    let n = trial_returns[0].len();
    let s = n_splits - (n_splits % 2);
    if s < 2 {
        return Err(crate::msg("n_splits must yield at least 2 blocks"));
    }
    let blocks = array_split_idx(t_len, s);
    let mut logits = Vec::new();
    for combo in combinations(s, s / 2) {
        let mut ins = Vec::new();
        let mut oos = Vec::new();
        let inset: std::collections::HashSet<usize> = combo.iter().copied().collect();
        for i in 0..s {
            if inset.contains(&i) {
                ins.extend_from_slice(&blocks[i]);
            } else {
                oos.extend_from_slice(&blocks[i]);
            }
        }
        let sr_is = column_sharpe(trial_returns, &ins, n);
        let best = argmax(&sr_is);
        let sro = column_sharpe(trial_returns, &oos, n);
        let less = sro.iter().filter(|v| **v < sro[best]).count();
        let eq = sro.iter().filter(|v| **v == sro[best]).count();
        let w = (less as f64 + 0.5 * (eq as f64 - 1.0) + 1.0) / (n as f64 + 1.0);
        logits.push((w / (1.0 - w)).ln());
    }
    let pbo = logits.iter().filter(|v| **v <= 0.0).count() as f64 / logits.len() as f64;
    let median_logit = {
        let mut s = logits.clone();
        crate::num::median_sorted(&mut s)
    };
    Ok(Pbo {
        pbo,
        n_combinations: logits.len(),
        median_logit,
    })
}

fn column_sharpe(rows: &[Vec<f64>], idx: &[usize], n: usize) -> Vec<f64> {
    (0..n)
        .map(|j| {
            let col: Vec<f64> = idx
                .iter()
                .map(|&i| rows[i][j])
                .filter(|v| !v.is_nan())
                .collect();
            if col.len() < 2 {
                return f64::NEG_INFINITY;
            }
            let s = std_sample(&col);
            if s > 0.0 {
                mean(&col) / s
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect()
}

fn argmax(xs: &[f64]) -> usize {
    let mut best_i = 0;
    let mut best = f64::NEG_INFINITY;
    for (i, v) in xs.iter().enumerate() {
        let v = if v.is_nan() { f64::NEG_INFINITY } else { *v };
        if v > best {
            best = v;
            best_i = i;
        }
    }
    best_i
}

fn array_split_idx(n: usize, s: usize) -> Vec<Vec<usize>> {
    let base = n / s;
    let extra = n % s;
    let mut out = Vec::new();
    let mut start = 0;
    for i in 0..s {
        let size = base + usize::from(i < extra);
        out.push((start..start + size).collect());
        start += size;
    }
    out
}

fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut comb = Vec::new();
    fn rec(start: usize, n: usize, k: usize, comb: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if comb.len() == k {
            out.push(comb.clone());
            return;
        }
        for i in start..n {
            comb.push(i);
            rec(i + 1, n, k, comb, out);
            comb.pop();
        }
    }
    rec(0, n, k, &mut comb, &mut out);
    out
}

#[derive(Clone, Debug)]
pub struct Summary {
    pub cagr: f64,
    pub vol: f64,
    pub sharpe: f64,
    pub sortino: f64,
    pub calmar: f64,
    pub max_dd: f64,
    pub max_dd_bars: i64,
    pub hit_rate: f64,
    pub psr0: f64,
    pub turnover: Option<f64>,
    pub exposure: Option<f64>,
}

pub fn summary(returns: &[f64], position: Option<&[f64]>, periods_per_year: f64) -> Summary {
    let r = finite(returns);
    Summary {
        cagr: cagr(returns, periods_per_year),
        vol: std_sample(&r) * periods_per_year.sqrt(),
        sharpe: sharpe(returns, periods_per_year, 0.0),
        sortino: sortino(returns, periods_per_year, 0.0),
        calmar: calmar(returns, periods_per_year),
        max_dd: max_drawdown(returns),
        max_dd_bars: max_drawdown_duration(returns),
        hit_rate: hit_rate(returns, position),
        psr0: probabilistic_sharpe_ratio(returns, 0.0),
        turnover: position.map(|p| turnover(p, periods_per_year)),
        exposure: position.map(exposure),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drawdown_known() {
        let r = [1.0, -0.5, 2.0, -0.1];
        assert!((max_drawdown(&r) + 0.5).abs() < 1e-12);
        assert_eq!(max_drawdown_duration(&r), 1);
        assert_eq!(max_drawdown_duration(&[0.1, -0.1, 0.01, 0.01, 0.5]), 3);
    }

    #[test]
    fn sharpe_sortino_cagr() {
        let r = [0.01, -0.01, 0.02, 0.0];
        let s = std_sample(&r);
        assert!((sharpe(&r, 1.0, 0.0) - mean(&r) / s).abs() < 1e-12);
        assert!((cagr(&[0.1, 0.1], 2.0) - 0.21).abs() < 1e-12);
    }

    #[test]
    fn hit_turnover_exposure() {
        assert!(
            (hit_rate(&[0.1, -0.1, 0.2, 0.0], Some(&[1.0, 1.0, 1.0, 0.0])) - 2.0 / 3.0).abs()
                < 1e-12
        );
        assert!((turnover(&[1.0, 1.0, 0.0, -1.0], 4.0) - 3.0).abs() < 1e-12);
        assert!((exposure(&[1.0, 0.0, -1.0, 0.5]) - 0.625).abs() < 1e-12);
    }

    #[test]
    fn expected_max_sharpe_range() {
        assert_eq!(expected_max_sharpe(1, 1.0), 0.0);
        let v = expected_max_sharpe(100, 1.0);
        assert!(v > 2.4 && v < 2.6, "{v}");
    }
}
