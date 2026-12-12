// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Causal vectorised backtest of simulated positions.
//! This module never talks to a broker and never places orders.

use crate::backtest::sample_cuts_engine;
use crate::costs::CostModel;
use crate::metrics::{self, Summary};
use crate::num::{ewm_std, mean, pct_change, shift};
use crate::signals::Signal;
use crate::splits::walk_forward_splits;
use crate::{msg, Result};

#[derive(Clone, Debug)]
pub struct Sizing {
    pub method: String,
    pub target_vol: f64,
    pub vol_span: usize,
    pub max_leverage: f64,
    pub periods_per_year: f64,
}

impl Default for Sizing {
    fn default() -> Self {
        Self {
            method: "unit".into(),
            target_vol: 0.10,
            vol_span: 60,
            max_leverage: 1.0,
            periods_per_year: 252.0,
        }
    }
}

impl Sizing {
    pub fn scale(&self, close: &[f64]) -> Result<Vec<f64>> {
        if self.method == "unit" {
            return Ok(vec![self.max_leverage; close.len()]);
        }
        if self.method != "vol_target" {
            return Err(msg(self.method.clone()));
        }
        let ret = pct_change(close);
        let vol = ewm_std(&ret, self.vol_span, self.vol_span);
        let ann = self.periods_per_year.sqrt();
        let mut out = vec![0.0; close.len()];
        for i in 0..close.len() {
            let v = vol[i] * ann;
            if !v.is_finite() {
                out[i] = if v.is_infinite() {
                    self.max_leverage
                } else {
                    0.0
                };
            } else if v == 0.0 {
                out[i] = self.max_leverage;
            } else {
                out[i] = (self.target_vol / v).min(self.max_leverage);
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct SimResult {
    pub name: String,
    pub returns: Vec<f64>,
    pub gross: Vec<f64>,
    pub costs: Vec<f64>,
    pub position: Vec<f64>,
    pub index: Vec<String>,
}

impl SimResult {
    pub fn equity(&self) -> Vec<f64> {
        let mut acc = 1.0;
        self.returns
            .iter()
            .map(|r| {
                acc *= 1.0 + r;
                acc
            })
            .collect()
    }
    pub fn stats(&self, periods_per_year: f64) -> (Summary, f64) {
        let s = metrics::summary(&self.returns, Some(&self.position), periods_per_year);
        let drag = if self.costs.is_empty() {
            0.0
        } else {
            mean(&self.costs) * periods_per_year * 1e4
        };
        (s, drag)
    }
}

pub fn target_position(direction: &[f64], mode: &str, scale: &[f64]) -> Result<Vec<f64>> {
    if !matches!(mode, "long_flat" | "long_short" | "long_only") {
        return Err(msg(format!(
            "mode must be one of ('long_flat', 'long_short', 'long_only')"
        )));
    }
    let mut d: Vec<f64> = direction
        .iter()
        .map(|v| if v.is_nan() { 0.0 } else { *v })
        .collect();
    if mode == "long_flat" {
        for v in &mut d {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
    } else if mode == "long_only" {
        d.fill(1.0);
    }
    if scale.len() == 1 && d.len() != 1 {
        let s = scale[0];
        return Ok(d.into_iter().map(|v| v * s).collect());
    }
    Ok(d.into_iter()
        .zip(scale.iter().cycle())
        .map(|(v, s)| v * s)
        .take(direction.len())
        .collect())
}

pub fn simulate(
    close: &[f64],
    target: &[f64],
    costs: &CostModel,
    delay: usize,
    name: &str,
    index: &[String],
) -> Result<SimResult> {
    if delay < 1 {
        return Err(msg(
            "delay must be >= 1 (a signal cannot trade on its own bar's return)",
        ));
    }
    let mut ret = pct_change(close);
    for v in &mut ret {
        if v.is_nan() {
            *v = 0.0;
        }
    }
    let shifted = shift(target, delay as isize);
    let pos: Vec<f64> = shifted
        .into_iter()
        .map(|v| if v.is_nan() { 0.0 } else { v })
        .collect();
    let mut dpos = vec![0.0; pos.len()];
    if !pos.is_empty() {
        dpos[0] = pos[0];
        for i in 1..pos.len() {
            dpos[i] = pos[i] - pos[i - 1];
        }
    }
    let vol_raw = ewm_std(&ret, 20, 1);
    let vol = shift(&vol_raw, 1);
    let trade = costs.trade_cost(&dpos, Some(&vol));
    let hold = costs.holding_cost(&pos);
    let c: Vec<f64> = trade.iter().zip(&hold).map(|(a, b)| a + b).collect();
    let gross: Vec<f64> = pos.iter().zip(&ret).map(|(p, r)| p * r).collect();
    let net: Vec<f64> = gross.iter().zip(&c).map(|(g, k)| g - k).collect();
    Ok(SimResult {
        name: name.into(),
        returns: net,
        gross,
        costs: c,
        position: pos,
        index: index.to_vec(),
    })
}

pub fn run(
    close: &[f64],
    signal: &Signal,
    mode: &str,
    costs: &CostModel,
    sizing: &Sizing,
    delay: usize,
    index: &[String],
) -> Result<SimResult> {
    let direction = signal.direction(close)?;
    let scale = sizing.scale(close)?;
    let tgt = target_position(&direction, mode, &scale)?;
    simulate(close, &tgt, costs, delay, &signal.label(), index)
}

#[derive(Clone, Debug)]
pub struct FoldChoice {
    pub test_start: String,
    pub test_end: String,
    pub chosen: String,
    pub train_score: f64,
}

pub fn walk_forward(
    close: &[f64],
    index: &[String],
    candidates: &[Signal],
    train: usize,
    test: usize,
    mode: &str,
    costs: &CostModel,
    sizing: &Sizing,
    delay: usize,
    gap: usize,
    expanding: bool,
    name: &str,
) -> Result<(SimResult, Vec<FoldChoice>)> {
    let scale = sizing.scale(close)?;
    let mut targets = Vec::new();
    let mut nets = Vec::new();
    let mut labels = Vec::new();
    for c in candidates {
        let direction = c.direction(close)?;
        let tgt = target_position(&direction, mode, &scale)?;
        let sim = simulate(close, &tgt, costs, delay, &c.label(), index)?;
        labels.push(c.label());
        nets.push(sim.returns);
        targets.push(tgt);
    }
    let folds = walk_forward_splits(close.len(), train, test, None, expanding, gap)?;
    let mut stitched = vec![f64::NAN; close.len()];
    let mut chosen = Vec::new();
    for (tr, te) in &folds {
        let mut best_i = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        let mut scores = Vec::new();
        for r in &nets {
            let slice: Vec<f64> = tr.iter().map(|&i| r[i]).collect();
            let s = metrics::sharpe(&slice, 252.0, 0.0);
            let key = if s.is_nan() { f64::NEG_INFINITY } else { s };
            scores.push(s);
            if key > best_s {
                best_s = key;
                best_i = scores.len() - 1;
            }
        }
        let lo = te[0].saturating_sub(delay);
        let hi = te.last().unwrap().saturating_sub(delay) + 1;
        let hi = hi.min(close.len());
        if lo < hi {
            stitched[lo..hi].copy_from_slice(&targets[best_i][lo..hi]);
        }
        let start = index_date(index, te[0]);
        let end = index_date(index, *te.last().unwrap());
        chosen.push(FoldChoice {
            test_start: start,
            test_end: end,
            chosen: labels[best_i].clone(),
            train_score: scores[best_i],
        });
    }
    for v in &mut stitched {
        if v.is_nan() {
            *v = 0.0;
        }
    }
    let res = simulate(close, &stitched, costs, delay, name, index)?;
    if folds.is_empty() {
        return Ok((
            SimResult {
                name: name.into(),
                returns: vec![],
                gross: vec![],
                costs: vec![],
                position: vec![],
                index: vec![],
            },
            chosen,
        ));
    }
    let first = folds[0].1[0];
    let last = *folds.last().unwrap().1.last().unwrap() + 1;
    let sl = first..last.min(res.returns.len());
    Ok((
        SimResult {
            name: res.name,
            returns: res.returns[sl.clone()].to_vec(),
            gross: res.gross[sl.clone()].to_vec(),
            costs: res.costs[sl.clone()].to_vec(),
            position: res.position[sl.clone()].to_vec(),
            index: if index.is_empty() {
                vec![]
            } else {
                index[sl].to_vec()
            },
        },
        chosen,
    ))
}

fn index_date(index: &[String], i: usize) -> String {
    index
        .get(i)
        .map(|s| s.chars().take(10).collect())
        .unwrap_or_else(|| i.to_string())
}

pub fn assert_causal<F>(
    mut f: F,
    close: &[f64],
    n_check: usize,
    seed: u64,
    perturb: bool,
) -> Result<()>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let full = f(close);
    let cuts = sample_cuts_engine(close.len(), n_check, seed);
    // A second stream for the perturbation, independent of which cuts were chosen.
    let mut noise_state = seed ^ 0xA5A5_A5A5_A5A5_A5A5;
    for t in cuts {
        let part = f(&close[..=t]);
        if part.len() > full.len() || !allclose(&full[..part.len()], &part) {
            return Err(msg(format!(
                "output at/before t={t} changes when the future is removed"
            )));
        }
        if perturb {
            let mut c2 = close.to_vec();
            let mut acc = 0.0;
            for i in t + 1..close.len() {
                noise_state = noise_state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u1 = ((noise_state >> 11) as f64) / ((1u64 << 53) as f64);
                noise_state = noise_state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u2 = ((noise_state >> 11) as f64) / ((1u64 << 53) as f64);
                let z =
                    (-2.0 * u1.max(1e-12).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                acc += 0.05 * z;
                c2[i] = close[t] * acc.exp();
            }
            let alt = f(&c2);
            let prefix = part.len().min(alt.len()).min(full.len());
            if !allclose(&full[..prefix], &alt[..prefix]) {
                return Err(msg(format!(
                    "output at/before t={t} changes when the future is perturbed"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::costs::CostModel;

    #[test]
    fn simulate_known_five_bars() {
        let close = [100.0, 110.0, 99.0, 99.0, 108.9];
        let target = [1.0, 1.0, 0.0, -1.0, -1.0];
        let cm = CostModel::new(5.0, 3.0, 2.0, 0.0, 0.0, 252.0);
        let r = simulate(&close, &target, &cm, 1, "t", &[]).unwrap();
        assert_eq!(r.position, vec![0.0, 1.0, 1.0, 0.0, -1.0]);
        for (a, b) in r.gross.iter().zip([0.0, 0.10, -0.10, 0.0, -0.10]) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
        for (a, b) in r.costs.iter().zip([0.0, 0.001, 0.0, 0.001, 0.001]) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }
}

fn allclose(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            if x.is_nan() && y.is_nan() {
                true
            } else {
                (x - y).abs() <= 1e-8 + 1e-5 * x.abs().max(y.abs())
            }
        })
}
