// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Example long/flat signals built from the streaming filters.
//! A value of 1 means the simulated research position is on; 0 means flat.
//! Nothing here is an order.

use crate::num::{diff, var_pop};
use crate::streaming::{run_ema, run_fir, run_kalman_trend};

pub fn buy_and_hold(close: &[f64]) -> Vec<f64> {
    vec![1.0; close.len()]
}

pub fn ema_cross(close: &[f64], fast: usize, slow: usize) -> Vec<f64> {
    let a = run_ema(fast as f64, close);
    let b = run_ema(slow as f64, close);
    a.iter()
        .zip(&b)
        .enumerate()
        .map(|(i, (u, v))| {
            if i < slow {
                0.0
            } else if u > v {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

pub fn sma_trend(close: &[f64], n: usize) -> Vec<f64> {
    let taps = vec![1.0 / n as f64; n.max(1)];
    let y = run_fir(&taps, close);
    close
        .iter()
        .zip(&y)
        .map(|(c, s)| {
            if s.is_nan() {
                0.0
            } else if c > s {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

pub fn kalman_slope(close: &[f64], q_level: f64, q_slope: f64) -> Vec<f64> {
    let lx: Vec<f64> = close.iter().map(|p| p.ln()).collect();
    let r = if lx.len() > 50 {
        var_pop(&diff(&lx[..50]))
    } else {
        1e-4
    };
    let states = run_kalman_trend(q_level, q_slope, r, &lx);
    states
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if i < 20 {
                0.0
            } else if s[1] > 0.0 {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}
