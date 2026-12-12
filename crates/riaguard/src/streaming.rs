// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Online causal filters. Output at step t depends only on inputs at or before t.
//! Analysis only: these filters do not place orders.

use ndarray::prelude::*;

use crate::num::var_pop;

#[derive(Clone, Debug)]
pub struct Ema {
    pub alpha: f64,
    y: Option<f64>,
}

impl Ema {
    pub fn span(span: f64) -> Self {
        Self::alpha(2.0 / (span + 1.0))
    }
    pub fn alpha(alpha: f64) -> Self {
        Self { alpha, y: None }
    }
    pub fn reset(&mut self) {
        self.y = None;
    }
    pub fn update(&mut self, x: f64) -> f64 {
        self.y = Some(match self.y {
            None => x,
            Some(y) => self.alpha * x + (1.0 - self.alpha) * y,
        });
        self.y.unwrap()
    }
    pub fn lag(&self) -> f64 {
        (1.0 - self.alpha) / self.alpha
    }
}

#[derive(Clone, Debug)]
pub struct Fir {
    b: Vec<f64>,
    buf: Vec<f64>,
}

impl Fir {
    pub fn new(taps: &[f64]) -> Self {
        Self {
            b: taps.to_vec(),
            buf: Vec::new(),
        }
    }
    pub fn sma(n: usize) -> Self {
        Self::new(&vec![1.0 / n as f64; n])
    }
    pub fn wma(n: usize) -> Self {
        let w: Vec<f64> = (1..=n).rev().map(|k| k as f64).collect();
        let s: f64 = w.iter().sum();
        Self::new(&w.into_iter().map(|v| v / s).collect::<Vec<_>>())
    }
    pub fn reset(&mut self) {
        self.buf.clear();
    }
    pub fn update(&mut self, x: f64) -> f64 {
        self.buf.insert(0, x);
        if self.buf.len() > self.b.len() {
            self.buf.pop();
        }
        if self.buf.len() < self.b.len() {
            return f64::NAN;
        }
        self.b.iter().zip(&self.buf).map(|(c, v)| c * v).sum()
    }
}

/// Causal direct-form IIR with the same steady-state start as `riaguard.streaming.IIR`.
#[derive(Clone, Debug)]
pub struct Iir {
    b: Vec<f64>,
    a: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    init: bool,
}

impl Iir {
    pub fn new(b: &[f64], a: &[f64]) -> Self {
        let a0 = a[0];
        let b: Vec<f64> = b.iter().map(|v| v / a0).collect();
        let a: Vec<f64> = a.iter().map(|v| v / a0).collect();
        let x = vec![0.0; b.len()];
        let y = vec![0.0; a.len().saturating_sub(1).max(1)];
        Self {
            b,
            a,
            x,
            y,
            init: false,
        }
    }
    pub fn reset(&mut self) {
        self.x.fill(0.0);
        self.y.fill(0.0);
        self.init = false;
    }
    pub fn update(&mut self, x: f64) -> f64 {
        if !self.init {
            self.x.fill(x);
            let yn = self.a.len().saturating_sub(1).max(1);
            self.y = vec![x; yn];
            self.init = true;
        }
        self.x.insert(0, x);
        self.x.pop();
        let nb = self.b.iter().zip(&self.x).map(|(c, v)| c * v).sum::<f64>();
        let na = self.a[1..]
            .iter()
            .zip(self.y.iter())
            .map(|(c, v)| c * v)
            .sum::<f64>();
        let y = nb - na;
        self.y.insert(0, y);
        if self.y.len() > self.a.len().saturating_sub(1).max(1) {
            self.y.pop();
        }
        y
    }
}

/// Two-state local linear trend. Returns `[level, slope]`.
#[derive(Clone, Debug)]
pub struct KalmanLocalLinearTrend {
    q_level: f64,
    q_slope: f64,
    r: f64,
    x: Option<Array1<f64>>,
    p: Array2<f64>,
}

impl KalmanLocalLinearTrend {
    pub fn new(q_level: f64, q_slope: f64, r: f64) -> Self {
        Self {
            q_level,
            q_slope,
            r,
            x: None,
            p: Array2::eye(2) * 1e3,
        }
    }
    pub fn reset(&mut self) {
        self.x = None;
        self.p = Array2::eye(2) * 1e3;
    }
    pub fn update(&mut self, z: f64) -> [f64; 2] {
        if self.x.is_none() {
            self.x = Some(array![z, 0.0]);
            return [z, 0.0];
        }
        let f: Array2<f64> = array![[1.0, 1.0], [0.0, 1.0]];
        let q: Array2<f64> = Array2::from_diag(&array![self.q_level, self.q_slope]);
        let x = self.x.as_ref().unwrap();
        let xp = f.dot(x);
        let pp = f.dot(&self.p).dot(&f.t()) + q;
        let s = pp[[0, 0]] + self.r;
        let k0 = pp[[0, 0]] / s;
        let k1 = pp[[1, 0]] / s;
        let innov = z - xp[0];
        let xn = array![xp[0] + k0 * innov, xp[1] + k1 * innov];
        // P = (I - K H) P, H = [1, 0]
        let p00 = (1.0 - k0) * pp[[0, 0]];
        let p01 = (1.0 - k0) * pp[[0, 1]];
        let p10 = pp[[1, 0]] - k1 * pp[[0, 0]];
        let p11 = pp[[1, 1]] - k1 * pp[[0, 1]];
        self.p = array![[p00, p01], [p10, p11]];
        let out = [xn[0], xn[1]];
        self.x = Some(xn);
        out
    }
}

/// Dynamic hedge ratio. Innovation uses the prior state.
#[derive(Clone, Debug)]
pub struct KalmanHedgeRatio {
    vw: f64,
    r: f64,
    theta: Array1<f64>,
    p: Array2<f64>,
}

impl KalmanHedgeRatio {
    pub fn new(delta: f64, r: f64) -> Self {
        let vw = delta / (1.0 - delta);
        Self {
            vw,
            r,
            theta: Array1::zeros(2),
            p: Array2::eye(2),
        }
    }
    pub fn reset(&mut self) {
        self.theta = Array1::zeros(2);
        self.p = Array2::eye(2);
    }
    pub fn update(&mut self, x: f64, y: f64) -> (f64, f64, f64, f64) {
        let mut p = self.p.clone();
        p[[0, 0]] += self.vw;
        p[[1, 1]] += self.vw;
        let h = array![x, 1.0];
        let yhat = h.dot(&self.theta);
        let e = y - yhat;
        let s = h.dot(&p).dot(&h) + self.r;
        let ph = p.dot(&h);
        let k = &ph / s;
        self.theta = &self.theta + &(&k * e);
        // P = P - outer(K, h) @ P
        let kh = outer(&k, &h);
        self.p = &p - kh.dot(&p);
        (self.theta[0], self.theta[1], e, s)
    }
}

fn outer(a: &Array1<f64>, b: &Array1<f64>) -> Array2<f64> {
    let mut m = Array2::zeros((a.len(), b.len()));
    for i in 0..a.len() {
        for j in 0..b.len() {
            m[[i, j]] = a[i] * b[j];
        }
    }
    m
}

#[derive(Clone, Debug)]
pub struct RollingZScore {
    n: usize,
    buf: Vec<f64>,
}

impl RollingZScore {
    pub fn new(n: usize) -> Self {
        Self { n, buf: Vec::new() }
    }
    pub fn update(&mut self, x: f64) -> f64 {
        self.buf.push(x);
        if self.buf.len() > self.n {
            self.buf.remove(0);
        }
        if self.buf.len() < self.n {
            return f64::NAN;
        }
        let m = self.buf.iter().sum::<f64>() / self.n as f64;
        // NumPy ndarray.std defaults to population (ddof=0).
        let v = var_pop(&self.buf);
        let s = v.sqrt();
        if s > 0.0 {
            (x - m) / s
        } else {
            0.0
        }
    }
}

pub fn run_ema(span: f64, xs: &[f64]) -> Vec<f64> {
    let mut f = Ema::span(span);
    xs.iter().map(|x| f.update(*x)).collect()
}

pub fn run_fir(taps: &[f64], xs: &[f64]) -> Vec<f64> {
    let mut f = Fir::new(taps);
    xs.iter().map(|x| f.update(*x)).collect()
}

pub fn run_iir(b: &[f64], a: &[f64], xs: &[f64]) -> Vec<f64> {
    let mut f = Iir::new(b, a);
    xs.iter().map(|x| f.update(*x)).collect()
}

pub fn run_kalman_trend(q_level: f64, q_slope: f64, r: f64, xs: &[f64]) -> Vec<[f64; 2]> {
    let mut f = KalmanLocalLinearTrend::new(q_level, q_slope, r);
    xs.iter().map(|x| f.update(*x)).collect()
}

pub fn run_kalman_hedge(delta: f64, r: f64, x: &[f64], y: &[f64]) -> Vec<(f64, f64, f64, f64)> {
    let mut f = KalmanHedgeRatio::new(delta, r);
    x.iter().zip(y).map(|(a, b)| f.update(*a, *b)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ema_matches_recursive_definition() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = run_ema(3.0, &x);
        let a = 2.0 / 4.0;
        let mut prev = 1.0;
        assert!((y[0] - prev).abs() < 1e-15);
        for (i, &xi) in x.iter().enumerate().skip(1) {
            prev = a * xi + (1.0 - a) * prev;
            assert!((y[i] - prev).abs() < 1e-15);
        }
    }

    #[test]
    fn sma_window_and_nan() {
        let y = run_fir(&[0.5, 0.5], &[1.0, 3.0, 5.0]);
        assert!(y[0].is_nan());
        assert!((y[1] - 2.0).abs() < 1e-15);
        assert!((y[2] - 4.0).abs() < 1e-15);
    }
}
