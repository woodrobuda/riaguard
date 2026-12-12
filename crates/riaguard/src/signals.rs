// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Causal directional signals. Direction is -1, 0 or +1.
//! These describe model state. They are not orders.

use serde_json::{json, Value};

use crate::num::{diff, nsign, pct_change, shift, var_pop};
use crate::spectral::butter_ba;
use crate::streaming::{run_ema, run_iir, run_kalman_trend};
use crate::{msg, Result};

#[derive(Clone, Debug, PartialEq)]
pub enum Param {
    Int(i64),
    Float(f64),
}

impl Param {
    pub fn as_f64(&self) -> f64 {
        match self {
            Param::Int(i) => *i as f64,
            Param::Float(f) => *f,
        }
    }
    pub fn as_usize(&self) -> usize {
        self.as_f64().round() as usize
    }
}

#[derive(Clone, Debug)]
pub struct Signal {
    pub name: String,
    pub params: Vec<Param>,
    pub threshold: f64,
    pub kind: String,
}

#[derive(Clone, Debug)]
pub struct SignalFrame {
    pub direction: Vec<f64>,
    pub score: Vec<f64>,
    pub features: Vec<(String, Vec<f64>)>,
}

impl Signal {
    pub fn make(name: &str, params: Vec<Param>, kind: Option<&str>) -> Result<Self> {
        if !known(name) {
            return Err(msg(format!("unknown signal {name}")));
        }
        let kind = kind
            .map(|s| s.to_string())
            .unwrap_or_else(|| default_kind(name).to_string());
        Ok(Self {
            name: name.to_string(),
            params,
            threshold: 0.0,
            kind,
        })
    }

    pub fn label(&self) -> String {
        if self.params.is_empty() {
            self.name.clone()
        } else {
            format!("{}{}", self.name, py_tuple(&self.params))
        }
    }

    pub fn to_value(&self) -> Value {
        json!({
            "kind": self.kind,
            "name": self.name,
            "params": params_json(&self.params),
            "threshold": self.threshold,
        })
    }

    pub fn compute(&self, close: &[f64]) -> Result<SignalFrame> {
        match self.name.as_str() {
            "ema_cross" => {
                let (fast, slow) = pair_usize(&self.params, 20, 100);
                Ok(ema_cross(close, fast, slow))
            }
            "kalman_slope" => {
                let (ql, qs) = pair_f64(&self.params, 1e-4, 1e-6);
                let rw = if self.params.len() > 2 {
                    self.params[2].as_usize()
                } else {
                    50
                };
                Ok(kalman_slope(close, ql, qs, rw))
            }
            "butter_trend" => {
                let cutoff = self.params.first().map(|p| p.as_f64()).unwrap_or(0.02);
                let order = if self.params.len() > 1 {
                    self.params[1].as_usize()
                } else {
                    2
                };
                butter_trend(close, cutoff, order)
            }
            "sma_crossover" => {
                let (fast, slow) = pair_usize(&self.params, 50, 200);
                Ok(sma_crossover(close, fast, slow))
            }
            "tsmom" => {
                let lookback = self.params.first().map(|p| p.as_usize()).unwrap_or(252);
                let skip = if self.params.len() > 1 {
                    self.params[1].as_usize()
                } else {
                    0
                };
                Ok(tsmom(close, lookback, skip))
            }
            "buy_and_hold" => Ok(buy_and_hold(close)),
            other => Err(msg(format!("unknown signal {other}"))),
        }
    }

    pub fn direction(&self, close: &[f64]) -> Result<Vec<f64>> {
        Ok(self.compute(close)?.direction)
    }
}

fn known(name: &str) -> bool {
    matches!(
        name,
        "ema_cross" | "kalman_slope" | "butter_trend" | "sma_crossover" | "tsmom" | "buy_and_hold"
    )
}

fn default_kind(name: &str) -> &'static str {
    match name {
        "sma_crossover" | "tsmom" | "buy_and_hold" => "benchmark",
        _ => "dsp",
    }
}

pub fn py_tuple(params: &[Param]) -> String {
    let parts: Vec<String> = params
        .iter()
        .map(|p| match p {
            Param::Int(i) => i.to_string(),
            Param::Float(f) => crate::num::py_json_float(*f),
        })
        .collect();
    if parts.len() == 1 {
        format!("({},)", parts[0])
    } else {
        format!("({})", parts.join(", "))
    }
}

pub fn params_json(params: &[Param]) -> Value {
    Value::Array(
        params
            .iter()
            .map(|p| match p {
                Param::Int(i) => json!(i),
                Param::Float(f) => serde_json::Number::from_f64(*f)
                    .map(Value::Number)
                    .unwrap_or(Value::Null),
            })
            .collect(),
    )
}

fn pair_usize(p: &[Param], d0: usize, d1: usize) -> (usize, usize) {
    let a = p.first().map(|x| x.as_usize()).unwrap_or(d0);
    let b = p.get(1).map(|x| x.as_usize()).unwrap_or(d1);
    (a, b)
}

fn pair_f64(p: &[Param], d0: f64, d1: f64) -> (f64, f64) {
    let a = p.first().map(|x| x.as_f64()).unwrap_or(d0);
    let b = p.get(1).map(|x| x.as_f64()).unwrap_or(d1);
    (a, b)
}

fn frame(score: Vec<f64>, warm: usize, features: Vec<(String, Vec<f64>)>) -> SignalFrame {
    let direction = score
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if i < warm || s.is_nan() {
                0.0
            } else {
                nsign(*s)
            }
        })
        .collect();
    SignalFrame {
        direction,
        score,
        features,
    }
}

pub fn ema_cross(close: &[f64], fast: usize, slow: usize) -> SignalFrame {
    let a = run_ema(fast as f64, close);
    let b = run_ema(slow as f64, close);
    let score = a.iter().zip(&b).map(|(u, v)| u / v - 1.0).collect();
    frame(
        score,
        slow,
        vec![("ema_fast".into(), a), ("ema_slow".into(), b)],
    )
}

pub fn kalman_slope(close: &[f64], q_level: f64, q_slope: f64, r_window: usize) -> SignalFrame {
    let lx: Vec<f64> = close.iter().map(|p| p.ln()).collect();
    let r = if lx.len() > r_window {
        var_pop(&diff(&lx[..=r_window]))
    } else {
        1e-4
    };
    let states = run_kalman_trend(q_level, q_slope, r, &lx);
    let level: Vec<f64> = states.iter().map(|s| s[0]).collect();
    let slope: Vec<f64> = states.iter().map(|s| s[1]).collect();
    let warm = r_window.max(20);
    frame(
        slope.clone(),
        warm,
        vec![
            ("kalman_level".into(), level),
            ("kalman_slope".into(), slope),
        ],
    )
}

pub fn butter_trend(close: &[f64], cutoff: f64, order: usize) -> Result<SignalFrame> {
    let (b, a) = butter_ba(order, cutoff)?;
    let lx: Vec<f64> = close.iter().map(|p| p.ln()).collect();
    let y = run_iir(&b, &a, &lx);
    let mut slope = vec![f64::NAN; close.len()];
    for i in 5..close.len() {
        slope[i] = y[i] - y[i - 5];
    }
    let warm = (2.0 / cutoff) as usize;
    Ok(frame(slope, warm, vec![("lowpass".into(), y)]))
}

pub fn sma_crossover(close: &[f64], fast: usize, slow: usize) -> SignalFrame {
    let f = rolling_mean(close, fast);
    let s = rolling_mean(close, slow);
    let score = f
        .iter()
        .zip(&s)
        .map(|(a, b)| {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a / b - 1.0
            }
        })
        .collect();
    frame(
        score,
        slow,
        vec![("sma_fast".into(), f), ("sma_slow".into(), s)],
    )
}

fn rolling_mean(xs: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; xs.len()];
    if n == 0 {
        return out;
    }
    let mut sum = 0.0;
    for i in 0..xs.len() {
        sum += xs[i];
        if i >= n {
            sum -= xs[i - n];
        }
        if i + 1 >= n {
            out[i] = sum / n as f64;
        }
    }
    out
}

pub fn tsmom(close: &[f64], lookback: usize, skip: usize) -> SignalFrame {
    let past = shift(close, skip as isize);
    let lagged = shift(&past, lookback as isize);
    let score: Vec<f64> = past
        .iter()
        .zip(&lagged)
        .map(|(a, b)| {
            if a.is_nan() || b.is_nan() || *b == 0.0 {
                f64::NAN
            } else {
                a / b - 1.0
            }
        })
        .collect();
    frame(
        score,
        lookback + skip,
        vec![("trailing_return".into(), {
            let past = shift(close, skip as isize);
            let lagged = shift(&past, lookback as isize);
            past.iter()
                .zip(&lagged)
                .map(|(a, b)| {
                    if a.is_nan() || b.is_nan() || *b == 0.0 {
                        f64::NAN
                    } else {
                        a / b - 1.0
                    }
                })
                .collect()
        })],
    )
}

pub fn buy_and_hold(close: &[f64]) -> SignalFrame {
    frame(vec![1.0; close.len()], 0, vec![])
}

pub fn benchmarks() -> Vec<Signal> {
    vec![
        Signal::make("buy_and_hold", vec![], None).unwrap(),
        Signal::make("sma_crossover", vec![Param::Int(50), Param::Int(200)], None).unwrap(),
        Signal::make("tsmom", vec![Param::Int(252)], None).unwrap(),
    ]
}

pub fn dsp_grid(name: &str) -> Vec<Signal> {
    match name {
        "ema_cross" => {
            let mut v = Vec::new();
            for f in [10, 20, 50] {
                for s in [100, 150, 200] {
                    v.push(
                        Signal::make("ema_cross", vec![Param::Int(f), Param::Int(s)], None)
                            .unwrap(),
                    );
                }
            }
            v
        }
        "kalman_slope" => {
            let mut v = Vec::new();
            for ql in [1e-5, 1e-4] {
                for qs in [1e-7, 1e-6, 1e-5] {
                    v.push(
                        Signal::make(
                            "kalman_slope",
                            vec![Param::Float(ql), Param::Float(qs)],
                            None,
                        )
                        .unwrap(),
                    );
                }
            }
            v
        }
        "butter_trend" => [0.01, 0.02, 0.04, 0.08]
            .into_iter()
            .map(|c| Signal::make("butter_trend", vec![Param::Float(c)], None).unwrap())
            .collect(),
        _ => vec![],
    }
}

/// Same percentage-change helper the engine uses, exposed for tests.
pub fn close_returns(close: &[f64]) -> Vec<f64> {
    pct_change(close)
}
