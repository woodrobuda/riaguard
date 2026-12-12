// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

use chrono::{DateTime, Utc};
use riaguard::backtest::{self, run_signal};
use riaguard::bars::{self, parse_step_seconds};
use riaguard::calendar::{expected_sessions, parse_naive_date};
use riaguard::costs::CostModel;
use riaguard::data::{self, parse_ts};
use riaguard::engine::{self, Sizing};
use riaguard::explain::{self, config_hash};
use riaguard::metrics::{self, Summary};
use riaguard::quality::{self, Bars};
use riaguard::signals::{self, Param, Signal};
use riaguard::spectral::{self, butter_lowpass};
use riaguard::splits;
use riaguard::strategies;
use riaguard::streaming::{
    self, Ema, Fir, Iir, KalmanHedgeRatio, KalmanLocalLinearTrend, RollingZScore,
};
use riaguard::VERSION;
use serde_json::{json, Map, Value};

const CONTRACT: &str = "riaguard.cli.v1";

pub fn dispatch(req: &Value) -> (Value, u8) {
    let op = req.get("op").and_then(|v| v.as_str());
    let Some(op) = op else {
        return (err(None, "bad_request", "request needs an op field"), 2);
    };
    let args = req.get("args").cloned().unwrap_or(json!({}));
    match run(op, &args) {
        Ok(result) => (ok(op, result), 0),
        Err(CliError::Assertion(m)) => (err(Some(op), "assertion_error", &m), 1),
        Err(CliError::Value(m)) => (err(Some(op), "value_error", &m), 1),
        Err(CliError::Unsupported(m)) => (err(Some(op), "unsupported_op", &m), 1),
        Err(CliError::Disabled(m)) => (err(Some(op), "ai_disabled", &m), 1),
    }
}

enum CliError {
    Assertion(String),
    Value(String),
    Unsupported(String),
    Disabled(String),
}

fn run(op: &str, a: &Value) -> Result<Value, CliError> {
    if op.starts_with("ai.") {
        return ai_op(op, a);
    }
    match op {
        "streaming.ema" => {
            let xs = f64s(a, "values")?;
            let mut f = if let Some(alpha) = a.get("alpha").and_then(|v| v.as_f64()) {
                Ema::alpha(alpha)
            } else {
                Ema::span(num(a, "span", 10.0))
            };
            Ok(json!({"values": arr(&xs.iter().map(|x| f.update(*x)).collect::<Vec<_>>())}))
        }
        "streaming.fir" => {
            Ok(json!({"values": arr(&streaming::run_fir(&f64s(a, "taps")?, &f64s(a, "values")?))}))
        }
        "streaming.sma" => {
            let n = a.get("n").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            Ok(
                json!({"values": arr(&streaming::run_fir(&vec![1.0 / n as f64; n], &f64s(a, "values")?))}),
            )
        }
        "streaming.wma" => {
            let n = a.get("n").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            let w: Vec<f64> = (1..=n).rev().map(|k| k as f64).collect();
            let s: f64 = w.iter().sum();
            let taps: Vec<f64> = w.into_iter().map(|v| v / s).collect();
            Ok(json!({"values": arr(&streaming::run_fir(&taps, &f64s(a, "values")?))}))
        }
        "streaming.iir" => Ok(
            json!({"values": arr(&streaming::run_iir(&f64s(a, "b")?, &f64s(a, "a")?, &f64s(a, "values")?))}),
        ),
        "streaming.kalman_trend" => {
            let states = streaming::run_kalman_trend(
                num(a, "q_level", 1e-4),
                num(a, "q_slope", 1e-6),
                num(a, "r", 1e-2),
                &f64s(a, "values")?,
            );
            Ok(json!({
                "level": arr(&states.iter().map(|s| s[0]).collect::<Vec<_>>()),
                "slope": arr(&states.iter().map(|s| s[1]).collect::<Vec<_>>()),
            }))
        }
        "streaming.kalman_hedge" => {
            let mut k = KalmanHedgeRatio::new(num(a, "delta", 1e-4), num(a, "r", 1e-3));
            let x = f64s(a, "x")?;
            let y = f64s(a, "y")?;
            let rows: Vec<_> = x.iter().zip(&y).map(|(u, v)| k.update(*u, *v)).collect();
            Ok(json!({
                "beta": arr(&rows.iter().map(|r| r.0).collect::<Vec<_>>()),
                "alpha": arr(&rows.iter().map(|r| r.1).collect::<Vec<_>>()),
                "innovation": arr(&rows.iter().map(|r| r.2).collect::<Vec<_>>()),
                "variance": arr(&rows.iter().map(|r| r.3).collect::<Vec<_>>()),
            }))
        }
        "streaming.rolling_zscore" => {
            let mut z = RollingZScore::new(a["n"].as_u64().unwrap_or(1) as usize);
            let ys: Vec<f64> = f64s(a, "values")?.iter().map(|x| z.update(*x)).collect();
            Ok(json!({"values": arr(&ys)}))
        }
        "spectral.periodogram" => {
            let (f, p) = spectral::periodogram(
                &f64s(a, "values")?,
                num(a, "fs", 1.0),
                a.get("detrend")
                    .and_then(|v| v.as_str())
                    .unwrap_or("linear"),
            );
            Ok(json!({"frequency": arr(&f), "power": arr(&p)}))
        }
        "spectral.welch" => {
            let (f, p) = spectral::welch(
                &f64s(a, "values")?,
                num(a, "fs", 1.0),
                a.get("nperseg").and_then(|v| v.as_u64()).unwrap_or(256) as usize,
                "linear",
                false,
            );
            Ok(json!({"frequency": arr(&f), "power": arr(&p)}))
        }
        "spectral.dominant_period" => {
            let v = spectral::dominant_period(
                &f64s(a, "values")?,
                num(a, "min_period", 4.0),
                a.get("max_period").and_then(|v| v.as_f64()),
            );
            Ok(json!({"value": numv(v)}))
        }
        "spectral.butter_lowpass" => {
            let (b, aa) = butter_lowpass(
                a["cutoff_period"].as_f64().unwrap_or(20.0),
                a.get("order").and_then(|v| v.as_u64()).unwrap_or(2) as usize,
            )
            .map_err(val)?;
            Ok(json!({"b": arr(&b), "a": arr(&aa)}))
        }
        "spectral.zero_phase" => {
            let y = spectral::zero_phase(&f64s(a, "values")?, &f64s(a, "b")?, &f64s(a, "a")?)
                .map_err(val)?;
            Ok(json!({"values": arr(&y)}))
        }
        "spectral.group_delay" => {
            let (w, gd) = spectral::group_delay(
                &f64s(a, "b")?,
                &f64s_or(a, "a", &[1.0]),
                a.get("n").and_then(|v| v.as_u64()).unwrap_or(512) as usize,
            );
            Ok(json!({"frequency": arr(&w), "group_delay": arr(&gd)}))
        }
        "spectral.wavelet_denoise" => {
            let y = spectral::wavelet_denoise_series(
                &f64s(a, "values")?,
                a.get("wavelet").and_then(|v| v.as_str()).unwrap_or("db4"),
                a.get("level").and_then(|v| v.as_u64()).map(|n| n as usize),
                a.get("mode").and_then(|v| v.as_str()).unwrap_or("soft"),
            )
            .map_err(val)?;
            Ok(json!({"values": arr(&y)}))
        }
        "spectral.wavelet_mra" => {
            let parts = spectral::wavelet_mra_series(
                &f64s(a, "values")?,
                a.get("wavelet").and_then(|v| v.as_str()).unwrap_or("db4"),
                a.get("level").and_then(|v| v.as_u64()).unwrap_or(4) as usize,
            )
            .map_err(val)?;
            let comps: Vec<Value> = parts
                .into_iter()
                .map(|(n, v)| json!({"name": n, "values": arr(&v)}))
                .collect();
            Ok(json!({"components": comps}))
        }
        "spectral.hilbert_phase" => {
            let (amp, ph, per) = spectral::hilbert_phase(&f64s(a, "values")?);
            Ok(json!({"amplitude": arr(&amp), "phase": arr(&ph), "period": arr(&per)}))
        }
        "spectral.rolling_causal" => {
            let b = f64s(a, "b")?;
            let aa = f64s(a, "a")?;
            let window = a["window"].as_u64().unwrap_or(1) as usize;
            let mp = a
                .get("min_periods")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            let y = spectral::rolling_causal(&f64s(a, "values")?, window, mp, |seg| {
                spectral::zero_phase(seg, &b, &aa).unwrap_or_default()
            });
            Ok(json!({"values": arr(&y)}))
        }
        "signals.compute" => {
            let s = signal_from(a)?;
            let close = f64s(a, "close")?;
            let frame = s.compute(&close).map_err(val)?;
            let mut features = Map::new();
            for (k, v) in &frame.features {
                features.insert(k.clone(), arr(v));
            }
            let mut out = json!({"direction": arr(&frame.direction), "score": arr(&frame.score), "features": features});
            if let Some(idx) = a.get("index") {
                out["index"] = idx.clone();
            }
            Ok(out)
        }
        "strategies.compute" => {
            let close = f64s(a, "close")?;
            let name = a["name"].as_str().unwrap_or("");
            let params = params_of(a.get("params"));
            let y = match name {
                "buy_and_hold" => strategies::buy_and_hold(&close),
                "sma_trend" => strategies::sma_trend(
                    &close,
                    params.first().map(|p| p.as_usize()).unwrap_or(200),
                ),
                "kalman_slope" => {
                    let (q, s) = pair_f(&params, 1e-4, 1e-6);
                    strategies::kalman_slope(&close, q, s)
                }
                _ => {
                    let (f, s) = pair_u(&params, 20, 100);
                    strategies::ema_cross(&close, f, s)
                }
            };
            Ok(json!({"index": a.get("index").cloned().unwrap_or(Value::Null), "values": arr(&y)}))
        }
        "backtest.run_signal" => {
            let close = f64s(a, "close")?;
            let signal = f64s(a, "signal")?;
            let idx = strings(a, "index");
            let res = run_signal(
                &close,
                &signal,
                a.get("name").and_then(|v| v.as_str()).unwrap_or("strategy"),
                num(a, "cost_bps", 5.0),
                &idx,
            );
            Ok(bt_body(&res))
        }
        "backtest.walk_forward" => {
            let close = f64s(a, "close")?;
            let idx = strings(a, "index");
            let grid = a["grid"]
                .as_array()
                .unwrap_or(&vec![])
                .iter()
                .map(|p| {
                    let xs = p.as_array().cloned().unwrap_or_default();
                    (
                        xs.first().and_then(|v| v.as_f64()).unwrap_or(0.0),
                        xs.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0),
                    )
                })
                .collect::<Vec<_>>();
            let (res, chosen) = backtest::walk_forward(
                &close,
                &idx,
                a.get("family")
                    .and_then(|v| v.as_str())
                    .unwrap_or("ema_cross"),
                &grid,
                a.get("train").and_then(|v| v.as_u64()).unwrap_or(504) as usize,
                a.get("test").and_then(|v| v.as_u64()).unwrap_or(126) as usize,
                num(a, "cost_bps", 5.0),
                a.get("name").and_then(|v| v.as_str()).unwrap_or("wf"),
            )
            .map_err(val)?;
            let mut body = bt_body(&res);
            body["chosen"] = Value::Array(
                chosen
                    .into_iter()
                    .map(|(i, p0, p1)| json!({"index": i, "params": [p0, p1]}))
                    .collect(),
            );
            Ok(body)
        }
        "backtest.assert_causal" => {
            let close = f64s(a, "close")?;
            let name = a
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("ema_cross");
            let params = params_of(a.get("params"));
            backtest::assert_causal(
                |c| match name {
                    "sma_trend" => strategies::sma_trend(
                        c,
                        params.first().map(|p| p.as_usize()).unwrap_or(200),
                    ),
                    "kalman_slope" => {
                        let (q, s) = pair_f(&params, 1e-4, 1e-6);
                        strategies::kalman_slope(c, q, s)
                    }
                    "buy_and_hold" => strategies::buy_and_hold(c),
                    "lookahead" => {
                        let mut y = vec![0.0; c.len()];
                        for i in 0..c.len().saturating_sub(1) {
                            y[i] = if c[i + 1] > c[i] { 1.0 } else { 0.0 };
                        }
                        y
                    }
                    _ => {
                        let (f, s) = pair_u(&params, 20, 100);
                        strategies::ema_cross(c, f, s)
                    }
                },
                &close,
                a.get("n_check").and_then(|v| v.as_u64()).unwrap_or(5) as usize,
                a.get("seed").and_then(|v| v.as_u64()).unwrap_or(0),
            )
            .map_err(|e| CliError::Assertion(e.to_string()))?;
            Ok(json!({"causal": true}))
        }
        "bars.time" | "bars.tick" | "bars.volume" | "bars.dollar" => bars_op(op, a),
        "costs.apply" => {
            let cm = cost_model(a);
            let dpos = f64s_or_empty(a, "dpos");
            let vol = a
                .get("vol")
                .and_then(|v| v.as_array())
                .map(|_| f64s(a, "vol").unwrap_or_default());
            let pos = f64s_or_empty(a, "position");
            Ok(json!({
                "per_side_bps": cm.per_side_bps(),
                "trade_cost": arr(&cm.trade_cost(&dpos, vol.as_deref())),
                "holding_cost": arr(&cm.holding_cost(&pos)),
            }))
        }
        "engine.simulate" => {
            let close = f64s(a, "close")?;
            let target = f64s(a, "target")?;
            let idx = strings(a, "index");
            let r = engine::simulate(
                &close,
                &target,
                &cost_from_nested(a),
                a.get("delay").and_then(|v| v.as_u64()).unwrap_or(1) as usize,
                a.get("name").and_then(|v| v.as_str()).unwrap_or("strategy"),
                &idx,
            )
            .map_err(val)?;
            Ok(sim_body(&r))
        }
        "engine.run" => {
            let close = f64s(a, "close")?;
            let sig = signal_from(a.get("signal").unwrap_or(&json!({})))?;
            let idx = strings(a, "index");
            let r = engine::run(
                &close,
                &sig,
                a.get("mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("long_flat"),
                &cost_from_nested(a),
                &sizing_from(a),
                a.get("delay").and_then(|v| v.as_u64()).unwrap_or(1) as usize,
                &idx,
            )
            .map_err(val)?;
            Ok(sim_body(&r))
        }
        "engine.walk_forward" => engine_wf(a),
        "engine.target_position" => {
            let d = f64s(a, "direction")?;
            let scale = if let Some(arr) = a.get("scale").and_then(|v| v.as_array()) {
                arr.iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect()
            } else {
                vec![a.get("scale").and_then(|v| v.as_f64()).unwrap_or(1.0)]
            };
            let y = engine::target_position(
                &d,
                a.get("mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("long_flat"),
                &scale,
            )
            .map_err(val)?;
            Ok(json!({"values": arr(&y)}))
        }
        "engine.sizing_scale" => {
            let close = f64s(a, "close")?;
            let y = sizing_from(a).scale(&close).map_err(val)?;
            Ok(json!({"values": arr(&y)}))
        }
        "engine.assert_causal" => {
            let close = f64s(a, "close")?;
            let sig = signal_from(a)?;
            let lookahead = a
                .get("lookahead")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            engine::assert_causal(
                |c| {
                    if lookahead {
                        let mut y = vec![0.0; c.len()];
                        for i in 0..c.len().saturating_sub(1) {
                            y[i] = riaguard::num::nsign(c[i + 1] - c[i]);
                        }
                        // flatten as direction, score pairs? Python returns a 2d array flattened by allclose on the array.
                        // The test passes a 2-column matrix. allclose is elementwise on the ndarray which is row-major.
                        // Our engine assert compares 1d. For parity of the boolean, causal signals return true.
                        y
                    } else {
                        let frame = sig.compute(c).unwrap_or_else(|_| signals::buy_and_hold(c));
                        let mut flat = Vec::with_capacity(frame.direction.len() * 2);
                        for i in 0..frame.direction.len() {
                            flat.push(frame.direction[i]);
                            flat.push(frame.score[i]);
                        }
                        flat
                    }
                },
                &close,
                a.get("n_check").and_then(|v| v.as_u64()).unwrap_or(4) as usize,
                a.get("seed").and_then(|v| v.as_u64()).unwrap_or(0),
                a.get("perturb").and_then(|v| v.as_bool()).unwrap_or(true),
            )
            .map_err(|e| CliError::Assertion(e.to_string()))?;
            Ok(json!({"causal": true}))
        }
        "explain.alerts" => alerts(a),
        "explain.config_hash" => {
            Ok(json!({"config_hash": config_hash(a.get("config").unwrap_or(&Value::Null))}))
        }
        "explain.write_jsonl" => {
            let records = a
                .get("records")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let path = explain::write_jsonl(
                &records,
                std::path::Path::new(a["path"].as_str().unwrap_or("alerts.jsonl")),
            )
            .map_err(val)?;
            Ok(json!({"path": path.display().to_string()}))
        }
        "metrics.sharpe" => Ok(
            json!({"value": numv(metrics::sharpe(&f64s(a, "returns")?, num(a, "periods_per_year", 252.0), num(a, "rf", 0.0)))}),
        ),
        "metrics.sortino" => Ok(
            json!({"value": numv(metrics::sortino(&f64s(a, "returns")?, num(a, "periods_per_year", 252.0), num(a, "mar", 0.0)))}),
        ),
        "metrics.cagr" => Ok(
            json!({"value": numv(metrics::cagr(&f64s(a, "returns")?, num(a, "periods_per_year", 252.0)))}),
        ),
        "metrics.max_drawdown" => {
            Ok(json!({"value": numv(metrics::max_drawdown(&f64s(a, "returns")?))}))
        }
        "metrics.max_drawdown_duration" => {
            Ok(json!({"value": metrics::max_drawdown_duration(&f64s(a, "returns")?)}))
        }
        "metrics.calmar" => Ok(
            json!({"value": numv(metrics::calmar(&f64s(a, "returns")?, num(a, "periods_per_year", 252.0)))}),
        ),
        "metrics.hit_rate" => {
            let pos = a
                .get("position")
                .and_then(|v| v.as_array())
                .map(|_| f64s(a, "position").unwrap_or_default());
            Ok(json!({"value": numv(metrics::hit_rate(&f64s(a, "returns")?, pos.as_deref()))}))
        }
        "metrics.turnover" => Ok(
            json!({"value": numv(metrics::turnover(&f64s(a, "position")?, num(a, "periods_per_year", 252.0)))}),
        ),
        "metrics.exposure" => Ok(json!({"value": numv(metrics::exposure(&f64s(a, "position")?))})),
        "metrics.psr" => Ok(
            json!({"value": numv(metrics::probabilistic_sharpe_ratio(&f64s(a, "returns")?, num(a, "sr_benchmark", 0.0)))}),
        ),
        "metrics.expected_max_sharpe" => Ok(
            json!({"value": numv(metrics::expected_max_sharpe(a["n_trials"].as_i64().unwrap_or(1), a["var_sr"].as_f64().unwrap_or(0.0)))}),
        ),
        "metrics.dsr" => {
            let trials = a
                .get("trial_sharpes")
                .and_then(|v| v.as_array())
                .map(|_| f64s(a, "trial_sharpes").unwrap_or_default());
            let var = a
                .get("var_trial_sr")
                .and_then(|v| if v.is_null() { None } else { v.as_f64() });
            Ok(
                json!({"value": numv(metrics::deflated_sharpe_ratio(&f64s(a, "returns")?, a["n_trials"].as_i64().unwrap_or(1), var, trials.as_deref()))}),
            )
        }
        "metrics.pbo" => {
            let rows = a["rows"]
                .as_array()
                .ok_or_else(|| CliError::Value("rows required".into()))?;
            let matrix: Vec<Vec<f64>> = rows
                .iter()
                .map(|r| {
                    r.as_array()
                        .unwrap_or(&vec![])
                        .iter()
                        .map(|v| v.as_f64().unwrap_or(f64::NAN))
                        .collect()
                })
                .collect();
            let p = metrics::pbo_cscv(
                &matrix,
                a.get("n_splits").and_then(|v| v.as_u64()).unwrap_or(10) as usize,
            )
            .map_err(val)?;
            Ok(
                json!({"pbo": p.pbo, "n_combinations": p.n_combinations, "median_logit": p.median_logit}),
            )
        }
        "metrics.summary" => {
            let pos = a
                .get("position")
                .and_then(|v| v.as_array())
                .map(|_| f64s(a, "position").unwrap_or_default());
            Ok(summary_json(
                &metrics::summary(
                    &f64s(a, "returns")?,
                    pos.as_deref(),
                    num(a, "periods_per_year", 252.0),
                ),
                None,
                None,
            ))
        }
        "metrics.drawdown" => Ok(json!({"values": arr(&metrics::drawdown(&f64s(a, "returns")?))})),
        "metrics.equity_curve" => {
            Ok(json!({"values": arr(&metrics::equity_curve(&f64s(a, "returns")?))}))
        }
        "splits.walk_forward" => {
            let folds = splits::walk_forward_splits(
                a["n"].as_u64().unwrap_or(0) as usize,
                a["train"].as_u64().unwrap_or(0) as usize,
                a["test"].as_u64().unwrap_or(0) as usize,
                a.get("step").and_then(|v| v.as_u64()).map(|n| n as usize),
                a.get("expanding")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                a.get("gap").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            )
            .map_err(val)?;
            Ok(
                json!({"folds": folds.into_iter().map(|(tr, te)| json!({"train": tr, "test": te})).collect::<Vec<_>>()}),
            )
        }
        "splits.purged_kfold" => {
            let folds = splits::purged_kfold(
                a["n"].as_u64().unwrap_or(0) as usize,
                a.get("k").and_then(|v| v.as_u64()).unwrap_or(5) as usize,
                a.get("purge").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                a.get("embargo").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            )
            .map_err(val)?;
            Ok(
                json!({"folds": folds.into_iter().map(|(tr, te)| json!({"train": tr, "test": te})).collect::<Vec<_>>()}),
            )
        }
        "quality.check_bars" => check_bars(a),
        "quality.clean_bars" => clean_bars(a),
        "quality.expected_sessions" => {
            let s = parse_naive_date(a["start"].as_str().unwrap_or("")).map_err(val)?;
            let e = parse_naive_date(a["end"].as_str().unwrap_or("")).map_err(val)?;
            let days = expected_sessions(s, e);
            Ok(
                json!({"dates": days.iter().map(|d| d.format("%Y-%m-%d").to_string()).collect::<Vec<_>>()}),
            )
        }
        "quality.bad_ticks" => {
            let flags = quality::bad_ticks(
                &f64s(a, "close")?,
                num(a, "z", 12.0),
                a.get("window").and_then(|v| v.as_u64()).unwrap_or(50) as usize,
            );
            Ok(json!({"flags": flags}))
        }
        "quality.adjust_for_splits" => adjust(a),
        "quality.regular_session" => {
            let idx = timestamps(a, "index")?;
            let keep = quality::regular_session(
                &idx,
                a.get("start").and_then(|v| v.as_str()).unwrap_or("09:30"),
                a.get("end").and_then(|v| v.as_str()).unwrap_or("16:00"),
            );
            let price = f64s_or_empty(a, "price");
            let mut out_i = Vec::new();
            let mut out_p = Vec::new();
            for (i, k) in keep.iter().enumerate() {
                if *k {
                    out_i.push(iso(idx[i]));
                    if i < price.len() {
                        out_p.push(price[i]);
                    }
                }
            }
            Ok(json!({"index": out_i, "price": arr(&out_p)}))
        }
        "data.synthetic_prices" => {
            let df = data::synthetic_prices(
                a.get("n").and_then(|v| v.as_u64()).unwrap_or(32) as usize,
                a.get("seed").and_then(|v| v.as_u64()).unwrap_or(0),
                num(a, "mu", 0.0003),
                num(a, "sigma", 0.012),
                num(a, "cycle_period", 60.0),
                num(a, "cycle_amp", 0.0),
                a.get("start")
                    .and_then(|v| v.as_str())
                    .unwrap_or("2018-01-01"),
            )
            .map_err(val)?;
            Ok(ohlcv_json(&df))
        }
        "data.synthetic_ticks" => {
            let t = data::synthetic_ticks(
                a.get("n").and_then(|v| v.as_u64()).unwrap_or(32) as usize,
                a.get("seed").and_then(|v| v.as_u64()).unwrap_or(0),
                a.get("start")
                    .and_then(|v| v.as_str())
                    .unwrap_or("2024-01-02 14:30"),
                num(a, "mean_gap_s", 1.5),
                num(a, "sigma", 0.0002),
            )
            .map_err(val)?;
            Ok(
                json!({"index": t.index.iter().map(|x| data::format_pandas_iso(*x)).collect::<Vec<_>>(), "price": arr(&t.price), "size": arr(&t.size)}),
            )
        }
        "data.load_csv" => {
            let df = data::load_csv(
                std::path::Path::new(a["path"].as_str().unwrap_or("")),
                a.get("time_col").and_then(|v| v.as_str()),
            )
            .map_err(val)?;
            Ok(ohlcv_json(&df))
        }
        "data.fetch" => {
            let (df, src) = data::fetch_with_fallback(
                a.get("ticker").and_then(|v| v.as_str()).unwrap_or("SPY"),
                a.get("start")
                    .and_then(|v| v.as_str())
                    .unwrap_or("2015-01-01"),
                a.get("allow_network")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                a.get("fallback").and_then(|v| v.as_bool()).unwrap_or(true),
            )
            .map_err(val)?;
            Ok(json!({"frame": ohlcv_json(&df), "source": src}))
        }
        "plugins.list" => Ok(json!({"names": []})),
        other => Err(CliError::Unsupported(format!("unknown op {other:?}"))),
    }
}

fn ai_op(op: &str, a: &Value) -> Result<Value, CliError> {
    let enabled = matches!(
        std::env::var("RIAGUARD_AI").unwrap_or_default().as_str(),
        "on" | "1" | "true" | "TRUE"
    );
    if op == "ai.status" {
        return Ok(json!({"enabled": enabled, "engine": "rust"}));
    }
    if !enabled {
        return Err(CliError::Disabled("AI is disabled. Set RIAGUARD_AI=on to draft explanations. Analysis ops are unaffected.".into()));
    }
    let _ = a;
    Err(CliError::Value("AI is enabled but this process has no model backend wired in the request. Use the library with a mock or set RIAGUARD_AI_BASE_URL and call riaguard-ai.".into()))
}

fn alerts(a: &Value) -> Result<Value, CliError> {
    let spec = a.get("signal").unwrap_or(a);
    let s = signal_from(spec)?;
    let close = f64s(a, "close")?;
    let idx = strings(a, "index");
    let extra = a
        .get("config")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let recs = explain::alerts_from_signal(
        a.get("symbol").and_then(|v| v.as_str()).unwrap_or("SYN"),
        &s,
        &close,
        &idx,
        &extra,
        None,
        a.get("lookback_inputs")
            .and_then(|v| v.as_u64())
            .unwrap_or(5) as usize,
    )
    .map_err(val)?;
    Ok(json!({"alerts": recs}))
}

fn engine_wf(a: &Value) -> Result<Value, CliError> {
    let close = f64s(a, "close")?;
    let idx = strings(a, "index");
    let mut cands = Vec::new();
    for c in a["candidates"].as_array().cloned().unwrap_or_default() {
        cands.push(signal_from(&c)?);
    }
    let (res, chosen) = engine::walk_forward(
        &close,
        &idx,
        &cands,
        a.get("train").and_then(|v| v.as_u64()).unwrap_or(756) as usize,
        a.get("test").and_then(|v| v.as_u64()).unwrap_or(126) as usize,
        a.get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("long_flat"),
        &cost_from_nested(a),
        &sizing_from(a),
        a.get("delay").and_then(|v| v.as_u64()).unwrap_or(1) as usize,
        a.get("gap").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
        a.get("expanding")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        a.get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("walk_forward"),
    )
    .map_err(val)?;
    let mut body = sim_body(&res);
    body["chosen"] = Value::Array(chosen.into_iter().map(|c| json!({"test_start": c.test_start, "test_end": c.test_end, "chosen": c.chosen, "train_score": numv(c.train_score)})).collect());
    Ok(body)
}

fn bars_op(op: &str, a: &Value) -> Result<Value, CliError> {
    let idx = timestamps(a, "index")?;
    let price = f64s(a, "price")?;
    let size = f64s(a, "size")?;
    let bars = match op {
        "bars.time" => bars::time_bars(
            &idx,
            &price,
            &size,
            a.get("freq").and_then(|v| v.as_str()).unwrap_or("1min"),
        )
        .map_err(val)?,
        "bars.tick" => bars::tick_bars(
            &idx,
            &price,
            &size,
            a["n_ticks"].as_u64().unwrap_or(1) as usize,
        ),
        "bars.volume" => {
            bars::volume_bars(&idx, &price, &size, a["threshold"].as_f64().unwrap_or(1.0))
        }
        _ => bars::dollar_bars(&idx, &price, &size, a["threshold"].as_f64().unwrap_or(1.0)),
    };
    let mut obj = json!({
        "index": bars.index.iter().copied().map(iso).collect::<Vec<_>>(),
        "open": arr(&bars.open),
        "high": arr(&bars.high),
        "low": arr(&bars.low),
        "close": arr(&bars.close),
        "volume": arr(&bars.volume),
        "ticks": arr(&bars.ticks),
    });
    if op != "bars.time" {
        obj["dollar"] = arr(&bars.dollar);
        obj["vwap"] = arr(&bars.vwap);
    }
    let _ = parse_step_seconds;
    Ok(obj)
}

fn check_bars(a: &Value) -> Result<Value, CliError> {
    let idx = timestamps(a, "index")?;
    let open = f64s(a, "open")?;
    let high = f64s(a, "high")?;
    let low = f64s(a, "low")?;
    let close = f64s(a, "close")?;
    let volume = f64s(a, "volume")?;
    let splits_v = a
        .get("splits")
        .and_then(|v| v.as_array())
        .map(|_| f64s(a, "splits").unwrap_or_default());
    let div_v = a
        .get("dividends")
        .and_then(|v| v.as_array())
        .map(|_| f64s(a, "dividends").unwrap_or_default());
    let rep = quality::check_bars(
        Bars {
            index: &idx,
            open: &open,
            high: &high,
            low: &low,
            close: &close,
            volume: &volume,
            splits: splits_v.as_deref(),
            dividends: div_v.as_deref(),
        },
        a.get("daily").and_then(|v| v.as_bool()).unwrap_or(true),
    );
    let mut splits_map = Map::new();
    for (k, v) in &rep.split_events {
        splits_map.insert(k.clone(), json!(v));
    }
    Ok(json!({
        "rows": rep.rows,
        "duplicate_timestamps": rep.duplicate_timestamps,
        "non_monotonic": rep.non_monotonic,
        "nan_rows": rep.nan_rows,
        "non_positive_price": rep.non_positive_price,
        "ohlc_inconsistent": rep.ohlc_inconsistent,
        "negative_volume": rep.negative_volume,
        "suspect_bad_ticks": rep.suspect_bad_ticks,
        "missing_sessions": rep.missing_sessions,
        "unexpected_sessions": rep.unexpected_sessions,
        "ok": rep.ok,
    }))
}

fn clean_bars(a: &Value) -> Result<Value, CliError> {
    let idx = timestamps(a, "index")?;
    let (index, open, high, low, close, volume) = quality::clean_bars(
        &idx,
        &f64s(a, "open")?,
        &f64s(a, "high")?,
        &f64s(a, "low")?,
        &f64s(a, "close")?,
        &f64s(a, "volume")?,
        a.get("drop_bad_ticks")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
    );
    Ok(json!({
        "index": index.iter().copied().map(iso).collect::<Vec<_>>(),
        "open": arr(&open), "high": arr(&high), "low": arr(&low), "close": arr(&close), "volume": arr(&volume),
    }))
}

fn adjust(a: &Value) -> Result<Value, CliError> {
    let splits = f64s(a, "splits")?;
    let (o, h, l, c, v) = quality::adjust_for_splits(
        &f64s(a, "open")?,
        &f64s(a, "high")?,
        &f64s(a, "low")?,
        &f64s(a, "close")?,
        &f64s(a, "volume")?,
        &splits,
    );
    Ok(json!({
        "index": a.get("index").cloned().unwrap_or(Value::Null),
        "open": arr(&o), "high": arr(&h), "low": arr(&l), "close": arr(&c), "volume": arr(&v), "splits": arr(&splits),
    }))
}

fn bt_body(res: &riaguard::backtest::ResultSeries) -> Value {
    let stats = res.stats(252.0);
    let stats_v = if let Some(s) = stats {
        json!({
            "strategy": s.strategy,
            "CAGR": numv(s.cagr),
            "vol": numv(s.vol),
            "Sharpe": numv(s.sharpe),
            "maxDD": numv(s.max_dd),
            "turnover/yr": numv(s.turnover_per_year),
            "exposure": numv(s.exposure),
        })
    } else {
        json!({})
    };
    json!({
        "name": res.name,
        "equity": arr(&res.equity),
        "returns": arr(&res.returns),
        "position": arr(&res.position),
        "index": res.index,
        "stats": stats_v,
    })
}

fn sim_body(r: &riaguard::engine::SimResult) -> Value {
    let (s, drag) = r.stats(252.0);
    let stats = summary_json(&s, Some(&r.name), Some(drag));
    json!({
        "name": r.name,
        "returns": arr(&r.returns),
        "gross": arr(&r.gross),
        "costs": arr(&r.costs),
        "position": arr(&r.position),
        "index": r.index,
        "equity": arr(&r.equity()),
        "stats": stats,
    })
}

fn summary_json(s: &Summary, strategy: Option<&str>, drag: Option<f64>) -> Value {
    let mut m = Map::new();
    if let Some(name) = strategy {
        m.insert("strategy".into(), json!(name));
    }
    m.insert("CAGR".into(), numv(s.cagr));
    m.insert("vol".into(), numv(s.vol));
    m.insert("Sharpe".into(), numv(s.sharpe));
    m.insert("Sortino".into(), numv(s.sortino));
    m.insert("Calmar".into(), numv(s.calmar));
    m.insert("maxDD".into(), numv(s.max_dd));
    m.insert("maxDD_bars".into(), json!(s.max_dd_bars));
    m.insert("hit_rate".into(), numv(s.hit_rate));
    m.insert("PSR0".into(), numv(s.psr0));
    if let Some(t) = s.turnover {
        m.insert("turnover".into(), numv(t));
    }
    if let Some(e) = s.exposure {
        m.insert("exposure".into(), numv(e));
    }
    if let Some(d) = drag {
        m.insert("cost_drag_bps_yr".into(), numv(d));
    }
    Value::Object(m)
}

fn ohlcv_json(df: &data::Ohlcv) -> Value {
    json!({
        "index": df.index.iter().copied().map(iso).collect::<Vec<_>>(),
        "open": arr(&df.open),
        "high": arr(&df.high),
        "low": arr(&df.low),
        "close": arr(&df.close),
        "volume": arr(&df.volume),
    })
}

fn signal_from(a: &Value) -> Result<Signal, CliError> {
    let name = a.get("name").and_then(|v| v.as_str()).unwrap_or("");
    Signal::make(
        name,
        params_of(a.get("params")),
        a.get("kind").and_then(|v| v.as_str()),
    )
    .map_err(val)
}

fn params_of(v: Option<&Value>) -> Vec<Param> {
    let Some(arr) = v.and_then(|v| v.as_array()) else {
        return vec![];
    };
    arr.iter()
        .map(|n| {
            let s = n.to_string();
            if s.contains('.') || s.contains('e') || s.contains('E') {
                Param::Float(n.as_f64().unwrap_or(f64::NAN))
            } else if let Some(i) = n.as_i64() {
                Param::Int(i)
            } else {
                Param::Float(n.as_f64().unwrap_or(f64::NAN))
            }
        })
        .collect()
}

fn pair_u(p: &[Param], d0: usize, d1: usize) -> (usize, usize) {
    (
        p.first().map(|x| x.as_usize()).unwrap_or(d0),
        p.get(1).map(|x| x.as_usize()).unwrap_or(d1),
    )
}
fn pair_f(p: &[Param], d0: f64, d1: f64) -> (f64, f64) {
    (
        p.first().map(|x| x.as_f64()).unwrap_or(d0),
        p.get(1).map(|x| x.as_f64()).unwrap_or(d1),
    )
}

fn cost_model(a: &Value) -> CostModel {
    CostModel::new(
        num(a, "commission_bps", 1.0),
        num(a, "half_spread_bps", 1.0),
        num(a, "slippage_bps", 2.0),
        num(a, "vol_slippage_k", 0.0),
        num(a, "borrow_bps_per_year", 0.0),
        num(a, "periods_per_year", 252.0),
    )
}

fn cost_from_nested(a: &Value) -> CostModel {
    if let Some(c) = a.get("costs").filter(|v| v.is_object()) {
        cost_model(c)
    } else {
        CostModel::default()
    }
}

fn sizing_from(a: &Value) -> Sizing {
    let empty = json!({});
    let s = a.get("sizing").unwrap_or(&empty);
    Sizing {
        method: s
            .get("method")
            .and_then(|v| v.as_str())
            .unwrap_or("unit")
            .to_string(),
        target_vol: s.get("target_vol").and_then(|v| v.as_f64()).unwrap_or(0.10),
        vol_span: s.get("vol_span").and_then(|v| v.as_u64()).unwrap_or(60) as usize,
        max_leverage: s
            .get("max_leverage")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0),
        periods_per_year: s
            .get("periods_per_year")
            .and_then(|v| v.as_f64())
            .unwrap_or(252.0),
    }
}

fn f64s(a: &Value, key: &str) -> Result<Vec<f64>, CliError> {
    let arr = a
        .get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| CliError::Value(format!("missing {key}")))?;
    Ok(arr
        .iter()
        .map(|v| {
            if v.is_null() {
                f64::NAN
            } else {
                v.as_f64().unwrap_or(f64::NAN)
            }
        })
        .collect())
}
fn f64s_or(a: &Value, key: &str, default: &[f64]) -> Vec<f64> {
    f64s(a, key).unwrap_or_else(|_| default.to_vec())
}
fn f64s_or_empty(a: &Value, key: &str) -> Vec<f64> {
    f64s(a, key).unwrap_or_default()
}
fn strings(a: &Value, key: &str) -> Vec<String> {
    a.get(key)
        .and_then(|v| v.as_array())
        .map(|xs| {
            xs.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default()
}
fn timestamps(a: &Value, key: &str) -> Result<Vec<DateTime<Utc>>, CliError> {
    strings(a, key)
        .iter()
        .map(|s| parse_ts(s).map_err(val))
        .collect()
}
fn num(a: &Value, key: &str, default: f64) -> f64 {
    a.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
}
fn numv(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        Value::Null
    }
}
fn arr(xs: &[f64]) -> Value {
    Value::Array(xs.iter().copied().map(numv).collect())
}
fn iso(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(chrono::SecondsFormat::Secs, false)
}
fn val(e: impl ToString) -> CliError {
    CliError::Value(e.to_string())
}
fn ok(op: &str, result: Value) -> Value {
    json!({"contract": CONTRACT, "ok": true, "op": op, "engine": "rust", "version": VERSION, "result": result})
}
fn err(op: Option<&str>, typ: &str, message: &str) -> Value {
    json!({"contract": CONTRACT, "ok": false, "op": op, "engine": "rust", "version": VERSION, "error": {"type": typ, "message": message}})
}

// silence unused import if the compiler keeps Fir
#[allow(dead_code)]
fn _types(f: Fir, i: Iir, k: KalmanLocalLinearTrend) -> (Fir, Iir, KalmanLocalLinearTrend) {
    (f, i, k)
}
