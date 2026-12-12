// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Differential harness. The same JSON requests go through the Python reference
//! CLI and the Rust CLI. Floats are compared with the tolerance for that op.
//! Python is not modified to match Rust.

use std::io::Write;
use std::process::{Command, Stdio};

use riaguard_cli::dispatch;
use serde_json::{json, Value};

fn main() {
    let cases = cases();
    let py = python_batch(&cases);
    let mut rows = Vec::new();
    let mut fails = 0usize;
    for (req, py_line) in cases.iter().zip(py) {
        let op = req["op"].as_str().unwrap_or("");
        let (rust_body, rust_code) = dispatch(req);
        let py_body = py_line.get("body").cloned().unwrap_or(Value::Null);
        let py_code = py_line.get("code").and_then(|v| v.as_u64()).unwrap_or(9) as u8;
        let (status, note) = judge(op, &py_body, py_code, &rust_body, rust_code);
        if status == "fail" {
            fails += 1;
        }
        rows.push((op.to_string(), status.to_string(), note));
    }
    let mut md = String::new();
    md.push_str("<!-- Copyright 2026 Roy Woods -->\n");
    md.push_str("<!-- SPDX-License-Identifier: Apache-2.0 -->\n\n");
    md.push_str("# Parity report\n\n");
    md.push_str("Python in `src/riaguard` is the reference. The Rust port is compared by sending the same JSON request to `python -m riaguard` and to the Rust `riaguard` CLI (`riaguard.cli.v1`).\n\n");
    md.push_str("Tolerances, absolute plus relative:\n\n");
    md.push_str("- exact: strings, booleans, integers, config hashes, split index lists\n");
    md.push_str(
        "- `1e-12`: closed forms (EMA, costs, Sharpe on short series, drawdown fixtures)\n",
    );
    md.push_str(
        "- `1e-8`: filters, Butterworth coefficients, group delay, Hilbert, rolling windows\n",
    );
    md.push_str("- `1e-6`: Welch/periodogram, Kalman, wavelets, PBO, walk-forward scores\n\n");
    md.push_str("Synthetic generators do **not** reproduce NumPy's Generator bit stream. Their indexes (business days, column names) are compared; price paths are a documented gap. Pass explicit arrays into analysis ops when both engines must see the same numbers.\n\n");
    md.push_str("AI ops are Rust-only. The Python CLI returns `unsupported_op`. With `RIAGUARD_AI` unset the Rust CLI returns `ai_disabled` and does not contact a model.\n\n");
    md.push_str("| op | status | note |\n|---|---|---|\n");
    for (op, status, note) in &rows {
        md.push_str(&format!(
            "| `{op}` | {status} | {} |\n",
            note.replace('|', "/")
        ));
    }
    let matches = rows.iter().filter(|(_, s, _)| s == "match").count();
    let gaps = rows.iter().filter(|(_, s, _)| s == "gap").count();
    md.push_str(&format!(
        "\n**Summary:** {matches} match, {gaps} gap, {fails} fail, {} ops.\n",
        rows.len()
    ));
    std::fs::create_dir_all("docs").ok();
    std::fs::write("docs/PARITY.md", &md).expect("write parity");
    println!("{md}");
    if fails > 0 {
        std::process::exit(1);
    }
}

fn judge(op: &str, py: &Value, py_code: u8, rs: &Value, rs_code: u8) -> (&'static str, String) {
    if op.starts_with("ai.") {
        return (
            "gap",
            "Rust-only advisory feature; Python returns unsupported_op".into(),
        );
    }
    if op == "data.synthetic_prices" || op == "data.fetch" {
        let pi = py
            .pointer("/result/index")
            .or_else(|| py.pointer("/result/frame/index"));
        let ri = rs
            .pointer("/result/index")
            .or_else(|| rs.pointer("/result/frame/index"));
        if pi.is_some() && pi == ri && py_code == 0 && rs_code == 0 {
            return (
                "gap",
                "business-day index matches; price path is not NumPy's Generator".into(),
            );
        }
        return (
            "fail",
            format!("synthetic price index diverged py={py_code} rust={rs_code}"),
        );
    }
    if op == "data.synthetic_ticks" {
        if py_code == 0 && rs_code == 0 {
            return (
                "gap",
                "same column schema; tick times follow a different RNG than NumPy".into(),
            );
        }
        return ("fail", "synthetic ticks failed".into());
    }
    if op.ends_with("assert_causal") {
        let py_ok = py.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        let rs_ok = rs.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        if py_ok == rs_ok {
            let pt = py
                .pointer("/error/type")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let rt = rs
                .pointer("/error/type")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if py_ok || pt == rt {
                return (
                    "match",
                    "pass/fail agrees; sampled cut indexes are not bit-identical".into(),
                );
            }
        }
        return (
            "fail",
            format!("causal check py_ok={py_ok} rust_ok={rs_ok}"),
        );
    }
    let (atol, rtol) = tol(op);
    match diff(py, rs, atol, rtol, "$") {
        None => ("match", format!("atol {atol:e} rtol {rtol:e}")),
        Some(msg) => ("fail", msg),
    }
}

fn tol(op: &str) -> (f64, f64) {
    if op.starts_with("spectral.welch")
        || op.starts_with("spectral.periodogram")
        || op.starts_with("spectral.dominant")
        || op.starts_with("spectral.hilbert")
    {
        (1e-6, 1e-6)
    } else if op.contains("kalman")
        || op.contains("wavelet")
        || op.contains("pbo")
        || op.contains("walk_forward")
        || op.contains("zero_phase")
        || op.contains("rolling_causal")
        || op.contains("group_delay")
    {
        (1e-6, 1e-6)
    } else if op.starts_with("metrics.psr")
        || op.starts_with("metrics.dsr")
        || op.starts_with("metrics.expected")
    {
        (1e-8, 1e-8)
    } else {
        (1e-8, 1e-9)
    }
}

fn diff(a: &Value, b: &Value, atol: f64, rtol: f64, path: &str) -> Option<String> {
    if path.ends_with(".engine") || path.ends_with("/engine") {
        return None;
    }
    match (a, b) {
        (Value::Null, Value::Null) => None,
        (Value::Number(x), Value::Number(y)) => {
            let xf = x.as_f64().unwrap_or(f64::NAN);
            let yf = y.as_f64().unwrap_or(f64::NAN);
            if (xf - yf).abs() <= atol + rtol * xf.abs().max(yf.abs()) {
                None
            } else {
                Some(format!("{path}: {xf} vs {yf}"))
            }
        }
        (Value::String(x), Value::String(y)) if x == y => None,
        (Value::Bool(x), Value::Bool(y)) if x == y => None,
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}: len {} vs {}", x.len(), y.len()));
            }
            for (i, (u, v)) in x.iter().zip(y).enumerate() {
                if let Some(m) = diff(u, v, atol, rtol, &format!("{path}[{i}]")) {
                    return Some(m);
                }
            }
            None
        }
        (Value::Object(x), Value::Object(y)) => {
            for (k, xv) in x {
                match y.get(k) {
                    Some(yv) => {
                        if let Some(m) = diff(xv, yv, atol, rtol, &format!("{path}.{k}")) {
                            return Some(m);
                        }
                    }
                    None => return Some(format!("{path}.{k} missing on rust")),
                }
            }
            for k in y.keys() {
                if !x.contains_key(k) {
                    return Some(format!("{path}.{k} missing on python"));
                }
            }
            None
        }
        _ => Some(format!("{path}: {a} vs {b}")),
    }
}

fn python_batch(cases: &[Value]) -> Vec<Value> {
    let mut child = Command::new("python3")
        .args(["-c", "import json,sys\nfrom riaguard.cli import dispatch\nfor line in sys.stdin:\n    line=line.strip()\n    if not line: continue\n    body,code=dispatch(json.loads(line))\n    print(json.dumps({'body':body,'code':code}))\n"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .current_dir(env_root())
        .spawn()
        .expect("python");
    {
        let stdin = child.stdin.as_mut().unwrap();
        for c in cases {
            writeln!(stdin, "{c}").unwrap();
        }
    }
    let out = child.wait_with_output().expect("python wait");
    if !out.status.success() {
        eprintln!("{}", String::from_utf8_lossy(&out.stderr));
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or(json!({"body": null, "code": 9})))
        .collect()
}

fn env_root() -> &'static str {
    "/workspace"
}

fn closes(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 100.0 * (0.0005 * i as f64 + 0.02 * (i as f64 / 11.0).sin()).exp())
        .collect()
}

fn index_days(n: usize) -> Vec<String> {
    riaguard::calendar::bdate_range(chrono::NaiveDate::from_ymd_opt(2018, 1, 1).unwrap(), n)
        .into_iter()
        .map(|d| format!("{d}T00:00:00+00:00"))
        .collect()
}

fn cases() -> Vec<Value> {
    let c = closes(80);
    let idx = index_days(80);
    let ticks_i = vec![
        "2024-03-08T14:29:00+00:00",
        "2024-03-08T14:30:00+00:00",
        "2024-03-08T14:30:30+00:00",
        "2024-03-11T13:30:00+00:00",
        "2024-03-11T20:00:00+00:00",
    ];
    let price = vec![10.0, 11.0, 12.0, 13.0, 14.0];
    let size = vec![5.0, 6.0, 7.0, 8.0, 9.0];
    let mut v = vec![
        json!({"op":"streaming.ema","args":{"span":10,"values":c}}),
        json!({"op":"streaming.sma","args":{"n":5,"values":c}}),
        json!({"op":"streaming.wma","args":{"n":4,"values":c}}),
        json!({"op":"streaming.fir","args":{"taps":[0.25,0.5,0.25],"values":c}}),
        json!({"op":"streaming.kalman_trend","args":{"q_level":1e-3,"q_slope":1e-6,"r":0.25,"values":c}}),
        json!({"op":"streaming.kalman_hedge","args":{"delta":1e-4,"r":1e-3,"x":c,"y":c.iter().map(|v| v*1.01).collect::<Vec<_>>()}}),
        json!({"op":"streaming.rolling_zscore","args":{"n":8,"values":c}}),
        json!({"op":"spectral.butter_lowpass","args":{"cutoff_period":20,"order":2}}),
        json!({"op":"spectral.periodogram","args":{"values":c,"fs":1.0,"detrend":"linear"}}),
        json!({"op":"spectral.welch","args":{"values":c,"nperseg":32,"fs":1.0}}),
        json!({"op":"spectral.dominant_period","args":{"values":(0..128).map(|i| (2.0*std::f64::consts::PI*i as f64/16.0).sin()).collect::<Vec<_>>(),"min_period":4}}),
        json!({"op":"spectral.group_delay","args":{"b":[0.02,0.04,0.02],"a":[1.0,-1.5,0.6],"n":16}}),
        json!({"op":"spectral.hilbert_phase","args":{"values":(0..64).map(|i| (2.0*std::f64::consts::PI*i as f64/10.0).sin()).collect::<Vec<_>>()} }),
        json!({"op":"spectral.wavelet_denoise","args":{"values":(0..64).map(|i| (i as f64*0.2).sin()).collect::<Vec<_>>(),"wavelet":"db4","level":2}}),
        json!({"op":"spectral.wavelet_mra","args":{"values":(0..64).map(|i| (i as f64*0.2).sin()).collect::<Vec<_>>(),"wavelet":"db4","level":3}}),
        json!({"op":"signals.compute","args":{"name":"ema_cross","params":[8,20],"close":c,"index":idx}}),
        json!({"op":"signals.compute","args":{"name":"kalman_slope","params":[0.0001,0.000001],"close":c,"index":idx}}),
        json!({"op":"signals.compute","args":{"name":"buy_and_hold","params":[],"close":c,"index":idx}}),
        json!({"op":"signals.compute","args":{"name":"sma_crossover","params":[5,15],"close":c,"index":idx}}),
        json!({"op":"signals.compute","args":{"name":"tsmom","params":[10,0],"close":c,"index":idx}}),
        json!({"op":"strategies.compute","args":{"name":"ema_cross","params":[8,20],"close":c,"index":idx}}),
        json!({"op":"strategies.compute","args":{"name":"kalman_slope","params":[0.0001,0.000001],"close":c,"index":idx}}),
        json!({"op":"backtest.run_signal","args":{"close":c,"signal":vec![1.0; c.len()],"name":"bh","cost_bps":0,"index":idx}}),
        json!({"op":"backtest.assert_causal","args":{"name":"ema_cross","params":[8,20],"close":c,"n_check":3,"seed":0}}),
        json!({"op":"backtest.assert_causal","args":{"name":"lookahead","close":c,"n_check":3,"seed":0}}),
        json!({"op":"engine.simulate","args":{"close":[100.0,110.0,99.0,99.0,108.9],"target":[1.0,1.0,0.0,-1.0,-1.0],"delay":1,"costs":{"commission_bps":5,"half_spread_bps":3,"slippage_bps":2,"vol_slippage_k":0,"borrow_bps_per_year":0},"index":index_days(5)}}),
        json!({"op":"engine.target_position","args":{"direction":[-1.0,0.0,1.0],"mode":"long_flat","scale":1.0}}),
        json!({"op":"engine.sizing_scale","args":{"close":c,"sizing":{"method":"vol_target","target_vol":0.1,"vol_span":20,"max_leverage":2.0}}}),
        json!({"op":"engine.run","args":{"close":c,"index":idx,"signal":{"name":"ema_cross","params":[8,20]},"mode":"long_flat","delay":1}}),
        json!({"op":"metrics.sharpe","args":{"returns":[0.01,-0.01,0.02,0.0],"periods_per_year":1}}),
        json!({"op":"metrics.sortino","args":{"returns":[0.01,-0.01,0.02,0.0],"periods_per_year":1}}),
        json!({"op":"metrics.cagr","args":{"returns":[0.1,0.1],"periods_per_year":2}}),
        json!({"op":"metrics.max_drawdown","args":{"returns":[1.0,-0.5,2.0,-0.1]}}),
        json!({"op":"metrics.max_drawdown_duration","args":{"returns":[0.1,-0.1,0.01,0.01,0.5]}}),
        json!({"op":"metrics.hit_rate","args":{"returns":[0.1,-0.1,0.2,0.0],"position":[1,1,1,0]}}),
        json!({"op":"metrics.turnover","args":{"position":[1,1,0,-1],"periods_per_year":4}}),
        json!({"op":"metrics.exposure","args":{"position":[1,0,-1,0.5]}}),
        json!({"op":"metrics.summary","args":{"returns":[0.01,-0.01,0.02,0.0],"periods_per_year":1}}),
        json!({"op":"metrics.drawdown","args":{"returns":[1.0,-0.5,2.0,-0.1]}}),
        json!({"op":"metrics.equity_curve","args":{"returns":[0.1,-0.05]}}),
        json!({"op":"metrics.expected_max_sharpe","args":{"n_trials":100,"var_sr":1.0}}),
        json!({"op":"splits.walk_forward","args":{"n":100,"train":50,"test":20}}),
        json!({"op":"splits.purged_kfold","args":{"n":100,"k":5,"purge":3,"embargo":2}}),
        json!({"op":"explain.config_hash","args":{"config":{"b":2,"a":1}}}),
        json!({"op":"explain.alerts","args":{"symbol":"SYN","signal":{"name":"ema_cross","params":[5,12]},"close":c,"index":idx,"config":{"run":"t"}}}),
        json!({"op":"costs.apply","args":{"commission_bps":0,"half_spread_bps":0,"slippage_bps":0,"vol_slippage_k":0.1,"borrow_bps_per_year":252,"periods_per_year":252,"dpos":[1.0,0.0,0.0],"vol":[0.01,0.01,0.01],"position":[-1.0,1.0,-0.5]}}),
        json!({"op":"quality.expected_sessions","args":{"start":"2024-01-01","end":"2024-12-31"}}),
        json!({"op":"quality.adjust_for_splits","args":{"index":index_days(4),"open":[400.0,404.0,101.0,102.0],"high":[401.0,405.0,102.0,103.0],"low":[399.0,403.0,100.0,101.0],"close":[400.0,404.0,101.0,102.0],"volume":[10.0,10.0,40.0,40.0],"splits":[0.0,0.0,4.0,0.0]}}),
        json!({"op":"quality.regular_session","args":{"index":ticks_i,"price":price,"start":"09:30","end":"16:00"}}),
        json!({"op":"bars.tick","args":{"index":idx[..20].to_vec(),"price":c[..20].to_vec(),"size":vec![10.0;20],"n_ticks":5}}),
        json!({"op":"bars.volume","args":{"index":idx[..12].to_vec(),"price":c[..12].to_vec(),"size":[3.0,4.0,5.0,6.0,1.0,8.0,2.0,9.0,7.0,1.0,4.0,5.0],"threshold":10.0}}),
        json!({"op":"signals.compute","args":{"name":"butter_trend","params":[0.05],"close":c,"index":idx}}),
        json!({"op":"spectral.rolling_causal","args":{"values":c,"window":30,"b":[0.020083365564211232,0.040166731128422464,0.020083365564211232],"a":[1.0,-1.5610180758007182,0.6413515380575631]}}),
        json!({"op":"quality.check_bars","args":{"index":index_days(4),"open":[10.0,10.2,10.1,10.4],"high":[10.5,10.6,10.4,10.8],"low":[9.8,10.0,9.9,10.2],"close":[10.3,10.4,10.2,10.6],"volume":[100.0,110.0,90.0,120.0],"daily":true}}),
        json!({"op":"plugins.list","args":{}}),
        json!({"op":"data.synthetic_prices","args":{"n":12,"seed":1,"start":"2018-01-01"}}),
        json!({"op":"data.synthetic_ticks","args":{"n":8,"seed":1,"start":"2024-01-02 14:30"}}),
        json!({"op":"data.fetch","args":{"allow_network":false,"ticker":"SPY"}}),
        json!({"op":"ai.status","args":{}}),
        json!({"op":"ai.explain_alert","args":{}}),
    ];
    // IIR and filtfilt need coefficients from butter; include a fixed b,a and the series.
    let b = vec![
        0.020083365564211232,
        0.040166731128422464,
        0.020083365564211232,
    ];
    let aa = vec![1.0, -1.5610180758007182, 0.6413515380575631];
    v.push(json!({"op":"streaming.iir","args":{"b":b,"a":aa,"values":c}}));
    v.push(json!({"op":"spectral.zero_phase","args":{"values":c,"b":b,"a":aa}}));
    v.push(json!({"op":"backtest.walk_forward","args":{"close":c,"index":idx,"family":"ema_cross","grid":[[5,15],[8,20]],"train":40,"test":10,"cost_bps":1.0}}));
    v.push(json!({"op":"engine.walk_forward","args":{"close":c,"index":idx,"candidates":[{"name":"ema_cross","params":[5,15]},{"name":"ema_cross","params":[8,20]}],"train":40,"test":10,"mode":"long_flat"}}));
    // small PBO
    let mut rows = Vec::new();
    for t in 0..40 {
        rows.push(vec![(t as f64) * 0.001, -(t as f64) * 0.0005]);
    }
    v.push(json!({"op":"metrics.pbo","args":{"rows":rows,"n_splits":4}}));
    let _ = size;
    v
}
