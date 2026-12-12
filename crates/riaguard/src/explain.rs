// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Explainable alerts. Every record describes an analysis state.
//! Research alert. Not investment advice. No order was placed.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::num::canonical_json;
use crate::signals::Signal;
use crate::VERSION;

pub const DISCLAIMER: &str = "Research alert. Not investment advice. No order was placed.";

pub fn config_hash(config: &Value) -> String {
    let blob = canonical_json(config);
    hex::encode(Sha256::digest(blob.as_bytes()))
}

fn clean(v: f64) -> Value {
    if v.is_finite() {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .unwrap_or(Value::Null)
    } else {
        Value::Null
    }
}

pub fn alerts_from_signal(
    symbol: &str,
    sig: &Signal,
    close: &[f64],
    index: &[String],
    extra: &Map<String, Value>,
    frame: Option<&crate::signals::SignalFrame>,
    lookback_inputs: usize,
) -> crate::Result<Vec<Value>> {
    let owned = if frame.is_none() {
        Some(sig.compute(close)?)
    } else {
        None
    };
    let frame = frame.unwrap_or_else(|| owned.as_ref().unwrap());
    let mut cfg = Map::new();
    cfg.insert("signal".into(), sig.to_value());
    for (k, v) in extra {
        cfg.insert(k.clone(), v.clone());
    }
    let cfg_v = Value::Object(cfg);
    let h = config_hash(&cfg_v);
    let d = &frame.direction;
    let mut out = Vec::new();
    for i in 1..d.len() {
        if d[i] == d[i - 1] {
            continue;
        }
        let mut features = Map::new();
        for (name, col) in &frame.features {
            features.insert(name.clone(), clean(col[i]));
        }
        let lo = i.saturating_sub(lookback_inputs.saturating_sub(1));
        let inputs: Vec<Value> = close[lo..=i].iter().copied().map(clean).collect();
        let ts = index.get(i).cloned().unwrap_or_else(|| i.to_string());
        out.push(json!({
            "ts": ts,
            "symbol": symbol,
            "signal": sig.label(),
            "event": "direction_change",
            "from": d[i - 1] as i64,
            "to": d[i] as i64,
            "threshold": sig.threshold,
            "score": clean(frame.score[i]),
            "crossed": if d[i] > d[i - 1] { "up" } else { "down" },
            "features": features,
            "inputs": {"close_last": inputs},
            "params": crate::signals::params_json(&sig.params),
            "config_hash": h,
            "config": cfg_v,
            "engine_version": VERSION,
            "disclaimer": DISCLAIMER,
        }));
    }
    Ok(out)
}

pub fn write_jsonl(records: &[Value], path: &Path) -> crate::Result<std::path::PathBuf> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| crate::msg(e.to_string()))?;
    }
    let stamp = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, true);
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| crate::msg(e.to_string()))?;
    for r in records {
        let mut obj = r.as_object().cloned().unwrap_or_default();
        obj.insert("logged_at".into(), Value::String(stamp.clone()));
        let line = canonical_json(&Value::Object(obj));
        writeln!(f, "{line}").map_err(|e| crate::msg(e.to_string()))?;
    }
    Ok(path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signals::{Param, Signal};
    use serde_json::json;

    #[test]
    fn hash_matches_python_golden() {
        let a = json!({"a": 1, "b": 2});
        assert_eq!(
            config_hash(&a),
            "43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777"
        );
        let sig = Signal::make("ema_cross", vec![Param::Int(20), Param::Int(100)], None).unwrap();
        let mut extra = Map::new();
        extra.insert("run".into(), json!("t"));
        let mut cfg = Map::new();
        cfg.insert("signal".into(), sig.to_value());
        cfg.insert("run".into(), json!("t"));
        assert_eq!(
            config_hash(&Value::Object(cfg)),
            "a6612dde27b4dd58779283e1f26ac8179a8d4db1f5610a71983ffd03eb8902fe"
        );
        let sigk = Signal::make(
            "kalman_slope",
            vec![Param::Float(1e-4), Param::Float(1e-6)],
            None,
        )
        .unwrap();
        assert_eq!(
            config_hash(&json!({"signal": sigk.to_value()})),
            "c373b4018fc85396e50535b90ded606c5c279a7b760dc100e2a76edd7eb7350b"
        );
    }
}
