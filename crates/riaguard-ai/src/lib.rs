// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! riaguard's own AI features.
//!
//! Both features are grounded in values this crate computes with the riaguard
//! library. The model may draft prose; it does not change data. With AI
//! disabled, callers get `AiError::Disabled` and no model is contacted.
//!
//! Not investment advice. No order is placed.

#![forbid(unsafe_code)]

use ai_access::backend::ChatBackend;
use ai_access::chat::run_chat;
use ai_access::error::AiError;
use ai_access::proposal::Proposal;
use ai_access::tools::{Tool, ToolRegistry};
use riaguard::metrics::{self, max_drawdown};
use riaguard::num::{pct_change, std_sample};
use riaguard::signals::{ema_cross, Param, Signal};
use serde_json::{json, Value};

pub const SYSTEM_PROMPT: &str = "\
You write plain-language descriptions of riaguard output for a human reviewer. \
riaguard is analysis and alerts only. It is not investment advice and it never places orders. \
Describe the supplied facts: features, thresholds, scores, and regime labels. \
Do not prescribe an action, a transaction, or a position change. \
Do not predict prices. The facts JSON is authoritative; do not invent numbers. \
A person reviews the draft and decides what, if anything, to do with it. \
End with: Research alert. Not investment advice. No order was placed.";

#[derive(Clone, Debug)]
pub struct SeriesInput {
    pub symbol: String,
    pub close: Vec<f64>,
    pub index: Vec<String>,
    pub fast: usize,
    pub slow: usize,
    pub vol_threshold: f64,
    pub drawdown_threshold: f64,
}

impl SeriesInput {
    pub fn synthetic_demo() -> Self {
        Self {
            symbol: "SYN".into(),
            close: vec![100.0, 101.0, 102.0, 100.0, 98.0, 97.0, 99.0, 101.0],
            index: (0..8).map(|i| format!("2024-01-{:02}", i + 2)).collect(),
            fast: 2,
            slow: 4,
            vol_threshold: 0.20,
            drawdown_threshold: -0.10,
        }
    }
}

pub fn regime_facts(input: &SeriesInput) -> Value {
    let frame = ema_cross(&input.close, input.fast, input.slow);
    let ret = pct_change(&input.close);
    let window = 20.min(input.close.len().saturating_sub(1)).max(2);
    let start = ret.len().saturating_sub(window);
    let recent: Vec<f64> = ret[start..]
        .iter()
        .copied()
        .filter(|v| !v.is_nan())
        .collect();
    let vol = if recent.len() > 1 {
        std_sample(&recent) * (252.0_f64).sqrt()
    } else {
        f64::NAN
    };
    let dd_path = metrics::drawdown(&ret);
    let dd = dd_path.last().copied().unwrap_or(0.0);
    let mdd = max_drawdown(&ret);
    let n = input.close.len();
    let score = *frame.score.last().unwrap_or(&f64::NAN);
    let direction = *frame.direction.last().unwrap_or(&0.0);
    let trend = if direction > 0.0 {
        "up"
    } else if direction < 0.0 {
        "down"
    } else {
        "flat"
    };
    let vol_regime = if vol.is_nan() {
        "unknown"
    } else if vol > input.vol_threshold {
        "elevated"
    } else {
        "normal"
    };
    let dd_regime = if dd <= input.drawdown_threshold {
        "past_review_threshold"
    } else {
        "inside_review_threshold"
    };
    let mut changes = Vec::new();
    for i in 1..n {
        if frame.direction[i] != frame.direction[i - 1] {
            changes.push(json!({
                "index": input.index.get(i).cloned().unwrap_or_else(|| i.to_string()),
                "what": "trend_direction",
                "from": frame.direction[i - 1],
                "to": frame.direction[i],
                "score": frame.score[i],
            }));
        }
    }
    json!({
        "symbol": input.symbol,
        "as_of": input.index.last().cloned().unwrap_or_default(),
        "bars": n,
        "trend": trend,
        "trend_score": score,
        "trend_direction": direction,
        "ema_fast": frame.features.iter().find(|(k, _)| k == "ema_fast").map(|(_, v)| v.last().copied()).flatten(),
        "ema_slow": frame.features.iter().find(|(k, _)| k == "ema_slow").map(|(_, v)| v.last().copied()).flatten(),
        "fast": input.fast,
        "slow": input.slow,
        "realized_vol_annualized": vol,
        "vol_threshold": input.vol_threshold,
        "vol_regime": vol_regime,
        "drawdown": dd,
        "max_drawdown": mdd,
        "drawdown_threshold": input.drawdown_threshold,
        "drawdown_regime": dd_regime,
        "recent_changes": changes,
        "disclaimer": riaguard::DISCLAIMER,
    })
}

pub fn alert_facts(input: &SeriesInput) -> riaguard::Result<Value> {
    let signal = Signal::make(
        "ema_cross",
        vec![Param::Int(input.fast as i64), Param::Int(input.slow as i64)],
        None,
    )?;
    let alerts = riaguard::explain::alerts_from_signal(
        &input.symbol,
        &signal,
        &input.close,
        &input.index,
        &serde_json::Map::new(),
        None,
        5,
    )?;
    let regime = regime_facts(input);
    let last = alerts.last().cloned().unwrap_or(Value::Null);
    Ok(json!({
        "symbol": input.symbol,
        "alert_count": alerts.len(),
        "latest_alert": last,
        "regime": regime,
        "disclaimer": riaguard::DISCLAIMER,
    }))
}

fn facts_prompt(kind: &str, facts: &Value) -> String {
    format!(
        "Write a short descriptive paragraph for a {kind}. Use only these computed facts:\n{facts}\n\
         Name the features, the threshold, and the regime labels that are present. \
         Research alert. Not investment advice. No order was placed."
    )
}

pub fn explain_alert(
    input: &SeriesInput,
    backend: &dyn ChatBackend,
    model: &str,
) -> Result<Proposal, AiError> {
    let facts = alert_facts(input).map_err(|e| ai_access::msg_err(e.to_string()))?;
    let user = facts_prompt("alert explanation", &facts);
    let reg = ToolRegistry::default();
    let turn = run_chat(
        backend,
        &reg,
        model,
        SYSTEM_PROMPT,
        &user,
        facts,
        "alert_explanation",
        None,
        &[],
    )?;
    Ok(turn.proposal)
}

pub fn regime_summary(
    input: &SeriesInput,
    backend: &dyn ChatBackend,
    model: &str,
) -> Result<Proposal, AiError> {
    let facts = regime_facts(input);
    let user = facts_prompt("regime summary", &facts);
    let reg = ToolRegistry::default();
    let turn = run_chat(
        backend,
        &reg,
        model,
        SYSTEM_PROMPT,
        &user,
        facts,
        "regime_summary",
        None,
        &[],
    )?;
    Ok(turn.proposal)
}

pub fn registry_for(input: SeriesInput) -> ToolRegistry {
    let mut reg = ToolRegistry::default();
    let a = input.clone();
    let b = input;
    reg.register(Tool::read_only(
        "explain_alert",
        "Describe the latest alert using computed features, the threshold, and the regime. Draft only.",
        json!({"type": "object", "properties": {}}),
        move |_| {
            let facts = alert_facts(&a).map_err(|e| ai_access::msg_err(e.to_string()))?;
            Ok(facts)
        },
    ))
    .expect("read-only");
    reg.register(Tool::read_only(
        "regime_summary",
        "Describe the current and recent regimes from computed scores. Draft only.",
        json!({"type": "object", "properties": {}}),
        move |_| Ok(regime_facts(&b)),
    ))
    .expect("read-only");
    reg.register(Tool::read_only(
        "plugin_metadata",
        "List explicitly registered plug-in names. The default registry is empty.",
        json!({"type": "object", "properties": {}}),
        |_| Ok(json!({"names": []})),
    ))
    .expect("read-only");
    reg
}

#[cfg(test)]
mod tests {
    use super::*;
    use ai_access::backend::MockBackend;

    #[test]
    fn explanation_is_grounded_and_not_applied() {
        let input = SeriesInput::synthetic_demo();
        let facts = alert_facts(&input).unwrap();
        let backend = MockBackend::new("The latest record describes a direction change. Research alert. Not investment advice. No order was placed.");
        let proposal = explain_alert(&input, &backend, "mock").unwrap();
        assert!(proposal.requires_human_approval);
        assert!(!proposal.applied);
        assert!(proposal.model_used);
        let prompt = backend.calls.lock().unwrap()[0].clone();
        let score = facts["regime"]["trend_score"].as_f64().unwrap();
        assert!(prompt.contains(&format!("{score}")));
        assert!(prompt.contains("SYN"));
    }

    #[test]
    fn regime_prompt_contains_vol_and_drawdown() {
        let input = SeriesInput::synthetic_demo();
        let facts = regime_facts(&input);
        let backend = MockBackend::new("Volatility and drawdown are described from the facts. Research alert. Not investment advice. No order was placed.");
        let proposal = regime_summary(&input, &backend, "mock").unwrap();
        assert_eq!(proposal.kind, "regime_summary");
        assert!(!proposal.applied);
        let prompt = backend.calls.lock().unwrap().join("\n");
        let vol = facts["realized_vol_annualized"].to_string();
        let dd = facts["drawdown"].to_string();
        assert!(prompt.contains(vol.trim_matches('"')), "{prompt}");
        assert!(prompt.contains(dd.trim_matches('"')), "{prompt}");
    }
}
