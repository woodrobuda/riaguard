// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! OpenAI-compatible chat client.
//! Loopback HTTP is allowed. Any other host requires HTTPS and explicit opt-in.
//! The API key is sent as a header and is not logged.

use std::net::IpAddr;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{msg_err, AiError};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub tools: Option<Value>,
}

#[derive(Clone, Debug)]
pub struct ChatResponse {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub raw: Value,
}

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

pub trait ChatBackend: Send + Sync {
    fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, AiError>;
}

pub struct OpenAiCompatible {
    pub base_url: String,
    pub api_key: Option<String>,
    client: reqwest::blocking::Client,
}

impl OpenAiCompatible {
    pub fn new(
        base_url: String,
        api_key: Option<String>,
        allow_remote: bool,
    ) -> Result<Self, AiError> {
        endpoint_allowed(&base_url, allow_remote)?;
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .map_err(|e| msg_err(e.to_string()))?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            client,
        })
    }
}

impl ChatBackend for OpenAiCompatible {
    fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, AiError> {
        let url = format!("{}/chat/completions", self.base_url);
        let mut body = json!({
            "model": req.model,
            "messages": req.messages,
            "temperature": 0,
        });
        if let Some(tools) = &req.tools {
            body["tools"] = tools.clone();
        }
        let mut builder = self.client.post(&url).json(&body);
        if let Some(key) = &self.api_key {
            builder = builder.bearer_auth(key);
        }
        let resp = builder.send().map_err(|e| msg_err(e.to_string()))?;
        let status = resp.status();
        let text = resp.text().map_err(|e| msg_err(e.to_string()))?;
        if !status.is_success() {
            return Err(msg_err(format!("model endpoint status {status}")));
        }
        let raw: Value = serde_json::from_str(&text).map_err(|e| msg_err(e.to_string()))?;
        parse_completion(&raw)
    }
}

pub fn parse_completion(raw: &Value) -> Result<ChatResponse, AiError> {
    let choice = raw
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .cloned()
        .unwrap_or(Value::Null);
    let content = choice
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    let mut tool_calls = Vec::new();
    if let Some(calls) = choice.get("tool_calls").and_then(|c| c.as_array()) {
        for call in calls {
            let id = call
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let name = call
                .pointer("/function/name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let args_raw = call
                .pointer("/function/arguments")
                .and_then(|v| v.as_str())
                .unwrap_or("{}");
            let arguments = serde_json::from_str(args_raw).unwrap_or(Value::Null);
            tool_calls.push(ToolCall {
                id,
                name,
                arguments,
            });
        }
    }
    Ok(ChatResponse {
        content,
        tool_calls,
        raw: raw.clone(),
    })
}

/// Test double. Records the user-visible messages, never a key.
pub struct MockBackend {
    pub response: String,
    pub calls: std::sync::Mutex<Vec<String>>,
}

impl MockBackend {
    pub fn new(response: impl Into<String>) -> Self {
        Self {
            response: response.into(),
            calls: std::sync::Mutex::new(Vec::new()),
        }
    }
}

impl ChatBackend for MockBackend {
    fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, AiError> {
        let joined = req
            .messages
            .iter()
            .map(|m| m.content.clone())
            .collect::<Vec<_>>()
            .join("\n");
        self.calls.lock().expect("mock lock").push(joined);
        Ok(ChatResponse {
            content: self.response.clone(),
            tool_calls: vec![],
            raw: json!({"mock": true}),
        })
    }
}

pub fn endpoint_allowed(base_url: &str, allow_remote: bool) -> Result<(), AiError> {
    let url = reqwest::Url::parse(base_url).map_err(|e| msg_err(format!("bad base URL: {e}")))?;
    let host = url.host_str().unwrap_or("");
    let loopback = is_loopback_host(host);
    if loopback {
        if url.scheme() == "http" || url.scheme() == "https" {
            return Ok(());
        }
        return Err(msg_err("loopback model URL must be http or https"));
    }
    if !allow_remote {
        return Err(msg_err(
            "remote model endpoints require RIAGUARD_AI_ALLOW_REMOTE and HTTPS",
        ));
    }
    if url.scheme() != "https" {
        return Err(msg_err("remote model endpoints must use HTTPS"));
    }
    Ok(())
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(v)) => v.is_loopback(),
        Ok(IpAddr::V6(v)) => v.is_loopback(),
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_policy() {
        assert!(endpoint_allowed("http://127.0.0.1:11434/v1", false).is_ok());
        assert!(endpoint_allowed("http://localhost:8000/v1", false).is_ok());
        assert!(endpoint_allowed("http://example.com/v1", false).is_err());
        assert!(endpoint_allowed("http://example.com/v1", true).is_err());
        assert!(endpoint_allowed("https://example.com/v1", false).is_err());
        assert!(endpoint_allowed("https://example.com/v1", true).is_ok());
    }
}
