// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Loopback HTTP: authenticated MCP POST and a small chat page.
//! The server is not started when AI is disabled.

use std::sync::Arc;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::backend::ChatBackend;
use crate::chat::run_chat;
use crate::config::AiConfig;
use crate::error::{msg_err, AiError};
use crate::mcp::handle_message;
use crate::tools::ToolRegistry;

const UI: &str = include_str!("ui.html");

pub struct AppState {
    pub registry: ToolRegistry,
    pub token_hash: [u8; 32],
    pub backend: Arc<dyn ChatBackend>,
    pub model: String,
    pub system: String,
    pub audit: crate::audit::AuditLog,
    pub secrets: Vec<String>,
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/mcp", post(mcp))
        .route("/api/chat", post(chat))
        .with_state(state)
}

async fn index() -> Html<&'static str> {
    Html(UI)
}

async fn health() -> Json<Value> {
    Json(json!({"ok": true, "ai": "read-only"}))
}

fn authorized(headers: &HeaderMap, token_hash: &[u8; 32]) -> bool {
    let Some(h) = headers.get(axum::http::header::AUTHORIZATION) else {
        return false;
    };
    let Ok(text) = h.to_str() else {
        return false;
    };
    let Some(token) = text.strip_prefix("Bearer ") else {
        return false;
    };
    let got = Sha256::digest(token.as_bytes());
    got.as_slice() == token_hash
}

async fn mcp(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> impl IntoResponse {
    if !authorized(&headers, &state.token_hash) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "unauthorized"})),
        );
    }
    match handle_message(&state.registry, &body) {
        Some(v) => (StatusCode::OK, Json(v)),
        None => (StatusCode::OK, Json(json!({"ok": true}))),
    }
}

#[derive(Deserialize)]
struct ChatBody {
    messages: Vec<crate::backend::ChatMessage>,
}

async fn chat(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<ChatBody>,
) -> impl IntoResponse {
    if !authorized(&headers, &state.token_hash) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "unauthorized"})),
        );
    }
    let user = body
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.clone())
        .unwrap_or_default();
    let facts = json!({"note": "chat uses registered read-only tools; this request does not change stored data"});
    match run_chat(
        state.backend.as_ref(),
        &state.registry,
        &state.model,
        &state.system,
        &user,
        facts,
        "chat",
        Some(&state.audit),
        &state.secrets,
    ) {
        Ok(turn) => (
            StatusCode::OK,
            Json(serde_json::to_value(&turn.proposal).unwrap_or(json!({}))),
        ),
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"error": e.to_string()})),
        ),
    }
}

pub async fn serve(config: &AiConfig, state: Arc<AppState>) -> Result<(), AiError> {
    if !config.enabled {
        return Err(AiError::Disabled);
    }
    config.validate()?;
    let listener = tokio::net::TcpListener::bind(&config.http_bind)
        .await
        .map_err(|e| msg_err(e.to_string()))?;
    let app = router(state);
    axum::serve(listener, app)
        .await
        .map_err(|e| msg_err(e.to_string()))
}

pub fn token_hash(token: &str) -> [u8; 32] {
    Sha256::digest(token.as_bytes()).into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::AuditLog;
    use crate::backend::MockBackend;

    #[tokio::test]
    async fn http_requires_bearer_and_does_not_echo_it() {
        let token = "test-token-value";
        let audit_path =
            std::env::temp_dir().join(format!("riaguard-ai-auth-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&audit_path);
        let state = Arc::new(AppState {
            registry: ToolRegistry::default(),
            token_hash: token_hash(token),
            backend: Arc::new(MockBackend::new(
                "A descriptive draft. Research alert. Not investment advice. No order was placed.",
            )),
            model: "mock".into(),
            system: "Describe facts. Do not prescribe an action.".into(),
            audit: AuditLog::new(&audit_path, vec![token.into()]),
            secrets: vec![token.into()],
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router(state)).await;
        });
        let base = format!("http://{addr}");
        let (missing, ok_status, body, audit) = tokio::task::spawn_blocking(move || {
            let client = reqwest::blocking::Client::new();
            let missing = client
                .post(format!("{base}/mcp"))
                .json(&json!({"jsonrpc":"2.0","id":1,"method":"ping"}))
                .send()
                .unwrap()
                .status()
                .as_u16();
            let yes = client
                .post(format!("{base}/mcp"))
                .bearer_auth("test-token-value")
                .json(&json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}))
                .send()
                .unwrap();
            let status = yes.status().as_u16();
            let text = yes.text().unwrap();
            let audit = std::fs::read_to_string(&audit_path).unwrap_or_default();
            (missing, status, text, audit)
        })
        .await
        .unwrap();
        assert_eq!(missing, 401);
        assert_eq!(ok_status, 200);
        assert!(!body.contains("test-token-value"), "{body}");
        assert!(!audit.contains("test-token-value"), "{audit}");
    }
}
