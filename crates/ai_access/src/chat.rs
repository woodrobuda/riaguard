// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Bounded tool-calling loop. The loop only invokes registered read-only tools
//! and returns a proposal. It does not apply the draft.

use serde_json::Value;

use crate::audit::AuditLog;
use crate::backend::{ChatBackend, ChatMessage, ChatRequest};
use crate::error::AiError;
use crate::proposal::Proposal;
use crate::redact::redact;
use crate::tools::ToolRegistry;

pub struct ChatTurn {
    pub proposal: Proposal,
}

pub fn run_chat(
    backend: &dyn ChatBackend,
    registry: &ToolRegistry,
    model: &str,
    system: &str,
    user: &str,
    facts: Value,
    kind: &str,
    audit: Option<&AuditLog>,
    secrets: &[String],
) -> Result<ChatTurn, AiError> {
    let mut messages = vec![
        ChatMessage {
            role: "system".into(),
            content: system.into(),
        },
        ChatMessage {
            role: "user".into(),
            content: user.into(),
        },
    ];
    let tools = registry.openai_tools();
    let mut model_used = false;
    let mut draft = String::new();
    for _ in 0..4 {
        let req = ChatRequest {
            model: model.into(),
            messages: messages.clone(),
            tools: Some(tools.clone()),
        };
        let resp = backend.complete(&req)?;
        model_used = true;
        if resp.tool_calls.is_empty() {
            draft = resp.content;
            break;
        }
        messages.push(ChatMessage {
            role: "assistant".into(),
            content: resp.content.clone(),
        });
        for call in resp.tool_calls {
            let result = registry.call(&call.name, call.arguments.clone())?;
            if let Some(log) = audit {
                let _ = log.record(
                    "tool",
                    serde_json::json!({
                        "tool": call.name,
                        "arguments": redact(&call.arguments.to_string(), secrets),
                    }),
                );
            }
            messages.push(ChatMessage {
                role: "tool".into(),
                content: result.to_string(),
            });
        }
    }
    if draft.is_empty() {
        draft =
            "The model did not return prose. The facts below are the authoritative record.".into();
    }
    if let Some(log) = audit {
        let _ = log.record(
            "chat",
            serde_json::json!({
                "kind": kind,
                "model": model,
                "preview": redact(&user.chars().take(400).collect::<String>(), secrets),
            }),
        );
    }
    Ok(ChatTurn {
        proposal: Proposal::new(kind, draft, facts, model_used),
    })
}
