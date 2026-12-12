// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Minimal MCP JSON-RPC (newline-delimited) over stdio, plus one-shot HTTP bodies.
//! Tools are the read-only registry. There is no write, send, or execute method.

use serde_json::{json, Value};

use crate::error::{msg_err, AiError};
use crate::tools::ToolRegistry;

const PROTOCOL: &str = "2024-11-05";

pub fn handle_message(registry: &ToolRegistry, msg: &Value) -> Option<Value> {
    let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let id = msg.get("id").cloned();
    if id.is_none() {
        // notification, no response
        return None;
    }
    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "ai_access", "version": "0.1.0"},
            "instructions": "Read-only advisory tools. Drafts are not applied. Not investment advice."
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": registry.list()})),
        "tools/call" => {
            let name = msg
                .pointer("/params/name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args = msg
                .pointer("/params/arguments")
                .cloned()
                .unwrap_or(json!({}));
            match registry.call(name, args) {
                Ok(value) => Ok(json!({
                    "content": [{"type": "text", "text": value.to_string()}],
                    "isError": false
                })),
                Err(e) => Ok(json!({
                    "content": [{"type": "text", "text": e.to_string()}],
                    "isError": true
                })),
            }
        }
        other => Err(msg_err(format!("unknown method {other}"))),
    };
    Some(match result {
        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
        Err(e) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {"code": -32601, "message": e.to_string()}
        }),
    })
}

pub fn stdio_loop(registry: &ToolRegistry) -> Result<(), AiError> {
    let stdin = std::io::stdin();
    let mut line = String::new();
    loop {
        line.clear();
        let n = std::io::BufRead::read_line(&mut stdin.lock(), &mut line)
            .map_err(|e| msg_err(e.to_string()))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                println!(
                    "{}",
                    json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message": e.to_string()}})
                );
                continue;
            }
        };
        if let Some(resp) = handle_message(registry, &msg) {
            println!("{resp}");
        }
    }
    Ok(())
}
