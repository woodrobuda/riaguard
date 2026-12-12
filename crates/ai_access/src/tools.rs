// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Read-only tool registry. Mutating tools are rejected.

use std::sync::Arc;

use serde_json::{json, Value};

use crate::error::{msg_err, AiError};

pub struct Tool {
    name: String,
    description: String,
    input_schema: Value,
    read_only: bool,
    handler: Arc<dyn Fn(Value) -> Result<Value, AiError> + Send + Sync>,
}

impl Tool {
    pub fn read_only(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
        handler: impl Fn(Value) -> Result<Value, AiError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema,
            read_only: true,
            handler: Arc::new(handler),
        }
    }

    #[cfg(test)]
    pub fn mutating_for_test(name: &str) -> Self {
        Self {
            name: name.into(),
            description: "not allowed".into(),
            input_schema: json!({"type": "object"}),
            read_only: false,
            handler: Arc::new(|_| Ok(json!({}))),
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }
    pub fn spec(&self) -> Value {
        json!({
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "read_only": self.read_only,
        })
    }
}

#[derive(Default)]
pub struct ToolRegistry {
    tools: Vec<Tool>,
}

impl ToolRegistry {
    pub fn register(&mut self, tool: Tool) -> Result<(), AiError> {
        if !tool.read_only {
            return Err(msg_err(format!(
                "refusing tool {}: the AI registry accepts read-only tools only",
                tool.name
            )));
        }
        if self.tools.iter().any(|t| t.name == tool.name) {
            return Err(msg_err(format!("duplicate tool {}", tool.name)));
        }
        self.tools.push(tool);
        Ok(())
    }

    pub fn list(&self) -> Vec<Value> {
        self.tools.iter().map(|t| t.spec()).collect()
    }

    pub fn call(&self, name: &str, args: Value) -> Result<Value, AiError> {
        let tool = self
            .tools
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| msg_err(format!("unknown tool {name}")))?;
        if !tool.read_only {
            return Err(msg_err("refusing a tool that is not read-only"));
        }
        (tool.handler)(args)
    }

    pub fn openai_tools(&self) -> Value {
        Value::Array(
            self.tools
                .iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.input_schema,
                        }
                    })
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_mutating_tool() {
        let mut reg = ToolRegistry::default();
        let err = reg
            .register(Tool::mutating_for_test("place_order"))
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("read-only"));
        assert!(reg.list().is_empty());
    }
}
