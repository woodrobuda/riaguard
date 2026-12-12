// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Append-only audit log. Entries are redacted before they are written.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

use serde_json::{json, Value};

use crate::error::{msg_err, AiError};
use crate::redact::redact;

pub struct AuditLog {
    path: std::path::PathBuf,
    secrets: Vec<String>,
}

impl AuditLog {
    pub fn new(path: impl AsRef<Path>, secrets: Vec<String>) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            secrets,
        }
    }

    pub fn record(&self, event: &str, fields: Value) -> Result<(), AiError> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| msg_err(e.to_string()))?;
            }
        }
        let preview = fields.to_string();
        let redacted = redact(&preview, &self.secrets);
        let line = json!({
            "ts": chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
            "event": event,
            "redacted": serde_json::from_str::<Value>(&redacted).unwrap_or(Value::String(redacted)),
        });
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| msg_err(e.to_string()))?;
        writeln!(f, "{line}").map_err(|e| msg_err(e.to_string()))?;
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}
