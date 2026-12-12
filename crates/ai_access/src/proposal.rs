// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! A proposal is a draft for a person. It is never applied by the AI layer.

use serde::Serialize;
use serde_json::Value;

#[derive(Clone, Debug, Serialize)]
pub struct Proposal {
    pub kind: String,
    pub draft: String,
    pub facts: Value,
    pub suggestions: Vec<String>,
    pub requires_human_approval: bool,
    pub applied: bool,
    pub model_used: bool,
}

impl Proposal {
    pub fn new(
        kind: impl Into<String>,
        draft: impl Into<String>,
        facts: Value,
        model_used: bool,
    ) -> Self {
        Self {
            kind: kind.into(),
            draft: draft.into(),
            facts,
            suggestions: vec![
                "Review the facts before any note is written.".into(),
                "A person decides whether the draft is kept, edited, or discarded.".into(),
            ],
            requires_human_approval: true,
            applied: false,
            model_used,
        }
    }
}
