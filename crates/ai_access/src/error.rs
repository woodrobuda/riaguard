// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AiError {
    #[error("{0}")]
    Msg(String),
    #[error("AI is disabled")]
    Disabled,
    #[error("unauthorized")]
    Unauthorized,
}

pub fn msg_err(s: impl Into<String>) -> AiError {
    AiError::Msg(s.into())
}
