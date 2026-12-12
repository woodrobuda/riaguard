// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

use thiserror::Error;

/// Library error. riaguard never places orders; these are analysis failures only.
#[derive(Debug, Error)]
pub enum Error {
    #[error("{0}")]
    Msg(String),
    #[error("{0}")]
    Assertion(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn msg(s: impl Into<String>) -> Self {
        Error::Msg(s.into())
    }
}

pub fn msg(s: impl Into<String>) -> Error {
    Error::msg(s)
}
