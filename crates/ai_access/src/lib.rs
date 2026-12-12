// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Shared advisory AI access layer.
//!
//! The model is read-only. It returns drafts and suggestions a person must
//! approve. It cannot change product data, configuration, or state. A single
//! switch disables the layer; with it off, nothing here starts and no model
//! endpoint is contacted.
//!
//! Not investment advice. Analysis support only.

#![forbid(unsafe_code)]

pub mod audit;
pub mod backend;
pub mod chat;
pub mod config;
pub mod error;
pub mod mcp;
pub mod proposal;
pub mod redact;
pub mod server;
pub mod tools;

pub use config::AiConfig;
pub use error::{msg_err, AiError};
pub use proposal::Proposal;
pub use tools::{Tool, ToolRegistry};
