// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! JSON CLI contract `riaguard.cli.v1`.
//! Analysis and alerts only. Never places orders. Not investment advice.

pub mod dispatch;

pub use dispatch::dispatch;
