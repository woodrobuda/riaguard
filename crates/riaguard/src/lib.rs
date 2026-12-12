// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! riaguard: risk overlays, regime detection and explainable alerts.
//!
//! **Analysis and alerts only. This crate never places, routes, modifies or
//! cancels orders, and it has no broker client.** Output is not investment advice.
//!
//! The Python package in `src/riaguard` is the reference implementation. This
//! crate is a port that sits beside it. Do not change the Python library to
//! match Rust.

#![forbid(unsafe_code)]

pub mod backtest;
pub mod bars;
pub mod calendar;
pub mod costs;
pub mod data;
pub mod datasources;
pub mod engine;
pub mod error;
pub mod explain;
pub mod metrics;
pub mod num;
mod numpy_rng;
pub mod plugins;
pub mod quality;
pub mod signals;
pub mod spectral;
pub mod splits;
pub mod strategies;
pub mod streaming;
pub mod wavelet;
mod ziggurat_tables;

pub use error::{msg, Error, Result};

pub const VERSION: &str = "0.1.0";

/// Compile-time statement of scope. Contributions that place orders are out of scope.
pub const PLACES_ORDERS: bool = false;

pub const DISCLAIMER: &str = explain::DISCLAIMER;

#[cfg(test)]
mod scope_tests {
    use super::*;

    #[test]
    fn analysis_only() {
        assert!(!PLACES_ORDERS);
        assert!(DISCLAIMER.contains("Not investment advice"));
        assert!(DISCLAIMER.contains("No order was placed"));
    }
}
