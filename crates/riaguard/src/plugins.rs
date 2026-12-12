// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Explicit plug-in registration.
//!
//! The Python package discovers plug-ins through the `riaguard.plugins`
//! importlib entry-point group. That mechanism does not exist for a native
//! binary, so the Rust port uses a `Plugin` trait and `PluginRegistry`.
//! A plug-in may add data-source names and signal names. It must not add
//! order entry. Nothing in this module loads code from disk.

use std::collections::BTreeMap;

use crate::{msg, Result};

pub trait Plugin {
    fn name(&self) -> &str;
    fn register(&self, ctx: &mut PluginContext);
}

pub struct PluginContext {
    pub datasources: BTreeMap<String, String>,
    pub signals: BTreeMap<String, String>,
}

impl PluginContext {
    pub fn new() -> Self {
        Self {
            datasources: BTreeMap::new(),
            signals: BTreeMap::new(),
        }
    }
    pub fn add_datasource(
        &mut self,
        key: impl Into<String>,
        description: impl Into<String>,
    ) -> Result<()> {
        let key = key.into();
        if self.datasources.contains_key(&key) {
            return Err(msg(format!("data source {key:?} already registered")));
        }
        self.datasources.insert(key, description.into());
        Ok(())
    }
    pub fn add_signal(
        &mut self,
        key: impl Into<String>,
        description: impl Into<String>,
    ) -> Result<()> {
        let key = key.into();
        if self.signals.contains_key(&key) {
            return Err(msg(format!("signal {key:?} already registered")));
        }
        self.signals.insert(key, description.into());
        Ok(())
    }
}

impl Default for PluginContext {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Default)]
pub struct PluginRegistry {
    plugins: BTreeMap<String, String>,
}

impl PluginRegistry {
    pub fn register(&mut self, plugin: &dyn Plugin, ctx: &mut PluginContext) {
        plugin.register(ctx);
        self.plugins
            .insert(plugin.name().to_string(), plugin.name().to_string());
    }
    pub fn available(&self) -> Vec<String> {
        let mut names: Vec<String> = self.plugins.keys().cloned().collect();
        names.sort();
        names
    }
    pub fn load<'a>(&self, name: &str, plugins: &'a [&'a dyn Plugin]) -> Result<&'a dyn Plugin> {
        plugins
            .iter()
            .copied()
            .find(|p| p.name() == name)
            .ok_or_else(|| msg(format!("riaguard plug-in {name:?} is not installed")))
    }
}
