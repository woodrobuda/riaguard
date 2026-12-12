// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

use pyo3::prelude::*;

#[pyfunction]
fn version() -> &'static str {
    riaguard::VERSION
}

/// Optional accelerator. `import riaguard` stays on the Python reference.
#[pyfunction]
fn ema(span: f64, values: Vec<f64>) -> Vec<f64> {
    riaguard::streaming::run_ema(span, &values)
}

#[pymodule]
fn riaguard_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(ema, m)?)?;
    Ok(())
}
