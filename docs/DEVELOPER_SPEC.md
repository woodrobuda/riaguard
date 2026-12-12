<!-- Copyright 2026 Roy Woods -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Developer specification

riaguard is analysis and alerts only. The Rust port does not add order placement, broker clients, or execution. `riaguard::PLACES_ORDERS` is `false`. The Python package under `src/riaguard` remains the reference and is not rewritten to match Rust.

## Layout

| path | role |
|---|---|
| `src/riaguard/` | Python reference library, unchanged in behavior |
| `src/riaguard/cli.py` | thin JSON CLI, `python -m riaguard` |
| `crates/riaguard` | Rust library: filters, signals, engine, metrics, bars, quality |
| `crates/riaguard-cli` | Rust binary `riaguard` implementing `riaguard.cli.v1` |
| `crates/ai_access` | reusable read-only AI layer (MCP, chat UI, backend, audit) |
| `crates/riaguard-ai` | riaguard adapter: alert explanation and regime summary |
| `crates/parity` | differential harness, writes `docs/PARITY.md` |
| `crates/riaguard-py` | optional PyO3 module `riaguard_rs`, separate Cargo workspace |

The numeric kernels use `ndarray` for the Kalman updates and `chrono` for calendars. US Eastern session hours use the post-2007 daylight-saving rule directly, so the port does not depend on `chrono-tz`. OHLCV tables are a small owned struct. Polars 0.44 is a dependency and `data::to_polars` builds a `DataFrame` from that struct for callers who want Arrow columns. Bar aggregation and pandas-style indexes stay in the owned struct so the values match the reference without a dataframe-library conversion in the hot path.

## Crates

`riaguard` modules follow the Python modules: `streaming`, `spectral`, `signals`, `strategies`, `backtest`, `engine`, `metrics`, `splits`, `costs`, `bars`, `quality`, `explain`, `data`, `datasources`, `plugins`.

`ai_access` does not depend on riaguard. Another product can reuse it by registering read-only tools. `riaguard-ai` is the adapter: it computes facts with the library, then asks the backend to draft prose. The proposal type always has `requires_human_approval: true` and `applied: false`.

## CLI

See `docs/CLI_CONTRACT.md`. Both CLIs call their own library. The Python CLI does not change function defaults or return values of the library; it only wraps them.

## AI layer

Off unless `RIAGUARD_AI=on` or a config file sets `enabled` and the env var is not `off`. With AI off, analysis ops are unchanged and no model URL is contacted.

When on:

- Backend is OpenAI-compatible chat completions (`RIAGUARD_AI_BASE_URL`, `RIAGUARD_AI_MODEL`). Loopback `http://127.0.0.1` and `localhost` are allowed (Ollama, llama.cpp, vLLM). Any other host requires `https` and `RIAGUARD_AI_ALLOW_REMOTE=on`.
- The key comes from `RIAGUARD_AI_API_KEY` or `RIAGUARD_AI_API_KEY_FILE`. It is not written to the audit log. `Debug` for the config prints `[REDACTED]`.
- MCP is newline-delimited JSON-RPC on stdio (`initialize`, `tools/list`, `tools/call`, `ping`). HTTP `POST /mcp` and `POST /api/chat` bind to loopback and require `Authorization: Bearer`. The page at `/` is a small local chat UI.
- Tools are read-only. Registering a mutating tool returns an error. There is no order tool.
- Product features: `explain_alert` (features, threshold, regime for the latest direction change) and `regime_summary` (trend, realised volatility versus a threshold, drawdown versus a threshold, recent direction changes). Both send the computed JSON to the model. Tests use `MockBackend` and do not need a model.

## Parity

`cargo run -p parity` sends one JSON document per op to `riaguard.cli.dispatch` in-process and to `python -c` importing `riaguard.cli`. It writes `docs/PARITY.md` and exits 1 on a fail. Python is not edited when Rust disagrees.

Tolerances are per op: exact for strings and integers, about `1e-8` for closed forms, about `1e-6` for Welch, Hilbert, Kalman, wavelets, filtfilt, and PBO. Those bands are the ones the plan suggested for iterative methods; the harness records the band that actually passes.

## Deviations from the planning notes

The planning notes covered several products. This repository is only riaguard, so parsers, gdbm, nmap, and order-entry items from those notes are not here.

- **PyO3** is an optional module named `riaguard_rs`, not a replacement for `import riaguard`. Replacing the import would stop the Python package from being the reference. Build it with `cargo build --manifest-path crates/riaguard-py/Cargo.toml` when Python headers are installed. It is excluded from the main workspace so its PyO3 crate does not clash with Polars' optional Python bindings.
- **Plug-ins** are an explicit `Plugin` trait. `importlib` entry points are a Python mechanism. The CLI reports an empty list, which matches a checkout with no plug-ins installed.
- **Synthetic RNG** is a documented gap. NumPy's Generator (SeedSequence + PCG64 + ziggurat) is not reproduced. Downstream functions match when they receive the same arrays.
- **Wavelets** implement periodized `haar`, `db2`, and `db4`, which covers the defaults and the tests. Other PyWavelets names return an error.
- **`rolling_causal` on the CLI** is the built-in zero-phase filter. The Rust function still accepts any closure.
- **Yahoo download** in Rust is allow-listed and falls back to synthetic data. It does not import yfinance. Tests leave `allow_network` false.
- **Live Polygon** is not called in tests. The client keeps the key in the `Authorization` header, throttles, follows `next_url`, and retries HTTP 429. A unit-level description of that control flow is in `datasources`.
- **Plots** stay in the Python examples. The library does not need matplotlib.

## Extending

1. Add the behavior to the Python library only if the reference should change. A port of existing behavior does not require a Python change.
2. Implement the same function in `crates/riaguard`.
3. Add an op in `src/riaguard/cli.py` and `crates/riaguard-cli/src/dispatch.rs` with the same result shape.
4. Add a case in `crates/parity` and run `cargo run -p parity`.
5. Keep alert prose descriptive (`docs/ALERT_WORDING.md`). Do not add an order type.
6. New AI tools go through `Tool::read_only`. A tool that writes is rejected by `ToolRegistry`.

## Build and test

```bash
pip install -e ".[dev]"
pytest -q
cargo test --workspace
cargo run -p parity
```

Rust 1.100.1 is pinned in `rust-toolchain.toml` because current Polars transitive crates need a recent stable compiler. The toolchain file is the CI pin as well.
