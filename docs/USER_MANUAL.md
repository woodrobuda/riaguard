<!-- Copyright 2026 Roy Woods -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# riaguard user manual

riaguard reads market data and writes risk, regime, and alert records. It does not place orders. It is not investment, legal, or tax advice. Figures from backtests are hypothetical. See `DISCLAIMER.md` and `docs/SCOPE.md`.

The Python package is the reference. The Rust port implements the same analysis contract. Either one can be driven by the JSON CLI in `docs/CLI_CONTRACT.md`.

## Install

Python:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python -m riaguard --help
```

Rust (toolchain 1.100.1, pinned in `rust-toolchain.toml`):

```bash
cargo test --workspace
cargo run -p riaguard-cli -- --input request.json
```

Network data is optional. With `allow_network` left false, `data.fetch` returns synthetic prices and does not open a socket. A Polygon key, if you use one later, belongs in the `POLYGON_API_KEY` environment variable and is not written into URLs.

## Roles

### Individual investor

Use the tool to describe a price history you already have: trend score, drawdown, and whether a configured threshold was crossed. Read the alert text. It names the inputs and the rule. It does not tell you to buy, sell, or hold. Any decision stays with you, outside this software.

### Analyst

Run walk-forward summaries and the metric set (Sharpe, drawdown, PBO). Compare a filter with buy-and-hold on the same series. Keep the negative results next to any figure you quote. Export the JSON from the CLI into your own notes. The software does not send that JSON anywhere.

### Advisor or compliance reviewer

Treat alerts as supervisory inputs, not as a recommendation and not as the firm's system of record. Each alert carries the features, the threshold, the config hash, and the footer "Research alert. Not investment advice. No order was placed." A reviewer can ask the optional AI layer for a plain-language draft of those same numbers. The draft is not applied. The reviewer edits or discards it.

### Developer or operator

Install either engine, point a job at `python -m riaguard` or the Rust binary, and select the engine with your own setting. Keep AI off in production until you have chosen a model endpoint. Bind the chat UI to loopback. Put any model key in the environment or a mode-600 file. Read `docs/DEVELOPER_SPEC.md` before adding a function.

## Workflows

### Run an analysis

Write a request file:

```json
{
  "op": "signals.compute",
  "args": {
    "name": "ema_cross",
    "params": [20, 100],
    "close": [100, 101, 102, 100, 98],
    "index": [
      "2024-01-02T00:00:00+00:00",
      "2024-01-03T00:00:00+00:00",
      "2024-01-04T00:00:00+00:00",
      "2024-01-05T00:00:00+00:00",
      "2024-01-08T00:00:00+00:00"
    ]
  }
}
```

```bash
python -m riaguard --input request.json
```

The result has `direction`, `score`, and the fast and slow averages. `direction` is -1, 0, or +1. Zero covers warm-up and a zero score.

To simulate a research position (still not an order):

```json
{
  "op": "engine.run",
  "args": {
    "close": [100, 101, 102, 100, 98, 99, 103],
    "index": ["2024-01-02T00:00:00+00:00", "2024-01-03T00:00:00+00:00", "2024-01-04T00:00:00+00:00", "2024-01-05T00:00:00+00:00", "2024-01-08T00:00:00+00:00", "2024-01-09T00:00:00+00:00", "2024-01-10T00:00:00+00:00"],
    "signal": {"name": "ema_cross", "params": [2, 4]},
    "mode": "long_flat"
  }
}
```

`long_flat` drops negative directions. `long_short` keeps them. `long_only` ignores the signal and stays at the scale. Costs default to a small commission, half-spread, and slippage model in basis points. Set them to zero in `costs` when you want a gross path.

### Read alerts

```json
{
  "op": "explain.alerts",
  "args": {
    "symbol": "SYN",
    "signal": {"name": "ema_cross", "params": [2, 4]},
    "close": [100, 101, 103, 102, 99, 97, 98, 104],
    "index": ["2024-01-02T00:00:00+00:00", "2024-01-03T00:00:00+00:00", "2024-01-04T00:00:00+00:00", "2024-01-05T00:00:00+00:00", "2024-01-08T00:00:00+00:00", "2024-01-09T00:00:00+00:00", "2024-01-10T00:00:00+00:00", "2024-01-11T00:00:00+00:00"],
    "config": {"run": "notes"}
  }
}
```

Each record has the time, the symbol, the score, which way the direction moved, the filter values, the last few closes, the threshold, and `config_hash`. The wording is descriptive. See `docs/ALERT_WORDING.md`.

### Use the AI explanations

AI is off by default. Nothing in the analysis CLI calls a model until you opt in.

```bash
export RIAGUARD_AI=on
export RIAGUARD_AI_BASE_URL=http://127.0.0.1:11434/v1
export RIAGUARD_AI_MODEL=llama3.2
export RIAGUARD_AI_HTTP_TOKEN="$(openssl rand -hex 16)"
```

The Rust library then computes the features, the threshold, and the regime labels, and asks the model to describe those numbers. The reply is a draft with `requires_human_approval: true` and `applied: false`. You copy the draft into your own notes if you want it. The software does not file it for you.

Two drafts are built in:

- Alert explanation: which features, which threshold, and which regime went into the latest direction change.
- Regime summary: the current trend label, realised volatility against the volatility threshold, drawdown against the drawdown threshold, and recent direction changes.

A local chat page is served on loopback at the bind address (default `127.0.0.1:8765`) when you start the HTTP server from the `ai_access` API. Paste the bearer token into the page. The token is not written to the audit log.

MCP clients can speak newline-delimited JSON-RPC on stdio, or `POST /mcp` on loopback with the same bearer token. The tools are read-only.

### Turn AI off

```bash
export RIAGUARD_AI=off
```

Unset is also off. With AI off, both the Python CLI and the Rust CLI return `ai_disabled` for `ai.explain_alert`, the HTTP server is not started by the library's serve function, and analysis ops behave as they do with the package alone. No model endpoint is contacted.

### Use a local model

Point `RIAGUARD_AI_BASE_URL` at an OpenAI-compatible server on the same machine:

| server | typical base URL |
|---|---|
| Ollama | `http://127.0.0.1:11434/v1` |
| llama.cpp | `http://127.0.0.1:8080/v1` |
| vLLM | `http://127.0.0.1:8000/v1` |

Loopback HTTP is allowed. A remote host is refused unless the URL is `https` and `RIAGUARD_AI_ALLOW_REMOTE=on`. Put a hosted key in `RIAGUARD_AI_API_KEY` or in a file named by `RIAGUARD_AI_API_KEY_FILE` (mode 600). Do not commit the key. The audit log stores a redacted preview.

Tests of the AI layer use a mock backend. They do not download a model.

## Data

Bundled sample files under `src/riaguard/sample_data/` are historical Yahoo prices shipped with the Python package for its existing offline tests. New Rust tests use synthetic series. Prefer passing your own CSV through `data.load_csv` or the `close` array on an analysis op.

`quality.expected_sessions` is an approximate NYSE weekday calendar (weekdays minus regular holidays, with 31 December kept when New Year's observance would otherwise remove that Friday). It is not a full exchange calendar. Ad-hoc closures are not listed.

## What this manual does not cover

Order entry, broker connections, and client-specific recommendations are out of scope. Do not add them. If a draft from the model uses prescriptive language, discard the draft. The facts JSON next to the draft is the record that came from the library.
