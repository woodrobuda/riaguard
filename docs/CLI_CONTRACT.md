<!-- Copyright 2026 Roy Woods -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CLI contract `riaguard.cli.v1`

The Python reference and the Rust port expose the same analysis contract. A later simulation driver can pick either engine. The field `engine` is `"python"` or `"rust"` and is the only field that is allowed to differ when a result matches.

This contract is analysis and alerts only. It never places orders. It is not investment advice.

## Invocation

```bash
python -m riaguard --input request.json
python -m riaguard < request.json
cargo run -p riaguard-cli -- --input request.json
```

The binary name after `cargo install --path crates/riaguard-cli` is `riaguard`. Whitespace in the JSON is not significant. One JSON value is written to stdout.

Exit codes:

| code | meaning |
|---|---|
| 0 | `ok` is true |
| 1 | the op ran and failed, or the op is unsupported |
| 2 | the request is empty or not JSON |

## Request

```json
{
  "contract": "riaguard.cli.v1",
  "op": "metrics.sharpe",
  "args": { "returns": [0.01, -0.01, 0.02], "periods_per_year": 252 }
}
```

`contract` may be omitted. `args` defaults to `{}`.

## Response

```json
{
  "contract": "riaguard.cli.v1",
  "ok": true,
  "op": "metrics.sharpe",
  "engine": "rust",
  "version": "0.1.0",
  "result": { "value": 0.1 }
}
```

Failures:

```json
{
  "contract": "riaguard.cli.v1",
  "ok": false,
  "op": "engine.simulate",
  "engine": "python",
  "version": "0.1.0",
  "error": { "type": "value_error", "message": "delay must be >= 1 (a signal cannot trade on its own bar's return)" }
}
```

Error types: `bad_request`, `value_error`, `assertion_error`, `unsupported_op`, `ai_disabled`.

Non-finite floats are JSON `null`. Integers stay integers when the request passed a JSON integer (no decimal point and no exponent).

## Ops

Scalar results use `{"value": ...}`. Series use `{"values": [...]}`.

| op | result |
|---|---|
| `streaming.ema` | `{values}` from `span` or `alpha` |
| `streaming.fir` | `{values}` from `taps` |
| `streaming.sma` / `streaming.wma` | `{values}` from `n` |
| `streaming.iir` | `{values}` from `b`, `a` |
| `streaming.kalman_trend` | `{level, slope}` |
| `streaming.kalman_hedge` | `{beta, alpha, innovation, variance}` |
| `streaming.rolling_zscore` | `{values}` |
| `spectral.periodogram` | `{frequency, power}` |
| `spectral.welch` | `{frequency, power}` |
| `spectral.dominant_period` | `{value}` |
| `spectral.butter_lowpass` | `{b, a}` |
| `spectral.zero_phase` | `{values}` |
| `spectral.group_delay` | `{frequency, group_delay}` |
| `spectral.wavelet_denoise` | `{values}`; wavelet `haar`, `db2`, or `db4` |
| `spectral.wavelet_mra` | `{components: [{name, values}]}` |
| `spectral.hilbert_phase` | `{amplitude, phase, period}` |
| `spectral.rolling_causal` | `{values}`; the named callable is `zero_phase` with `b` and `a` |
| `signals.compute` | `{direction, score, features, index?}` |
| `strategies.compute` | `{values, index}` |
| `backtest.run_signal` | equity, returns, position, stats |
| `backtest.walk_forward` | the same, plus `chosen` |
| `backtest.assert_causal` | `{causal: true}` or `assertion_error` |
| `bars.time` / `bars.tick` / `bars.volume` / `bars.dollar` | OHLCV-like columns |
| `costs.apply` | `{per_side_bps, trade_cost, holding_cost}` |
| `engine.simulate` / `engine.run` / `engine.walk_forward` | simulated path and stats |
| `engine.target_position` / `engine.sizing_scale` | `{values}` |
| `engine.assert_causal` | `{causal: true}` or `assertion_error` |
| `explain.alerts` | `{alerts: [...]}` |
| `explain.config_hash` | `{config_hash}` |
| `explain.write_jsonl` | `{path}`; `logged_at` is the wall clock |
| `metrics.*` | the matching Python function |
| `splits.walk_forward` / `splits.purged_kfold` | `{folds}` |
| `quality.check_bars` / `clean_bars` / `expected_sessions` / `bad_ticks` / `adjust_for_splits` / `regular_session` | the matching report |
| `data.synthetic_prices` / `data.synthetic_ticks` | OHLCV or ticks. Same seed matches NumPy's default Generator |
| `data.load_csv` | OHLCV |
| `data.fetch` | `{frame, source}`; `allow_network` defaults to false |
| `plugins.list` | `{names}` |
| `ai.status` | `{enabled, engine}` even when AI is unset (`enabled` is false) |
| `ai.explain_alert` / `ai.regime_summary` | `ai_disabled` when `RIAGUARD_AI` is unset. Same message on both CLIs |

`data.fetch` with `allow_network: false` returns source `synthetic (network disabled)` and does not open a socket. That default keeps tests and the simulation driver offline.

## What is not bit-identical

- `engine` in the envelope (`python` or `rust`). With `RIAGUARD_AI` unset, `ai.status` still differs only in that field.
- `rolling_causal` on the CLI accepts the built-in `zero_phase` filter. Arbitrary Python callables stay on the Python function, not on this contract.
- Wavelets on the Rust CLI are `haar`, `db2`, and `db4`.
- Plug-ins: Python discovers `riaguard.plugins` entry points. Rust uses `PluginRegistry` and the CLI lists an empty set unless a process registers one. There is no entry-point scan in the binary.

`data.synthetic_prices`, `data.synthetic_ticks`, and the offline `data.fetch` fallback draw from NumPy's default Generator (PCG64, ziggurat normal, ziggurat exponential) in the same order as `src/riaguard/data.py`. `assert_causal` samples its cut index with `Generator.integers` on that stream, so the index inside an `assertion_error` matches. The error type is `assertion_error`.

Float comparison for a driver should use the tolerances in `docs/PARITY.md` (about `1e-8` for closed forms and `1e-6` for Welch, Kalman, wavelets, and PBO).
