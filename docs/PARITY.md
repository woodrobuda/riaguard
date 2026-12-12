<!-- Copyright 2026 Roy Woods -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Parity report

Python in `src/riaguard` is the reference. The Rust port is compared by sending the same JSON request to `python -m riaguard` and to the Rust `riaguard` CLI (`riaguard.cli.v1`).

Tolerances, absolute plus relative:

- exact: strings, booleans, integers, config hashes, split index lists
- `1e-12`: closed forms (EMA, costs, Sharpe on short series, drawdown fixtures)
- `1e-8`: filters, Butterworth coefficients, group delay, Hilbert, rolling windows
- `1e-6`: Welch/periodogram, Kalman, wavelets, PBO, walk-forward scores

Synthetic generators do **not** reproduce NumPy's Generator bit stream. Their indexes (business days, column names) are compared; price paths are a documented gap. Pass explicit arrays into analysis ops when both engines must see the same numbers.

AI ops are Rust-only. The Python CLI returns `unsupported_op`. With `RIAGUARD_AI` unset the Rust CLI returns `ai_disabled` and does not contact a model.

| op | status | note |
|---|---|---|
| `streaming.ema` | match | atol 1e-8 rtol 1e-9 |
| `streaming.sma` | match | atol 1e-8 rtol 1e-9 |
| `streaming.wma` | match | atol 1e-8 rtol 1e-9 |
| `streaming.fir` | match | atol 1e-8 rtol 1e-9 |
| `streaming.kalman_trend` | match | atol 1e-6 rtol 1e-6 |
| `streaming.kalman_hedge` | match | atol 1e-6 rtol 1e-6 |
| `streaming.rolling_zscore` | match | atol 1e-8 rtol 1e-9 |
| `spectral.butter_lowpass` | match | atol 1e-8 rtol 1e-9 |
| `spectral.periodogram` | match | atol 1e-6 rtol 1e-6 |
| `spectral.welch` | match | atol 1e-6 rtol 1e-6 |
| `spectral.dominant_period` | match | atol 1e-6 rtol 1e-6 |
| `spectral.group_delay` | match | atol 1e-6 rtol 1e-6 |
| `spectral.hilbert_phase` | match | atol 1e-6 rtol 1e-6 |
| `spectral.wavelet_denoise` | match | atol 1e-6 rtol 1e-6 |
| `spectral.wavelet_mra` | match | atol 1e-6 rtol 1e-6 |
| `signals.compute` | match | atol 1e-8 rtol 1e-9 |
| `signals.compute` | match | atol 1e-8 rtol 1e-9 |
| `signals.compute` | match | atol 1e-8 rtol 1e-9 |
| `signals.compute` | match | atol 1e-8 rtol 1e-9 |
| `signals.compute` | match | atol 1e-8 rtol 1e-9 |
| `strategies.compute` | match | atol 1e-8 rtol 1e-9 |
| `strategies.compute` | match | atol 1e-8 rtol 1e-9 |
| `backtest.run_signal` | match | atol 1e-8 rtol 1e-9 |
| `backtest.assert_causal` | match | pass/fail agrees; sampled cut indexes are not bit-identical |
| `backtest.assert_causal` | match | pass/fail agrees; sampled cut indexes are not bit-identical |
| `engine.simulate` | match | atol 1e-8 rtol 1e-9 |
| `engine.target_position` | match | atol 1e-8 rtol 1e-9 |
| `engine.sizing_scale` | match | atol 1e-8 rtol 1e-9 |
| `engine.run` | match | atol 1e-8 rtol 1e-9 |
| `metrics.sharpe` | match | atol 1e-8 rtol 1e-9 |
| `metrics.sortino` | match | atol 1e-8 rtol 1e-9 |
| `metrics.cagr` | match | atol 1e-8 rtol 1e-9 |
| `metrics.max_drawdown` | match | atol 1e-8 rtol 1e-9 |
| `metrics.max_drawdown_duration` | match | atol 1e-8 rtol 1e-9 |
| `metrics.hit_rate` | match | atol 1e-8 rtol 1e-9 |
| `metrics.turnover` | match | atol 1e-8 rtol 1e-9 |
| `metrics.exposure` | match | atol 1e-8 rtol 1e-9 |
| `metrics.summary` | match | atol 1e-8 rtol 1e-9 |
| `metrics.drawdown` | match | atol 1e-8 rtol 1e-9 |
| `metrics.equity_curve` | match | atol 1e-8 rtol 1e-9 |
| `metrics.expected_max_sharpe` | match | atol 1e-8 rtol 1e-8 |
| `splits.walk_forward` | match | atol 1e-6 rtol 1e-6 |
| `splits.purged_kfold` | match | atol 1e-8 rtol 1e-9 |
| `explain.config_hash` | match | atol 1e-8 rtol 1e-9 |
| `explain.alerts` | match | atol 1e-8 rtol 1e-9 |
| `costs.apply` | match | atol 1e-8 rtol 1e-9 |
| `quality.expected_sessions` | match | atol 1e-8 rtol 1e-9 |
| `quality.adjust_for_splits` | match | atol 1e-8 rtol 1e-9 |
| `quality.regular_session` | match | atol 1e-8 rtol 1e-9 |
| `bars.tick` | match | atol 1e-8 rtol 1e-9 |
| `bars.volume` | match | atol 1e-8 rtol 1e-9 |
| `signals.compute` | match | atol 1e-8 rtol 1e-9 |
| `spectral.rolling_causal` | match | atol 1e-6 rtol 1e-6 |
| `quality.check_bars` | match | atol 1e-8 rtol 1e-9 |
| `plugins.list` | match | atol 1e-8 rtol 1e-9 |
| `data.synthetic_prices` | gap | business-day index matches; price path is not NumPy's Generator |
| `data.synthetic_ticks` | gap | same column schema; tick times follow a different RNG than NumPy |
| `data.fetch` | gap | business-day index matches; price path is not NumPy's Generator |
| `ai.status` | gap | Rust-only advisory feature; Python returns unsupported_op |
| `ai.explain_alert` | gap | Rust-only advisory feature; Python returns unsupported_op |
| `streaming.iir` | match | atol 1e-8 rtol 1e-9 |
| `spectral.zero_phase` | match | atol 1e-6 rtol 1e-6 |
| `backtest.walk_forward` | match | atol 1e-6 rtol 1e-6 |
| `engine.walk_forward` | match | atol 1e-6 rtol 1e-6 |
| `metrics.pbo` | match | atol 1e-6 rtol 1e-6 |

**Summary:** 60 match, 5 gap, 0 fail, 65 ops.
