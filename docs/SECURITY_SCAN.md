<!-- Copyright 2026 Roy Woods -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Security scan

Scanned on 12 December 2026 from this branch. No credentials are stored in the tree. Analysis code does not place orders.

## What was run

| check | result |
|---|---|
| `cargo audit` 0.23.0 | passed. No vulnerability advisories. Two unmaintained advisories are ignored in `.cargo/audit.toml` (see below). |
| `cargo deny check` 0.22.3 | passed (`advisories ok, bans ok, licenses ok, sources ok`). |
| `pip-audit` 2.10.0 on the project (`pip-audit . --skip-editable`) | passed. `No known vulnerabilities found`. |
| `python scripts/check_alert_wording.py` | passed (`alert wording OK`) |
| `pytest -q` | 55 passed, 1 skipped (live Polygon, no key in the environment) |
| `cargo test --workspace` | passed |
| `cargo run -p parity` | 67 match, 0 gap, 0 fail |

`pip-audit` was installed with `python3 -m pip install --user --break-system-packages pip-audit` because the image Python is externally managed. The scan audits this repository (`pip-audit .`), which builds a temporary environment from `pyproject.toml`. It does not audit unrelated packages that happen to be installed on the machine. The same command is the `security` job in `.github/workflows/ci.yml`, next to `cargo audit` and `cargo deny check`.

## `cargo audit`

The default dependency tree no longer contains Polars 0.44.2. That line pinned `fast-float` 0.2.0, `quick-xml` 0.36.2, `pyo3` 0.21.2, and `memmap2` 0.7.1, and it also pulled `chrono-tz`, `humantime`, and a second `paste` user. CSV loading uses the `csv` crate and `flate2`. OHLCV stays in the owned struct. `data::to_polars` was removed with that dependency so those crates are not in `Cargo.lock` (204 crates after the change).

`cargo audit` then reports only unmaintained advisories that have no patched release. They are ignored in `.cargo/audit.toml`. Nothing in that file is a vulnerability or a soundness bug.

| crate | id | title | why it is ignored |
|---|---|---|---|
| chrono 0.4.46 | RUSTSEC-2026-0543 | unmaintained | No patched release. Used for business-day calendars and RFC3339 timestamps, not for certificate times or other security boundaries. `cargo deny` ignores the same id, with the same reason, in `deny.toml`. |
| paste 1.0.15 | RUSTSEC-2024-0436 | unmaintained | No fixed upgrade. Transitive macro dependency of `simba` via `statrs`. riaguard does not call it. The advisory assigns no vulnerability. |

## `cargo deny`

`cargo deny check` exits 0. Advisories are clean after the chrono ignore above. `paste` is not in the deny advisory failure set, so it is not listed in `deny.toml` (an unused ignore would fail the check).

Warnings that do not fail the check:

- duplicate versions of `base64`, `syn`, and `windows-sys` (`multiple-versions = "warn"`)
- license allowances that this graph does not use: `CC0-1.0`, `MPL-2.0`, `Unicode-DFS-2016`

The Polars license clarification and the `BSL-1.0` allowance's only previous user left with Polars. `CDLA-Permissive-2.0` remains for the CA bundle used by rustls.

## Python

`pip-audit . --skip-editable` reported no known vulnerabilities in the resolved project dependencies (numpy, pandas, scipy, PyWavelets, matplotlib, pytest, and their dependencies). `riaguard` itself is the local project and is skipped as an editable install.

`scripts/check_alert_wording.py` passed. The skipped pytest is `test_polygon_live`, which the existing suite skips when `POLYGON_API_KEY` is unset.

## AI layer

The audit log redacts bearer tokens, `sk-` keys, and assignment-style secrets before append. HTTP on loopback rejects a missing bearer token. The model key is not part of `Debug` output. Tests cover that without a live model.
