<!-- Copyright 2026 Roy Woods -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Security scan

Scanned on 12 December 2026 from this branch. No credentials are stored in the tree. Analysis code does not place orders.

## What was run

| check | result |
|---|---|
| `python scripts/check_alert_wording.py` | passed (`alert wording OK`) |
| `pytest -q` | 55 passed, 1 skipped (live Polygon, no key in the environment) |
| `cargo audit` | failed closed on transitive and unmaintained advisories listed below |
| `cargo deny check` | bans ok, sources ok, licenses ok with one warning, advisories failed on the same RustSec set |
| `pip-audit` | not run. The image's system Python is externally managed (PEP 668) and `python3-venv` is not installed, so a scanner virtualenv could not be created. The repository's existing Python scan is the alert-wording script above. |

## `cargo audit`

`cargo audit` loaded the RustSec database and reported these crates from `Cargo.lock`. None of them are hand-written in this port. They arrive through Polars 0.44.2 (Arrow IO, time zones, optional Python bindings) or through `chrono`, which this port uses for timestamps.

| crate | id | title | fix available |
|---|---|---|---|
| fast-float 0.2.0 | RUSTSEC-2025-0003 | segmentation fault from a missing bound check | no |
| fast-float 0.2.0 | RUSTSEC-2024-0379 | multiple soundness issues | no |
| pyo3 0.21.2 | RUSTSEC-2026-0177 | missing `Sync` bound on a closure API | yes, >= 0.29.0 |
| pyo3 0.21.2 | RUSTSEC-2025-0020 | buffer overflow in `PyString::from_object` | yes, >= 0.24.1 |
| quick-xml 0.36.2 | RUSTSEC-2026-0194 | quadratic duplicate-attribute check | yes, >= 0.41.0 |
| quick-xml 0.36.2 | RUSTSEC-2026-0195 | unbounded namespace allocation | yes, >= 0.41.0 |
| chrono 0.4.46 | RUSTSEC-2026-0543 | unmaintained | no |
| chrono-tz 0.8.6 and 0.10.4 | RUSTSEC-2026-0555 | unmaintained | no |
| chrono-tz-build 0.2.1 | RUSTSEC-2026-0559 | unmaintained | no |
| humantime 2.4.0 | RUSTSEC-2026-0542 | unmaintained | no |
| paste 1.0.15 | RUSTSEC-2024-0436 | unmaintained | no |
| memmap2 0.7.1 | RUSTSEC-2026-0186 | unchecked pointer offset | yes, >= 0.9.11 |

### What was changed

- Session-hour conversion no longer calls `chrono-tz` from riaguard code. It uses the post-2007 US Eastern rule (UTC-4 from 07:00 UTC on the second Sunday in March until 06:00 UTC on the first Sunday in November, otherwise UTC-5). `quality.regular_session` still matches the Python reference on the 2024 daylight-saving sample in the parity harness. Polars 0.44 still depends on `chrono-tz`, so the crate remains in the lockfile.
- `deny.toml` allows `BSL-1.0` (OSI, used by `xxhash-rust` via Polars) and `CDLA-Permissive-2.0` (the CA-bundle license used by `webpki-roots` via rustls). It records that `polars-arrow-format` 0.1.0 ships an Apache-2.0 `LICENSE` file and no SPDX field.

### What was not changed, and why

Polars 0.44.2 pins `fast-float` 0.2.0, `quick-xml` 0.36.2, `pyo3` 0.21.2, and `memmap2` 0.7.1. Those versions are inside Polars, not chosen by this port. Moving the whole dataframe stack to a later Polars line is a separate upgrade: it does not fix `fast-float` (no fixed release) and it would still pull `chrono`. The optional PyO3 module in `crates/riaguard-py` uses PyO3 0.23 and is not part of the workspace that `cargo audit` scans with the Polars 0.21 copy.

`chrono` has no patched release. The port needs it for timestamps. The advisory is "unmaintained", not a patch we can apply.

This repository does not parse untrusted XML, does not call `PyString::from_object`, and does not map files with `memmap2` in its own code. Those APIs sit under Polars' IO stack. CSV in the port goes through the `csv` crate plus `flate2` for `.gz`.

## `cargo deny`

`cargo deny check`: bans ok, sources ok, licenses ok, advisories failed on the RustSec items above.

Licenses: one warning remains. `polars-arrow-format` 0.1.0 sets `license-file` and does not set `license`. The file is the Apache-2.0 text. `cargo deny` still warns `no-license-field` after a clarification entry; the check itself exits 0 for licenses.

## Python

`scripts/check_alert_wording.py` passed. It is the scan already wired in `.github/workflows/ci.yml`. `pytest` passed, including the wording tests. The skipped test is `test_polygon_live`, which the existing suite skips when `POLYGON_API_KEY` is unset. No key was set for this scan.

## AI layer

The audit log redacts bearer tokens, `sk-` keys, and assignment-style secrets before append. HTTP on loopback rejects a missing bearer token. The model key is not part of `Debug` output. Tests cover that without a live model.
