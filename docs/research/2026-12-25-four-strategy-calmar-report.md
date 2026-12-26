# Four-strategy blend, Calmar tuning, and overfitting audit

**Analysis, not financial advice.** Hypothetical simulated research on public historical
data. No orders were placed. Past simulated results do not predict future results.

Pre-registration: [`2026-12-25-four-strategy-calmar-preregistration.md`](2026-12-25-four-strategy-calmar-preregistration.md)
(commit `121220e`, written **before** any backtest). Machine-readable numbers:
[`2026-12-25-four-strategy-calmar-results.json`](2026-12-25-four-strategy-calmar-results.json).
Reproduce with `python research/run_four_strategy_calmar.py` after installing
`riaguard[yfinance,parquet]`.

Headline, stated first:

* After realistic (1×) costs, **none of the four research sleeves, and none of the locked
  blends, beat SPY buy-and-hold on holdout CAGR**.
* **Grok** (QQQ 3-tranche SMA) is the only research sleeve that stayed profitable after
  1× costs and posted a higher holdout Sharpe (0.99) and Calmar (0.86) than SPY (0.88 /
  0.48), with a smaller holdout drawdown (−17.9% vs −33.7%). Holdout CAGR was 15.4% vs
  SPY 16.3%. That is a risk-shape difference, not excess wealth versus the benchmark.
* **Gemini, ChatGPT ORB, and Claude FX fail after costs.** Claude looks strong at 0×
  (selection Sharpe 1.53) and is negative at 1×. That is a cost failure, not an edge.
* The locked five-sleeve blend lost money on the selection window at 1× costs (CAGR −0.2%)
  and made 0.7% on the holdout, versus SPY 16.3%.
* Tuning riaguard walk-forward by **Calmar instead of Sharpe improved selection Calmar
  and then lost on the holdout**. Under the pre-registered rule, that is **not** a
  meaningful held-out improvement. It is evidence of single-path drawdown overfitting.

---

## 1. Data: sources, ranges, and limitations

### 1.1 Daily

| series | source | range used | notes |
|---|---|---|---|
| SPY, QQQ, GLD | Yahoo Finance via `yfinance` | 2010-01-04 → 2026-12-24 | `adj_close` total return; Gemini uses raw SPY/GLD OHLC |
| `^N225` | Yahoo | 2010-01-04 → 2026-12-25 | price index, **no dividend adjustment**; USD-converted with `USDJPY=X` |
| `USDJPY=X`, `EURUSD=X` | Yahoo | 2010-01-01 → 2026-12-25 | conversion and scale checks |
| `^GSPC`, `^GDAXI` | Yahoo | through 2026-12-24 / 2026-12-23 | scale checks only |
| CPIAUCSL, DFEDTARU, DFF | FRED CSV | CPI through 2026-11; funds through 2026-12 | regime labels |

Stooq returned a JavaScript challenge from this VM and was not used. Bundled sample CSVs
end 2026-09-30 and were not used for headline numbers.

### 1.2 Intraday

Yahoo 5-minute history from this VM covered only the last 60 days (2026-10-01 →
2026-12-24) and 1-minute history about 7 days. That is too short for the locked split.

The pre-registration named Dukascopy 1-minute BID candles as the primary intraday source.
Probe downloads succeeded (USDJPY 2010–2026, SPX CFD from 2012, DAX CFD from 2014). A
full download then hit repeated HTTP 503 and SSL EOF rate limits (only 23 day-files
cached). **No Dukascopy bars enter the performance tables.**

Empirical 1-minute bars therefore come from **HistData.com Generic ASCII M1 bid bars**,
a freely downloadable public source reached from this VM. This is a data-availability
fallback, not a rule change. Last-bar closes matched Yahoo daily references within 0.3%.

| HistData id | instrument | first bar (UTC) | last bar (UTC) | raw timezone |
|---|---|---|---|---|
| SPXUSD | S&P 500 | 2010-11-14 23:00 | 2026-11-13 21:13 | EST (UTC−5), **no DST shift** |
| GRXEUR | DAX | 2010-11-15 07:00 | 2026-11-13 20:58 | same |
| USDJPY | USD/JPY | 2010-01-03 22:00 | 2026-11-13 21:58 | same |
| EURUSD | EUR/USD | 2010-01-03 22:00 | 2026-11-13 21:58 | same |

December 2026 HistData files were not published. Daily sleeves run through 2026-12-24;
intraday sleeves stop at 2026-11-13. Stamps were localized as fixed UTC−5 and converted
with IANA zones. Spot checks recovered 09:30 `America/New_York` S&P cash opens in both
January and July, and 09:30 `Asia/Tokyo` USD/JPY bars.

HistData index series are vendor bid bars, not the cash auction tape or CME futures.
Some DAX sessions are missing the exact 09:00 Berlin minute; those sessions trade only
if the locked opening-range bar count is met. Missing minutes were **not** filled.

No synthetic prices were mixed into the empirical tables. No synthetic stress path was
required after HistData M1 became available.

### 1.3 Split

* Selection: 2010-01-04 → 2018-12-31 (SPY sessions: 2,264 days).
* Holdout: 2019-01-01 → 2026-12-24 (2,007 days). Daily holdout was scored once.
* riaguard walk-forward needs 756 training bars, so the first out-of-sample fold starts
  in 2013. Part 1 aligns every sleeve to the full SPY calendar and treats pre-fold days
  as cash, which lowers core **selection** CAGR (5.1%). Part 2 scores the walk-forward
  out-of-sample index itself (Sharpe-WF selection CAGR 7.7%). Both conventions were
  fixed before holdout scoring; they are not interchangeable.

---

## 2. Part 1 — standalone sleeves and blends vs S&P 500

Costs: 0× / 1× realistic / 2× stressed, as locked. Headline tables are **1×**.
Win rate and profit factor are trade-level. Core walk-forward does not emit a trade
list; its invested-day hit rate is about 54–55%.

### 2.1 Selection window, 1× costs

| sleeve | CAGR | vol | Sharpe | Sortino | Calmar | maxDD | win rate | PF | trades | cost drag CAGR | corr core | corr SPY |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY buy-and-hold | 11.4% | 14.9% | 0.80 | 1.12 | 0.59 | −19.3% | n/a | n/a | 1 | 0.0% | 0.58 | 1.00 |
| riaguard core (Sharpe WF) | 5.1% | 8.7% | 0.61 | 0.83 | 0.29 | −17.5% | n/a | n/a | n/a | 0.1% | 1.00 | 0.58 |
| Grok QQQ 3-SMA | 9.0% | 11.9% | 0.79 | 1.09 | 0.65 | −13.8% | 39.7% | 2.29 | 131 | 0.4% | 0.66 | 0.68 |
| Gemini dip/momentum | −0.7% | 5.6% | −0.10 | −0.15 | −0.05 | −14.3% | 51.7% | 1.01 | 1,029 | 4.2% | 0.17 | 0.22 |
| ChatGPT 30-min ORB | −13.3% | 4.9% | −2.86 | −3.52 | −0.18 | −72.5% | 33.1% | 0.52 | 2,968 | 10.5% | −0.01 | −0.04 |
| Claude clock FX | −0.4% | 3.8% | −0.09 | −0.14 | −0.03 | −12.9% | 44.1% | 0.97 | 3,533 | 6.3% | −0.01 | −0.08 |
| 50/50 core+Grok | 7.1% | 9.4% | 0.78 | 1.07 | 0.49 | −14.5% | 39.7% | 2.29 | 131 | 0.2% | 0.88 | 0.70 |
| 50/50 core+Gemini | 2.3% | 5.6% | 0.43 | 0.60 | 0.21 | −10.9% | 51.7% | 1.01 | 1,029 | 2.2% | 0.87 | 0.57 |
| 50/50 core+ORB | −4.4% | 5.0% | −0.89 | −1.16 | −0.13 | −33.8% | 33.1% | 0.52 | 2,968 | 5.6% | 0.87 | 0.49 |
| 50/50 core+Claude | 2.4% | 4.7% | 0.53 | 0.73 | 0.23 | −10.5% | 44.1% | 0.97 | 3,533 | 3.2% | 0.92 | 0.50 |
| four equal research | −1.5% | 3.8% | −0.37 | −0.50 | −0.08 | −18.0% | 40.8% | 0.98 | 7,661 | 5.6% | 0.57 | 0.57 |
| five equal | −0.2% | 4.3% | −0.02 | −0.02 | −0.02 | −10.8% | 40.8% | 0.98 | 7,661 | 4.5% | 0.81 | 0.64 |

Grok selection trades: 131 / 9 years ≈ 14.6 per year, near the ~20/year sketch.
Claude selection trades: 3,533 / 9 years ≈ 393 per year, matching the ~390/year sketch.

### 2.2 Holdout window, 1× costs (never used to choose rules)

| sleeve | CAGR | vol | Sharpe | Sortino | Calmar | maxDD | win rate | PF | trades | cost drag CAGR | corr core | corr SPY |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY buy-and-hold | **16.3%** | 19.3% | 0.88 | 1.24 | 0.48 | −33.7% | n/a | n/a | 1 | 0.0% | 0.59 | 1.00 |
| riaguard core | 5.8% | 11.4% | 0.55 | 0.76 | 0.27 | −21.4% | n/a | n/a | n/a | 0.6% | 1.00 | 0.59 |
| Grok | 15.4% | 15.7% | **0.99** | 1.38 | **0.86** | **−17.9%** | 42.2% | 4.27 | 102 | 0.4% | 0.68 | 0.62 |
| Gemini | −0.5% | 5.9% | −0.05 | −0.08 | −0.02 | −21.5% | 51.1% | 1.06 | 926 | 4.1% | 0.21 | 0.34 |
| ChatGPT ORB | −13.0% | 5.0% | −2.72 | −3.39 | −0.19 | −67.1% | 35.4% | 0.59 | 2,973 | 11.8% | 0.01 | −0.02 |
| Claude FX | −3.4% | 3.1% | −1.10 | −1.66 | −0.12 | −27.7% | 45.0% | 0.85 | 3,033 | 5.5% | −0.03 | 0.01 |
| 50/50 core+Grok | 10.7% | 12.5% | 0.88 | 1.21 | 0.59 | −18.2% | 42.2% | 4.27 | 102 | 0.5% | 0.89 | 0.66 |
| 50/50 core+Gemini | 2.8% | 6.9% | 0.43 | 0.60 | 0.17 | −16.5% | 51.1% | 1.06 | 926 | 2.4% | 0.91 | 0.63 |
| 50/50 core+ORB | −3.8% | 6.3% | −0.59 | −0.80 | −0.14 | −28.3% | 35.4% | 0.59 | 2,973 | 6.6% | 0.91 | 0.53 |
| 50/50 core+Claude | 1.3% | 5.9% | 0.25 | 0.34 | 0.09 | −13.7% | 45.0% | 0.85 | 3,033 | 3.2% | 0.96 | 0.57 |
| four equal research | −0.6% | 4.8% | −0.10 | −0.14 | −0.04 | −13.9% | 41.7% | 1.15 | 7,034 | 5.8% | 0.62 | 0.61 |
| five equal | 0.7% | 5.5% | 0.16 | 0.21 | 0.05 | −13.5% | 41.7% | 1.15 | 7,034 | 4.8% | 0.84 | 0.66 |

Holdout losers, stated plainly:

* Gemini, ORB, Claude, the four-sleeve research blend, and the five-sleeve blend all
  **failed to beat SPY** on CAGR, Sharpe, and Calmar.
* ORB lost money **even at 0× costs** on the holdout (CAGR −1.1%). Costs then took
  another 11.8 percentage points of CAGR.
* Claude holdout CAGR was +2.1% at 0× and **−3.4% at 1×**. Cost drag was 5.5 CAGR
  points, about 557 bps/year. At 2×, holdout CAGR was −8.6% and maxDD −52.3%.
* Gemini holdout was +3.6% at 0× and −0.5% at 1×.
* Blending a losing high-turnover sleeve into riaguard reduced the damage versus the
  standalone loser and still left the blend far behind SPY.

Grok holdout correlation to SPY is 0.62. The Calmar improvement is mostly smaller
drawdowns from being in cash, not a low-correlation diversifier.

### 2.3 Cost-sensitivity sweep (holdout CAGR)

| sleeve | 0× | 1× realistic | 2× stressed |
|---|---|---|---|
| SPY | 16.3% | 16.3% | 16.3% |
| riaguard core | 6.4% | 5.8% | 7.3% |
| Grok | 15.8% | 15.4% | 15.0% |
| Gemini | 3.6% | −0.5% | −4.4% |
| ChatGPT ORB | −1.1% | −13.0% | −23.4% |
| Claude FX | 2.1% | −3.4% | −8.6% |
| five equal | 5.5% | 0.7% | −3.5% |

Core 2× holdout CAGR is higher than 1× because walk-forward **re-selects** candidates
net of the stressed costs and can pick slower filters. That is the same non-monotonic
cost effect documented in `docs/reports/phase1_results.md`. It is not evidence that
higher costs help.

### 2.4 Regime-by-regime holdout, 1× costs

Regime labels are causal (prior close / lagged CPI). A day can sit in more than one
regime. Figures below are **conditional annualizations of the days in that label**,
not a tradable regime-switching book. SPY’s high “bear/drawdown” conditional CAGR
(31.5% holdout, 116.9% selection) is the rebound-heavy subset of days that are still
≥10% below the prior peak; it is not a buy-and-hold bear-market return.

Holdout excess CAGR versus SPY (sleeve − SPY), 1×:

| sleeve | bull / low-vol | bear / drawdown | high-rate / inflation | sideways / choppy |
|---|---|---|---|---|
| riaguard core | −2.2% | −29.6% | −10.0% | **+2.3%** |
| Grok | **+3.3%** | −10.8% | +0.1% | **+24.9%** |
| Gemini | −14.9% | −23.2% | −14.8% | −14.4% |
| ChatGPT ORB | −22.9% | −45.1% | −24.6% | −22.3% |
| Claude FX | −13.9% | −34.4% | −15.9% | −13.1% |
| five equal | −10.3% | −28.9% | −13.1% | −5.5% |

Grok’s large sideways/choppy excess is a small 249-day slice and should not be
over-read. Core’s only positive holdout excess is the same choppy slice, with a
smaller drawdown than SPY (−10.4% vs −23.2%). In bear/drawdown days the long-flat
core missed the rebound and lagged SPY by a wide margin.

No blend beat SPY in the bull, bear, or high-rate holdout slices.

---

## 3. Part 2 — Calmar tuning and overfitting audit

### 3.1 What riaguard currently optimizes

* Python: `engine.walk_forward(..., select_metric=M.sharpe)` in
  `src/riaguard/engine.py`. Each fold picks the candidate with the best **training-window
  net Sharpe**.
* Rust port: `crates/riaguard/src/engine.rs` hard-codes `metrics::sharpe` for the same
  choice. There is no Calmar selector in production.
* Phase-1 research (`scripts/phase1_research.py`) records `"select_metric": "sharpe"`.
* Default costs: `CostModel` 1 + 1 + 2 bps per side; phase-1 adds 50 bp/year short borrow.

This study did **not** change those defaults.

### 3.2 Calmar vs Sharpe on the locked split (SPY, long-flat, 19 DSP candidates, 1×)

| selector | window | CAGR | Sharpe | Calmar | maxDD |
|---|---|---|---|---|---|
| WF Sharpe, gap 0 (production) | selection | 7.7% | 0.75 | 0.44 | −17.5% |
| WF Sharpe, gap 0 | **holdout** | **5.8%** | **0.55** | **0.27** | **−21.4%** |
| WF Calmar, gap 0 | selection | 8.2% | 0.80 | 0.60 | −13.8% |
| WF Calmar, gap 0 | **holdout** | **5.1%** | **0.45** | **0.19** | **−26.7%** |
| WF Sharpe, gap 21 | holdout | 4.8% | 0.46 | 0.25 | −19.1% |
| WF Calmar, gap 21 | holdout | 4.3% | 0.39 | 0.16 | −26.7% |

Static pick on the **selection window only**:

* Best selection Sharpe: `ema_cross(50, 150)`.
* Best selection Calmar: `ema_cross(50, 150)` (same name).
* That frozen name on the holdout: CAGR 6.6%, Sharpe 0.49, Calmar 0.22, maxDD −30.0%.

Pre-registered verdict rule: Calmar WF must beat Sharpe WF on holdout Calmar **and**
maxDD, without Sharpe falling by more than 0.05. Result: **no meaningful held-out
improvement**. Calmar selection raised in-sample Calmar from 0.44 to 0.60 and then
produced a worse holdout Calmar, a worse holdout Sharpe, and a deeper holdout drawdown.

Holdout DSR (19 trials): Sharpe-WF 0.77, Calmar-WF 0.68. Neither clears 0.95.
Selection-window PBO (CSCV, 10 blocks) is **0.56** for every walk-forward variant:
picking the best in-sample DSP configuration is no better than chance out of sample.

### 3.3 Parameter-neighborhood stability

The selection Calmar winner `ema_cross(50, 150)` ranks **last of 19** on holdout Calmar
(0.22). Nearby EMA names on the holdout range from Calmar 0.25 to 0.53. The best
holdout Calmar in the same grid is `kalman_slope(1e-05, 1e-07)` at 0.75 — a name that
was **not** the selection winner. Using that holdout ranking to switch would itself be
holdout tuning, so it is reported only as instability, not as a new recommended
parameter.

### 3.4 How riaguard already mitigates overfitting

Cited from the current tree:

| control | where |
|---|---|
| Causal signals; `delay >= 1` | `src/riaguard/engine.py` `simulate`, `assert_causal`; tests `test_signals_are_causal_truncate_and_perturb`, `test_delay_zero_rejected` |
| Walk-forward OOS stitch, switching costs charged | `engine.walk_forward`; `docs/BACKTESTING.md` |
| Optional embargo `gap=` | `splits.walk_forward_splits`; `test_walk_forward_splits` |
| Purged/embargoed k-fold | `splits.purged_kfold`; `test_purged_kfold` |
| Costs inside the selection metric | `walk_forward` scores `simulate(...).returns` net of `CostModel` |
| Deflated Sharpe and PBO/CSCV | `metrics.deflated_sharpe_ratio`, `metrics.pbo_cscv`; `test_expected_max_sharpe_and_dsr`, `test_pbo_noise_vs_skill` |
| Published negative results | `docs/reports/phase1_results.md`: DSP WF beat buy-and-hold Sharpe in 4/40 cases |
| Small pre-declared grids | `signals.DSP_GRIDS` (19 DSP names) |

Gaps that remain:

* Production walk-forward default `gap=0` (no embargo).
* Selector is a single metric on one contiguous training window; Calmar makes that
  window’s **single worst drawdown** the objective.
* `purged_kfold` exists but is not the walk-forward default.
* Phase-1 PBO is computed, then not used as a gate.
* No parameter-neighborhood stability check before a name is published.
* Cost stress is a side table, not part of the selection rule.

### 3.5 Prioritized recommendations (do not implement in this PR)

1. **Keep Sharpe as the production walk-forward objective.** This holdout does not
   support switching to Calmar.
2. **Default a non-zero embargo** (`gap=21` or a purged walk-forward) and publish both
   gapped and ungapped OOS numbers.
3. **Require neighborhood stability**: reject a selected name if adjacent grid points
   lose more than a pre-set holdout-free threshold on the training window.
4. **Gate publication on DSR and PBO**, not only on the point Sharpe. Selection PBO
   0.56 here is a warning, not a pass.
5. **Make 2× cost stress part of selection**, especially before any high-turnover
   sleeve is discussed.
6. **Report Calmar and maxDD beside Sharpe**, without letting Calmar become the
   in-sample objective.
7. If Calmar is studied again, use a **drawdown distribution** (ulcer, CDaR, or
   average of several worst drawdowns), not one maxDD path.

---

## 4. Implementation notes and honesty checks

* Production package `src/riaguard/` and Rust crates were not modified.
* `.github/workflows/` contains `ci.yml` and `dco.yml` only; no `python-reference-frozen`
  job is present. Research code lives in `research/` with offline tests in
  `tests/test_research_four_strategy.py`.
* Blend weights were locked at 50/50 and equal-weight; none were optimized.
* Holdout numbers were not used to change stops, costs, calendars, or blend weights.
* Gemini Nikkei results inherit Yahoo’s unadjusted `^N225` price index.
* ORB and FX results inherit HistData bid bars and the locked cost model, not a
  reconstructed historical tape of retail spreads.

**Analysis, not financial advice.**
