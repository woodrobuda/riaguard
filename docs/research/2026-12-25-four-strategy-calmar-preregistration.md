# Pre-registration: four-strategy blend, Calmar tuning, and overfitting audit

**Analysis, not financial advice.** This document locks the research design **before** any
strategy backtest is run and before any selection or holdout performance number is inspected.
Hypothetical simulated research only. riaguard never places orders.

| item | locked value |
|---|---|
| Document date | 2026-12-25 (filename); committed 2026-12-26 UTC |
| Repository | `woodrobuda/riaguard` |
| Branch | `cursor/four-strategy-calmar-eval-7c9c` |
| Production code | Unchanged. Research lives under `research/` and `docs/research/`. |
| Holdout rule | Holdout metrics are computed **once**, after this file is committed. No rule, cost, stop, blend weight, or parameter is changed after holdout numbers are seen. |

This pre-registration is the first commit on the research branch. Later commits may add
code, cached public data provenance, and the findings report. They may **not** rewrite the
locked rules below. If a data source fails, the failure is reported; rules are not retuned.

---

## 1. Purpose

1. Evaluate four published-style sleeves, standalone and blended with riaguard's existing
   core overlay, against an S&P 500 total-return benchmark, on a **selection** window and a
   **strictly disjoint holdout** window, including identifiable market regimes.
2. Audit whether retuning riaguard's walk-forward selector from Sharpe to Calmar improves
   **held-out** risk-adjusted results, or mainly overfits a single drawdown path.
3. Document how riaguard currently mitigates overfitting, and recommend further controls.

No live trading. No fabricated prices. Synthetic series, if used, are labeled as
**synthetic sensitivity stress tests** and are never mixed into empirical public-data tables.

---

## 2. Data sources, availability probe, and limitations

Availability was probed on 2026-12-26 UTC **before** this commit. Probe results are data
coverage facts, not strategy returns.

### 2.1 Daily public data (primary empirical sample)

| series | source | ticker | probed range | notes |
|---|---|---|---|---|
| S&P 500 total return / OHLC | Yahoo Finance via `yfinance` | `SPY` | 2010-01-04 → 2026-12-24 | `adj_close` for total return; raw OHLC for Gemini fifths |
| NASDAQ tradable proxy | Yahoo | `QQQ` | 2010-01-04 → 2026-12-24 | Grok sleeve; NASDAQ-100 ETF, not the Composite index |
| Gold | Yahoo | `GLD` | 2010-01-04 → 2026-12-24 | Gemini gold momentum |
| Nikkei 225 | Yahoo | `^N225` | 2010-01-04 → 2026-12-25 | JPY price index; USD conversion via `USDJPY=X` |
| USDJPY / EURUSD daily | Yahoo | `USDJPY=X`, `EURUSD=X` | 2010-01-01 → 2026-12-25 | FX conversion and daily fallback only |
| DAX | Yahoo | `^GDAXI` | 2010-01-04 → 2026-12-23 | daily fallback / regime context only |
| Fed funds target upper | FRED | `DFEDTARU` | through 2026-12-25 | regime label |
| CPI | FRED | `CPIAUCSL` | through 2026-11-01 | YoY inflation; last print lagged |
| Effective fed funds | FRED | `DFF` | through 2026-12-22 | robustness for the rate regime |

Stooq CSV endpoints returned a JavaScript browser challenge from this VM and are **not**
used. Bundled `src/riaguard/sample_data/` ends 2026-09-30 and is reserved for offline CI,
not for the headline study.

Yahoo daily timestamps are treated as session dates. US ETF returns use dividend-adjusted
closes. `^N225` has no dividend adjustment in Yahoo; Nikkei results are price-index returns
converted to USD. That limitation is reported, not patched with invented dividends.

### 2.2 Intraday public data

Yahoo Finance intraday lookback from this VM on 2026-12-26:

| interval | Yahoo lookback | probed window |
|---|---|---|
| 1-minute | ~7 days | 2026-12-16/17 → 2026-12-24/25 |
| 5-minute | last 60 days | 2026-10-01 → 2026-12-24 (SPY/`^GSPC`); `^GDAXI` through 2026-12-23 |
| 1-hour | ~730 days | SPY from 2024-01-30; FX from 2024-03-11 |

Yahoo 5-minute history is **too short** for the locked 2010–2018 / 2019–2026 split. It is
used only as a recent microstructure cross-check, not as the headline ORB or FX sample.

**Primary intraday source:** Dukascopy public datafeed, 1-minute BID candles
(`BID_candles_min_1.bi5`, LZMA). Month in the URL is 0-indexed. Probe facts:

| instrument | Dukascopy id | coverage probe |
|---|---|---|
| USD/JPY | `USDJPY` | 1-minute present on 2010-01-04 and 2026-12-22 |
| EUR/USD | `EURUSD` | 1-minute present on 2016-01-04, 2019-01-03, 2022-01-03; 2010/2026 probes hit HTTP 503/timeouts and will be retried at download time |
| S&P 500 CFD | `USA500IDXUSD` | 2011-07-01 returned 404; 2012-01-03 present through 2026-12-22 |
| DAX CFD | `DEUIDXEUR` | 2013-07-01 returned 404; 2014-07-01 present through 2026-12-22 |

Dukascopy candles are **CFD/broker quotes**, not the cash index tape or CME futures. Spreads
on the Dukascopy feed are not assumed to equal retail FX or ETF spreads. Empirical fills use
the locked cost model in §5, not a zero-spread mid.

If a Dukascopy day fails after retries, that session is skipped and counted in a missing-data
log. Missing sessions are **not** filled with synthetic prices.

Timezone / DST:

- Store Dukascopy minutes as UTC (the feed's native day boundary).
- Convert with IANA zones: `America/New_York`, `Europe/Berlin`, `Europe/London`, `Asia/Tokyo`.
- US cash open = 09:30 `America/New_York`. DAX cash open = 09:00 `Europe/Berlin` (Xetra).
- Tokyo has no DST. London and New York / Berlin DST are handled by zone conversion, including
  the weeks when US and EU DST dates differ.
- Gotobi windows are defined in `Asia/Tokyo`. EUR/USD windows are defined in `Europe/London`.

### 2.3 What will not be treated as empirical evidence

- Yahoo 5-minute 60-day sample: descriptive only.
- Any synthetic path used to stress stops, gaps, or cost multipliers: labeled
  **SYNTHETIC SENSITIVITY**, never pooled with public-data CAGR/Sharpe tables.
- Hourly Yahoo bars: not a substitute for 5-minute ORB or 9:30–9:55 Tokyo windows.

---

## 3. Sample split (locked, disjoint)

| window | start | end | use |
|---|---|---|---|
| Warm-up | first available bar | day before selection metrics start | SMA/vol estimators only; no metric credit |
| **Selection (in-sample)** | 2010-01-04 | 2018-12-31 | rule evaluation, Calmar vs Sharpe choice, cost calibration checks |
| **Holdout (out-of-sample)** | 2019-01-01 | last available session on or before 2026-12-24 | reported once; never used to choose rules |

The two windows do not overlap. Indicator warm-up may use pre-2010 bars if a source has them;
performance metrics never include warm-up bars.

ORB exception, locked because of Dukascopy coverage: the ORB sleeve starts on the first date
when **both** `USA500IDXUSD` and `DEUIDXEUR` 1-minute files exist. Probe evidence puts that
start in 2014 (DAX missing in mid-2013, present 2014-07-01). Selection metrics for ORB
therefore cover `[ORB start, 2018-12-31]`; holdout remains 2019-01-01 onward. The shorter
ORB selection window is a data limitation, not a license to move the holdout.

Walk-forward riaguard sleeves are computed on the full causal history, then **sliced** to
the selection and holdout windows. Fold training never uses holdout bars when the reported
metric is a holdout metric: a fold whose test window starts in 2019 may train on late
selection bars, which is standard walk-forward and is **not** the same as picking a Calmar
specification after seeing 2019–2026 results.

---

## 4. Strategy rules (locked)

All daily sleeves are causal: the decision at the close of day *t* earns the return of day
*t+1* (riaguard `delay=1`). Intraday sleeves decide and fill on the same session using only
bars already printed; they do not use the session close to enter.

Cash earns 0. No leverage above 1.0× sleeve notional. No pyramiding.

### 4.1 riaguard core sleeve (existing production research overlay)

Locked to the published phase-1 configuration. **Not retuned for Part 1.**

- Instrument: `SPY` total-return close.
- Candidates: `signals.DSP_GRIDS` (`ema_cross` 9 configs, `kalman_slope` 6, `butter_trend` 4;
  19 total — phase-1 `all_dsp` used these three families).
- Mode: `long_flat`. Sizing: unit, max leverage 1.
- Walk-forward: `train=756`, `test=126`, rolling, `gap=0`, `delay=1`.
- Selector: net-of-cost **Sharpe** (`engine.walk_forward(..., select_metric=metrics.sharpe)`).
- Costs: `CostModel(commission_bps=1, half_spread_bps=1, slippage_bps=2, borrow_bps_per_year=50)`.

This is the "existing core strategy" blended in Part 1. Part 2 compares this Sharpe selector
with a Calmar selector; Part 2 does **not** change the production default.

### 4.2 Grok — NASDAQ daily 3-tranche trend

- Instrument: `QQQ` adjusted close.
- Three equal tranches, weights 1/3 each.
- Tranche *k* is long when `close > SMA(n_k)`, else cash, with `n = (50, 150, 200)`.
- No stop. No short. No discretionary override.
- Sleeve exposure = mean of the three tranche positions (0, 1/3, 2/3, or 1).
- Expected turnover: on the order of ~20 trades/year across the three tranches (reported, not targeted).

### 4.3 Gemini — S&P 500 and Nikkei daily dip, Gold momentum

Range fifths use that session's high and low. If `high == low`, no signal.

**Dip rule (SPY and `^N225`), long only:**

- Enter at the close of day *t* if `(close - low) / (high - low) <= 0.20` (close in the bottom fifth).
- Exit at the close of day *t+1* if that day's close is in the **upper half** of day *t+1*'s
  range (`(close - low) / (high - low) >= 0.50`); otherwise exit at the close of day *t+2*.
- Maximum hold: 2 sessions after entry.
- Emergency stop: if, on a hold day, `low <= entry_close * (1 - 0.02)`, exit at the stop
  price `entry_close * 0.98` (gap through the stop fills at the open if `open` is already
  through the stop). Stop is checked before the discretionary close exit.

**Gold momentum (`GLD`), long only:**

- Enter at the close of day *t* if `(close - low) / (high - low) >= 0.80` (close in the top fifth).
- Exit at the close of day *t+1* if that day's close is in the **lower half** of the range
  (`(close - low) / (high - low) <= 0.50`); otherwise exit at the close of day *t+2*.
- Same 2% emergency stop and gap rule as the dip sleeve.

Gemini sleeve = equal-weight average of the three instrument sub-sleeves (1/3 each). Nikkei
P&L is converted from JPY to USD with the contemporaneous `USDJPY=X` close-to-close return
while the Nikkei sub-sleeve is invested. One position per instrument at a time; a new entry
is ignored until the current hold ends.

### 4.4 ChatGPT — S&P 500 and DAX 30-minute opening-range breakout

Instruments: Dukascopy `USA500IDXUSD` and `DEUIDXEUR`, aggregated from 1-minute BID to
5-minute bars.

**S&P cash session (`America/New_York`):**

- Opening range = high/low of 1-minute bars with start stamps in `[09:30, 10:00)`.
- Direction filter: range is "up" if the last 1-minute close before 10:00 is **strictly above**
  the 09:30 open; "down" if strictly below; if equal, no trade.
- After 10:00, scan 5-minute closes. Up day: buy on the first 5-minute close **strictly above**
  the range high. Down day: sell short on the first 5-minute close **strictly below** the range low.
- Stop: opposite side of the opening range (long stop = range low; short stop = range high).
- No take profit.
- Time exit: 12:00 `America/New_York` (2.5 hours after the 09:30 open), at that bar's close
  if still open.
- If a 5-minute bar's range trades through both the entry trigger and the stop, assume the
  stop is hit (conservative). If both long and short triggers print on a no-direction day,
  no trade.

**DAX cash session (`Europe/Berlin`):** same rules with open 09:00, range `[09:00, 09:30)`,
time exit 11:30.

One trade per index per cash session. Sleeve = equal-weight average of the two index
sub-sleeves. DAX EUR P&L is converted to USD with `EURUSD=X` daily returns on days the DAX
sub-sleeve traded; if that FX print is missing, the day's DAX USD return is omitted and logged.

### 4.5 Claude — clock/calendar FX

Instruments: Dukascopy `USDJPY` and `EURUSD` 1-minute BID.

**Gotobi USD/JPY (`Asia/Tokyo`):**

- Nominal Gotobi dates: calendar days 5, 10, 15, 20, 25, 30.
- **Rollback convention (locked):** if the nominal date is a Saturday, Sunday, or Japanese
  bank holiday, the observation rolls **backward** to the previous Japanese business day.
  If two nominal dates collapse onto the same business day, a single Gotobi session is run.
- Japanese bank holidays locked as: Saturdays, Sundays, 1–3 January, Coming of Age Day
  (second Monday of January), National Foundation Day (11 Feb), Emperor's Birthday
  (23 Feb from 2020; 23 Dec before 2019), Vernal Equinox (approx. 20/21 Mar), Showa Day
  (29 Apr), Constitution Day (3 May), Greenery Day (4 May), Children's Day (5 May),
  Marine Day (third Monday of July), Mountain Day (11 Aug from 2016), Respect for the Aged
  Day (third Monday of September), Autumnal Equinox (approx. 22/23 Sep), Sports Day
  (second Monday of October; 10 Oct in 2020/2021 Olympic years), Culture Day (3 Nov),
  Labour Thanksgiving Day (23 Nov), and substitute holidays when a national holiday falls
  on Sunday (observed the next non-holiday weekday). Year-end bank holidays 31 December
  are included.
- Trade 1: long USD/JPY from 09:30 to 09:55 Tokyo.
- Trade 2: short USD/JPY from 09:55 to 10:30 Tokyo.
- Entry and exit at the 1-minute open of the named minute (09:30, 09:55, 10:30).

**Weekday EUR/USD (`Europe/London`, DST-aware):**

- Monday–Friday, excluding UK bank holidays (New Year, Good Friday, Easter Monday, Early May,
  Spring bank holiday, Summer bank holiday, Christmas, Boxing Day, and published substitute
  days).
- Short EUR/USD from 09:00 to 13:00 London, filled at those minutes' 1-minute opens.

**Stop (every Claude trade):** 0.20% adverse move from the entry price. Long stop =
`entry * (1 - 0.002)`; short stop = `entry * (1 + 0.002)`. Checked on subsequent 1-minute
high/low. Gap through the stop fills at the next available 1-minute open. Stop has priority
over the time exit if both occur in the same minute.

Expected frequency ~390 trades/year is an implication of the calendar rules, not a target
to be tuned toward.

---

## 5. Costs, spreads, slippage, funding (locked)

Cost multiplier sweep, applied to **every** commission, spread, slippage, and funding term:
**0×, 1× (realistic), 2× (stressed)**. Headline tables use 1×. 0× is a diagnostic, not a
result to advertise.

### 5.1 Daily ETF / index sleeves (per side, 1×)

| sleeve | commission | half-spread | slippage | total per side |
|---|---|---|---|---|
| SPY / QQQ / GLD | 1.0 bp | 1.0 bp | 2.0 bp | 4.0 bp |
| `^N225` | 1.0 bp | 4.0 bp | 3.0 bp | 8.0 bp |
| riaguard core | 1.0 bp | 1.0 bp | 2.0 bp | 4.0 bp + 50 bp/yr borrow on shorts (none in long-flat) |

### 5.2 Intraday ORB (per side, 1×)

| instrument | commission | half-spread | slippage | total per side |
|---|---|---|---|---|
| `USA500IDXUSD` | 0.5 bp | 1.0 bp | 1.5 bp | 3.0 bp |
| `DEUIDXEUR` | 0.5 bp | 1.5 bp | 2.0 bp | 4.0 bp |

Stop fills pay an extra 1× slippage (already inside the per-side figure when the stop is a
marketable exit). No overnight funding: both ORB books are flat by the time exit.

### 5.3 FX (1×)

Pip definition: USD/JPY 0.01; EUR/USD 0.0001.

| pair | full spread | slippage | commission equivalent | round-trip cost |
|---|---|---|---|---|
| USD/JPY | 1.0 pip | 0.3 pip per side | 0.2 pip per side | 2.0 pips |
| EUR/USD | 0.8 pip | 0.2 pip per side | 0.2 pip per side | 1.6 pips |

Half-spread is paid on entry and exit. Stop exits pay an extra 0.3 pip (USD/JPY) or 0.2 pip
(EUR/USD).

**Funding / rollover:** Claude and ORB trades are specified to be flat before 17:00
`America/New_York`. Locked funding charge = 0 when the position is closed before rollover.
If a data gap forces a hold across 17:00 New York, charge 1.0 bp of notional per night
(USD/JPY) or 0.6 bp (EUR/USD) at 1×, and log the event. Daily Nikkei USD conversion does
not add a separate FX carry; the USDJPY spot change is the conversion.

Costs are charged on traded notional. A 1/3 Grok tranche pays costs on 1/3 of sleeve equity.

---

## 6. Blends (locked)

Daily USD returns, aligned to the SPY session calendar. A sleeve with no print that day
contributes 0 (cash). Rebalance to target weights at each daily close; rebalance turnover
is charged at the SPY 1× (or 0×/2×) cost rate on the absolute weight change.

| blend id | weights |
|---|---|
| `core` | 100% riaguard Sharpe walk-forward long-flat SPY |
| `grok` / `gemini` / `chatgpt` / `claude` | 100% that sleeve |
| `core_plus_<sleeve>` | 50% core + 50% that sleeve |
| `four_equal` | 25% each of the four research sleeves |
| `five_equal` | 20% each of core + four research sleeves |
| `spy_bh` | 100% SPY buy-and-hold, 4 bp entry cost on day 1 only |

No blend weight is optimized on selection or holdout.

---

## 7. Market regimes (locked)

Regimes are labeled from **SPY** and FRED only, using information available at the prior
close (causal). A day may belong to more than one regime; each regime is reported separately.
Days in none of the four labels go to `other`.

| regime | definition on day *t* (using data through *t−1*) |
|---|---|
| `bull_low_vol` | SPY close > 200-day SMA **and** 20-day realized vol < trailing 252-day median of that vol |
| `bear_drawdown` | SPY close is at least 10% below its running maximum close |
| `high_rate_inflation` | last available CPI YoY ≥ 3.0% **or** last available `DFEDTARU` ≥ 3.0% |
| `sideways_choppy` | absolute SPY 60-day return < 3% **and** 20-day realized vol ≥ trailing 252-day median |

CPI YoY uses the latest FRED print whose observation month is strictly before month *t*
(publication lag). `DFEDTARU` is forward-filled from its last change.

---

## 8. Metrics (locked)

Reported separately for selection and holdout, at 0× / 1× / 2× costs:

- Net CAGR, annualized volatility, Sharpe, Sortino, Calmar
- Maximum drawdown
- Win rate (fraction of **trades** with net P&L > 0; for daily overlays, fraction of
  invested days with net return > 0, labeled as such)
- Profit factor (sum of winning trade P&L / absolute sum of losing trade P&L)
- Trade count and annualized turnover
- Cost drag (gross CAGR − net CAGR, and cost bps/year)
- Correlation of daily net returns to the riaguard core sleeve and to SPY buy-and-hold

Sharpe and Sortino use 252 periods/year for daily series. Risk-free rate = 0, matching
riaguard `metrics.sharpe`. Calmar = CAGR / |maxDD|.

Losers, drawdowns, cost drag, and failures to beat SPY or to improve holdout Calmar/Sharpe
are reported in the same tables as winners.

---

## 9. Part 2 — Calmar tuning protocol (locked)

Production objective today: `engine.walk_forward` selects the candidate with the best
training-window **Sharpe** (`src/riaguard/engine.py`, default `select_metric=M.sharpe`;
Rust port hard-codes Sharpe in `crates/riaguard/src/engine.rs`).

Experiments, all on SPY total-return close, long-flat, same 19 DSP candidates, same costs:

1. Walk-forward Sharpe selector (production) vs walk-forward **Calmar** selector
   (`select_metric=metrics.calmar`), `train=756`, `test=126`, `gap=0`.
2. Same pair with embargo `gap=21`.
3. Static pick: on the **selection window only**, choose the single candidate with the best
   net Sharpe, and separately the best net Calmar; freeze; score both on the holdout.
4. Parameter-neighborhood: for the selection-window Calmar winner, score adjacent grid
   points on the holdout (no re-picking).
5. Overfitting diagnostics already in-tree: `metrics.deflated_sharpe_ratio`,
   `metrics.pbo_cscv`, `splits.purged_kfold`, `splits.walk_forward_splits(..., gap=)`.

A Calmar tune is called a **meaningful held-out improvement** only if, on the holdout at 1×
costs, Calmar-selected walk-forward beats Sharpe-selected walk-forward on **both** Calmar
and max drawdown, without a lower Sharpe of more than 0.05. Otherwise the result is
"no meaningful held-out improvement" or "overfit / mixed."

Holdout numbers are not used to choose among experiments 1–4. All four are reported.

---

## 10. Implementation constraints

- Do not modify `src/riaguard/`, `crates/`, existing tests, or CI workflows except if a
  change is required to keep CI green — and none is planned.
- `.github/workflows/` on `main` contains `ci.yml` and `dco.yml` only. No
  `python-reference-frozen` job is present. Research code still stays out of the Python
  reference package.
- New unit tests live in `tests/test_research_four_strategy.py` and must pass offline
  without network.
- Research runner: `research/run_four_strategy_calmar.py`.
- Findings: `docs/research/2026-12-25-four-strategy-calmar-report.md`.
- Every report and research module carries the disclaimer **Analysis, not financial advice.**

---

## 11. What would falsify a positive claim

- After 1× costs, a sleeve or blend with higher selection Calmar than SPY but lower holdout
  Calmar is **not** evidence of a durable edge.
- A Claude or ORB result that is positive at 0× and negative at 1× is a cost failure.
- A Calmar walk-forward that wins on selection and loses on holdout is overfitting.
- Incomplete Dukascopy coverage is reported as incomplete; it is not replaced with invented bars.
