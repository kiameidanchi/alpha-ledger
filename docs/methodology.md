# Methodology

This page is the long version of the README's methodology section. All settings
live in [`config/config.yaml`](../config/config.yaml); nothing below is
hard-coded anywhere else.

## Question and targets

For each of 21 US securities (SPY and 20 large stocks), after each close *t*,
predict:

| Target | Definition | Scored with |
|:--|:--|:--|
| Direction | 1 if the close-to-close return from *t* to *t+1* is positive | accuracy, balanced accuracy, log loss, Brier score, AUC |
| Beats SPY | 1 if the stock's return from *t* to *t+1* is above SPY's (not defined for SPY itself) | the direction metrics, plus daily rank IC and a top-5 minus bottom-5 spread |
| Volatility, 1 day | variance proxy of day *t+1* | QLIKE, RMSE of volatility |
| Volatility, 5 days | mean variance proxy over *t+1 … t+5* | QLIKE, RMSE of volatility |

The daily variance proxy is the squared overnight gap plus the Garman-Klass
intraday estimator, computed from split- and dividend-adjusted prices. Range
estimators are several times less noisy than squared close-to-close returns,
which makes volatility forecasts easier to tell apart.

QLIKE (`y/f − log(y/f) − 1` on variances) is used because it is robust to the
noise in the volatility proxy: rankings of forecasts under QLIKE agree with
rankings under the true, unobservable variance (Patton, 2011).

## Data

* **Prices:** Yahoo Finance via `yfinance` (raw OHLCV plus adjusted close),
  with Stooq as a fallback. Bad rows (non-positive prices, high below low) are
  dropped, never patched. A blank day is a special case, below.
* **Market series:** VIX, the US dollar index, and three bond ETFs (HYG, LQD,
  IEF) used as a credit-risk gauge.
* **Rates:** 10-year, 2-year and 3-month Treasury constant-maturity yields
  from the US Treasury's daily par yield curve (FRED's source; FRED's CSV is
  the fallback).
* **Calendar:** `exchange_calendars` (XNYS), so holidays and half days are
  exact.
* **News:** GDELT headlines scored by FinBERT, collected live only (see below).

Every downloaded table is frozen into a dated snapshot with SHA-256 hashes;
backtest results name the snapshot they used.

### Point in time

Each input is used only from the moment it was public:

| Input | Known at the close of | Why |
|:--|:--|:--|
| Prices, bond ETFs | the same day | trade until 16:00 New York |
| VIX | the same day | settles 16:15, before the daily run |
| Dollar index | the next day | settles after 17:00 |
| Treasury yields | two sessions later | published the next business day, plus one session of margin |

Only series that are market observations, and so are never revised, are used.
Revised macro series (GDP, payrolls) would need a vintage database.

### Missing days

Yahoo sometimes leaves a whole session blank, as it did for every symbol on 22
December 2026. Features and labels work row by row, so an unnoticed gap would
turn a two-day move into a one-day one. Three rules deal with it:

* The missing session is rebuilt from the vendor's hourly prices and marked as
  rebuilt. Checked for six symbols on 20 ordinary sessions, the rebuilt highs
  and lows typically equal the official ones, and the close is typically within
  10 basis points (it misses the closing auction).
* A rebuilt day may feed a forecast, but never a score. A prediction stays
  pending until every session it covers has an official daily price.
* If a session can't be rebuilt, no forecast is made. The job tries again
  through the night until the next open. A session that still ends up without a
  forecast is listed in the README, because it can't be filled in later.

### News sentiment is live-only

GDELT's free DOC API returns article lists for roughly the last three months
only. A feature that exists for three months cannot be tested over a 2012+
walk-forward without either back-filling it (dishonest) or shrinking the test
to a few weeks (meaningless). So headlines are collected and scored every day
from launch, logged append-only, and kept out of every model until there is
enough history to test the feature with the same rules as everything else.

## Features

All features at *t* use data up to the close of *t* only:

* returns over 1, 2, 5, 10, 21, 63, 126 and 252 days; 12-1 momentum;
  volatility-scaled momentum; distance from the 52-week high;
* volatility: close-to-close, Parkinson and Garman-Klass over 5, 21 and 63
  days; HAR components (1, 5, 22 days); EWMA variance; short/long vol ratio;
* volume: log volume relative to its 5- and 21-day averages; dollar volume;
* overnight gap and intraday return;
* market context: SPY returns and volatility, 63-day beta, return relative to
  SPY;
* sector context: sector mean returns and each stock's excess over them;
* cross-sectional ranks (within a single day) of returns, volatility and
  volume;
* VIX level and change, VIX minus realised volatility, dollar index changes,
  credit (HYG and LQD minus IEF), yields, the 10y-2y spread and their changes;
* calendar: day of week, month, month end, sessions to the next trading day
  (pre-holiday).

## Validation

**Walk-forward.** Expanding training window, test blocks of 63 sessions, first
test day 2012-01-03. Before each test block, the 5 sessions whose labels would
reach into it are purged from training.

**Nested tuning.** Hyperparameters are chosen inside each training window with
4-fold *purged* k-fold: training rows within 5 sessions before a validation
fold are removed (purge), and so are the 5 sessions after it (embargo), because
serially correlated features would otherwise leak the fold. The search re-runs
yearly; refits in between reuse the chosen settings.

**Leakage tests that can fail** (`tests/test_leakage.py`, `tests/test_models.py`):

* *Truncation test.* Rebuild all features using data up to *T* only and
  compare with the features at *T* from the full history. Any feature that
  looks forward changes, whatever the code that computes it looks like.
* *Deliberate leak.* Tomorrow's return is added as a feature; both the
  truncation test and a label-correlation check must flag it, and only it.
* *Purging.* With purge set to zero, an overlap check must fire, proving the
  check can detect the leak it guards against.
* *GARCH and the regime model* must give identical forecasts at *t* whether or
  not later data exists. The test also confirms that hmmlearn's smoothed
  probabilities *would* fail this check.
* *Portfolio timing.* On a random walk, a signal built from already-known data
  must show no edge, and a signal that knows tomorrow must show a huge one
  (proving returns line up with signals).

## Models

| Family | Direction | Volatility |
|:--|:--|:--|
| Baselines | always up; each stock's historical up-rate; 21-day momentum (calibrated) | yesterday's variance; EWMA (λ = 0.94) |
| Volatility models | | GARCH(1,1), GJR-GARCH, EGARCH (Student t, per stock); HAR-RV (per stock OLS) |
| Classic ML | L2 logistic regression; LightGBM | ridge on log variance; LightGBM on log variance |
| Deep learning | LSTM, TCN, transformer (trained on a GPU, run via ONNX) | same networks, variance head |
| Ensemble | logistic stack on base log-odds + regime | ridge stack on log forecasts |

Volatility baselines and GARCH get a single scale factor fitted on each
training window, because the target proxy and close-to-close variance differ
slightly in scale. The regime detector is a two-state Gaussian HMM on SPY's
return and log variance, using *filtered* (not smoothed) probabilities. The
ensemble is trained only on out-of-sample base predictions.

## Statistics

* **Diebold-Mariano** tests on the daily *average* loss across stocks, with a
  Newey-West variance and the Harvey-Leybourne-Newbold correction. Averaging
  first matters: the 21 stocks on one day are highly correlated, and treating
  them as independent would overstate significance roughly twentyfold.
* **Registry.** Every configuration run is appended to
  `results/registry.jsonl`, whether it won or lost.
* **Rank IC** for beats-SPY: the Spearman correlation, across the 20
  stocks, between the forecast and the next-day excess return, averaged over
  days, with a t-statistic from the daily series. The long-short spread buys
  the five highest forecasts and sells the five lowest, before costs.
* **Deflated Sharpe ratio** (Bailey and López de Prado, 2014) for the
  simulated portfolio, counting every tradeable variant tried.

## Backtest gate and live ledger

A model version goes live only if its walk-forward loss is below its
reference (best direction baseline, a coin flip for beats-SPY, or GARCH(1,1))
with a DM p-value under 0.05.
Baselines are always live because they are the yardstick. Live predictions are
appended to a hash-chained CSV and committed before the next open; a test
checks that no commit ever rewrote a past row. Versions that fail the gate still have
their predictions logged before the open, in a separate shadow ledger with the
same hash chain, so a later promotion can be checked against an honest record.

## Simulated portfolio

$10,000 of paper money. After each close, hold stocks whose ensemble P(up) is
above 0.52, weighted by inverse predicted volatility and scaled to a 15%
annualised volatility target (63-day covariance), long only, at most 20% per
stock. Orders fill at the **next open**; returns are open to open; every trade
pays 5 bp commission plus 5 bp slippage. An idealised version (fill at the
same close, no costs) is shown only to measure how much any edge depends on
timing and costs.

## Limitations

* **Survivorship bias.** The stocks are today's giants. A 2012 investor could
  not have known that NVDA, AVGO or LLY would be in this list. Anything that
  tilts towards these names in the backtest looks better than it would have
  been in real time. The live ledger does not have this problem going forward.
* **Twenty stocks is a small universe.** Cross-sectional signals are weak
  with so few names.
* **Daily data only.** The volatility proxy is built from daily OHLC, not
  intraday data.
* **Costs are a flat assumption.** Real slippage depends on size and timing.
* **Yahoo data** is free and occasionally revised by the vendor; the dated
  snapshot freezes what the backtest saw.
