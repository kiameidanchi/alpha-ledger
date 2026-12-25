<div align="center">

# alpha-ledger

**Can machine learning predict the stock market? A live, public, time-stamped test.**

<a href="https://github.com/kiameidanchi/alpha-ledger/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/kiameidanchi/alpha-ledger/actions/workflows/ci.yml/badge.svg"></a>
<a href="LICENSE"><img alt="Licence: MIT" src="https://img.shields.io/badge/licence-MIT-0072B2"></a>
<img alt="Python 3.11 or newer" src="https://img.shields.io/badge/python-3.11%2B-0072B2">
<!-- LEDGER-BADGE:START -->
<img alt="Last ledger update: 2026-12-24" src="https://img.shields.io/badge/last%20ledger%20update-2026--12--24-0072B2">
<!-- LEDGER-BADGE:END -->

<br>
<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/trades-dark.png">
  <img alt="kiameidanchi.com/trades: forecast candles over the real ones for SPY, the expected range for the next five days, and the forecasts for the next session" src="results/figures/trades-light.png" width="100%">
</picture>

</div>

## The headline

Over 13 years of walk-forward testing, no model predicted the **direction** of the next day better than simple baselines: the best, a stacked ensemble, called 52.8% of days correctly, against 52.9% for always saying "up" (Diebold-Mariano p = 0.62). **Volatility** is different: the ensemble's next-day forecasts have 24% lower error than GARCH(1,1), the standard model (DM t = −9.4). Against a tougher rival, a three-input regression called log-HAR, the error is still 15% lower (DM t = −10.1), and the gain holds in both halves of the test. The live record below tests the same claims on days that hadn't happened when the predictions were made.

A third question, **which stock beats the market tomorrow**, sits in between. As calibrated probabilities the forecasts are no better than a coin flip (log-loss ratio 0.9998, p = 0.21), so they stay in the shadow ledger. As a *ranking* they once carried a small signal, but it has faded. The daily rank correlation (IC) was 0.037 in the first half of the test, up to February 2020 (t = 6.4), and 0.009 in the second (t = 1.4), too little to tell from luck. Averaged over all 13 years it is 0.023, worth 14.6% a year before costs for a top-five minus bottom-five book. It wouldn't pay: the gain is gone once a trade costs 0.03%, and the simulations here assume 0.10%. Part of it is survivorship, since a model that only knows each stock's past up-rate already reaches an IC of 0.016. The live ledger will say whether anything is left.

**How long until the live record means anything?** Longer than a few good weeks. If the volatility edge is as large live as in the backtest, it has an even chance of showing after about 150 trading days (seven months), and four chances in five after about 310. The ranking would need around two years at its 13-year average, and more than thirteen at its strength since 2020.

**See it live:** [kiameidanchi.com/trades](https://kiameidanchi.com/trades) draws every forecast as a ghost candle over the real one, with a five-day range cone and a daily leaderboard of the 20 stocks. The [Track record](https://kiameidanchi.com/trades/#record) tab has the simulated portfolio and every model tried, including the ones that failed.

<!-- SCOREBOARD:START -->
*Live record: 3 trading days scored. Newest forecast: made after the close of 2026-12-24.*

*No forecast was published before the open on: 2026-12-23.*

| Target | Model | Live days | Live | Reference, same days | Backtest |
|:--|:--|--:|--:|--:|--:|
| Next-day direction, accuracy | Ensemble (shadow) | 3 | 77.8% | 77.8% (Momentum) | 52.8% |
| Next-day volatility, QLIKE | Ensemble | 3 | 0.345 | 0.594 (GARCH(1,1)) | 0.397 |
| 5-day volatility, QLIKE | Ensemble | 0 | pending | pending (GARCH(1,1)) | 0.288 |
| Beats the market (v2), accuracy | Ensemble (shadow) | 3 | 61.7% | 38.3% (Coin flip) | 50.5% |

Lower QLIKE is better. *Shadow* means the model failed the backtest gate: its calls are still logged before the open, in a separate ledger, but it doesn't count as live.

<details>
<summary>Every live model</summary>

| Target | Model | Since | Days | Live | Reference, same days | Backtest |
|:--|:--|:--|--:|--:|--:|--:|
| Next-day direction | Always up v1 | 2026-12-21 | 3 | 77.8% | 77.8% | 52.9% |
| Next-day direction | Historical up-rate v1 | 2026-12-21 | 3 | 77.8% | 77.8% | 52.5% |
| Next-day direction | Momentum v1 | 2026-12-21 | 3 | 77.8% | 77.8% | 52.9% |
| Next-day volatility | EGARCH v1 | 2026-12-21 | 3 | 0.575 | 0.594 | 0.509 |
| Next-day volatility | Ensemble v1 | 2026-12-21 | 3 | 0.345 | 0.594 | 0.397 |
| Next-day volatility | EWMA v1 | 2026-12-21 | 3 | 0.570 | 0.594 | 0.557 |
| Next-day volatility | GARCH(1,1) v1 | 2026-12-21 | 3 | 0.594 | 0.594 | 0.520 |
| Next-day volatility | LightGBM v1 | 2026-12-21 | 3 | 0.330 | 0.594 | 0.397 |
| Next-day volatility | Ridge v1 | 2026-12-21 | 3 | 0.341 | 0.594 | 0.430 |
| Next-day volatility | Yesterday's vol v1 | 2026-12-21 | 3 | 0.365 | 0.594 | 0.763 |
| 5-day volatility | Ensemble v1 | 2026-12-21 | 0 | pending | pending | 0.288 |
| 5-day volatility | EWMA v1 | 2026-12-21 | 0 | pending | pending | 0.399 |
| 5-day volatility | GARCH(1,1) v1 | 2026-12-21 | 0 | pending | pending | 0.358 |
| 5-day volatility | LightGBM v1 | 2026-12-21 | 0 | pending | pending | 0.292 |
| 5-day volatility | Ridge v1 | 2026-12-21 | 0 | pending | pending | 0.305 |
| 5-day volatility | Yesterday's vol v1 | 2026-12-21 | 0 | pending | pending | 0.775 |
| Beats the market (v2) | Coin flip v1 | 2026-12-21 | 3 | 38.3% | 38.3% | 49.8% |
| Beats the market (v2) | Historical up-rate v1 | 2026-12-21 | 3 | 48.3% | 38.3% | 50.7% |
| Beats the market (v2) | Momentum v1 | 2026-12-21 | 3 | 55.0% | 38.3% | 49.7% |

</details>

**Simulated portfolio, live:** 1.1% against SPY's 0.2% since the first live trade.

<picture><source media="(prefers-color-scheme: dark)" srcset="results/figures/live-by-version-dark.png"><img alt="Direction accuracy by model version, backtest then live" src="results/figures/live-by-version-light.png" width="100%"></picture>

<details>
<summary>Model version changelog</summary>

- `2026-12-21` rejected by the gate: ensemble v1 (beats the market), logistic_l2 v1 (beats the market), lgbm_direction v1 (beats the market)
- `2026-12-21` live: ensemble v1 (next-day volatility), lgbm_logvar v1 (next-day volatility), ridge_logvar v1 (next-day volatility), egarch v1 (next-day volatility), garch11 v1 (next-day volatility), ensemble v1 (5-day volatility), lgbm_logvar v1 (5-day volatility), ridge_logvar v1 (5-day volatility), garch11 v1 (5-day volatility); rejected by the gate: ensemble v1 (direction), logistic_l2 v1 (direction), lgbm_direction v1 (direction), har_rv v1 (next-day volatility), gjr_garch v1 (next-day volatility), har_rv v1 (5-day volatility), egarch v1 (5-day volatility), gjr_garch v1 (5-day volatility)

</details>
<!-- SCOREBOARD:END -->

## How it works

```mermaid
flowchart LR
    A["Data<br/>prices · VIX · yields"] --> B["Features<br/>point in time"]
    B --> C["Models<br/>baselines · GARCH · ML"]
    C --> D["Ensemble<br/>stacked, out-of-sample"]
    D --> E["Ledger<br/>committed before the open"]
    E --> F["kiameidanchi.com/trades<br/>and this README"]
```

Every weekday after the US close, a GitHub Actions job downloads fresh data, scores yesterday's predictions against what happened, and predicts the next session for 21 large US stocks. It appends the predictions to a hash-chained ledger and commits it before the market opens. A commit's own date can be faked, so each forecast also gets a time stamp from [Sigstore](https://www.sigstore.dev), a public log outside this project, and `python3 scripts/check_time.py` checks every stamp. The first three forecasts, for 21, 22 and 24 December 2026, are older than the stamps. A model only reaches the live ledger after beating its baseline in a purged walk-forward backtest, and no past row can be changed without breaking every hash after it.

## Results

<picture><source media="(prefers-color-scheme: dark)" srcset="results/figures/vol-by-version-dark.png"><img alt="Volatility forecast error relative to GARCH(1,1) by model, twelve-month rolling; the machine-learning models stay below one throughout" src="results/figures/vol-by-version-light.png" width="100%"></picture>

Machine-learning volatility forecasts beat GARCH(1,1) in every year of the backtest, not just on average.

<picture><source media="(prefers-color-scheme: dark)" srcset="results/figures/backtest-portfolio-dark.png"><img alt="Simulated $10,000 portfolio against buying and holding SPY, 2013 to 2026; the portfolio ends lower than SPY" src="results/figures/backtest-portfolio-light.png" width="100%"></picture>

Trading the ensemble's direction calls, with realistic fills and costs, returned 7.2% a year against SPY's 13.7%: no edge after costs, as the direction results predicted.

## Quickstart

```bash
git clone https://github.com/kiameidanchi/alpha-ledger && cd alpha-ledger
uv sync --extra dev
uv run alpha-ledger backtest --data sample --max-folds 2
```

The third command runs a two-fold smoke test on a small sample with invented prices. `uv run pytest` runs the test suite. `cd trades && npm ci && npm run build` builds the page into `build/trades-site`.

## Methodology

<details>
<summary><b>Validation: walk-forward, purged and embargoed</b></summary>

<br>

Models are trained on an expanding window and tested on the next 63 trading days, 60 times, from January 2012 to December 2026. The five sessions before each test block are purged from training, because their labels reach into the test period. Hyperparameters are chosen inside each training window by purged k-fold with a five-session embargo, so test data never picks a setting.

The leakage tests can fail. One rebuilds every feature using only data up to day *t*, and any feature that changes was looking ahead. Another adds a deliberately leaky feature (tomorrow's return) and checks that both detectors flag it, and only it. Others check that the regime model uses filtered rather than smoothed probabilities, and that GARCH forecasts don't move when future data is added.

</details>

<details>
<summary><b>Models: every one tried, winners and losers, and what comes next</b></summary>

<br>

| Family | Direction and beats-SPY | Volatility |
|:--|:--|:--|
| Baselines | coin flip · always up · historical up-rate · momentum | yesterday's variance · EWMA |
| Volatility | | GARCH(1,1) · GJR-GARCH · EGARCH · HAR-RV |
| Classic ML | L2 logistic regression · LightGBM | ridge · LightGBM (log variance) |
| Deep learning, not trained yet | LSTM · TCN · transformer | same networks, second head |
| Ensemble | logistic stack + HMM regime | ridge stack |

The ensemble is trained only on out-of-sample predictions. The deep-learning models will be trained on a GPU in January 2027 ([guide](docs/gpu-training.md)) and have to pass the same gate as everything else. Every configuration ever run is logged in [`results/registry.jsonl`](results/registry.jsonl), and the full scores are in [`results/backtest`](results/backtest).

</details>

<details>
<summary><b>Metrics and significance</b></summary>

<br>

Direction and beats-SPY are scored with accuracy, balanced accuracy, log loss, Brier score and AUC, and beats-SPY also with the daily Spearman rank correlation (IC) and a top-five minus bottom-five spread. Volatility is scored with QLIKE and RMSE, against a range-based variance proxy (squared overnight gap plus Garman-Klass). Log-HAR regresses log variance on its last day, week and month; `uv run alpha-ledger stress` repeats that comparison, the trading costs, the waiting times and the two halves. Significance comes from Diebold-Mariano tests on daily average losses with Newey-West errors. Averaging across stocks first matters, because 21 stocks on the same day are far from independent. The simulated portfolio's Sharpe ratio is deflated for the number of variants tried (deflated Sharpe 0.55, so no evidence of skill).

| Backtest, Apr 2013 to Dec 2026 | Score | Baseline | DM p |
|:--|--:|--:|--:|
| Direction accuracy, ensemble | 52.8% | 52.9% (momentum) | 0.62 |
| Next-day volatility QLIKE, ensemble | 0.397 | 0.520 (GARCH) | < 0.001 |
| | | 0.466 (log-HAR) | < 0.001 |
| 5-day volatility QLIKE, ensemble | 0.288 | 0.358 (GARCH) | < 0.001 |
| | | 0.319 (log-HAR) | < 0.001 |
| Beats-SPY log loss, ensemble | 0.69302 | 0.69315 (coin flip) | 0.21 |
| Beats-SPY rank IC, ensemble | 0.023 | 0.016 (historical up-rate) | t = 5.3 |
| The same since February 2020 | 0.009 | | t = 1.4 |
| Portfolio Sharpe, after costs | 0.58 | 0.84 (SPY) | |

</details>

<details>
<summary><b>Limitations, including survivorship bias</b></summary>

<br>

**Survivorship bias.** The 20 stocks are today's giants, picked in 2026. Someone in 2012 could not have known that NVIDIA or Broadcom would end up on this list, so any strategy that leans towards these names looks better in the backtest than it could have in real time. It's why a simple "hold whatever looks slightly bullish" variant appears to beat SPY. The live ledger doesn't have this problem from launch onwards.

**Other limits.** 20 stocks is a small cross-section. The data is daily only. Costs are a flat 5 bp commission plus 5 bp slippage per trade. There is no news input: the free headline archive covers three months, far too little for a backtest. Yahoo Finance data is free and can be revised by the vendor, which is why every backtest names the dated snapshot it used.

More detail: [docs/methodology.md](docs/methodology.md).

</details>

---

<div align="center">
<sub><b>Research only. Not financial advice.</b> Every portfolio figure is simulated. Nothing here is a recommendation to buy or sell any security.<br>MIT licence.</sub>
</div>
