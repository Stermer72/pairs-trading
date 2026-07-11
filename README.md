# Pairs Trading — Statistical Arbitrage

![tests](https://github.com/Stermer72/pairs-trading/actions/workflows/tests.yml/badge.svg)

> Finds cointegrated pairs of assets and trades
> the mean-reversion of their spread in a fully market-neutral two-leg strategy.
> Part of a four-project quant portfolio, built on my event-driven backtesting engine.

![Backtest output — XOM/CVX 2018–2023](outputs/backtest_charts.png)

*Six-panel output: normalised prices, spread stability, z-score signals, trade entries/exits,
equity curves (fixed-β vs Kalman-β), and Kalman hedge ratio evolution.*

---

## What it does

Some pairs of assets move together because they are economically linked — two energy companies,
a commodity ETF and its miners. When the gap between them stretches unusually wide, the strategy
bets it will close: **short the expensive leg, long the cheap leg**, and profit as they converge.
Because both legs are held simultaneously, the overall market direction is irrelevant —
this is **market-neutral trading**, the foundation of statistical arbitrage.

The strategy only trades a pair when it is **cointegrated** — meaning a specific linear
combination of the two prices is stationary (has a fixed mean it returns to). Cointegration is
tested rigorously on a training period before any trading decision is made.

---

## Pipeline

```
Universe of prices
        |
        v  [training period only]
  ADF stationarity test
  Engle-Granger cointegration  -->  rank pairs by p-value  -->  select best
        |
        v  [training period only]
  Estimate hedge ratio beta via OLS regression
        |
        v  [test period — beta is now fixed from training]
  Spread = A - beta * B
  Rolling z-score (60-day window)
  Signal: z > +2 => short A / long B | z < -2 => long A / short B | |z| < 0.5 => exit
        |
        v
  Two-leg engine: fill both legs with realistic commission + slippage
        |
        v
  Equity curve  -->  Sharpe ratio, CAGR, max drawdown
```

The hard wall between training and test is the central design decision — see
*In-sample bias* below.

---

## Quick start

```bash
git clone https://github.com/eitanstermer/pairs-trading.git
cd pairs-trading

python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt

# Run all 50 tests
pytest

# Print backtest metrics (downloads data on first run, caches to data/prices.csv)
python scripts/run_pairs_backtest.py

# Generate the six-panel chart (opens window + saves to outputs/)
python scripts/visualize_backtest.py
```

To try a different universe, edit the `TICKERS`, `START`, `END` constants at the top of
`scripts/visualize_backtest.py`, delete `data/prices.csv`, and re-run.

---

## Example output

Running on XLE / XOM / CVX (energy sector, 2018–2023, 60/40 train/test split):

```
Training period : 2018-01-02 to 2021-08-04  (904 days)
Test period     : 2021-08-05 to 2023-12-28  (604 days)

Pair rankings (training data only):
 ticker_a ticker_b     beta  p_value  is_cointegrated
      XOM      CVX 0.912466 0.012280             True
      XLE      XOM 0.432772 0.154858            False
      XLE      CVX 0.392700 0.298132            False

Selected pair : XOM / CVX  (p=0.0123)
Training beta : 0.9125

  Fixed-beta strategy
  ------------------------------------
  Total return       : -1.70%
  CAGR               : -0.71%
  Sharpe ratio       : -0.60
  Max drawdown       :  3.11%
  # position changes : 19

  Kalman-beta strategy
  ------------------------------------
  Total return       : -2.30%
  CAGR               : -0.97%
  Sharpe ratio       : -1.62
  Max drawdown       :  2.44%
  # position changes : 65

  Final Kalman beta  : 0.685  (started at 0.0, adapted to data)
```

The small loss is a realistic out-of-sample result: XOM/CVX was cointegrated during training
(p = 0.012), but the 2022 energy supercycle caused CVX to outperform XOM structurally, breaking
the historical relationship. This is **regime risk** — explained in *Limitations* below.

---

## Modules

| File | Purpose |
|------|---------|
| `src/pairs/data.py` | Multi-symbol point-in-time bar feed; `train_test_split` |
| `src/pairs/stats.py` | `adf_test`, `hedge_ratio` (OLS), `engle_granger` |
| `src/pairs/screener.py` | Ranks all candidate pairs by cointegration p-value |
| `src/pairs/spread.py` | `build_spread` and rolling `zscore` (point-in-time) |
| `src/pairs/strategy.py` | `PairsStrategy` (fixed beta) and `KalmanPairsStrategy` (dynamic beta) |
| `src/pairs/kalman.py` | Scalar Kalman filter tracking a slowly-drifting hedge ratio |
| `src/pairs/engine.py` | Two-leg event loop; converts spread signal into two orders |
| `src/pairs/portfolio.py` | Tracks two positions; equity = cash + pos_A * price_A + pos_B * price_B |
| `src/pairs/execution.py` | Fill simulation with commission + slippage *(shared with my backtesting engine)** |
| `src/pairs/metrics.py` | Sharpe, CAGR, max drawdown, win rate *(shared with my backtesting engine)** |
| `scripts/run_pairs_backtest.py` | End-to-end script: screen, estimate, backtest, report |
| `scripts/visualize_backtest.py` | Six-panel chart — prices, spread, z-score, signals, equity, Kalman beta |

---

## The in-sample bias this design prevents

This is the main look-ahead trap of pairs trading and the easiest mistake to miss.

If you estimate the hedge ratio beta on the **full dataset** and backtest on that same data,
you have used future information to size the trade. The spread you construct looks artificially
stationary because beta was chosen with perfect hindsight. The backtest result is meaningless.

This project prevents that in three ways:

1. **Beta estimated on training period only.** `train_test_split` enforces a hard date wall.
   The test period is completely invisible during estimation.
2. **Pair selection uses only training data.** The screener runs `engle_granger` on the
   training slice; pairs that happen to cointegrate only in the test period are never chosen.
3. **Rolling z-score is point-in-time.** At bar *t*, the rolling mean and standard deviation
   use only bars <= *t*. The test `test_zscore_point_in_time` verifies this by deleting all
   bars after *t* and confirming the z-score at *t* is unchanged.

`test_no_full_sample_leakage` asserts that the beta used during the backtest numerically
differs from the full-sample beta, proving the split is enforced and not just documented.

---

## Kalman filter (stretch goal)

The fixed-beta approach assumes the relationship between the two assets is constant. In practice
it drifts — a regime change, corporate event, or market restructuring can shift the hedge ratio.

`KalmanPairsStrategy` replaces the static beta with a scalar Kalman filter that updates at
every bar using the state-space model:

```
State transition : beta_t = beta_{t-1} + process_noise    (beta drifts slowly)
Observation      : A_t    = beta_t * B_t  + obs_noise     (prices are noisy)
```

The filter balances prior knowledge of beta against each new price observation via the Kalman
gain. It is inherently point-in-time — beta at bar *t* depends only on prices up to bar *t*.
The structure is identical to a tracking filter from control theory or signal processing,
applied to a financial parameter estimation problem.

`test_filter_adapts_to_regime_change` verifies that the Kalman beta tracks a mid-series shift
in the true relationship that a fixed estimate cannot detect.

---

## Tests

50 tests across 7 test files, one per module:

```
pytest
```

Key tests beyond the basic correctness checks:

| Test | What it proves |
|------|----------------|
| `test_future_prices_never_in_history` | Data feed never exposes a future bar |
| `test_zscore_point_in_time` | Z-score at bar *t* is unchanged when future bars are deleted |
| `test_no_full_sample_leakage` | Beta used in backtest provably differs from full-sample beta |
| `test_filter_point_in_time` | Kalman beta at bar *t* is unchanged by future bars |
| `test_filter_adapts_to_regime_change` | Kalman tracks a mid-series shift; fixed beta cannot |

---

## Honest limitations

**Regime risk.** Cointegration is not permanent. A pair that passes the Engle-Granger test on
training data can diverge in the test period when market conditions change. This is a fundamental
risk of statistical arbitrage, not a bug in the code. The 2022 energy sector results above
demonstrate this directly. The Kalman filter partially mitigates it by letting beta adapt, but
it cannot anticipate a structural break.

**Survivorship bias.** Price data reflects assets that exist and trade today. Companies that
were delisted, went bankrupt, or were absorbed are absent. This makes any historical universe
appear more stable than it was, likely making backtest results more optimistic than real-time
execution would have been.

**Single pair.** The screener selects one pair. A production desk would run a diversified
portfolio of pairs to reduce dependence on any single cointegrating relationship holding.

**Parameter sensitivity.** Entry/exit z-score thresholds and the lookback window were not
optimised — doing so on the test set would reintroduce in-sample bias. In production these
would be calibrated via walk-forward analysis on held-out data.

---

## Stack

Python 3.11+, pandas, numpy, matplotlib, statsmodels, scipy, curl_cffi, pytest
