# Pairs Trading: Statistical Arbitrage

![tests](https://github.com/Stermer72/pairs-trading/actions/workflows/tests.yml/badge.svg)

A market neutral statistical arbitrage strategy in Python. The system finds
cointegrated pairs of assets and trades the mean reversion of their spread with
two simultaneous legs, one long and one short. It is part of a four project
portfolio in quantitative trading and is built on the event driven backtesting
engine from that portfolio.

![Backtest output, XOM/CVX 2018 to 2023](outputs/backtest_charts.png)

*Six panel output: normalised prices, spread stability, z-score signals, trade
entries and exits, equity curves for the fixed-beta and Kalman-beta strategies,
and the evolution of the Kalman hedge ratio.*

## Background

Some pairs of assets move together because they are economically linked, for
example two energy companies, or a commodity ETF and the miners of that
commodity. When the gap between such assets stretches unusually wide, the
strategy bets that it will close: it shorts the expensive leg, buys the cheap
leg, and profits as the two converge. Because both legs are held
simultaneously, the direction of the overall market largely cancels out. This
is market neutral trading, the foundation of statistical arbitrage.

The strategy only trades a pair when it is cointegrated, meaning that a specific
linear combination of the two price series is stationary: it has a fixed mean to
which it returns. Cointegration is tested on a training period before any
trading decision is made, using the Engle-Granger two-step procedure with an
augmented Dickey-Fuller (ADF) test on the residual.

## Pipeline

```
Universe of prices
        |
        v   training period only
  ADF stationarity test
  Engle-Granger cointegration test
  rank pairs by p-value and select the best
        |
        v   training period only
  estimate hedge ratio beta by OLS regression
        |
        v   test period; beta is fixed from training
  spread = A - beta * B
  rolling z-score (60-day window)
  signals: z > +2 short A, long B | z < -2 long A, short B | |z| < 0.5 exit
        |
        v
  two-leg engine: fill both legs with commission and slippage
        |
        v
  equity curve, then Sharpe ratio, CAGR, max drawdown
```

The hard wall between the training and test periods is the central design
decision; see the section on in-sample bias below.

## Installation and usage

```bash
git clone https://github.com/Stermer72/pairs-trading.git
cd pairs-trading

python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux

pip install -r requirements.txt

pytest                            # 50 tests

# Print backtest metrics (downloads data on first run, caches to data/prices.csv)
python scripts/run_pairs_backtest.py

# Generate the six-panel chart (opens a window and saves to outputs/)
python scripts/visualize_backtest.py
```

Both scripts accept command-line options (see `--help`), so a different
universe or different thresholds can be tried without editing code:

```bash
python scripts/run_pairs_backtest.py --tickers GLD GDX SLV --entry-z 1.5
python scripts/visualize_backtest.py --tickers GLD GDX SLV
```

Data downloads are cached to `data/prices.csv`; the cache refreshes
automatically when the requested tickers change, and `--refresh` forces a
fresh download.

## Example output

Running on XLE, XOM, and CVX (energy sector, 2018 to 2023, 60/40 train/test
split):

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

The small loss is a realistic out-of-sample result. XOM/CVX was cointegrated
during training (p = 0.012), but the 2022 energy supercycle caused CVX to
outperform XOM structurally, breaking the historical relationship. This is
regime risk, discussed under limitations below.

## Modules

| File | Purpose |
|------|---------|
| `src/pairs/data.py` | Multi-symbol point-in-time bar feed; `train_test_split` |
| `src/pairs/stats.py` | `adf_test`, `hedge_ratio` (OLS), `engle_granger` |
| `src/pairs/screener.py` | Ranks all candidate pairs by cointegration p-value |
| `src/pairs/spread.py` | `build_spread` and rolling `zscore`, both point-in-time |
| `src/pairs/strategy.py` | `PairsStrategy` (fixed beta) and `KalmanPairsStrategy` (dynamic beta) |
| `src/pairs/kalman.py` | Scalar Kalman filter tracking a slowly drifting hedge ratio |
| `src/pairs/engine.py` | Two-leg event loop; converts the spread signal into two orders |
| `src/pairs/portfolio.py` | Tracks two positions; equity = cash + pos_A * price_A + pos_B * price_B |
| `src/pairs/execution.py` | Fill simulation with commission and slippage (shared with the backtesting engine) |
| `src/pairs/metrics.py` | Sharpe, CAGR, max drawdown, win rate (shared with the backtesting engine) |
| `scripts/run_pairs_backtest.py` | End-to-end script: screen, estimate, backtest, report |
| `scripts/visualize_backtest.py` | Six panel chart: prices, spread, z-score, signals, equity, Kalman beta |

## The in-sample bias this design prevents

This is the principal look ahead trap in pairs trading and the easiest mistake
to miss. If the hedge ratio beta is estimated on the full dataset and the
backtest then runs on that same data, future information has been used to size
the trade. The constructed spread looks artificially stationary because beta was
chosen with hindsight, and the backtest result is meaningless.

The project prevents this in three ways:

1. Beta is estimated on the training period only. `train_test_split` enforces a
   hard date wall, and the test period is invisible during estimation.
2. Pair selection uses only training data. The screener runs `engle_granger` on
   the training slice, so a pair that happens to cointegrate only during the
   test period is never chosen.
3. The rolling z-score is point in time. At bar t, the rolling mean and standard
   deviation use only bars up to and including t. The test
   `test_zscore_point_in_time` verifies this by deleting all bars after t and
   confirming that the z-score at t is unchanged.

In addition, `test_no_full_sample_leakage` asserts that the beta used during the
backtest differs numerically from the full sample beta, which proves the split
is enforced rather than merely documented.

## Kalman filter extension

The fixed-beta approach assumes the relationship between the two assets is
constant. In practice it drifts: a regime change, a corporate event, or a market
restructuring can shift the hedge ratio. `KalmanPairsStrategy` replaces the
static beta with a scalar Kalman filter that updates at every bar using the
state-space model:

```
State transition : beta_t = beta_{t-1} + process_noise    (beta drifts slowly)
Observation      : A_t    = beta_t * B_t + obs_noise      (prices are noisy)
```

The filter balances its prior estimate of beta against each new price
observation through the Kalman gain. It is inherently point in time, since beta
at bar t depends only on prices up to bar t. The structure is identical to a
tracking filter from control theory or signal processing, applied here to a
financial parameter estimation problem.

The test `test_filter_adapts_to_regime_change` verifies that the Kalman beta
tracks a mid-series shift in the true relationship, which a fixed estimate
cannot detect.

## Testing

The suite contains 50 tests across 7 files, one per module:

```bash
pytest
```

Key tests beyond basic correctness checks:

| Test | What it establishes |
|------|---------------------|
| `test_future_prices_never_in_history` | The data feed never exposes a future bar |
| `test_zscore_point_in_time` | The z-score at bar t is unchanged when future bars are deleted |
| `test_no_full_sample_leakage` | The beta used in the backtest provably differs from the full-sample beta |
| `test_filter_point_in_time` | The Kalman beta at bar t is unchanged by future bars |
| `test_filter_adapts_to_regime_change` | The Kalman filter tracks a mid-series shift; a fixed beta cannot |

## Limitations

Regime risk. Cointegration is not permanent. A pair that passes the
Engle-Granger test on training data can diverge in the test period when market
conditions change. This is a fundamental risk of statistical arbitrage rather
than a defect in the code, and the 2022 energy sector results above demonstrate
it directly. The Kalman filter partially mitigates it by letting beta adapt, but
it cannot anticipate a structural break.

Survivorship bias. The price data reflects assets that exist and trade today.
Companies that were delisted, went bankrupt, or were acquired are absent, which
makes any historical universe appear more stable than it was and likely makes
backtest results more optimistic than real-time execution would have been.

Single pair. The screener selects one pair. A production desk would run a
diversified portfolio of pairs to reduce dependence on any single cointegrating
relationship continuing to hold.

Parameter sensitivity. The entry and exit z-score thresholds and the lookback
window were not optimised, since tuning them on the test set would reintroduce
in-sample bias. In production these would be calibrated by walk forward analysis
on held-out data.

## Stack

Python 3.11+, pandas, numpy, matplotlib, statsmodels, scipy, curl_cffi, pytest

## References

Engle, R. F. and Granger, C. W. J. (1987). Co-integration and error correction:
representation, estimation, and testing. Econometrica, 55(2), 251-276.

Gatev, E., Goetzmann, W. N. and Rouwenhorst, K. G. (2006). Pairs trading:
performance of a relative-value arbitrage rule. Review of Financial Studies,
19(3), 797-827.
