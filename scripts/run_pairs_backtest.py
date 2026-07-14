"""
End-to-end pairs trading backtest.

Pipeline (strictly in order, no leakage):
  1. Download closing prices for a small universe of energy ETFs
  2. Split into training (60%) and test (40%) with a hard chronological wall
  3. Screen all pairs on training data to pick the most cointegrated pair
  4. Estimate beta on training data only
  5. Run the strategy on test data using the training beta
  6. Report metrics via the reused metrics module

The key discipline: steps 3 and 4 are blind to the test period.
"""

import argparse
import sys
from pathlib import Path

# Allow running from the repo root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.pairs.data import DataHandler, train_test_split
from src.pairs.stats import engle_granger
from src.pairs.screener import rank_pairs
from src.pairs.strategy import PairsStrategy, KalmanPairsStrategy
from src.pairs.portfolio import Portfolio
from src.pairs.engine import Engine
from src.pairs.execution import ExecutionHandler
from src.pairs import metrics

# -- Configuration -------------------------------------------------------------
# Defaults reproduce the README output; override from the command line, e.g.
#   python scripts/run_pairs_backtest.py --tickers GLD GDX SLV --entry-z 1.5

parser = argparse.ArgumentParser(
    description="Screen a universe for the most cointegrated pair and backtest "
                "fixed-beta and Kalman-beta strategies on the test period."
)
parser.add_argument("--tickers", nargs="+", default=["XLE", "XOM", "CVX"],
                    help="universe of tickers to screen (three or more)")
parser.add_argument("--start", default="2018-01-01", help="start date, YYYY-MM-DD")
parser.add_argument("--end", default="2023-12-31", help="end date, YYYY-MM-DD")
parser.add_argument("--train-ratio", type=float, default=0.6,
                    help="fraction of the data used for training")
parser.add_argument("--lookback", type=int, default=60,
                    help="rolling z-score window in trading days")
parser.add_argument("--entry-z", type=float, default=2.0, help="entry threshold on |z|")
parser.add_argument("--exit-z", type=float, default=0.5, help="exit threshold on |z|")
parser.add_argument("--quantity", type=int, default=100, help="shares of the A leg per trade")
parser.add_argument("--commission", type=float, default=1.0, help="dollars per trade per leg")
parser.add_argument("--slippage", type=float, default=0.0005, help="slippage fraction per side")
parser.add_argument("--refresh", action="store_true",
                    help="delete the cached data/prices.csv and download fresh data")
args = parser.parse_args()

TICKERS    = args.tickers
START      = args.start
END        = args.end
TRAIN_RATIO = args.train_ratio
LOOKBACK   = args.lookback
ENTRY_Z    = args.entry_z
EXIT_Z     = args.exit_z
QUANTITY   = args.quantity
COMMISSION = args.commission
SLIPPAGE   = args.slippage

if args.refresh:
    cache = Path(__file__).resolve().parents[1] / "data" / "prices.csv"
    if cache.exists():
        cache.unlink()
        print(f"Deleted cache {cache}")

# -- Step 1: Load data ----------------------------------------------------------

print("Loading price data...")
handler = DataHandler(TICKERS, start=START, end=END)
handler.load()
all_prices = handler.prices

if all_prices.empty:
    print("\nERROR: No price data was downloaded.")
    print("yfinance rate-limits by IP. Wait ~1 hour and try again.")
    print("Once the first download succeeds it is cached to data/prices.csv")
    print("and all future runs will be instant.\n")
    raise SystemExit(1)

print(f"  {len(all_prices)} trading days loaded for {TICKERS}\n")

# -- Step 2: Train / test split -------------------------------------------------

train_prices, test_prices = train_test_split(all_prices, train_ratio=TRAIN_RATIO)
print(f"Training period : {train_prices.index[0].date()} to {train_prices.index[-1].date()}  ({len(train_prices)} days)")
print(f"Test period     : {test_prices.index[0].date()} to {test_prices.index[-1].date()}  ({len(test_prices)} days)\n")

# -- Step 3: Screen pairs on training data only --------------------------------

print("Screening pairs on training data...")
pair_rankings = rank_pairs(train_prices)
print(pair_rankings.to_string(index=False))
print()

best = pair_rankings.iloc[0]
ticker_a, ticker_b = best["ticker_a"], best["ticker_b"]

if not best["is_cointegrated"]:
    print("WARNING: best pair is not significantly cointegrated (p > 0.05). Proceeding anyway.")
else:
    print(f"Selected pair : {ticker_a} / {ticker_b}  (p={best['p_value']:.4f})")

# -- Step 4: Estimate beta on training data only ----------------------------------

beta, _, p_value, is_coint = engle_granger(train_prices[ticker_a], train_prices[ticker_b])
print(f"Training beta : {beta:.4f}")
print(f"Training p    : {p_value:.4f}  ({'cointegrated' if is_coint else 'NOT cointegrated'})\n")

# -- Step 5: Run strategy on test data with training beta -------------------------

print("Running backtest on test period...")

test_handler = DataHandler([ticker_a, ticker_b], start=START, end=END)
test_handler.prices = test_prices[[ticker_a, ticker_b]]

strategy  = PairsStrategy(ticker_a, ticker_b, beta=beta,
                           entry_z=ENTRY_Z, exit_z=EXIT_Z, lookback=LOOKBACK)
portfolio = Portfolio(initial_cash=100_000.0)
execution = ExecutionHandler(commission=COMMISSION, slippage=SLIPPAGE)
engine    = Engine(test_handler, strategy, portfolio, execution,
                   ticker_a=ticker_a, ticker_b=ticker_b, beta=beta, quantity=QUANTITY)
engine.run()

# -- Step 6: Report metrics ----------------------------------------------------

equity = portfolio.get_equity_curve()
returns = equity.pct_change().dropna()
hist = portfolio.get_history()
n_trades = (hist["pos_a"].diff() != 0).sum()

def print_metrics(label, portfolio):
    equity  = portfolio.get_equity_curve()
    returns = equity.pct_change().dropna()
    hist    = portfolio.get_history()
    n_trades = (hist["pos_a"].diff() != 0).sum()
    print(f"\n  {label}")
    print(f"  {'-'*36}")
    print(f"  Total return       : {metrics.total_return(equity)*100:+.2f}%")
    print(f"  CAGR               : {metrics.cagr(equity, 252)*100:+.2f}%")
    print(f"  Sharpe ratio       : {metrics.sharpe(returns, 252):.2f}")
    print(f"  Max drawdown       : {metrics.max_drawdown(equity)*100:.2f}%")
    print(f"  # position changes : {n_trades}")


print_metrics("Fixed-beta strategy", portfolio)

# -- Step 7: Run Kalman-beta strategy on the same test period --------------------

print("\nRunning Kalman-beta backtest on same test period...")

kalman_handler  = DataHandler([ticker_a, ticker_b], start=START, end=END)
kalman_handler.prices = test_prices[[ticker_a, ticker_b]]

kalman_strategy  = KalmanPairsStrategy(ticker_a, ticker_b,
                                        entry_z=ENTRY_Z, exit_z=EXIT_Z, lookback=LOOKBACK)
kalman_portfolio = Portfolio(initial_cash=100_000.0)
kalman_engine    = Engine(kalman_handler, kalman_strategy, kalman_portfolio,
                          ExecutionHandler(commission=COMMISSION, slippage=SLIPPAGE),
                          ticker_a=ticker_a, ticker_b=ticker_b,
                          beta=0.0,       # placeholder, engine uses strategy.current_beta
                          quantity=QUANTITY)
kalman_engine.run()

print_metrics("Kalman-beta strategy", kalman_portfolio)
print(f"\n  Final Kalman beta : {kalman_strategy.current_beta:.4f}  "
      f"(started at 0.0, adapted to the data)")

print(f"\n{'-'*40}")
print("Limitations:")
print("  - Cointegration can break out-of-sample (regime risk).")
print("  - Universe contains only surviving ETFs (survivorship bias).")
print("  - Results are sensitive to the chosen train/test split date.")
print("  - Kalman beta parameters (process/obs noise) are not optimised.")
