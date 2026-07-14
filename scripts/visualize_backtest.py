"""
Visual breakdown of the pairs trading backtest.

Generates 6 panels:
  1. Raw prices (full period) with train/test split line
  2. Spread (A - beta*B), should look stationary in training, less so in test
  3. Z-score in the test period with entry/exit threshold lines
  4. Trade signals overlaid on price chart (test period only)
  5. Equity curves, fixed-beta vs Kalman-beta
  6. Kalman beta evolution, how the hedge ratio drifted over the test period

Pass --tickers, --start, --end, or --train-ratio to experiment with different
data, e.g.  python scripts/visualize_backtest.py --tickers GLD GDX SLV
Use --refresh to discard the cached prices and download fresh data.
"""

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.pairs.data import DataHandler, train_test_split
from src.pairs.stats import engle_granger
from src.pairs.screener import rank_pairs
from src.pairs.spread import build_spread, zscore
from src.pairs.strategy import PairsStrategy, KalmanPairsStrategy
from src.pairs.portfolio import Portfolio
from src.pairs.engine import Engine
from src.pairs.execution import ExecutionHandler
from src.pairs import metrics

# Configuration: defaults reproduce the README chart
parser = argparse.ArgumentParser(
    description="Run the pairs backtest and draw the six-panel diagnostic chart."
)
parser.add_argument("--tickers", nargs="+", default=["XLE", "XOM", "CVX"],
                    help="universe of tickers to screen")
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
parser.add_argument("--no-show", action="store_true",
                    help="save the chart to outputs/ without opening a window")
args = parser.parse_args()

TICKERS     = args.tickers
START       = args.start
END         = args.end
TRAIN_RATIO = args.train_ratio
LOOKBACK    = args.lookback
ENTRY_Z     = args.entry_z
EXIT_Z      = args.exit_z
QUANTITY    = args.quantity
COMMISSION  = args.commission
SLIPPAGE    = args.slippage

if args.refresh:
    cache = Path(__file__).resolve().parents[1] / "data" / "prices.csv"
    if cache.exists():
        cache.unlink()
        print(f"Deleted cache {cache}")

# Run the full pipeline
print("Loading data...")
handler = DataHandler(TICKERS, start=START, end=END)
handler.load()
all_prices = handler.prices

train_prices, test_prices = train_test_split(all_prices, train_ratio=TRAIN_RATIO)
split_date = test_prices.index[0]

print("Screening pairs on training data...")
pair_rankings = rank_pairs(train_prices)
best = pair_rankings.iloc[0]
ticker_a, ticker_b = best["ticker_a"], best["ticker_b"]
print(f"  Best pair: {ticker_a}/{ticker_b}  p={best['p_value']:.4f}  cointegrated={best['is_cointegrated']}")

beta, _, p_val, _ = engle_granger(train_prices[ticker_a], train_prices[ticker_b])
print(f"  Training beta={beta:.4f}")

# Fixed-beta backtest
print("Running fixed-beta backtest...")
fixed_handler = DataHandler([ticker_a, ticker_b], start=START, end=END)
fixed_handler.prices = test_prices[[ticker_a, ticker_b]]
strategy  = PairsStrategy(ticker_a, ticker_b, beta=beta,
                          entry_z=ENTRY_Z, exit_z=EXIT_Z, lookback=LOOKBACK)
portfolio = Portfolio(initial_cash=100_000.0)
engine    = Engine(fixed_handler, strategy, portfolio,
                   ExecutionHandler(commission=COMMISSION, slippage=SLIPPAGE),
                   ticker_a=ticker_a, ticker_b=ticker_b, beta=beta, quantity=QUANTITY)
engine.run()
fixed_equity = portfolio.get_equity_curve()
fixed_hist   = portfolio.get_history()

# Kalman-beta backtest
print("Running Kalman-beta backtest...")
kalman_handler  = DataHandler([ticker_a, ticker_b], start=START, end=END)
kalman_handler.prices = test_prices[[ticker_a, ticker_b]]
kalman_strategy  = KalmanPairsStrategy(ticker_a, ticker_b,
                                       entry_z=ENTRY_Z, exit_z=EXIT_Z, lookback=LOOKBACK)
kalman_portfolio = Portfolio(initial_cash=100_000.0)
kalman_engine    = Engine(kalman_handler, kalman_strategy, kalman_portfolio,
                          ExecutionHandler(commission=COMMISSION, slippage=SLIPPAGE),
                          ticker_a=ticker_a, ticker_b=ticker_b, beta=0.0, quantity=QUANTITY)
kalman_engine.run()
kalman_equity = kalman_portfolio.get_equity_curve()

# Compute spread and z-score series for the full period (for plotting)
full_spread = build_spread(all_prices[ticker_a], all_prices[ticker_b], beta)
full_z      = zscore(full_spread, LOOKBACK)

test_spread = full_spread.loc[split_date:]
test_z      = full_z.loc[split_date:]

# Extract position series from portfolio history (timestamp is the index)
fixed_pos = fixed_hist["pos_a"].reindex(test_prices.index).fillna(0)

# Collect Kalman beta evolution from the portfolio history (proxy: pos_a changes)
# Re-run Kalman to capture beta at each bar
from src.pairs.kalman import KalmanHedgeRatio
kf = KalmanHedgeRatio()
kalman_betas = []
for i in range(len(test_prices)):
    a = float(test_prices[ticker_a].iloc[i])
    b = float(test_prices[ticker_b].iloc[i])
    kf.update(a, b)
    kalman_betas.append(kf.beta)
kalman_beta_series = pd.Series(kalman_betas, index=test_prices.index)

print("Plotting...")

# Figure layout
fig, axes = plt.subplots(3, 2, figsize=(16, 14))
fig.suptitle(
    f"Pairs Trading: {ticker_a} / {ticker_b}   |   "
    f"Training beta={beta:.3f}   |   "
    f"Train: {train_prices.index[0].date()} to {train_prices.index[-1].date()}   "
    f"Test: {test_prices.index[0].date()} to {test_prices.index[-1].date()}",
    fontsize=11, y=0.98
)

TRAIN_COLOR = "#d4e6f1"   # light blue shading for training region
TEST_COLOR  = "#fdf2e9"   # light orange shading for test region

def shade_split(ax):
    ymin, ymax = ax.get_ylim()
    ax.axvspan(all_prices.index[0], split_date, alpha=0.15, color="steelblue", label="Training")
    ax.axvspan(split_date, all_prices.index[-1], alpha=0.10, color="darkorange", label="Test")
    ax.axvline(split_date, color="black", linewidth=1.2, linestyle="--", alpha=0.6)

# Panel 1: Raw prices (normalised to 100 at start)
ax = axes[0, 0]
norm = all_prices / all_prices.iloc[0] * 100
for col in norm.columns:
    ax.plot(norm.index, norm[col], label=col, linewidth=1.2)
ax.axvline(split_date, color="black", linewidth=1.2, linestyle="--", alpha=0.6)
ax.axvspan(all_prices.index[0], split_date, alpha=0.10, color="steelblue")
ax.axvspan(split_date, all_prices.index[-1], alpha=0.08, color="darkorange")
ax.set_title("1. Normalised prices (rebased to 100)")
ax.set_ylabel("Index (start = 100)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
# Annotate the split
ax.text(split_date, ax.get_ylim()[1]*0.97, " train | test",
        fontsize=8, color="black", alpha=0.7)

# Panel 2: Spread over full period
ax = axes[0, 1]
ax.plot(full_spread.index, full_spread, color="purple", linewidth=0.9, label="Spread")
# Rolling mean and bands on training period
train_mean = full_spread.loc[:split_date].mean()
ax.axhline(train_mean, color="black", linewidth=1.0, linestyle="-", alpha=0.5, label=f"Train mean ({train_mean:.2f})")
ax.axvline(split_date, color="black", linewidth=1.2, linestyle="--", alpha=0.6)
ax.axvspan(all_prices.index[0], split_date, alpha=0.10, color="steelblue")
ax.axvspan(split_date, all_prices.index[-1], alpha=0.08, color="darkorange")
ax.set_title(f"2. Spread  =  {ticker_a}  -  {beta:.3f} x {ticker_b}")
ax.set_ylabel("Spread ($)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

# Panel 3: Z-score in test period
ax = axes[1, 0]
ax.plot(test_z.index, test_z, color="royalblue", linewidth=0.9, label="Z-score")
ax.axhline( ENTRY_Z,  color="red",   linewidth=1.2, linestyle="--", label=f"+{ENTRY_Z} entry (short A)")
ax.axhline(-ENTRY_Z,  color="green", linewidth=1.2, linestyle="--", label=f"-{ENTRY_Z} entry (long A)")
ax.axhline( EXIT_Z,   color="gray",  linewidth=0.8, linestyle=":",  label=f"exit band (+/-{EXIT_Z})")
ax.axhline(-EXIT_Z,   color="gray",  linewidth=0.8, linestyle=":")
ax.axhline(0,         color="black", linewidth=0.6, alpha=0.4)
# Shade positions
pos = fixed_pos.reindex(test_z.index).fillna(0)
ax.fill_between(test_z.index, ENTRY_Z,  test_z, where=(pos == -1), alpha=0.15, color="red",   label="Short position")
ax.fill_between(test_z.index, -ENTRY_Z, test_z, where=(pos == +1), alpha=0.15, color="green", label="Long position")
ax.set_title("3. Z-score (test period) with entry/exit signals")
ax.set_ylabel("Standard deviations")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3)

# Panel 4: Trade signals on price chart (test period)
ax = axes[1, 1]
a_prices = test_prices[ticker_a]
b_prices = test_prices[ticker_b]
ax.plot(a_prices.index, a_prices, color="steelblue", linewidth=1.0, label=ticker_a)
ax.plot(b_prices.index, b_prices, color="darkorange", linewidth=1.0, label=ticker_b)

# Mark trade entries
signal_changes = pos.diff().fillna(0)
long_entries  = pos.index[signal_changes == 1]
short_entries = pos.index[signal_changes == -1]
exits         = pos.index[(signal_changes != 0) & (pos == 0)]

ax.scatter(long_entries,  a_prices.reindex(long_entries),  marker="^", color="green", s=60, zorder=5, label="Long A entry")
ax.scatter(short_entries, a_prices.reindex(short_entries), marker="v", color="red",   s=60, zorder=5, label="Short A entry")
ax.scatter(exits,         a_prices.reindex(exits),         marker="x", color="black", s=40, zorder=5, label="Exit")

ax.set_title(f"4. Trade signals on prices (test period)")
ax.set_ylabel("Price ($)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Panel 5: Equity curves
ax = axes[2, 0]
ax.plot(fixed_equity.index,  fixed_equity,  color="steelblue",  linewidth=1.2, label="Fixed-beta strategy")
ax.plot(kalman_equity.index, kalman_equity, color="darkorange", linewidth=1.2, label="Kalman-beta strategy")
ax.axhline(100_000, color="black", linewidth=0.8, linestyle="--", alpha=0.5, label="Starting capital $100k")

fixed_ret  = metrics.total_return(fixed_equity)  * 100
kalman_ret = metrics.total_return(kalman_equity) * 100
ax.set_title(
    f"5. Equity curves   |   "
    f"Fixed: {fixed_ret:+.1f}%   Kalman: {kalman_ret:+.1f}%"
)
ax.set_ylabel("Portfolio value ($)")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

# Panel 6: Kalman beta evolution
ax = axes[2, 1]
ax.plot(kalman_beta_series.index, kalman_beta_series, color="purple", linewidth=1.1, label="Kalman beta")
ax.axhline(beta, color="steelblue", linewidth=1.0, linestyle="--",
           label=f"Fixed training beta ({beta:.3f})")
ax.set_title(f"6. Kalman beta evolution (test period), final beta: {kalman_beta_series.iloc[-1]:.3f}")
ax.set_ylabel("Hedge ratio (beta)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.97])

out_path = Path("outputs/backtest_charts.png")
out_path.parent.mkdir(exist_ok=True)
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved to {out_path}")
if not args.no_show:
    plt.show()
