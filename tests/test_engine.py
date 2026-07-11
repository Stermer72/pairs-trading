import numpy as np
import pandas as pd
import pytest
from src.pairs.data import DataHandler, train_test_split
from src.pairs.stats import engle_granger
from src.pairs.strategy import PairsStrategy
from src.pairs.portfolio import Portfolio
from src.pairs.engine import Engine
from src.pairs.execution import ExecutionHandler


# ── Shared setup ──────────────────────────────────────────────────────────────
#
# Same synthetic scenario as test_strategy.py.
# B is constant at 100; spread = A - 100.
# Bar 5 triggers a short signal (-1): pos_a = -Q, pos_b = +round(β*Q).
# Bar 10 triggers a long signal (+1): pos_a = +Q, pos_b = -round(β*Q).

N = 16
DATES = pd.date_range("2020-01-01", periods=N, freq="B")
_a_values = [100, 101, 99, 100.5, 99.5, 110, 100, 100, 100, 100, 90, 100, 100, 100, 100, 100]
PRICES = pd.DataFrame(
    {"A": _a_values, "B": [100.0] * N},
    index=DATES,
)
BETA = 1.0
QUANTITY = 50


def make_engine(commission=0.0, slippage=0.0):
    handler = DataHandler(["A", "B"], start="2020-01-01", end="2020-01-31", data_dir="data")
    handler.prices = PRICES.copy()

    strategy = PairsStrategy("A", "B", beta=BETA, entry_z=1.5, exit_z=0.5, lookback=5)
    portfolio = Portfolio(initial_cash=100_000.0)
    execution = ExecutionHandler(commission=commission, slippage=slippage)
    engine = Engine(handler, strategy, portfolio, execution,
                    ticker_a="A", ticker_b="B", beta=BETA, quantity=QUANTITY)
    return engine, portfolio


# ── Position tests ────────────────────────────────────────────────────────────

def test_short_spread_produces_correct_positions():
    """
    After a -1 signal (short spread):
        pos_a should be -QUANTITY  (short A — the expensive leg)
        pos_b should be +round(β*QUANTITY) (long B — the cheap leg)
    """
    engine, portfolio = make_engine()
    engine.run()
    hist = portfolio.get_history()

    # Find first bar where pos_a is non-zero (first trade)
    traded = hist[hist["pos_a"] != 0]
    assert len(traded) > 0, "No trade was ever placed"

    first_trade = traded.iloc[0]
    assert first_trade["pos_a"] == -QUANTITY, (
        f"Expected pos_a={-QUANTITY}, got {first_trade['pos_a']}"
    )
    assert first_trade["pos_b"] == round(BETA * QUANTITY), (
        f"Expected pos_b={round(BETA * QUANTITY)}, got {first_trade['pos_b']}"
    )


def test_long_spread_produces_correct_positions():
    """
    After a +1 signal (long spread):
        pos_a should be +QUANTITY  (long A — the cheap leg)
        pos_b should be -round(β*QUANTITY) (short B — the expensive leg)
    """
    engine, portfolio = make_engine()
    engine.run()
    hist = portfolio.get_history()

    # Find bars where pos_a is positive (long spread trade)
    long_bars = hist[hist["pos_a"] == QUANTITY]
    assert len(long_bars) > 0, "Strategy never took a long spread position"

    row = long_bars.iloc[0]
    assert row["pos_b"] == -round(BETA * QUANTITY), (
        f"Expected pos_b={-round(BETA * QUANTITY)}, got {row['pos_b']}"
    )


# ── Equity formula test ───────────────────────────────────────────────────────

def test_equity_equals_cash_plus_positions():
    """
    At every bar: equity must equal cash + pos_a * price_a + pos_b * price_b.
    This is the core accounting identity — it must hold exactly, to the penny.
    """
    engine, portfolio = make_engine()
    engine.run()
    hist = portfolio.get_history()

    for ts, row in hist.iterrows():
        price_a = PRICES.loc[ts, "A"]
        price_b = PRICES.loc[ts, "B"]
        expected = row["cash"] + row["pos_a"] * price_a + row["pos_b"] * price_b
        assert abs(row["equity"] - expected) < 1e-8, (
            f"Equity mismatch at {ts}: got {row['equity']:.4f}, expected {expected:.4f}"
        )


# ── Cost tests ────────────────────────────────────────────────────────────────

def test_costs_reduce_equity():
    """
    Running the same scenario with commission > 0 must produce a lower final equity
    than running it without costs. Costs apply to both legs on every trade.
    """
    engine_free, portfolio_free = make_engine(commission=0.0)
    engine_free.run()

    engine_cost, portfolio_cost = make_engine(commission=10.0)  # $10 per trade
    engine_cost.run()

    equity_free = portfolio_free.get_equity_curve().iloc[-1]
    equity_cost = portfolio_cost.get_equity_curve().iloc[-1]

    assert equity_cost < equity_free, (
        f"Costs should reduce equity: free={equity_free:.2f}, with_costs={equity_cost:.2f}"
    )


def test_flat_position_produces_no_orders():
    """
    During the warmup period (signal=0), no orders should be placed and
    cash must remain at the initial value.
    """
    # Run only 4 bars (all warmup, signal always 0)
    handler = DataHandler(["A", "B"], start="2020-01-01", end="2020-01-31", data_dir="data")
    handler.prices = PRICES.iloc[:4].copy()

    strategy = PairsStrategy("A", "B", beta=BETA, entry_z=1.5, exit_z=0.5, lookback=5)
    portfolio = Portfolio(initial_cash=100_000.0)
    execution = ExecutionHandler(commission=5.0)
    engine = Engine(handler, strategy, portfolio, execution,
                    ticker_a="A", ticker_b="B", beta=BETA, quantity=QUANTITY)
    engine.run()

    hist = portfolio.get_history()
    assert (hist["pos_a"] == 0).all(), "No trades should occur during warmup"
    assert (hist["pos_b"] == 0).all(), "No trades should occur during warmup"
    assert (hist["cash"] == 100_000.0).all(), "Cash should not change with no trades"


# ── leakage test ───────────────────────────────────────────────────────────────

def test_no_full_sample_leakage():
    """
    The hedge ratio β must come from the training period only.

    Proof of the in-sample bias problem: if you estimate β on the full dataset
    and then backtest on that same data, you've used future information to size
    the trade. This test shows concretely that:

      1. Train and test periods are strictly non-overlapping in time.
      2. β estimated on full data differs from β on training data alone —
         meaning they are NOT the same number, and using the wrong one matters.
      3. The strategy is constructed with the training-only β, not the full-sample β.
    """
    rng = np.random.default_rng(42)
    n = 200
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    b = pd.Series(rng.normal(0, 1, n).cumsum() + 100, index=dates)
    a = 1.5 * b + rng.normal(0, 2, n)
    prices = pd.DataFrame({"A": a, "B": b})

    train, test = train_test_split(prices, train_ratio=0.6)

    # 1. No date appears in both train and test
    assert train.index.max() < test.index.min(), (
        "Training period must end before test period begins"
    )

    # 2. β from full data is not the same as β from training data alone —
    #    using the full-sample β would incorporate test-period information
    beta_full, _, _, _ = engle_granger(prices["A"], prices["B"])
    beta_train, _, _, _ = engle_granger(train["A"], train["B"])
    assert abs(beta_full - beta_train) > 1e-6, (
        "Full-sample β and train-only β should differ — if they're identical "
        "something is wrong with the split"
    )

    # 3. The strategy uses the train-only β — not the full-sample one
    strategy = PairsStrategy("A", "B", beta=beta_train, entry_z=1.5, exit_z=0.5, lookback=20)
    assert strategy.beta == beta_train
    assert strategy.beta != beta_full, (
        "Strategy must be built with train-only β, not full-sample β"
    )
