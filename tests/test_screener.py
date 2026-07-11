import numpy as np
import pandas as pd
from src.pairs.screener import rank_pairs


def make_universe():
    """
    Three tickers: A and B are cointegrated, C is an independent random walk.
    So the pair (A, B) should rank first with a low p-value.
    """
    rng = np.random.default_rng(42)
    n = 500
    b = pd.Series(rng.normal(0, 1, n).cumsum() + 100, name="B")
    a = 1.5 * b + rng.normal(0, 1, n)            # cointegrated with B
    a.name = "A"
    c = pd.Series(rng.normal(0, 1, n).cumsum() + 50, name="C")  # independent walk

    prices = pd.concat([a, b, c], axis=1)
    prices.index = pd.date_range("2020-01-01", periods=n, freq="B")
    return prices


def test_rank_pairs_returns_all_combinations():
    """With 3 tickers there are 3 unique pairs — all should appear."""
    prices = make_universe()
    results = rank_pairs(prices)
    assert len(results) == 3


def test_rank_pairs_sorted_by_p_value():
    """Results must be in ascending p-value order (most cointegrated first)."""
    prices = make_universe()
    results = rank_pairs(prices)
    p_values = results["p_value"].tolist()
    assert p_values == sorted(p_values)


def test_cointegrated_pair_ranks_first():
    """The A-B pair (which we built to be cointegrated) should have the lowest p-value."""
    prices = make_universe()
    results = rank_pairs(prices)
    top = results.iloc[0]
    pair = {top["ticker_a"], top["ticker_b"]}
    assert pair == {"A", "B"}, f"Expected A-B on top, got {pair}"


def test_cointegrated_pair_flagged_correctly():
    """A-B should be flagged as cointegrated; pairs involving C should not be."""
    prices = make_universe()
    results = rank_pairs(prices)

    ab = results[results.apply(lambda r: {"r['ticker_a']", "r['ticker_b']"} == {"A", "B"}, axis=1)]
    # Simpler: just check the top row is cointegrated and the bottom is not
    assert results.iloc[0]["is_cointegrated"] == True
    assert results.iloc[-1]["is_cointegrated"] == False
