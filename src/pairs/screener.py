import itertools
import pandas as pd
from src.pairs.stats import engle_granger


def rank_pairs(prices: pd.DataFrame, significance: float = 0.05) -> pd.DataFrame:
    """
    Tests every candidate pair in the universe and ranks them by cointegration strength.

    For each unique pair of tickers, runs Engle-Granger and records the p-value.
    Returns a DataFrame sorted by p-value ascending — the most confidently
    cointegrated pairs (lowest p-value) come first.

    Args:
        prices      - DataFrame with dates as rows and tickers as columns
        significance - threshold for flagging a pair as cointegrated

    Returns:
        DataFrame with columns: ticker_a, ticker_b, beta, p_value, is_cointegrated
        sorted by p_value ascending.
    """
    tickers = prices.columns.tolist()
    rows = []

    for ticker_a, ticker_b in itertools.combinations(tickers, 2):
        a = prices[ticker_a]
        b = prices[ticker_b]
        beta, _, p_value, is_cointegrated = engle_granger(a, b, significance=significance)
        rows.append({
            "ticker_a": ticker_a,
            "ticker_b": ticker_b,
            "beta": beta,
            "p_value": p_value,
            "is_cointegrated": is_cointegrated,
        })

    results = pd.DataFrame(rows)
    return results.sort_values("p_value").reset_index(drop=True)
