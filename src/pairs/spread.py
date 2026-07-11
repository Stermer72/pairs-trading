import pandas as pd


def build_spread(a: pd.Series, b: pd.Series, beta: float) -> pd.Series:
    """
    Computes the spread between asset A and asset B given the hedge ratio beta.

    spread = A - beta * B

    This is the quantity that is expected to be stationary (mean-reverting)
    for a cointegrated pair. It removes B's influence from A so what remains
    is purely the gap between them.
    """
    return a - beta * b


def zscore(spread: pd.Series, lookback: int) -> pd.Series:
    """
    Converts a spread series into a rolling z-score.

    At each bar t, computes:
        z_t = (spread_t - mean of last `lookback` bars) / std of last `lookback` bars

    The rolling window only looks backward — bars 0..t — so no future data
    is ever used. Bars before the first full window are NaN.

    A z-score of +2 means the spread is 2 standard deviations above its
    recent average — unusually wide, a signal to short the spread.
    A z-score of -2 means it's unusually narrow — a signal to long the spread.
    """
    rolling_mean = spread.rolling(window=lookback).mean()
    rolling_std = spread.rolling(window=lookback).std()
    return (spread - rolling_mean) / rolling_std
