import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant


def adf_test(series: pd.Series, significance: float = 0.05) -> tuple[float, float, bool]:
    """
    Tests whether a price series is stationary (mean-reverting) or a random walk.

    Runs the Augmented Dickey-Fuller test, which estimates the mean-reversion
    coefficient gamma from the regression:
        daily_change = gamma × price_yesterday + noise
    A significantly negative gamma means the series pulls back toward its mean.

    Returns:
        statistic  - the ADF test statistic (more negative = stronger evidence of stationarity)
        p_value    - probability of seeing this data if the series were a random walk;
                     below `significance` means we reject the random walk -> stationary
        is_stationary - True if p_value < significance
    """
    result = adfuller(series.dropna(), autolag="AIC")
    statistic = result[0]
    p_value = result[1]
    is_stationary = bool(p_value < significance)
    return statistic, p_value, is_stationary


def hedge_ratio(a: pd.Series, b: pd.Series) -> float:
    """
    Finds beta, the hedge ratio between asset A and asset B, using OLS regression.

    Fits the line:  A = beta × B + intercept + noise
    and returns the slope beta.

    beta tells you: "for every 1 unit B moves, A tends to move beta units."
    You use this to build the spread:  spread = A - beta × B
    which removes B's influence from A, leaving only the gap between them.

    Both series must be the same length and already aligned by date.
    """
    b_with_const = add_constant(b)          # adds an intercept column so the line doesn't force through zero
    model = OLS(a, b_with_const).fit()      # fits A = beta×B + intercept
    beta = float(model.params.iloc[1])      # slope is the second parameter; first is the intercept
    return beta


def engle_granger(
    a: pd.Series, b: pd.Series, significance: float = 0.05
) -> tuple[float, pd.Series, float, bool]:
    """
    Tests whether assets A and B are cointegrated using the Engle-Granger two-step method.

    Step 1, Regression: fit A = beta×B + intercept to find the hedge ratio beta.
    Step 2, Residuals: compute spread = A - beta×B.  These residuals are the "gap" between the pair.
    Step 3, ADF test: if the spread is stationary (low p-value), the pair is cointegrated,
              the gap has a home it returns to, so it's tradeable.

    Returns:
        beta           - the hedge ratio from step 1
        residuals      - the spread series (A - beta×B) from step 2
        p_value        - ADF p-value on the residuals from step 3
        is_cointegrated - True if p_value < significance
    """
    beta = hedge_ratio(a, b)
    residuals = a - beta * b
    _, p_value, is_cointegrated = adf_test(residuals, significance=significance)
    return beta, residuals, p_value, is_cointegrated
