import numpy as np
import pandas as pd


def total_return(equity: pd.Series) -> float:
    return equity.iloc[-1] / equity.iloc[0] - 1


def cagr(equity: pd.Series, periods_per_year: float) -> float:
    years = len(equity) / periods_per_year
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1


def sharpe(returns: pd.Series, periods_per_year: float, rf: float = 0.0) -> float:
    std = returns.std()
    if std == 0:
        return 0.0
    return (returns.mean() - rf) / std * np.sqrt(periods_per_year)


def sortino(returns: pd.Series, periods_per_year: float, rf: float = 0.0) -> float:
    downside = returns[returns < 0]
    if len(downside) == 0:
        return 0.0
    downside_std = downside.std()
    if downside_std == 0:
        return 0.0
    return (returns.mean() - rf) / downside_std * np.sqrt(periods_per_year)


def max_drawdown(equity: pd.Series) -> float:
    drawdown = equity / equity.cummax() - 1
    return abs(drawdown.min())


def win_rate(trades: pd.Series) -> float:
    if len(trades) == 0:
        return 0.0
    return float((trades > 0).sum() / len(trades))


def exposure(positions: pd.Series) -> float:
    if len(positions) == 0:
        return 0.0
    return float((positions != 0).sum() / len(positions))
