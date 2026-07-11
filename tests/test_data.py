import pandas as pd
import pytest
from src.pairs.data import DataHandler


def make_handler(tmp_path):
    """Build a DataHandler pre-loaded with two tickers of synthetic prices."""
    tickers = ["AAA", "BBB"]
    dates = pd.date_range("2020-01-01", periods=5, freq="B")  # 5 business days
    prices = pd.DataFrame(
        {"AAA": [10.0, 11.0, 12.0, 11.5, 13.0], "BBB": [20.0, 21.0, 19.0, 22.0, 21.5]},
        index=dates,
    )
    handler = DataHandler(tickers, start="2020-01-01", end="2020-01-10", data_dir=str(tmp_path))
    # Bypass load() and inject synthetic prices directly
    handler.prices = prices
    return handler, dates


def test_bars_come_out_in_chronological_order(tmp_path):
    """Timestamps must be strictly increasing — no jumps back in time."""
    handler, _ = make_handler(tmp_path)
    timestamps = [ts for ts, _ in handler]
    assert timestamps == sorted(timestamps)


def test_correct_number_of_bars(tmp_path):
    """Should yield exactly one bar per row in prices."""
    handler, _ = make_handler(tmp_path)
    bars = list(handler)
    assert len(bars) == 5


def test_history_grows_by_one_each_step(tmp_path):
    """At step i (0-indexed), history must have exactly i+1 rows."""
    handler, _ = make_handler(tmp_path)
    for i, (_, history) in enumerate(handler):
        assert len(history) == i + 1


def test_current_bar_is_last_row_of_history(tmp_path):
    """The timestamp yielded must match the last row in history — today is visible."""
    handler, _ = make_handler(tmp_path)
    for timestamp, history in handler:
        assert history.index[-1] == timestamp


def test_future_prices_never_in_history(tmp_path):
    """At every step, history must not contain any date after the current timestamp."""
    handler, _ = make_handler(tmp_path)
    for timestamp, history in handler:
        assert history.index.max() <= timestamp


def test_both_tickers_present_at_every_step(tmp_path):
    """history columns must always include all tickers."""
    handler, _ = make_handler(tmp_path)
    for _, history in handler:
        assert "AAA" in history.columns
        assert "BBB" in history.columns


def test_prices_correct_on_first_bar(tmp_path):
    """Sanity check: first bar's prices match the synthetic data."""
    handler, dates = make_handler(tmp_path)
    first_ts, first_history = next(iter(handler))
    assert first_ts == dates[0]
    assert first_history.loc[dates[0], "AAA"] == 10.0
    assert first_history.loc[dates[0], "BBB"] == 20.0
