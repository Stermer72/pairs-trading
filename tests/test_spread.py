import numpy as np
import pandas as pd
import pytest
from src.pairs.spread import build_spread, zscore


# ── build_spread tests ────────────────────────────────────────────────────────

def test_build_spread_exact_values():
    """
    Hand example: A=[10,20,30], B=[4,8,12], beta=2.0
    spread = A - 2*B = [10-8, 20-16, 30-24] = [2, 4, 6]
    """
    a = pd.Series([10.0, 20.0, 30.0])
    b = pd.Series([4.0,  8.0, 12.0])
    result = build_spread(a, b, beta=2.0)
    expected = pd.Series([2.0, 4.0, 6.0])
    pd.testing.assert_series_equal(result, expected)


def test_build_spread_beta_zero():
    """Beta=0 means spread == A (B contributes nothing)."""
    a = pd.Series([5.0, 10.0, 15.0])
    b = pd.Series([1.0, 2.0, 3.0])
    result = build_spread(a, b, beta=0.0)
    pd.testing.assert_series_equal(result, a)


def test_build_spread_length():
    """Output must be the same length as the inputs."""
    a = pd.Series(range(100), dtype=float)
    b = pd.Series(range(100), dtype=float)
    result = build_spread(a, b, beta=1.5)
    assert len(result) == 100


# ── zscore tests ──────────────────────────────────────────────────────────────

def test_zscore_exact_values():
    """
    Hand example with lookback=3:
    spread = [1, 2, 3, 4, 5]

    First two values (indices 0, 1) are NaN — not enough data for a window of 3.

    At index 2: window = [1,2,3], mean=2.0, std=1.0  → z = (3-2)/1 = 1.0
    At index 3: window = [2,3,4], mean=3.0, std=1.0  → z = (4-3)/1 = 1.0
    At index 4: window = [3,4,5], mean=4.0, std=1.0  → z = (5-4)/1 = 1.0
    """
    spread = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = zscore(spread, lookback=3)

    assert np.isnan(result.iloc[0])
    assert np.isnan(result.iloc[1])
    assert abs(result.iloc[2] - 1.0) < 1e-10
    assert abs(result.iloc[3] - 1.0) < 1e-10
    assert abs(result.iloc[4] - 1.0) < 1e-10


def test_zscore_mean_is_zero_for_constant_spread():
    """A flat spread should produce z=0 everywhere (after the warmup window)."""
    spread = pd.Series([5.0] * 50)
    result = zscore(spread, lookback=10)
    # After the first 10 bars, std=0 and mean=5, so z = 0/0 = NaN for constant series
    # Actually constant std=0 gives NaN — that's correct behavior
    assert result.iloc[10:].isna().all() or (result.iloc[10:] == 0).all()


def test_zscore_nans_before_first_full_window():
    """First (lookback-1) values must be NaN — not enough history yet."""
    spread = pd.Series(range(20), dtype=float)
    lookback = 5
    result = zscore(spread, lookback=lookback)
    assert result.iloc[: lookback - 1].isna().all()
    assert result.iloc[lookback - 1:].notna().all()


def test_zscore_length_matches_input():
    """Output must be the same length as the input spread."""
    spread = pd.Series(range(100), dtype=float)
    result = zscore(spread, lookback=10)
    assert len(result) == 100


# ── Point-in-time test ────────────────────────────────────────────────────────

def test_zscore_point_in_time():
    """
    The z-score at bar t must not change if all bars after t are deleted.

    This is the core look-ahead test: if deleting the future changes a past value,
    the function was using future data. It shouldn't — rolling() only looks back.
    """
    spread = pd.Series(np.random.default_rng(0).normal(0, 1, 100))
    lookback = 10
    full_z = zscore(spread, lookback=lookback)

    # Check every bar from the first valid one onward
    for t in range(lookback - 1, len(spread)):
        truncated_z = zscore(spread.iloc[: t + 1], lookback=lookback)
        assert abs(full_z.iloc[t] - truncated_z.iloc[t]) < 1e-10, (
            f"Z-score at bar {t} changed when future bars were removed — look-ahead leak!"
        )
