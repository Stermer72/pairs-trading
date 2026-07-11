import pandas as pd
import pytest
from src.pairs.strategy import PairsStrategy

# ── Shared synthetic scenario ─────────────────────────────────────────────────
#
# B is constant at 100.  spread = A - 1.0*B = A - 100.
# With lookback=5 and entry_z=1.5:
#
#  Bars 0-4  (warmup)  : spread ≈ 0±1   → z is NaN or mild  → signal = 0
#  Bar  5    (spike up): spread = +10    → z ≈ +1.76 > 1.5   → signal = -1
#  Bars 6-9  (normal)  : spread = 0      → |z| < 0.5 soon    → signal = 0
#  Bar  10   (spike dn): spread = -10    → z ≈ -1.76 < -1.5  → signal = +1
#  Bars 11+  (normal)  : spread = 0      → |z| < 0.5 soon    → signal = 0

N = 16
DATES = pd.date_range("2020-01-01", periods=N, freq="B")
_a_values = [
    100, 101, 99, 100.5, 99.5,   # warmup
    110,                          # spike up
    100, 100, 100, 100,           # return to normal
    90,                           # spike down
    100, 100, 100, 100, 100,      # return to normal
]
_B = pd.Series([100.0] * N, index=DATES, name="B")
_A = pd.Series(_a_values, index=DATES, name="A")
PRICES = pd.concat([_A, _B], axis=1)


def make_strategy():
    return PairsStrategy("A", "B", beta=1.0, entry_z=1.5, exit_z=0.5, lookback=5)


def run_all_bars(strategy):
    """Run strategy through all bars, return list of (timestamp, signal)."""
    results = []
    for i in range(N):
        ts = DATES[i]
        history = PRICES.iloc[: i + 1]
        signal = strategy.on_bar(ts, history)
        results.append((ts, signal))
    return results


# ── Signal logic tests ────────────────────────────────────────────────────────

def test_no_signal_during_warmup():
    """
    First 4 bars (indices 0-3): rolling window hasn't filled yet → z is NaN → signal must be 0.
    """
    strategy = make_strategy()
    for i in range(4):
        ts = DATES[i]
        history = PRICES.iloc[: i + 1]
        signal = strategy.on_bar(ts, history)
        assert signal == 0, f"Expected 0 during warmup at bar {i}, got {signal}"


def test_short_signal_after_spike_up():
    """
    After the spike up at bar 5, z > entry_z → strategy should signal -1 (short spread).
    Spread too wide: sell A (expensive), buy B (cheap).
    """
    strategy = make_strategy()
    results = run_all_bars(strategy)
    signals = [s for _, s in results]
    assert -1 in signals, "Expected a short signal (-1) after the spike up"


def test_long_signal_after_spike_down():
    """
    After the spike down at bar 10, z < -entry_z → strategy should signal +1 (long spread).
    Spread too narrow: buy A (cheap), sell B (expensive).
    """
    strategy = make_strategy()
    results = run_all_bars(strategy)
    signals = [s for _, s in results]
    assert 1 in signals, "Expected a long signal (+1) after the spike down"


def test_signal_exits_after_return_to_normal():
    """
    After entering a position, the signal should return to 0 once |z| < exit_z.
    """
    strategy = make_strategy()
    results = run_all_bars(strategy)
    signals = [s for _, s in results]

    # Find a non-zero signal followed by a 0
    for i in range(len(signals) - 1):
        if signals[i] != 0 and signals[i + 1] == 0:
            return  # found an exit transition
    pytest.fail("Strategy never exited a position back to 0")


def test_signal_is_never_outside_valid_set():
    """Signal must always be one of {-1, 0, +1}."""
    strategy = make_strategy()
    results = run_all_bars(strategy)
    for ts, signal in results:
        assert signal in (-1, 0, 1), f"Invalid signal {signal} at {ts}"


# ── Point-in-time test ────────────────────────────────────────────────────────

def test_history_never_includes_future_bars():
    """
    At every call to on_bar, history.index.max() must equal the current timestamp.
    If it were greater, the strategy would be seeing a future price.
    """
    strategy = make_strategy()
    for i in range(N):
        ts = DATES[i]
        history = PRICES.iloc[: i + 1]
        assert history.index.max() == ts, (
            f"At bar {i}: history contains dates beyond {ts}"
        )
        strategy.on_bar(ts, history)
