import numpy as np
import pandas as pd
from src.pairs.kalman import KalmanHedgeRatio
from src.pairs.strategy import KalmanPairsStrategy


# ── KalmanHedgeRatio tests ────────────────────────────────────────────────────

def test_filter_converges_to_true_beta():
    """
    With A = 1.5 * B + small_noise (true β = 1.5), the filter should converge
    to β ≈ 1.5 after enough bars. This confirms the recursion is correct.

    Note: B prices around 100 help convergence because a large B value means
    each bar gives a lot of information about β (high signal-to-noise ratio
    in the observation equation A = β * B + noise).
    """
    rng = np.random.default_rng(0)
    n = 300
    b = 100 + rng.normal(0, 2, n).cumsum()
    a = 1.5 * b + rng.normal(0, 0.5, n)

    kf = KalmanHedgeRatio(process_noise=1e-4, obs_noise=0.25)
    for ai, bi in zip(a, b):
        kf.update(ai, bi)

    assert abs(kf.beta - 1.5) < 0.1, f"Expected β ≈ 1.5, got {kf.beta:.4f}"


def test_filter_adapts_to_regime_change():
    """
    The Kalman filter's main advantage over fixed β: when the true relationship
    between A and B shifts mid-series, the filter adapts.

    Setup: true β = 1.0 for first 150 bars, then shifts to 2.0.
    A fixed OLS β estimated on the full series would be stuck near 1.5.
    The Kalman β at the end should be closer to 2.0.
    """
    rng = np.random.default_rng(1)
    n = 300
    b = rng.normal(100, 2, n)
    a_first  = 1.0 * b[:n // 2] + rng.normal(0, 0.3, n // 2)
    a_second = 2.0 * b[n // 2:] + rng.normal(0, 0.3, n // 2)
    a = np.concatenate([a_first, a_second])

    # Faster process_noise so the filter can track the regime shift
    kf = KalmanHedgeRatio(process_noise=1e-3, obs_noise=0.1)
    for ai, bi in zip(a, b):
        kf.update(ai, bi)

    # After the shift, Kalman β should have moved past 1.5 toward 2.0
    assert kf.beta > 1.5, (
        f"Kalman β should have adapted toward 2.0 after regime shift, got {kf.beta:.4f}"
    )


def test_filter_point_in_time():
    """
    The Kalman β at bar t must be identical whether or not future bars exist.
    The recursion is inherently point-in-time: bar t's output depends only on
    bars 0..t, so deleting bars t+1.. cannot change it.
    """
    rng = np.random.default_rng(2)
    n = 100
    b = rng.normal(100, 2, n)
    a = 1.5 * b + rng.normal(0, 0.5, n)

    t = 50  # the bar we check

    # Run 1: filter stops at bar t
    kf1 = KalmanHedgeRatio()
    for ai, bi in zip(a[:t], b[:t]):
        kf1.update(ai, bi)
    beta_truncated = kf1.beta

    # Run 2: filter runs through all 100 bars; record β at bar t
    kf2 = KalmanHedgeRatio()
    beta_at_t_full = None
    for i, (ai, bi) in enumerate(zip(a, b)):
        kf2.update(ai, bi)
        if i == t - 1:
            beta_at_t_full = kf2.beta

    assert abs(beta_truncated - beta_at_t_full) < 1e-12, (
        f"Kalman β at bar {t} changed when future bars were added — look-ahead leak!"
    )


def test_uncertainty_shrinks_with_more_data():
    """
    P (estimation uncertainty) should decrease as more observations arrive —
    the filter becomes more confident in its β estimate over time.
    """
    rng = np.random.default_rng(3)
    n = 200
    b = rng.normal(100, 2, n)
    a = 1.5 * b + rng.normal(0, 0.5, n)

    kf = KalmanHedgeRatio()
    uncertainties = []
    for ai, bi in zip(a, b):
        kf.update(ai, bi)
        uncertainties.append(kf.P)

    # After a warmup period, P should be much smaller than at bar 1
    assert uncertainties[50] < uncertainties[1], (
        "Uncertainty P should decrease as more observations arrive"
    )


def test_update_returns_innovation():
    """
    update() must return A − β_prior * B (the innovation using the prior β).
    Hand check: start with β=1.0, P=1.0. Call update(a=150, b=100).
    innovation = 150 − 1.0*100 = 50.
    """
    kf = KalmanHedgeRatio(process_noise=1e-4, obs_noise=1.0)
    kf.beta = 1.0
    kf.P = 1.0

    innovation = kf.update(a=150.0, b=100.0)
    assert abs(innovation - 50.0) < 1e-10, (
        f"Expected innovation=50.0, got {innovation:.6f}"
    )


def test_zero_b_price_is_safe():
    """update() with b=0 should not crash or divide by zero."""
    kf = KalmanHedgeRatio()
    result = kf.update(a=100.0, b=0.0)
    assert result == 0.0


# ── KalmanPairsStrategy tests ─────────────────────────────────────────────────

def _make_kalman_scenario(n=120):
    """Synthetic price history for strategy tests."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    b = pd.Series([100.0] * n, index=dates, name="B")
    a_vals = [100 + rng.normal(0, 1) for _ in range(n)]
    a = pd.Series(a_vals, index=dates, name="A")
    return pd.concat([a, b], axis=1), dates


def test_kalman_strategy_signals_are_valid():
    """Signal must always be one of {-1, 0, +1}."""
    prices, dates = _make_kalman_scenario()
    strategy = KalmanPairsStrategy("A", "B", entry_z=1.5, exit_z=0.5, lookback=20)

    for i in range(len(dates)):
        ts = dates[i]
        signal = strategy.on_bar(ts, prices.iloc[: i + 1])
        assert signal in (-1, 0, 1), f"Invalid signal {signal} at bar {i}"


def test_kalman_strategy_no_signal_before_warmup():
    """First (lookback−1) bars: not enough innovations for the window → signal = 0."""
    prices, dates = _make_kalman_scenario()
    lookback = 20
    strategy = KalmanPairsStrategy("A", "B", lookback=lookback)

    for i in range(lookback - 1):
        signal = strategy.on_bar(dates[i], prices.iloc[: i + 1])
        assert signal == 0, f"Expected 0 before warmup at bar {i}, got {signal}"


def test_kalman_beta_updates_each_bar():
    """
    current_beta should change as new bars arrive — verifying the filter
    is actually updating and not frozen at its initial value of 0.
    """
    prices, dates = _make_kalman_scenario()
    strategy = KalmanPairsStrategy("A", "B")

    betas = []
    for i in range(30):
        strategy.on_bar(dates[i], prices.iloc[: i + 1])
        betas.append(strategy.current_beta)

    # β starts at 0 and should have moved substantially after 30 bars
    assert betas[-1] != 0.0, "Kalman β never moved from initial value 0"
    # β should not be the same every bar (it's updating)
    assert len(set(round(b, 8) for b in betas)) > 1, "Kalman β never changed"
