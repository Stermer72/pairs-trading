import numpy as np
import pandas as pd
import pytest
from src.pairs.stats import adf_test, hedge_ratio, engle_granger

RNG = np.random.default_rng(42)


# ── ADF tests ──────────────────────────────────────────────────────────────────

def test_adf_white_noise_is_stationary():
    """
    White noise: random numbers drawn independently around zero.
    Has no memory — each value is unrelated to the last.
    γ is strongly negative → ADF should confidently call it stationary.
    """
    series = pd.Series(RNG.normal(0, 1, 500))
    _, p_value, is_stationary = adf_test(series)
    assert is_stationary, f"White noise should be stationary, got p={p_value:.4f}"
    assert p_value < 0.05


def test_adf_random_walk_is_not_stationary():
    """
    Random walk: each value is the previous value plus a random step (cumulative sum).
    Drifts with no anchor — γ is near zero → ADF should not call it stationary.
    """
    steps = RNG.normal(0, 1, 500)
    series = pd.Series(steps.cumsum())
    _, p_value, is_stationary = adf_test(series)
    assert not is_stationary, f"Random walk should not be stationary, got p={p_value:.4f}"
    assert p_value > 0.05


def test_adf_returns_three_values():
    """adf_test must return exactly (statistic, p_value, is_stationary)."""
    series = pd.Series(RNG.normal(0, 1, 100))
    result = adf_test(series)
    assert len(result) == 3
    statistic, p_value, is_stationary = result
    assert isinstance(statistic, float)
    assert 0.0 <= p_value <= 1.0
    assert isinstance(is_stationary, bool)


def test_adf_statistic_more_negative_for_stationary():
    """
    A stationary series should produce a more negative ADF statistic than a random walk.
    More negative = stronger pull-back toward the mean = stronger evidence against unit root.
    """
    noise = pd.Series(RNG.normal(0, 1, 500))
    walk = pd.Series(RNG.normal(0, 1, 500).cumsum())
    stat_noise, _, _ = adf_test(noise)
    stat_walk, _, _ = adf_test(walk)
    assert stat_noise < stat_walk


# ── Hedge ratio tests ────────────────────────────────────────────────────────

def test_hedge_ratio_recovers_known_beta():
    """
    Build a synthetic pair where A = 2.5 * B + noise (true β = 2.5).
    OLS regression should recover β close to 2.5.
    """
    rng = np.random.default_rng(0)
    b = pd.Series(rng.normal(100, 5, 500))   # B is just random prices around 100
    a = 2.5 * b + rng.normal(0, 1, 500)      # A tracks B with true β=2.5, plus small noise
    beta = hedge_ratio(a, b)
    assert abs(beta - 2.5) < 0.1, f"Expected β≈2.5, got {beta:.4f}"


def test_hedge_ratio_returns_float():
    rng = np.random.default_rng(1)
    b = pd.Series(rng.normal(50, 2, 200))
    a = 1.5 * b + rng.normal(0, 0.5, 200)
    beta = hedge_ratio(a, b)
    assert isinstance(beta, float)


# ── Engle-Granger tests ──────────────────────────────────────────────────────

def make_cointegrated_pair(rng, n=500, true_beta=1.5):
    """
    Builds two price series that are cointegrated by construction.

    B is a random walk (drifts freely).
    A = true_beta * B + stationary_noise  (tracks B with a fixed ratio, plus small noise).

    The spread A - true_beta*B = stationary_noise, which is stationary by design.
    So ADF on the spread should pass easily.
    """
    b = pd.Series(rng.normal(0, 1, n).cumsum() + 100)  # random walk for B
    noise = pd.Series(rng.normal(0, 1, n))              # stationary noise
    a = true_beta * b + noise                           # A cointegrated with B
    return a, b


def test_engle_granger_detects_cointegrated_pair():
    """A synthetically cointegrated pair should be flagged as cointegrated."""
    rng = np.random.default_rng(7)
    a, b = make_cointegrated_pair(rng)
    beta, residuals, p_value, is_cointegrated = engle_granger(a, b)
    assert is_cointegrated, f"Cointegrated pair should pass, got p={p_value:.4f}"
    assert p_value < 0.05


def test_engle_granger_rejects_two_independent_random_walks():
    """Two unrelated random walks should NOT be flagged as cointegrated."""
    rng = np.random.default_rng(99)
    a = pd.Series(rng.normal(0, 1, 500).cumsum())
    b = pd.Series(rng.normal(0, 1, 500).cumsum())
    _, _, p_value, is_cointegrated = engle_granger(a, b)
    assert not is_cointegrated, f"Independent walks should not cointegrate, got p={p_value:.4f}"


def test_engle_granger_residuals_are_spread():
    """Residuals returned must equal A - beta*B exactly."""
    rng = np.random.default_rng(3)
    a, b = make_cointegrated_pair(rng)
    beta, residuals, _, _ = engle_granger(a, b)
    expected = a - beta * b
    pd.testing.assert_series_equal(residuals, expected)


def test_engle_granger_beta_close_to_true_value():
    """The recovered beta should be close to the true beta used to generate the pair."""
    rng = np.random.default_rng(5)
    true_beta = 1.5
    a, b = make_cointegrated_pair(rng, true_beta=true_beta)
    beta, _, _, _ = engle_granger(a, b)
    assert abs(beta - true_beta) < 0.15, f"Expected β≈{true_beta}, got {beta:.4f}"
