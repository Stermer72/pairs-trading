import numpy as np
import pandas as pd
from src.pairs.spread import build_spread, zscore
from src.pairs.kalman import KalmanHedgeRatio


class PairsStrategy:
    """
    Converts a z-score into a spread signal: +1 (long), -1 (short), or 0 (flat).

    Entry rule: when |z| crosses above entry_z, enter against the extreme.
        z > +entry_z  -> spread too wide  -> short the spread (-1): sell A, buy B
        z < -entry_z  -> spread too narrow -> long the spread (+1): buy A, sell B

    Exit rule: when |z| falls back below exit_z, the spread is back to normal -> go flat (0).

    Only uses history up to and including the current bar, no future data.
    Uses a fixed beta estimated on training data.
    """

    def __init__(
        self,
        ticker_a: str,
        ticker_b: str,
        beta: float,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        lookback: int = 60,
    ):
        self.ticker_a = ticker_a
        self.ticker_b = ticker_b
        self.beta = beta
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.lookback = lookback
        self._position = 0

    @property
    def current_beta(self) -> float:
        """The hedge ratio used for position sizing at the current bar."""
        return self.beta

    def on_bar(self, timestamp, history: pd.DataFrame) -> int:
        a = history[self.ticker_a]
        b = history[self.ticker_b]
        spread = build_spread(a, b, self.beta)
        z_series = zscore(spread, self.lookback)
        z = z_series.iloc[-1]

        if np.isnan(z):
            return 0

        if self._position == 0:
            if z > self.entry_z:
                self._position = -1
            elif z < -self.entry_z:
                self._position = +1
        else:
            if abs(z) < self.exit_z:
                self._position = 0

        return self._position


class KalmanPairsStrategy:
    """
    Like PairsStrategy but uses a Kalman filter to track a time-varying beta.

    At each bar, the Kalman filter:
      1. Produces an innovation (= A_t - beta_prior * B_t) using yesterday's beta.
         This innovation is the "spread" for this bar.
      2. Updates beta toward what today's prices imply.

    The z-score is computed over the running series of innovations (spreads),
    using a rolling window, same entry/exit logic as the fixed-beta strategy.

    Because the filter is purely recursive, it is automatically point-in-time:
    beta at bar t depends only on prices seen up to bar t.
    """

    def __init__(
        self,
        ticker_a: str,
        ticker_b: str,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        lookback: int = 60,
        process_noise: float = 1e-4,
        obs_noise: float = 1e-2,
    ):
        self.ticker_a = ticker_a
        self.ticker_b = ticker_b
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.lookback = lookback
        self.kalman = KalmanHedgeRatio(process_noise=process_noise, obs_noise=obs_noise)
        self._innovations: list[float] = []
        self._position = 0

    @property
    def current_beta(self) -> float:
        """Current Kalman beta estimate, updates every bar."""
        return self.kalman.beta

    def on_bar(self, timestamp, history: pd.DataFrame) -> int:
        a_price = float(history[self.ticker_a].iloc[-1])
        b_price = float(history[self.ticker_b].iloc[-1])

        # Update the filter; collect the innovation as this bar's spread value
        innovation = self.kalman.update(a_price, b_price)
        self._innovations.append(innovation)

        if len(self._innovations) < self.lookback:
            return 0

        window = self._innovations[-self.lookback:]
        mean = np.mean(window)
        std = np.std(window, ddof=1)

        if std < 1e-10:
            return 0

        z = (innovation - mean) / std

        if self._position == 0:
            if z > self.entry_z:
                self._position = -1
            elif z < -self.entry_z:
                self._position = +1
        else:
            if abs(z) < self.exit_z:
                self._position = 0

        return self._position
